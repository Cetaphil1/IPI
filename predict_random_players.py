#!/usr/bin/env python3
"""
Script to run predictions for N random player seasons and print a compact report.
"""

import pandas as pd
import numpy as np
import joblib
import argparse
import os
import sys
import json

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'src'))

from train import load_season_data, create_player_id, prepare_training_data


def build_aggregated_features(hist: pd.DataFrame, agg_method: str, feature_cols: list) -> pd.Series:
    """
    Build aggregated features from player history.
    
    Args:
        hist: DataFrame with player's historical seasons (sorted by Season ascending)
        agg_method: 'mean' (recommended, default), 'last', or 'last3'
        feature_cols: List of feature column names expected by the pipeline
    
    Returns:
        Series with aggregated feature values
    """
    hist = hist.sort_values('Season').reset_index(drop=True)
    
    # Identify numeric and categorical columns
    numeric_cols = []
    categorical_cols = []
    
    for col in feature_cols:
        if col in hist.columns:
            if hist[col].dtype in ['int64', 'float64']:
                numeric_cols.append(col)
            else:
                categorical_cols.append(col)
    
    feature_dict = {}
    
    # Handle numeric columns based on aggregation method
    if agg_method == 'last':
        # Use most recent season values
        if len(hist) > 0:
            last_row = hist.iloc[-1]
            for col in numeric_cols:
                feature_dict[col] = last_row[col]
    elif agg_method == 'mean':
        # Use mean of all prior seasons (recommended default method)
        for col in numeric_cols:
            feature_dict[col] = hist[col].mean()
    elif agg_method == 'last3':
        # Use mean of last 3 seasons (or all if fewer than 3)
        last_n = min(3, len(hist))
        if last_n > 0:
            last_n_rows = hist.iloc[-last_n:]
            for col in numeric_cols:
                feature_dict[col] = last_n_rows[col].mean()
        else:
            for col in numeric_cols:
                feature_dict[col] = np.nan
    else:
        raise ValueError(f"Unknown aggregation method: {agg_method}")
    
    # Handle categorical columns - use last row (most recent)
    if len(hist) > 0:
        last_row = hist.iloc[-1]
        for col in categorical_cols:
            feature_dict[col] = last_row[col]
    else:
        for col in categorical_cols:
            feature_dict[col] = None
    
    return pd.Series(feature_dict)


def main():
    """Main prediction function."""
    parser = argparse.ArgumentParser(description='Predict missed games for N random player seasons')
    parser.add_argument('--n', type=int, default=20, help='Number of random players to predict (default: 20)')
    parser.add_argument('--season', type=int, required=True, help='Season year (e.g., 2019). Predicts for season+1 using data up to this season.')
    parser.add_argument('--agg', type=str, default='mean', choices=['last', 'mean', 'last3'],
                       help='Aggregation method (default: mean). Options: mean (recommended, uses all prior seasons), last (most recent season only), last3 (mean of last 3 seasons)')
    parser.add_argument('--seed', type=int, default=42, help='Random seed for reproducibility (default: 42)')
    
    args = parser.parse_args()
    
    # Check if pipeline exists
    pipeline_path = 'artifacts/best_pipeline.joblib'
    if not os.path.exists(pipeline_path):
        print(f"ERROR: Pipeline file not found at {pipeline_path}")
        print("Please train the model first using src/train.py")
        sys.exit(1)
    
    print("Loading trained pipeline...")
    pipeline = joblib.load(pipeline_path)
    
    print("Loading and preparing data...")
    # Load season data
    df_raw = load_season_data(".")
    
    # Create player_id
    df_raw = create_player_id(df_raw)
    
    # Sort by player_id and Season
    df_raw = df_raw.sort_values(['player_id', 'Season']).reset_index(drop=True)
    
    # Coerce numeric columns in raw data to match training data processing
    for col in df_raw.select_dtypes(include=[np.number]).columns:
        if col not in ['Season']:  # Don't coerce Season
            df_raw[col] = pd.to_numeric(df_raw[col], errors='coerce')
    
    # Build merged dataframe using prepare_training_data to get feature columns
    # This gives us the merged player-season pairs (t to t+1)
    X, y, baseline, seasons, numeric_features, categorical_features = prepare_training_data(df_raw)
    
    # Reconstruct df_merged from the prepared data for accessing actual values
    # We need to merge back to get the full merged dataframe with actual missed_games_next
    df_current = df_raw.copy()
    df_next = df_raw[['player_id', 'Season', 'G']].copy()
    df_next['Season'] = df_next['Season'] - 1
    df_next = df_next.rename(columns={'G': 'next_games'})
    
    df_merged = df_current.merge(
        df_next,
        on=['player_id', 'Season'],
        how='inner'
    )
    
    df_merged["G"] = pd.to_numeric(df_merged["G"], errors="coerce")
    df_merged["next_games"] = pd.to_numeric(df_merged["next_games"], errors="coerce")
    df_merged = df_merged.dropna(subset=["G", "next_games"])
    
    # Build feature columns (exclude target, baseline, and join columns)
    exclude_cols = [
        'availability_next', 'availability_current', 'next_games',
        'Player', 'player_id', 'Season'
    ]
    
    feature_cols = [col for col in df_merged.columns if col not in exclude_cols]
    
    # Get expected feature columns from pipeline if available
    if hasattr(pipeline, 'feature_names_in_'):
        expected_cols = list(pipeline.feature_names_in_)
    else:
        expected_cols = feature_cols
    
    # Build pool of eligible player_ids that have at least one record with Season == args.season
    eligible_players = df_raw[df_raw['Season'] == args.season]['player_id'].unique()
    
    if len(eligible_players) == 0:
        print(f"\nERROR: No players found with data for season {args.season}")
        sys.exit(1)
    
    # Randomly sample N unique player_ids
    n_sample = min(args.n, len(eligible_players))
    rng = np.random.RandomState(args.seed)
    selected_player_ids = rng.choice(eligible_players, size=n_sample, replace=False)
    
    print(f"\nSelected {n_sample} random players (seed={args.seed})")
    print(f"Predicting availability for season {args.season + 1} using data up to season {args.season}")
    print(f"Aggregation method: {args.agg}")
    print("\n" + "="*80)
    
    # Store results for MAE calculation (only for cases with actual values)
    # Store availability values for MAE calculation
    avail_predictions_with_actual = []
    avail_actuals = []
    results = []
    
    # Process each player
    for player_id in selected_player_ids:
        try:
            # Get player name for display
            player_name_row = df_raw[df_raw['player_id'] == player_id].iloc[0]
            player_name = player_name_row.get('Player', player_id)
            
            # Build player history up to and including the requested season
            hist = df_raw[(df_raw['player_id'] == player_id) & (df_raw['Season'] <= args.season)].copy()
            hist = hist.sort_values('Season').reset_index(drop=True)
            
            if len(hist) == 0:
                # Skip if no history
                results.append({
                    'player_name': player_name,
                    'player_id': player_id,
                    'pred_avail': None,
                    'pred_missed': None,
                    'actual_avail': None,
                    'actual_missed': None,
                    'error': 'No historical data'
                })
                continue
            
            # Build aggregated features
            aggregated_features = build_aggregated_features(hist, args.agg, feature_cols)
            
            # Create X_one DataFrame with correct column ordering
            X_one = pd.DataFrame([aggregated_features])
            X_one = X_one.reindex(columns=expected_cols)
            
            # Make prediction (model outputs availability in [0, 1])
            prediction = pipeline.predict(X_one)[0]
            
            # Treat prediction as availability and clip to [0.0, 1.0]
            pred_avail = float(prediction)
            pred_avail = max(0.0, min(1.0, pred_avail))
            pred_missed = 82 * (1 - pred_avail)
            
            # Get actual values from merged dataframe if available
            actual_row = df_merged[(df_merged['player_id'] == player_id) & (df_merged['Season'] == args.season)]
            if len(actual_row) > 0:
                next_games = actual_row.iloc[0]['next_games']
                actual_avail = next_games / 82.0
                actual_avail = max(0.0, min(1.0, actual_avail))
                actual_missed = 82 * (1 - actual_avail)
                actual_available = True
            else:
                actual_available = False
                actual_avail = None
                actual_missed = None
            
            # Store for MAE calculation (only when actual is available)
            if actual_available:
                avail_predictions_with_actual.append(pred_avail)
                avail_actuals.append(actual_avail)
            
            results.append({
                'player_name': player_name,
                'player_id': player_id,
                'pred_avail': pred_avail,
                'pred_missed': pred_missed,
                'actual_avail': actual_avail,
                'actual_missed': actual_missed,
                'actual_available': actual_available
            })
            
        except Exception as e:
            # Handle any errors gracefully
            player_name = df_raw[df_raw['player_id'] == player_id].iloc[0].get('Player', player_id) if len(df_raw[df_raw['player_id'] == player_id]) > 0 else player_id
            results.append({
                'player_name': player_name,
                'player_id': player_id,
                'pred_avail': None,
                'pred_missed': None,
                'actual_avail': None,
                'actual_missed': None,
                'error': str(e)
            })
    
    # Print results
    for result in results:
        player_name = result['player_name']
        base_season = args.season
        target_season = args.season + 1
        
        if result['pred_avail'] is not None:
            avail_pred_str = f"{result['pred_avail']:.3f}"
            missed_pred_str = f"{result['pred_missed']:.1f}"
        else:
            avail_pred_str = "ERROR"
            missed_pred_str = "ERROR"
        
        if result['actual_avail'] is not None:
            avail_actual_str = f"{result['actual_avail']:.3f}"
            missed_actual_str = f"{result['actual_missed']:.1f}"
        else:
            avail_actual_str = "NA"
            missed_actual_str = "NA"
        
        print(f"{player_name} | base_season={base_season} -> target={target_season} | avail_pred={avail_pred_str} | missed_pred={missed_pred_str} | avail_actual={avail_actual_str} | missed_actual={missed_actual_str}")
    
    # Compute MAE over subset where actual is available (using availability)
    if len(avail_actuals) > 0:
        mae = np.mean(np.abs(np.array(avail_predictions_with_actual) - np.array(avail_actuals)))
        games_mae = 82 * mae
        print("="*80)
        print(f"Subset MAE ({len(avail_actuals)} with actual): {mae:.3f} (availability)")
        print(f"Subset MAE ({len(avail_actuals)} with actual): {games_mae:.3f} (games)")
    else:
        print("="*80)
        print("Subset MAE: N/A (no actual values available)")
    
    # Bar graphs section - only for 2019 expected vs actual
    if args.season == 2019:
        import matplotlib.pyplot as plt
        
        # Filter results to only those with actual values available
        results_with_actual = [r for r in results if r.get('actual_available', False)]
        
        if len(results_with_actual) > 0:
            print("\n" + "="*80)
            print("BAR GRAPHS SECTION - 2019 Expected vs Actual")
            print("="*80)
            
            # Prepare data for plotting
            player_names = [r['player_name'] for r in results_with_actual]
            pred_avail = [r['pred_avail'] for r in results_with_actual]
            actual_avail = [r['actual_avail'] for r in results_with_actual]
            pred_missed = [r['pred_missed'] for r in results_with_actual]
            actual_missed = [r['actual_missed'] for r in results_with_actual]
            
            # Create plots directory if needed
            os.makedirs('artifacts/plots', exist_ok=True)
            
            # Chart 1: Availability comparison
            fig, ax = plt.subplots(figsize=(14, 8))
            x_pos = np.arange(len(player_names))
            width = 0.35
            
            bars1 = ax.bar(x_pos - width/2, pred_avail, width, label='Expected (2019)', alpha=0.8)
            bars2 = ax.bar(x_pos + width/2, actual_avail, width, label='Actual', alpha=0.8)
            
            ax.set_xlabel('Player', fontsize=12)
            ax.set_ylabel('Availability', fontsize=12)
            ax.set_title(f'2019 Expected vs Actual Availability', fontsize=14, fontweight='bold')
            ax.set_xticks(x_pos)
            ax.set_xticklabels(player_names, rotation=45, ha='right', fontsize=9)
            ax.legend(fontsize=11)
            ax.grid(True, alpha=0.3, axis='y')
            
            plt.tight_layout()
            plot_path_avail = 'artifacts/plots/2019_expected_vs_actual_availability.png'
            plt.savefig(plot_path_avail, dpi=150, bbox_inches='tight')
            plt.close()
            print(f"Saved availability chart to: {plot_path_avail}")
            
            # Chart 2: Missed games comparison
            fig, ax = plt.subplots(figsize=(14, 8))
            
            bars1 = ax.bar(x_pos - width/2, pred_missed, width, label='Expected (2019)', alpha=0.8)
            bars2 = ax.bar(x_pos + width/2, actual_missed, width, label='Actual', alpha=0.8)
            
            ax.set_xlabel('Player', fontsize=12)
            ax.set_ylabel('Missed Games', fontsize=12)
            ax.set_title(f'2019 Expected vs Actual Missed Games', fontsize=14, fontweight='bold')
            ax.set_xticks(x_pos)
            ax.set_xticklabels(player_names, rotation=45, ha='right', fontsize=9)
            ax.legend(fontsize=11)
            ax.grid(True, alpha=0.3, axis='y')
            
            plt.tight_layout()
            plot_path_missed = 'artifacts/plots/2019_expected_vs_actual_missed_games.png'
            plt.savefig(plot_path_missed, dpi=150, bbox_inches='tight')
            plt.close()
            print(f"Saved missed games chart to: {plot_path_missed}")


if __name__ == "__main__":
    main()

