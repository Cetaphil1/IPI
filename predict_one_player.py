#!/usr/bin/env python3
"""
Script to predict missed games for a single player using the trained pipeline.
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

from train import load_season_data, create_player_id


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
    parser = argparse.ArgumentParser(description='Predict missed games for a single player')
    parser.add_argument('--name', type=str, required=True, help='Player name (case insensitive substring match)')
    parser.add_argument('--season', type=int, required=True, help='Season year (e.g., 2019)')
    parser.add_argument('--agg', type=str, default='mean', choices=['last', 'mean', 'last3'],
                       help='Aggregation method (default: mean). Options: mean (recommended, uses all prior seasons), last (most recent season only), last3 (mean of last 3 seasons)')
    parser.add_argument('--plot', action='store_true', default=False, help='Generate bar charts comparing prediction vs actual')
    parser.add_argument('--out', type=str, default='artifacts/prediction_bar.png', help='Path to save plot (default: artifacts/prediction_bar.png)')
    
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
    df = load_season_data(".")
    
    # Create player_id
    df = create_player_id(df)
    
    # Sort by player_id and Season
    df = df.sort_values(['player_id', 'Season']).reset_index(drop=True)
    
    # Find matching player first (before building merged dataframe)
    name_lower = args.name.lower()
    season = args.season
    
    # Case insensitive search for player_id containing the name substring
    player_mask = df['player_id'].str.lower().str.contains(name_lower, na=False)
    matching_players = df[player_mask]['player_id'].unique()
    
    if len(matching_players) == 0:
        # Print first 25 player_id values that contain the last name part
        name_parts = name_lower.split()
        last_name = name_parts[-1] if name_parts else name_lower
        last_name_matches = df[df['player_id'].str.lower().str.contains(last_name, na=False)]
        unique_players = last_name_matches['player_id'].unique()[:25]
        
        print(f"\nNo matches found for player name '{args.name}'")
        print(f"\nFirst 25 player_id values containing '{last_name}':")
        for player_id in unique_players:
            print(f"  - {player_id}")
        sys.exit(1)
    
    # Take the first matching player_id
    player_id = matching_players[0]
    
    # Check if player has data for the requested season or earlier
    player_seasons = df[df['player_id'] == player_id]['Season'].unique()
    if season not in player_seasons and not any(s <= season for s in player_seasons):
        print(f"\nPlayer '{player_id}' has no data for season {season} or earlier")
        print(f"Available seasons: {sorted(player_seasons)}")
        sys.exit(1)
    
    # Build player history up to and including the requested season
    hist = df[(df['player_id'] == player_id) & (df['Season'] <= season)].copy()
    hist = hist.sort_values('Season').reset_index(drop=True)
    
    if len(hist) == 0:
        print(f"\nNo historical data found for player '{player_id}' up to season {season}")
        sys.exit(1)
    
    # Coerce numeric columns in history to match training data processing
    # This ensures consistency with how the model was trained
    for col in hist.select_dtypes(include=[np.number]).columns:
        if col not in ['Season']:  # Don't coerce Season
            hist[col] = pd.to_numeric(hist[col], errors='coerce')
    
    # Now build the merged dataframe to get feature columns and actual values
    df_current = df.copy()
    df_next = df[['player_id', 'Season', 'G']].copy()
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
        # Fallback: try to load from metrics.json or use feature_cols
        try:
            metrics_path = 'artifacts/metrics.json'
            if os.path.exists(metrics_path):
                with open(metrics_path, 'r') as f:
                    metrics = json.load(f)
                # If feature columns are stored in metrics, use them
                # Otherwise use feature_cols
                expected_cols = feature_cols
            else:
                expected_cols = feature_cols
        except:
            expected_cols = feature_cols
    
    # Determine available future seasons for multi-season forecast
    player_all_seasons = sorted(df[df['player_id'] == player_id]['Season'].unique())
    # Find seasons after the base season
    future_seasons = [s for s in player_all_seasons if s > season]
    # Limit to reasonable number of seasons (e.g., up to 4 seasons ahead)
    max_future_seasons = min(4, len(future_seasons))
    forecast_seasons = future_seasons[:max_future_seasons] if future_seasons else []
    
    # If no future seasons, just predict for season + 1
    if not forecast_seasons:
        forecast_seasons = [season + 1]
    
    # Collect results for multi-season forecast
    seasons_list = []
    pred_missed_list = []
    pred_avail_list = []
    actual_missed_list = []
    actual_avail_list = []
    
    agg_method = args.agg
    if agg_method == 'mean':
        print(f"\nBuilding features from {len(hist)} season(s) using 'mean' aggregation (default, uses all prior seasons)...")
    else:
        print(f"\nBuilding features from {len(hist)} season(s) using '{agg_method}' aggregation...")
    
    # Make predictions for each target season
    for target_season in forecast_seasons:
        # Build history up to the season before target (i.e., target_season - 1)
        base_season_for_target = target_season - 1
        hist_for_target = df[(df['player_id'] == player_id) & (df['Season'] <= base_season_for_target)].copy()
        hist_for_target = hist_for_target.sort_values('Season').reset_index(drop=True)
        
        if len(hist_for_target) == 0:
            continue
        
        # Coerce numeric columns
        for col in hist_for_target.select_dtypes(include=[np.number]).columns:
            if col not in ['Season']:
                hist_for_target[col] = pd.to_numeric(hist_for_target[col], errors='coerce')
        
        # Build aggregated features
        aggregated_features = build_aggregated_features(hist_for_target, agg_method, feature_cols)
        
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
        actual_row = df_merged[(df_merged['player_id'] == player_id) & (df_merged['Season'] == base_season_for_target)]
        if len(actual_row) > 0:
            next_games = actual_row.iloc[0]['next_games']
            actual_avail = next_games / 82.0
            actual_avail = max(0.0, min(1.0, actual_avail))
            actual_missed = 82 * (1 - actual_avail)
        else:
            actual_avail = None
            actual_missed = None
        
        # Store results
        seasons_list.append(target_season)
        pred_missed_list.append(pred_missed)
        pred_avail_list.append(pred_avail)
        actual_missed_list.append(actual_missed)
        actual_avail_list.append(actual_avail)
    
    # Build a list of rows for plotting
    plot_rows = []
    for i, target_season in enumerate(seasons_list):
        plot_rows.append({
            'season': target_season,
            'predicted_missed': pred_missed_list[i],
            'actual_missed': actual_missed_list[i],
            'predicted_avail': pred_avail_list[i],
            'actual_avail': actual_avail_list[i]
        })
    
    # Print results
    print("\n" + "="*60)
    print("PREDICTION RESULTS")
    print("="*60)
    print(f"Found player_id: {player_id}")
    print(f"Base season: {season}")
    if agg_method == 'mean':
        print(f"Aggregation method: mean (default, uses all prior seasons)")
    else:
        print(f"Aggregation method: {agg_method}")
    print(f"\nMulti-season forecast:")
    for i, target_season in enumerate(seasons_list):
        print(f"\nSeason {target_season}:")
        print(f"  Predicted availability: {pred_avail_list[i]:.3f}")
        print(f"  Predicted missed games: {pred_missed_list[i]:.1f}")
        if actual_avail_list[i] is not None:
            print(f"  Actual availability: {actual_avail_list[i]:.3f}")
            print(f"  Actual missed games: {actual_missed_list[i]:.1f}")
        else:
            print(f"  Actual: Not available")
    print("="*60)
    
    # Generate plots if requested
    if args.plot:
        import matplotlib.pyplot as plt
        
        # Get player name for title
        player_name_row = df[df['player_id'] == player_id].iloc[0]
        player_name_display = player_name_row.get('Player', player_id)
        
        # Ensure output directory exists
        out_dir = os.path.dirname(args.out)
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
        
        # Extract data from plot_rows
        seasons = [row['season'] for row in plot_rows]
        pred_missed = [row['predicted_missed'] for row in plot_rows]
        actual_missed = [row['actual_missed'] for row in plot_rows]
        pred_avail = [row['predicted_avail'] for row in plot_rows]
        actual_avail = [row['actual_avail'] for row in plot_rows]
        
        # Chart 1: Missed games
        x_pos = np.arange(len(seasons))
        width = 0.35
        
        fig, ax = plt.subplots(figsize=(10, 5))
        
        bars1 = ax.bar(x_pos - width/2, pred_missed, width, label='Predicted', alpha=0.8)
        
        # Only include actual bars for seasons where actual exists
        actual_missed_plot = []
        actual_positions = []
        for i, actual_val in enumerate(actual_missed):
            if actual_val is not None:
                actual_missed_plot.append(actual_val)
                actual_positions.append(x_pos[i] + width/2)
        
        if len(actual_missed_plot) > 0:
            bars2 = ax.bar(actual_positions, actual_missed_plot, width, label='Actual', alpha=0.8)
        
        ax.set_xlabel('Season')
        ax.set_ylabel('Missed games')
        ax.set_title(f'{player_name_display} forecast from {season}')
        ax.set_xticks(x_pos)
        ax.set_xticklabels(seasons)
        ax.legend()
        ax.grid(True, alpha=0.3, axis='y')
        
        plt.tight_layout()
        plt.savefig(args.out, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"Saved plot to: {args.out}")
        
        # Chart 2: Availability
        plot_path_avail = 'artifacts/prediction_bar_availability.png'
        os.makedirs(os.path.dirname(plot_path_avail), exist_ok=True)
        
        fig, ax = plt.subplots(figsize=(10, 5))
        
        bars1 = ax.bar(x_pos - width/2, pred_avail, width, label='Predicted', alpha=0.8)
        
        # Only include actual bars for seasons where actual exists
        actual_avail_plot = []
        actual_positions = []
        for i, actual_val in enumerate(actual_avail):
            if actual_val is not None:
                actual_avail_plot.append(actual_val)
                actual_positions.append(x_pos[i] + width/2)
        
        if len(actual_avail_plot) > 0:
            bars2 = ax.bar(actual_positions, actual_avail_plot, width, label='Actual', alpha=0.8)
        
        ax.set_xlabel('Season')
        ax.set_ylabel('Availability')
        ax.set_title(f'{player_name_display} forecast from {season}')
        ax.set_xticks(x_pos)
        ax.set_xticklabels(seasons)
        ax.legend()
        ax.grid(True, alpha=0.3, axis='y')
        
        plt.tight_layout()
        plt.savefig(plot_path_avail, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"Saved plot to: {plot_path_avail}")


if __name__ == "__main__":
    main()

