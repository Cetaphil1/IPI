#!/usr/bin/env python3
"""
Generate IPI Timeline for a Player

This script generates a daily IPI timeline for a chosen player, showing how
IPI spikes and decays over time based on recency-weighted injury calculations.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from datetime import datetime, timedelta
import argparse
import os
import sys

# Add parent directory to path to import NBA_IPI
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from NBA_IPI import NBAIPICalculator
from recency import compute_recency_injury_totals


def generate_player_timeline(
    player_name: str,
    start_date: datetime,
    end_date: datetime,
    half_life_days: float = 60.0,
    step_size_days: int = 1,
    output_png: str = None,
    output_csv: str = None
) -> pd.DataFrame:
    """
    Generate daily IPI timeline for a player.
    
    Args:
        player_name: Name of the player
        start_date: Start date for timeline
        end_date: End date for timeline
        half_life_days: Half-life for exponential decay (default 60)
        step_size_days: Step size in days (default 1)
        output_png: Path to save PNG output (optional)
        output_csv: Path to save CSV output (optional)
    
    Returns:
        DataFrame with columns: Date, IPI, Shock, Events_rec, DaysMiss_rec, InjMiss_rec
    """
    print(f"Generating IPI timeline for {player_name}")
    print(f"Date range: {start_date.strftime('%Y-%m-%d')} to {end_date.strftime('%Y-%m-%d')}")
    print(f"Half-life: {half_life_days} days")
    print(f"Step size: {step_size_days} days")
    
    # Initialize calculator
    calculator = NBAIPICalculator()
    
    # Load data
    print("Loading data...")
    calculator.load_season_files()
    calculator.load_injury_data_full()
    
    # Standardize player name
    standardized_name = calculator._standardize_name(player_name)
    
    # Check if player exists
    if standardized_name not in calculator.injury_history_players:
        print(f"Warning: Player {player_name} not found in injury history")
        # Try to find similar name
        possible_matches = [p for p in calculator.injury_history_players if player_name.lower() in p.lower() or p.lower() in player_name.lower()]
        if possible_matches:
            print(f"Possible matches: {possible_matches}")
            standardized_name = possible_matches[0]
            print(f"Using: {standardized_name}")
        else:
            print("Player not found. Returning empty DataFrame.")
            return pd.DataFrame()
    
    # Get player's season data to determine career window
    all_seasons = []
    for year, df in calculator.season_data.items():
        player_seasons = df[df['Player_Clean'] == standardized_name]
        if not player_seasons.empty:
            all_seasons.append(player_seasons)
    
    if not all_seasons:
        print(f"Player {player_name} not found in season data")
        return pd.DataFrame()
    
    player_seasons_df = pd.concat(all_seasons, ignore_index=True)
    min_season = int(player_seasons_df['Season'].min())
    max_season = int(player_seasons_df['Season'].max())
    
    # Calculate window stats once (static across all dates)
    print("Calculating player window statistics...")
    window_start = min_season
    window_end = max_season
    
    # Filter window data
    window_data = []
    for year in range(window_start, window_end + 1):
        if year in calculator.season_data:
            player_data = calculator.season_data[year][calculator.season_data[year]['Player_Clean'] == standardized_name]
            if not player_data.empty:
                window_data.append(player_data)
    
    if not window_data:
        print("No window data found")
        return pd.DataFrame()
    
    window_df = pd.concat(window_data, ignore_index=True)
    
    # Calculate static stats
    total_games_played = int(window_df['G'].sum())
    seasons_count = len(window_df)
    total_possible_games = seasons_count * 82
    
    if window_df['G'].sum() > 0:
        weighted_mpg = (window_df['MPG'] * window_df['G']).sum() / window_df['G'].sum()
    else:
        weighted_mpg = 0
    
    primary_position = window_df['Pos'].mode().iloc[0] if len(window_df['Pos'].mode()) > 0 else 'Unknown'
    
    # Calculate durability trend
    if len(window_df) > 1:
        from scipy.stats import linregress
        years = window_df['Season'].values
        gp_values = window_df['G'].values
        if len(set(years)) > 1:
            slope, _, _, _, _ = linregress(years, gp_values)
            durability_trend = slope
        else:
            durability_trend = 0
    else:
        durability_trend = 0
    
    # Calculate position average for workload
    calculator._calculate_window_position_averages(window_df, window_start, window_end)
    if '-' in primary_position:
        primary_position = primary_position.split('-')[0]
    position_avg = calculator.position_avg_mpg.get(primary_position, 25.0)
    baseline_mpg = 25.0
    workload_factor = weighted_mpg / baseline_mpg if weighted_mpg > 0 else 0.1
    
    # Filter raw injury events for this player
    if calculator.raw_injury_events.empty:
        print("No raw injury events available")
        return pd.DataFrame()
    
    player_injury_events = calculator.raw_injury_events[
        calculator.raw_injury_events['Player'] == standardized_name
    ].copy()
    
    if player_injury_events.empty:
        print(f"No injury events found for {player_name}")
        # Return timeline with zero IPI
        timeline_data = []
        current_date = start_date
        while current_date <= end_date:
            timeline_data.append({
                'Date': current_date,
                'IPI': 0.0,
                'Shock': 0.0,
                'Events_rec': 0.0,
                'DaysMiss_rec': 0.0,
                'InjMiss_rec': 0.0
            })
            current_date += timedelta(days=step_size_days)
        return pd.DataFrame(timeline_data)
    
    # Generate timeline
    print("Generating daily IPI timeline...")
    timeline_data = []
    current_date = start_date
    
    # Get all injury start dates for markers
    event_markers = sorted(player_injury_events['StartDate'].dropna().unique())
    
    while current_date <= end_date:
        # Compute recency totals at this date
        recency_totals = compute_recency_injury_totals(
            player_injury_events,
            current_date,
            half_life_days=half_life_days
        )
        
        if not recency_totals.empty and standardized_name in recency_totals['Player'].values:
            row = recency_totals[recency_totals['Player'] == standardized_name].iloc[0]
            events_rec = float(row['Events_rec'])
            days_miss_rec = float(row['DaysMiss_rec'])
            inj_miss_rec = float(row['InjMiss_rec'])
            shock_rec = float(row['Shock_rec'])
        else:
            events_rec = 0.0
            days_miss_rec = 0.0
            inj_miss_rec = 0.0
            shock_rec = 0.0
        
        # Calculate IPI components at this date
        # 1. Availability (static)
        availability = total_games_played / total_possible_games if total_possible_games > 0 else 1.0
        availability = min(availability, 1.0)
        a_norm = 1 - availability  # Lower availability = higher risk
        
        # 2. Injury Games Rate (recency-weighted)
        injury_rate = inj_miss_rec / total_possible_games if total_possible_games > 0 else 0
        i_norm = min(injury_rate * 2, 1.0)
        
        # 3. Injury Frequency (recency-weighted)
        frequency = events_rec / seasons_count if seasons_count > 0 else 0
        f_norm = min(frequency / 5, 1.0)
        
        # 4. Workload Factor (static)
        l_norm = min(workload_factor / 2.0, 1.0) if workload_factor > 0 else 0
        
        # 5. Durability Trend (static)
        beta_norm = min(abs(durability_trend) / 10.0, 1.0) if durability_trend < 0 else 0
        
        # 6. Recovery Severity (recency-weighted)
        recovery_severity = days_miss_rec / events_rec if events_rec > 0 else 0
        r_norm = min(recovery_severity / 30.0, 1.0)
        
        # 7. Shock (recency-weighted)
        s_norm = min(shock_rec / 50.0, 1.0)  # Normalize shock
        
        # Calculate raw IPI (weighted sum)
        raw_ipi = (1.6 * a_norm + 1.4 * i_norm + 1.2 * f_norm + 1.0 * l_norm + 
                   0.9 * beta_norm + 0.9 * r_norm + 1.0 * s_norm)
        raw_ipi = max(0, raw_ipi)
        
        # For single player, we can't compute league normalization
        # Use a simple scaling: multiply by 12.5 to get approximate 0-100 range
        ipi = min(max(raw_ipi * 12.5, 0), 100)
        
        timeline_data.append({
            'Date': current_date,
            'IPI': round(ipi, 1),
            'Shock': round(shock_rec, 2),
            'Events_rec': round(events_rec, 2),
            'DaysMiss_rec': round(days_miss_rec, 1),
            'InjMiss_rec': round(inj_miss_rec, 1)
        })
        
        current_date += timedelta(days=step_size_days)
    
    timeline_df = pd.DataFrame(timeline_data)
    
    # Plot if output path provided
    if output_png:
        plot_timeline(timeline_df, player_name, event_markers, output_png)
    
    # Save CSV if output path provided
    if output_csv:
        timeline_df.to_csv(output_csv, index=False)
        print(f"Timeline data saved to {output_csv}")
    
    return timeline_df


def plot_timeline(timeline_df: pd.DataFrame, player_name: str, event_markers: list, output_path: str):
    """
    Plot two-panel timeline: shocks on top, IPI on bottom.
    """
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 10), sharex=True)
    
    dates = timeline_df['Date']
    shocks = timeline_df['Shock']
    ipi_values = timeline_df['IPI']
    
    # Top panel: Shock spikes
    ax1.plot(dates, shocks, color='#d62728', linewidth=1.5, label='Shock')
    ax1.fill_between(dates, 0, shocks, alpha=0.3, color='#d62728')
    
    # Add vertical lines for injury events
    for event_date in event_markers:
        if event_date >= dates.min() and event_date <= dates.max():
            ax1.axvline(x=event_date, color='#ff7f0e', linestyle='--', alpha=0.7, linewidth=1)
    
    ax1.set_ylabel('Shock', fontsize=12, fontweight='bold')
    ax1.set_title(f'Injury Shocks Over Time: {player_name}', fontsize=14, fontweight='bold')
    ax1.grid(True, alpha=0.3)
    ax1.legend()
    
    # Bottom panel: IPI over time
    ax2.plot(dates, ipi_values, color='#1f77b4', linewidth=2, label='IPI')
    
    # Add risk zone bands
    ax2.axhspan(0, 40, alpha=0.1, color='green', label='Durable (0-40)')
    ax2.axhspan(40, 60, alpha=0.1, color='yellow', label='Medium Risk (40-60)')
    ax2.axhspan(60, 100, alpha=0.1, color='red', label='High Risk (60-100)')
    
    # Add vertical lines for injury events
    for event_date in event_markers:
        if event_date >= dates.min() and event_date <= dates.max():
            ax2.axvline(x=event_date, color='#ff7f0e', linestyle='--', alpha=0.7, linewidth=1)
    
    ax2.set_xlabel('Date', fontsize=12, fontweight='bold')
    ax2.set_ylabel('IPI', fontsize=12, fontweight='bold')
    ax2.set_title(f'IPI Over Time: {player_name}', fontsize=14, fontweight='bold')
    ax2.set_ylim(0, 100)
    ax2.grid(True, alpha=0.3)
    ax2.legend(loc='upper left')
    
    # Format x-axis dates
    ax2.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
    ax2.xaxis.set_major_locator(mdates.MonthLocator(interval=3))
    plt.setp(ax2.xaxis.get_majorticklabels(), rotation=45, ha='right')
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"Timeline plot saved to {output_path}")
    plt.close()


def main():
    parser = argparse.ArgumentParser(description='Generate IPI timeline for a player')
    parser.add_argument('player_name', type=str, help='Player name')
    parser.add_argument('--start_date', type=str, default=None, help='Start date (YYYY-MM-DD)')
    parser.add_argument('--end_date', type=str, default=None, help='End date (YYYY-MM-DD)')
    parser.add_argument('--half_life', type=float, default=60.0, help='Half-life in days (default: 60)')
    parser.add_argument('--step_size', type=int, default=1, help='Step size in days (default: 1)')
    parser.add_argument('--output_png', type=str, default=None, help='Output PNG path')
    parser.add_argument('--output_csv', type=str, default=None, help='Output CSV path')
    
    args = parser.parse_args()
    
    # Set default dates if not provided
    if args.start_date:
        start_date = datetime.strptime(args.start_date, '%Y-%m-%d')
    else:
        start_date = datetime(2010, 10, 1)
    
    if args.end_date:
        end_date = datetime.strptime(args.end_date, '%Y-%m-%d')
    else:
        end_date = datetime(2020, 6, 30)
    
    # Set default output paths
    if not args.output_png:
        safe_name = args.player_name.replace(' ', '_').replace("'", "")
        args.output_png = f"ipi_timeline_{safe_name}.png"
    
    if not args.output_csv:
        safe_name = args.player_name.replace(' ', '_').replace("'", "")
        args.output_csv = f"ipi_timeline_{safe_name}.csv"
    
    # Generate timeline
    timeline_df = generate_player_timeline(
        args.player_name,
        start_date,
        end_date,
        half_life_days=args.half_life,
        step_size_days=args.step_size,
        output_png=args.output_png,
        output_csv=args.output_csv
    )
    
    if not timeline_df.empty:
        print(f"\nTimeline generated successfully!")
        print(f"Date range: {timeline_df['Date'].min()} to {timeline_df['Date'].max()}")
        print(f"IPI range: {timeline_df['IPI'].min():.1f} to {timeline_df['IPI'].max():.1f}")
        print(f"Average IPI: {timeline_df['IPI'].mean():.1f}")
    else:
        print("Failed to generate timeline")


if __name__ == "__main__":
    main()

