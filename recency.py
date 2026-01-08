#!/usr/bin/env python3
"""
Recency Weighted Injury Calculations for IPI

This module implements time-weighted injury metrics using exponential decay
to make IPI calculations date-sensitive and responsive to recent injuries.
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import Dict, Optional


def compute_decay_weight(delta_days: float, half_life_days: float = 60.0) -> float:
    """
    Compute exponential decay weight for an injury event.
    
    Formula: w_e = 2^(-delta_days / half_life_days)
    
    Args:
        delta_days: Days between evaluation date and injury event date
        half_life_days: Half-life in days (default 60)
    
    Returns:
        Decay weight between 0 and 1
    """
    if delta_days < 0:
        # Future events get weight 0
        return 0.0
    
    if half_life_days <= 0:
        return 1.0
    
    weight = 2.0 ** (-delta_days / half_life_days)
    return max(0.0, min(1.0, weight))  # Clamp to [0, 1]


def compute_recency_injury_totals(
    injury_df: pd.DataFrame,
    eval_date: datetime,
    half_life_days: float = 60.0,
    type_multipliers: Optional[Dict[str, float]] = None,
    a_days: float = 0.1,
    b_games: float = 0.2
) -> pd.DataFrame:
    """
    Compute recency-weighted injury totals for all players at a given evaluation date.
    
    Args:
        injury_df: DataFrame with columns:
            - Player (or Player_Clean): Player name
            - StartDate (or Date): Injury start date (datetime)
            - DaysMiss: Days missed for this injury
            - GamesMissed: Games missed for this injury
            - InjuryType (optional): Type of injury for severity multiplier
        eval_date: Date to evaluate IPI at
        half_life_days: Half-life for exponential decay (default 60 days)
        type_multipliers: Dict mapping injury types to severity multipliers
            Default: {'torn': 2.0, 'fractured': 2.0, 'sprained': 1.2, 'strained': 1.1}
        a_days: Coefficient for days in shock calculation
        b_games: Coefficient for games in shock calculation
    
    Returns:
        DataFrame with columns:
            - Player (or Player_Clean)
            - Events_rec: Recency-weighted event count
            - DaysMiss_rec: Recency-weighted days missed
            - InjMiss_rec: Recency-weighted games missed
            - Shock_rec: Recency-weighted shock term
    """
    if injury_df.empty:
        return pd.DataFrame(columns=['Player', 'Events_rec', 'DaysMiss_rec', 'InjMiss_rec', 'Shock_rec'])
    
    # Standardize column names
    df = injury_df.copy()
    
    # Map column names
    player_col = 'Player' if 'Player' in df.columns else 'Player_Clean'
    date_col = 'StartDate' if 'StartDate' in df.columns else 'Date'
    
    # Ensure date column is datetime
    if date_col in df.columns:
        df[date_col] = pd.to_datetime(df[date_col], errors='coerce')
    
    # Default type multipliers
    if type_multipliers is None:
        type_multipliers = {
            'torn': 2.0,
            'fractured': 2.0,
            'broken': 2.0,
            'sprained': 1.2,
            'strained': 1.1,
            'sore': 1.0,
            'bruised': 1.0
        }
    
    # Initialize results
    results = []
    players = df[player_col].unique()
    
    for player in players:
        player_injuries = df[df[player_col] == player].copy()
        
        events_rec = 0.0
        days_miss_rec = 0.0
        inj_miss_rec = 0.0
        shock_rec = 0.0
        
        for _, row in player_injuries.iterrows():
            # Get injury date
            injury_date = row[date_col]
            
            if pd.isna(injury_date):
                continue
            
            # Calculate delta days
            delta_days = (eval_date - injury_date).total_seconds() / 86400.0
            
            # Clamp to 0 if future event
            if delta_days < 0:
                continue
            
            # Compute decay weight
            weight = compute_decay_weight(delta_days, half_life_days)
            
            # Get injury metrics
            days_miss = float(row.get('DaysMiss', 0))
            games_missed = float(row.get('GamesMissed', 0))
            
            # If GamesMissed not provided, estimate from DaysMiss
            if games_missed == 0 and days_miss > 0:
                games_missed = days_miss / 2.5  # ~1 game per 2.5 days
            
            # Accumulate recency-weighted totals
            events_rec += weight
            days_miss_rec += days_miss * weight
            inj_miss_rec += games_missed * weight
            
            # Compute shock term
            injury_type = str(row.get('InjuryType', '')).lower()
            if pd.isna(injury_type) or injury_type == '':
                injury_type = str(row.get('Notes', '')).lower()
            
            # Find matching type multiplier
            type_mult = 1.0
            for injury_key, mult in type_multipliers.items():
                if injury_key in injury_type:
                    type_mult = mult
                    break
            
            # Calculate shock for this event
            shock_e = type_mult * (a_days * days_miss + b_games * games_missed)
            shock_rec += shock_e * weight
        
        results.append({
            player_col: player,
            'Events_rec': events_rec,
            'DaysMiss_rec': days_miss_rec,
            'InjMiss_rec': inj_miss_rec,
            'Shock_rec': shock_rec
        })
    
    result_df = pd.DataFrame(results)
    
    # Fill missing values
    result_df = result_df.fillna(0)
    
    return result_df

