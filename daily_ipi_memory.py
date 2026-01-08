#!/usr/bin/env python3
"""
Daily IPI Memory Model

This module implements a memory-based daily IPI calculation where injuries
add to a cumulative memory that decays exponentially over time.
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple
import math


def compute_lambda_decay(half_life_days: float = 180.0) -> float:
    """
    Compute lambda decay constant for exponential memory decay.
    
    Formula: lambda_decay = 2^(-1.0 / H)
    where H is the half-life in days.
    
    Args:
        half_life_days: Half-life in days (default 180)
    
    Returns:
        Lambda decay constant (0 < lambda < 1)
    """
    if half_life_days <= 0:
        return 1.0  # No decay if invalid half-life
    
    lambda_decay = 2.0 ** (-1.0 / half_life_days)
    return lambda_decay


def compute_injury_shock(
    days_out: float,
    injury_type: Optional[str] = None,
    recurrence_flag: bool = False,
    body_part: Optional[str] = None,
    previous_injuries: Optional[List[Dict]] = None
) -> float:
    """
    Compute injury shock value for a single injury event.
    
    Args:
        days_out: Number of days the player was out
        injury_type: Optional injury type label ('minor', 'moderate', 'major')
        recurrence_flag: Whether this is a recurring injury
        body_part: Optional body part identifier for recurrence detection
        previous_injuries: List of previous injuries with 'date' and 'body_part' keys
    
    Returns:
        Shock value S = weight * severity * recurrence_multiplier
    """
    # Base severity: log(1 + days_out)
    severity = math.log(1.0 + max(0, days_out))
    
    # Type weight
    if injury_type:
        type_weights = {
            'minor': 0.8,
            'moderate': 1.0,
            'major': 1.4
        }
        weight = type_weights.get(injury_type.lower(), 1.0)
    else:
        # Infer from days_out
        if days_out <= 7:
            weight = 0.8
        elif days_out <= 30:
            weight = 1.0
        else:
            weight = 1.4
    
    # Recurrence multiplier
    recurrence_multiplier = 1.0
    if recurrence_flag:
        recurrence_multiplier = 1.5
    elif body_part and previous_injuries:
        # Check if same body part occurred within 365 days
        for prev_injury in previous_injuries:
            if prev_injury.get('body_part') == body_part:
                days_ago = (datetime.now() - prev_injury.get('date', datetime.now())).days
                if days_ago <= 365:
                    recurrence_multiplier = 1.5
                    break
    
    # Shock = weight * severity * recurrence_multiplier
    shock = weight * severity * recurrence_multiplier
    
    return shock


def build_daily_memory_timeline(
    player_name: str,
    injury_events: pd.DataFrame,
    start_date: datetime,
    end_date: datetime,
    half_life_days: float = 180.0
) -> pd.DataFrame:
    """
    Build a daily memory timeline for a player.
    
    Memory decays exponentially: M_t = lambda_decay * M_{t-1}
    On injury start dates: M_t = lambda_decay * M_{t-1} + S_event
    
    Args:
        player_name: Name of the player
        injury_events: DataFrame with columns:
            - 'StartDate': datetime of injury start
            - 'DaysMiss': days out for this injury
            - 'InjuryType': optional type label
            - 'BodyPart': optional body part identifier
        start_date: First date in timeline
        end_date: Last date in timeline
        half_life_days: Half-life for memory decay (default 180)
    
    Returns:
        DataFrame with columns:
            - 'date': daily dates
            - 'memory': memory value on that date
            - 'injury_event_start': boolean indicating injury start
            - 'days_out': days out for injury (if applicable)
            - 'shock': shock value for injury (if applicable)
    """
    # Compute lambda decay
    lambda_decay = compute_lambda_decay(half_life_days)
    
    # Generate daily date range
    dates = pd.date_range(start=start_date, end=end_date, freq='D')
    
    # Initialize memory timeline
    timeline_data = []
    memory = 0.0
    
    # Track previous injuries for recurrence detection
    previous_injuries = []
    
    # Create a lookup for injury events by date
    injury_lookup = {}
    if not injury_events.empty and 'StartDate' in injury_events.columns:
        for _, row in injury_events.iterrows():
            start_date_injury = pd.to_datetime(row['StartDate'])
            if start_date <= start_date_injury <= end_date:
                injury_lookup[start_date_injury.date()] = {
                    'days_out': float(row.get('DaysMiss', 0)),
                    'injury_type': row.get('InjuryType', None),
                    'body_part': row.get('BodyPart', None)
                }
    
    # Process each day
    for date in dates:
        date_only = date.date()
        
        # Apply decay: M = lambda_decay * M
        memory = lambda_decay * memory
        
        # Check if injury event starts on this day
        injury_info = injury_lookup.get(date_only)
        shock = 0.0
        days_out = 0.0
        is_injury_start = False
        
        if injury_info:
            is_injury_start = True
            days_out = injury_info['days_out']
            
            # Compute shock for this injury
            shock = compute_injury_shock(
                days_out=days_out,
                injury_type=injury_info.get('injury_type'),
                body_part=injury_info.get('body_part'),
                previous_injuries=previous_injuries
            )
            
            # Add shock to memory: M = M + S_event
            memory = memory + shock
            
            # Record this injury for recurrence detection
            previous_injuries.append({
                'date': date,
                'body_part': injury_info.get('body_part'),
                'days_out': days_out
            })
        
        timeline_data.append({
            'date': date,
            'memory': memory,
            'injury_event_start': is_injury_start,
            'days_out': days_out,
            'shock': shock
        })
    
    timeline_df = pd.DataFrame(timeline_data)
    return timeline_df


def convert_memory_to_ipi(
    memory_timeline: pd.DataFrame,
    global_mean: Optional[float] = None,
    global_std: Optional[float] = None,
    use_global: bool = True
) -> pd.DataFrame:
    """
    Convert memory values to IPI scores using bell curve scaling.
    
    Option 1 (use_global=False): League relative bell curve each day
    Option 2 (use_global=True): Absolute baseline bell curve using global stats
    
    Formula: z = (M - mean) / std
            IPI = clip(50 + 15*z, 0, 100)
    
    Args:
        memory_timeline: DataFrame with 'memory' column
        global_mean: Global mean memory (for Option 2)
        global_std: Global std memory (for Option 2)
        use_global: If True, use global stats; if False, compute daily stats
    
    Returns:
        DataFrame with added 'ipi_daily' column
    """
    df = memory_timeline.copy()
    
    if use_global:
        # Option 2: Use global mean and std
        if global_mean is None or global_std is None:
            # Compute from this timeline if not provided
            global_mean = df['memory'].mean()
            global_std = df['memory'].std()
        
        if global_std > 0:
            z_scores = (df['memory'] - global_mean) / global_std
        else:
            z_scores = np.zeros(len(df))
        
        df['ipi_daily'] = np.clip(50 + 15 * z_scores, 0, 100)
    else:
        # Option 1: Compute daily stats (not implemented yet)
        # For now, fall back to global
        if global_mean is None or global_std is None:
            global_mean = df['memory'].mean()
            global_std = df['memory'].std()
        
        if global_std > 0:
            z_scores = (df['memory'] - global_mean) / global_std
        else:
            z_scores = np.zeros(len(df))
        
        df['ipi_daily'] = np.clip(50 + 15 * z_scores, 0, 100)
    
    return df

