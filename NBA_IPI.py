#!/usr/bin/env python3
"""
NBA Injury Prone Index (IPI) Calculator

This module implements a comprehensive injury risk assessment system for NBA players
based on historical performance, injury data, and durability metrics.

IPI Score Range: 0-100 (Low = Durable, High = Injury Prone)
"""

import pandas as pd
import numpy as np
import os
import re
from datetime import datetime, timedelta
from scipy.stats import norm, linregress
from typing import Dict, List, Tuple, Optional
import warnings
warnings.filterwarnings('ignore')

class NBAIPICalculator:
    """
    NBA Injury Prone Index Calculator
    
    Calculates injury risk scores for NBA players based on:
    - Availability (games played vs total games)
    - Injury frequency and severity
    - Workload factors
    - Durability trends over time
    """
    
    def __init__(self, data_dir: str = "."):
        """Initialize the IPI calculator with data directory path."""
        self.data_dir = data_dir
        self.season_data = {}
        self.draft_data = pd.DataFrame()
        self.injury_data = pd.DataFrame()
        self.raw_injury_events = pd.DataFrame()  # Raw injury events with dates for recency calculations
        self.player_stats = pd.DataFrame()
        self.injury_history_players = set()  # All players mentioned in injury history CSV
        
        # Position average MPG (will be calculated from data)
        self.position_avg_mpg = {}
        
    def load_season_files(self) -> Dict[int, pd.DataFrame]:
        """
        Load all season stat files (2007-2020, excluding missing years).
        
        Handles players with multiple team entries (2TM, 3TM) by keeping only
        the total season stats (2TM/3TM rows).
        
        Returns:
            Dict mapping year to DataFrame of player stats
        """
        print("Loading season stat files...")
        
        # Available years based on file listing
        available_years = []
        for year in range(2007, 2021):
            filepath = os.path.join(self.data_dir, f"{year}.csv")
            if os.path.exists(filepath):
                available_years.append(year)
        
        print(f"Found season files for years: {available_years}")
        
        for year in available_years:
            filepath = os.path.join(self.data_dir, f"{year}.csv")
            try:
                # Try to read as regular season file first
                df = pd.read_csv(filepath)
                
                # Check if this looks like a draft file (has header row)
                if 'Player' not in df.columns and len(df.columns) > 20:
                    # Skip this file - it's likely a draft file misnamed
                    print(f"Skipping {year}.csv - appears to be draft data")
                    continue
                
                # Clean and process the data
                df = self._clean_season_data(df, year)
                self.season_data[year] = df
                print(f"Loaded {year}: {len(df)} players")
                
            except Exception as e:
                print(f"Error loading {year}.csv: {e}")
                continue
        
        return self.season_data
    
    def _clean_season_data(self, df: pd.DataFrame, year: int) -> pd.DataFrame:
        """
        Clean season data by handling multi-team players and standardizing names.
        
        For players with 2TM/3TM entries, keep only the total season stats.
        """
        # Create a copy to avoid modifying original
        df = df.copy()
        
        # Add season year
        df['Season'] = year
        
        # Handle missing values
        numeric_cols = ['G', 'GS', 'MP', 'Age']
        for col in numeric_cols:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors='coerce')
        
        # Standardize player names
        df['Player_Clean'] = df['Player'].apply(self._standardize_name)
        
        # Handle multi-team players
        # For each player-age combination, if there are 2TM/3TM rows, keep only those
        processed_rows = []
        
        for (player, age), group in df.groupby(['Player_Clean', 'Age']):
            if len(group) > 1:
                # Check if there's a 2TM or 3TM entry
                multi_team = group[group['Team'].isin(['2TM', '3TM'])]
                if len(multi_team) > 0:
                    # Keep only the multi-team total
                    processed_rows.append(multi_team.iloc[0])
                else:
                    # No multi-team entry, keep the first one (shouldn't happen but safety)
                    processed_rows.append(group.iloc[0])
            else:
                # Single entry, keep it
                processed_rows.append(group.iloc[0])
        
        if processed_rows:
            result = pd.DataFrame(processed_rows).reset_index(drop=True)
        else:
            result = df
        
        # Calculate MPG if not present - handle both total MP and per-game MP
        if 'MP' in result.columns and 'G' in result.columns:
            # Check if MP looks like total minutes (large numbers) or per-game (small numbers)
            avg_mp = result['MP'].mean()
            if avg_mp > 100:  # Likely total minutes
                result['MPG'] = result['MP'] / result['G']
            else:  # Already per-game
                result['MPG'] = result['MP']
            result['MPG'] = result['MPG'].fillna(0)
        
        return result
    
    def _standardize_name(self, name: str) -> str:
        """
        Standardize player names for consistent matching across datasets.
        
        Removes special characters, standardizes spacing, handles common variations.
        """
        if pd.isna(name):
            return ""
        
        # Remove asterisks and other special characters
        name = re.sub(r'[*]', '', str(name))
        
        # Handle common name variations
        name_replacements = {
            'Jr.': 'Jr',
            'Sr.': 'Sr',
            'III': 'III',
            'II': 'II'
        }
        
        for old, new in name_replacements.items():
            name = name.replace(old, new)
        
        # Clean up spacing
        name = ' '.join(name.split())
        
        return name.strip()
    
    def load_draft_files(self) -> pd.DataFrame:
        """
        Load and combine all draft files (2006-2022).
        
        Returns:
            DataFrame with draft information for all years
        """
        print("Loading draft files...")
        
        draft_dfs = []
        
        for year in range(2006, 2023):
            # Handle filename variations
            possible_files = [
                f"draft_{year}.csv",
                f"draft_{year}csv.csv",  # Handle typos like draft_2014csv.csv
                f"draff_{year}.csv"     # Handle typos like draff_2008.csv
            ]
            
            filepath = None
            for filename in possible_files:
                test_path = os.path.join(self.data_dir, filename)
                if os.path.exists(test_path):
                    filepath = test_path
                    break
            
            if filepath:
                try:
                    # Skip header row for draft files
                    df = pd.read_csv(filepath, skiprows=1)
                    df['Draft_Year'] = year
                    
                    # Standardize player names
                    if 'Player' in df.columns:
                        df['Player_Clean'] = df['Player'].apply(self._standardize_name)
                    
                    draft_dfs.append(df)
                    print(f"Loaded draft {year}: {len(df)} players")
                    
                except Exception as e:
                    print(f"Error loading draft {year}: {e}")
        
        if draft_dfs:
            self.draft_data = pd.concat(draft_dfs, ignore_index=True)
            print(f"Combined draft data: {len(self.draft_data)} total entries")
        else:
            print("No draft files loaded")
            
        return self.draft_data
    
    def load_injury_data_full(self) -> pd.DataFrame:
        """
        Load and parse the comprehensive injury history data from NBAPlayerInjuryFull.csv.
        
        This file has a different format:
        - Columns: [index], Date, Team, Acquired, Relinquished, Notes
        - Date format: YYYY-MM-DD
        - Player names in either Acquired or Relinquished columns
        - Covers 1951-2023
        
        Returns:
            DataFrame with processed injury data
        """
        print("Loading comprehensive injury history...")
        
        filepath = os.path.join(self.data_dir, "NBAPlayerInjuryFull.csv")
        
        if not os.path.exists(filepath):
            print(f"Full injury file not found: {filepath}")
            return self.load_injury_data()  # Fall back to original method
        
        try:
            df = pd.read_csv(filepath)
            print(f"Loaded comprehensive injury data: {len(df)} entries")
            
            # Process the data to extract player injury events
            processed_data = []
            
            for idx, row in df.iterrows():
                date = row['Date']
                team = row['Team'] if pd.notna(row['Team']) else ''
                acquired = row['Acquired'] if pd.notna(row['Acquired']) else ''
                relinquished = row['Relinquished'] if pd.notna(row['Relinquished']) else ''
                notes = row['Notes'] if pd.notna(row['Notes']) else ''
                
                # Parse date
                try:
                    parsed_date = pd.to_datetime(date, format='%Y-%m-%d', errors='coerce')
                except:
                    parsed_date = pd.NaT
                
                # Extract player name and determine if it's injury-related
                player_name = ''
                is_injury_event = False
                
                # Check if this is an injury-related event based on notes
                injury_keywords = [
                    'placed on il', 'placed on disabled', 'injury', 'injured', 
                    'sprained', 'strained', 'torn', 'fractured', 'bruised',
                    'sore', 'inflammation', 'concussion', 'surgery'
                ]
                
                activation_keywords = [
                    'activated from il', 'activated from disabled', 'restored to active',
                    'reactivated', 'returned to lineup'
                ]
                
                notes_lower = notes.lower()
                
                if any(keyword in notes_lower for keyword in injury_keywords):
                    # This is an injury start event
                    player_name = relinquished.strip() if relinquished else ''
                    is_injury_event = True
                    event_type = 'injury_start'
                elif any(keyword in notes_lower for keyword in activation_keywords):
                    # This is an injury end event  
                    player_name = acquired.strip() if acquired else ''
                    is_injury_event = True
                    event_type = 'injury_end'
                
                # Only include injury-related events with valid player names
                if is_injury_event and player_name and pd.notna(parsed_date):
                    # Clean player name
                    clean_name = self._standardize_name(player_name)
                    
                    processed_data.append({
                        'Name': player_name,
                        'Player_Clean': clean_name,
                        'Team': team,
                        'Position': '',  # Not available in this dataset
                        'Date': parsed_date,
                        'Notes': notes,
                        'Event_Type': event_type
                    })
            
            if not processed_data:
                print("No injury events found, falling back to original data")
                return self.load_injury_data()
            
            # Convert to DataFrame
            injury_df = pd.DataFrame(processed_data)
            
            # Store all unique players mentioned in injury history CSV
            self.injury_history_players = set(injury_df['Player_Clean'].unique())
            print(f"Found {len(self.injury_history_players)} unique players in comprehensive injury history")
            
            # Sort by player and date for processing
            injury_df = injury_df.sort_values(['Player_Clean', 'Date']).reset_index(drop=True)
            
            # Store raw injury events for recency calculations
            self.raw_injury_events = self._build_injury_event_records(injury_df)
            
            # Process injury events using the existing logic
            self.injury_data = self._process_injury_events_full(injury_df)
            
            return self.injury_data
            
        except Exception as e:
            print(f"Error loading comprehensive injury data: {e}")
            print("Falling back to original injury data...")
            return self.load_injury_data()
    
    def load_injury_data(self) -> pd.DataFrame:
        """
        Load and parse injury history data.
        
        Parses injury events, dates, and calculates days missed per injury.
        
        Returns:
            DataFrame with processed injury data
        """
        print("Loading injury history...")
        
        filepath = os.path.join(self.data_dir, "Injury_History_2010_2020.csv")
        
        if not os.path.exists(filepath):
            print(f"Injury file not found: {filepath}")
            return pd.DataFrame()
        
        try:
            df = pd.read_csv(filepath)
            print(f"Loaded injury data: {len(df)} entries")
            
            # Standardize column names
            df.columns = ['Name', 'Team', 'Position', 'Date', 'Notes']
            
            # Standardize player names
            df['Player_Clean'] = df['Name'].apply(self._standardize_name)
            
            # Store all unique players mentioned in injury history CSV
            self.injury_history_players = set(df['Player_Clean'].unique())
            print(f"Found {len(self.injury_history_players)} unique players in injury history")
            
            # Parse dates
            df['Date'] = pd.to_datetime(df['Date'], format='%d/%m/%Y', errors='coerce')
            
            # Sort by player and date for processing
            df = df.sort_values(['Player_Clean', 'Date']).reset_index(drop=True)
            
            # Store raw injury events for recency calculations
            self.raw_injury_events = self._build_injury_event_records(df)
            
            # Process injury events
            self.injury_data = self._process_injury_events(df)
            
            return self.injury_data
            
        except Exception as e:
            print(f"Error loading injury data: {e}")
            return pd.DataFrame()
    
    def _process_injury_events(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Process injury events to calculate days missed and injury counts by player and season.
        
        Logic:
        - "placed on IL", "out indefinitely", "sore"/"sprained" = injury start
        - "activated from IL", "returned to lineup" = injury end
        - Track events and days missed per player per season
        """
        print("Processing injury events by player and season...")
        
        # First, add season mapping to injury data
        df['Season'] = df['Date'].apply(self._map_date_to_season)
        
        injury_by_player_season = []
        
        for player in df['Player_Clean'].unique():
            player_data = df[df['Player_Clean'] == player].copy()
            
            # Group by season for this player
            for season in player_data['Season'].unique():
                season_data = player_data[player_data['Season'] == season].copy()
                season_data = season_data.sort_values('Date').reset_index(drop=True)
                
                events = 0
                total_days_missed = 0
                current_event_start = None
                
                # Process each injury event in this season
                for idx, row in season_data.iterrows():
                    notes = str(row['Notes']).lower()
                    date = row['Date']
                    
                    # Check for injury start
                    is_start = any(keyword in notes for keyword in [
                        'placed on il', 'out indefinitely', 'sore', 'sprained', 'strained', 'bruised'
                    ])
                    
                    # Check for injury end
                    is_end = any(keyword in notes for keyword in [
                        'activated from il', 'returned to lineup'
                    ])
                    
                    if is_start and current_event_start is None:
                        # Start new injury event
                        current_event_start = date
                    
                    elif is_end and current_event_start is not None:
                        # End current injury event
                        if pd.notna(current_event_start) and pd.notna(date):
                            days_missed = max(1, (date - current_event_start).days)
                            events += 1
                            total_days_missed += days_missed
                        
                        current_event_start = None
                
                # Handle case where injury event doesn't end in the season
                if current_event_start is not None:
                    # Assume injury lasts until end of season (rough estimate)
                    season_end = pd.to_datetime(f"{season}-06-30")  # NBA season typically ends in June
                    if pd.notna(current_event_start):
                        days_missed = max(1, (season_end - current_event_start).days)
                        events += 1
                        total_days_missed += days_missed
                
                # Store results for this player-season
                if events > 0 or total_days_missed > 0:  # Only store if there were injuries
                    injury_by_player_season.append({
                        'Player_Clean': player,
                        'Season': season,
                        'Events': events,
                        'DaysMiss': total_days_missed
                    })
        
        result_df = pd.DataFrame(injury_by_player_season)
        print(f"Processed injury events: {len(result_df)} player-season records with injuries")
        
        return result_df
    
    def _process_injury_events_full(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Process injury events from the comprehensive dataset to calculate days missed and injury counts.
        
        This handles the different structure where we have explicit injury_start and injury_end events.
        """
        print("Processing comprehensive injury events by player and season...")
        
        # Add season mapping to injury data
        df['Season'] = df['Date'].apply(self._map_date_to_season)
        
        injury_by_player_season = []
        
        for player in df['Player_Clean'].unique():
            player_data = df[df['Player_Clean'] == player].copy()
            
            # Group by season for this player
            for season in player_data['Season'].unique():
                if pd.isna(season):
                    continue
                    
                season_data = player_data[player_data['Season'] == season].copy()
                season_data = season_data.sort_values('Date').reset_index(drop=True)
                
                events = 0
                total_days_missed = 0
                current_event_start = None
                
                # Process each injury event in this season
                for idx, row in season_data.iterrows():
                    date = row['Date']
                    event_type = row['Event_Type']
                    
                    if event_type == 'injury_start' and current_event_start is None:
                        # Start new injury event
                        current_event_start = date
                        events += 1
                    
                    elif event_type == 'injury_end' and current_event_start is not None:
                        # End current injury event
                        if pd.notna(current_event_start) and pd.notna(date):
                            days_missed = max(1, (date - current_event_start).days)
                            total_days_missed += days_missed
                        
                        current_event_start = None
                
                # Handle case where injury event doesn't end in the season
                if current_event_start is not None:
                    # Assume injury lasts until end of season (rough estimate)
                    season_end = pd.to_datetime(f"{int(season)}-06-30")
                    if pd.notna(current_event_start):
                        days_missed = max(1, (season_end - current_event_start).days)
                        total_days_missed += days_missed
                
                # Store results for this player-season (even if no events for completeness)
                injury_by_player_season.append({
                    'Player_Clean': player,
                    'Season': int(season),
                    'Events': events,
                    'DaysMiss': total_days_missed
                })
        
        result_df = pd.DataFrame(injury_by_player_season)
        print(f"Processed comprehensive injury events: {len(result_df)} player-season records")
        
        return result_df
    
    def _map_date_to_season(self, date) -> int:
        """
        Map injury date to NBA season year.
        NBA season runs from October to June of the following year.
        """
        if pd.isna(date):
            return None
        
        if date.month >= 10:  # October-December = current season
            return date.year + 1
        else:  # January-September = previous season
            return date.year
    
    def _build_injury_event_records(self, injury_df: pd.DataFrame) -> pd.DataFrame:
        """
        Build injury event records with StartDate, DaysMiss, GamesMissed, InjuryType.
        
        This creates individual injury event records from the raw injury data
        for use in recency-weighted calculations.
        
        Args:
            injury_df: DataFrame with Player_Clean, Date, Event_Type, Notes columns
        
        Returns:
            DataFrame with columns: Player (or Player_Clean), StartDate, DaysMiss, GamesMissed, InjuryType
        """
        if injury_df.empty:
            return pd.DataFrame(columns=['Player', 'StartDate', 'DaysMiss', 'GamesMissed', 'InjuryType'])
        
        injury_events = []
        
        # Group by player
        for player in injury_df['Player_Clean'].unique():
            player_data = injury_df[injury_df['Player_Clean'] == player].copy()
            player_data = player_data.sort_values('Date').reset_index(drop=True)
            
            current_event_start = None
            current_event_start_date = None
            
            for idx, row in player_data.iterrows():
                date = row['Date']
                event_type = row.get('Event_Type', '')
                notes = str(row.get('Notes', '')).lower()
                
                # Determine if this is a start or end event
                if 'Event_Type' in row:
                    is_start = (event_type == 'injury_start')
                    is_end = (event_type == 'injury_end')
                else:
                    # Fallback: use keyword matching
                    is_start = any(keyword in notes for keyword in [
                        'placed on il', 'out indefinitely', 'sore', 'sprained', 'strained', 'bruised'
                    ])
                    is_end = any(keyword in notes for keyword in [
                        'activated from il', 'returned to lineup'
                    ])
                
                if is_start and current_event_start is None:
                    # Start new injury event
                    current_event_start = date
                    current_event_start_date = date
                
                elif is_end and current_event_start is not None:
                    # End current injury event
                    if pd.notna(current_event_start) and pd.notna(date):
                        days_missed = max(1, (date - current_event_start).days)
                        games_missed = days_missed / 2.5  # Estimate: ~1 game per 2.5 days
                        
                        # Extract injury type from notes
                        injury_type = self._extract_injury_type(notes)
                        
                        injury_events.append({
                            'Player': player,
                            'StartDate': current_event_start_date,
                            'DaysMiss': days_missed,
                            'GamesMissed': games_missed,
                            'InjuryType': injury_type
                        })
                    
                    current_event_start = None
                    current_event_start_date = None
            
            # Handle unclosed events (assume they last 30 days)
            if current_event_start is not None:
                days_missed = 30  # Default estimate
                games_missed = days_missed / 2.5
                notes = str(player_data.iloc[-1].get('Notes', '')).lower()
                injury_type = self._extract_injury_type(notes)
                
                injury_events.append({
                    'Player': player,
                    'StartDate': current_event_start_date,
                    'DaysMiss': days_missed,
                    'GamesMissed': games_missed,
                    'InjuryType': injury_type
                })
        
        result_df = pd.DataFrame(injury_events)
        if not result_df.empty:
            result_df['StartDate'] = pd.to_datetime(result_df['StartDate'])
        
        return result_df
    
    def _extract_injury_type(self, notes: str) -> str:
        """
        Extract injury type from notes for severity classification.
        
        Returns a string indicating injury severity type.
        """
        notes_lower = notes.lower()
        
        if any(keyword in notes_lower for keyword in ['torn', 'rupture', 'tear']):
            return 'torn'
        elif any(keyword in notes_lower for keyword in ['fractured', 'broken', 'fracture']):
            return 'fractured'
        elif any(keyword in notes_lower for keyword in ['sprained']):
            return 'sprained'
        elif any(keyword in notes_lower for keyword in ['strained']):
            return 'strained'
        elif any(keyword in notes_lower for keyword in ['sore', 'bruised']):
            return 'sore'
        else:
            return 'other'
    
    def merge_all_data(self) -> pd.DataFrame:
        """
        Merge season stats, draft data, and injury data into a comprehensive dataset.
        
        Returns:
            DataFrame with all player information merged
        """
        print("Merging all datasets...")
        
        # Combine all season data
        all_seasons = []
        for year, df in self.season_data.items():
            all_seasons.append(df)
        
        if not all_seasons:
            print("No season data to merge")
            return pd.DataFrame()
        
        combined_seasons = pd.concat(all_seasons, ignore_index=True)
        
        # Calculate player career statistics
        player_careers = self._calculate_career_stats(combined_seasons)
        
        # Merge with draft data
        if not self.draft_data.empty:
            player_careers = player_careers.merge(
                self.draft_data[['Player_Clean', 'Pk', 'Draft_Year']].drop_duplicates(),
                on='Player_Clean',
                how='left'
            )
        
        # Merge with injury data - aggregate by player
        if not self.injury_data.empty:
            # Aggregate injury data by player (sum across all seasons)
            injury_agg = self.injury_data.groupby('Player_Clean').agg({
                'Events': 'sum',
                'DaysMiss': 'sum'
            }).reset_index()
            
            # Rename columns to match expected names
            injury_agg.rename(columns={
                'Events': 'Total_Events',
                'DaysMiss': 'Total_Days_Missed'
            }, inplace=True)
            
            # Calculate average days per injury
            injury_agg['Avg_Days_Per_Injury'] = np.where(
                injury_agg['Total_Events'] > 0,
                injury_agg['Total_Days_Missed'] / injury_agg['Total_Events'],
                0
            )
            
            player_careers = player_careers.merge(
                injury_agg,
                on='Player_Clean',
                how='left'
            )
        
        # Fill missing injury data
        injury_cols = ['Total_Events', 'Total_Days_Missed', 'Avg_Days_Per_Injury']
        for col in injury_cols:
            if col in player_careers.columns:
                player_careers[col] = player_careers[col].fillna(0)
        
        self.player_stats = player_careers
        print(f"Final merged dataset: {len(player_careers)} players")
        
        return player_careers
    
    def _calculate_career_stats(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Calculate career statistics for each player across all seasons.
        """
        career_stats = []
        
        for player in df['Player_Clean'].unique():
            player_data = df[df['Player_Clean'] == player]
            
            # Basic career totals
            total_games_played = player_data['G'].sum()
            total_seasons = len(player_data)
            
            # Calculate total possible games (approximate 82 games per season)
            total_possible_games = total_seasons * 82
            
            # Average MPG across career
            avg_mpg = player_data['MPG'].mean() if 'MPG' in player_data.columns else 0
            
            # Get primary position (most common)
            primary_position = player_data['Pos'].mode().iloc[0] if len(player_data['Pos'].mode()) > 0 else 'Unknown'
            
            # Durability trend (regression of GP over time)
            if len(player_data) > 1:
                years = player_data['Season'].values
                gp_values = player_data['G'].values
                
                # Check if all years are the same (shouldn't happen, but safety check)
                if len(set(years)) > 1:
                    slope, _, _, _, _ = linregress(years, gp_values)
                    durability_trend = slope
                else:
                    durability_trend = 0
            else:
                durability_trend = 0
            
            career_stats.append({
                'Player_Clean': player,
                'Player': player_data['Player'].iloc[0],
                'Seasons': total_seasons,
                'Total_GP': total_games_played,
                'Total_Possible_Games': total_possible_games,
                'Career_MPG': avg_mpg,
                'Primary_Position': primary_position,
                'Durability_Trend': durability_trend,
                'First_Season': player_data['Season'].min(),
                'Last_Season': player_data['Season'].max()
            })
        
        return pd.DataFrame(career_stats)
    
    def calculate_position_averages(self) -> Dict[str, float]:
        """
        Calculate average MPG by position for workload factor calculation.
        """
        if self.player_stats.empty:
            return {}
        
        # Get all season data for position averages
        all_seasons = []
        for year, df in self.season_data.items():
            all_seasons.append(df)
        
        if not all_seasons:
            return {}
        
        combined = pd.concat(all_seasons, ignore_index=True)
        
        # Calculate average MPG by position
        pos_avg = combined.groupby('Pos')['MPG'].mean().to_dict()
        
        # Handle combined positions (e.g., PG-SG -> use PG)
        standardized_pos_avg = {}
        for pos, mpg in pos_avg.items():
            if '-' in pos:
                primary_pos = pos.split('-')[0]
                if primary_pos not in standardized_pos_avg:
                    standardized_pos_avg[primary_pos] = mpg
            else:
                standardized_pos_avg[pos] = mpg
        
        self.position_avg_mpg = standardized_pos_avg
        print(f"Position averages calculated: {standardized_pos_avg}")
        
        return standardized_pos_avg
    
    def calculate_ipi_components(self) -> pd.DataFrame:
        """
        Calculate simple IPI based on availability and injury events.
        
        Formula:
        - Availability: A_i = GP_i / G_i
        - Availability IPI: AvailIPI_i = 100 * (1 - A_i)
        - Final IPI: IPI_i = AvailIPI_i + E_i (capped at 100)
        """
        print("Calculating IPI (simple availability-based)...")
        
        if self.player_stats.empty:
            print("No player stats available")
            return pd.DataFrame()
        
        df = self.player_stats.copy()
        
        # Step 1: Calculate Availability
        df['A_i'] = df['Total_GP'] / df['Total_Possible_Games']
        df['A_i'] = df['A_i'].clip(0, 1)  # Cap at 1.0
        
        # Step 2: Convert availability to risk score
        df['AvailIPI_i'] = 100 * (1 - df['A_i'])
        
        # Step 3: Add injury event penalty (+1 per event)
        df['IPI'] = df['AvailIPI_i'] + df['Total_Events']
        
        # Step 4: Cap at 100
        df['IPI'] = df['IPI'].clip(0, 100)
        
        # Store raw IPI for compatibility
        df['IPI_raw'] = df['IPI'].copy()
        df['IPI_Final'] = df['IPI'].copy()
        
        # Handle any infinite or NaN values
        df['A_i'] = df['A_i'].fillna(0)
        df['AvailIPI_i'] = df['AvailIPI_i'].fillna(0)
        df['IPI'] = df['IPI'].fillna(0)
        df['IPI'] = df['IPI'].replace([np.inf, -np.inf], 0)
        
        print("IPI calculated (simple formula)")
        return df
    
    def _estimate_injury_games(self, row) -> float:
        """
        Estimate games missed due to injury for a player.
        """
        if pd.isna(row.get('Injury_Games_By_Season')) or row.get('Total_Days_Missed', 0) == 0:
            return 0
        
        # Simple estimation: 1 game missed per 2.5 days injured
        return min(row.get('Total_Days_Missed', 0) / 2.5, row.get('Total_Possible_Games', 82))
    
    def _calculate_workload_factor(self, row) -> float:
        """
        Calculate workload factor for a player based on position average.
        """
        player_mpg = row.get('Career_MPG', 0)
        position = row.get('Primary_Position', 'PG')
        
        # Handle multi-position entries
        if '-' in position:
            position = position.split('-')[0]
        
        position_avg = self.position_avg_mpg.get(position, 25.0)  # Default 25 MPG
        
        if position_avg > 0:
            return player_mpg / position_avg
        else:
            return 1.0
    
    def normalize_components(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        No normalization needed for simple IPI formula.
        Returns dataframe unchanged.
        """
        return df
    
    def calculate_raw_ipi(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        IPI is already calculated in calculate_ipi_components.
        Returns dataframe unchanged.
        """
        return df
    
    def apply_bell_curve_scaling(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        No bell curve scaling needed for simple IPI formula.
        Returns dataframe unchanged.
        """
        return df
    
    def apply_rule_adjustments(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        No rule adjustments needed for simple IPI formula.
        Returns dataframe unchanged.
        """
        return df
    
    def generate_final_output(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Generate final output DataFrame with key metrics.
        
        Columns: Player | Seasons | GP_i | InjMiss_i | Events_i | DaysMiss_i | MPG_i | beta_i | IPI
        """
        print("Generating final output...")
        
        output_cols = [
            'Player_Clean',
            'Player',
            'Seasons', 
            'Total_GP',
            'InjMiss_i',
            'Total_Events',
            'Total_Days_Missed',
            'Career_MPG',
            'beta_i',
            'IPI_raw',
            'IPI_Final'
        ]
        
        # Rename columns for final output
        final_df = df[output_cols].copy()
        final_df.columns = [
            'Player_Clean',
            'Player',
            'Seasons',
            'GP_i', 
            'InjMiss_i',
            'Events_i',
            'DaysMiss_i',
            'MPG_i',
            'beta_i',
            'IPI_raw',
            'IPI'
        ]
        
        # Round numerical columns
        numerical_cols = ['GP_i', 'InjMiss_i', 'DaysMiss_i', 'MPG_i', 'beta_i', 'IPI_raw', 'IPI']
        for col in numerical_cols:
            if col in final_df.columns:
                final_df[col] = final_df[col].round(2)
        
        # Sort by IPI descending (most injury prone first)
        final_df = final_df.sort_values('IPI', ascending=False).reset_index(drop=True)
        
        print(f"Final output generated: {len(final_df)} players")
        return final_df
    
    def run_windowed_analysis(self, end_year: int = 2020, window_size: int = 4, eval_date: Optional[datetime] = None, half_life_days: float = 60.0) -> pd.DataFrame:
        """
        Run IPI analysis for a specific four-season window with optional recency weighting.
        
        Args:
            end_year: The final year of the evaluation window (default 2020)
            window_size: Number of seasons to include (default 4)
            eval_date: Evaluation date for recency-weighted calculations (default: last day of last season)
            half_life_days: Half-life in days for exponential decay (default 60.0)
            
        Returns:
            DataFrame with IPI scores for players in the specified window
        """
        start_year = end_year - window_size + 1
        print(f"Starting NBA IPI Analysis for {start_year}-{end_year} window...")
        print("=" * 60)
        
        # Set default eval_date if not provided
        if eval_date is None:
            eval_date = datetime(end_year, 6, 30)  # Last day of last season in window
        
        print(f"Evaluation date: {eval_date.strftime('%Y-%m-%d')}")
        print(f"Half-life for decay: {half_life_days} days")
        
        # Step 1: Load season and injury data only (no draft data for windowed analysis)
        self.load_season_files()
        self.load_injury_data_full()
        
        # Step 2: Filter data for the specified window
        window_data = self._filter_window_data(start_year, end_year)
        if window_data.empty:
            print(f"No data found for {start_year}-{end_year} window")
            return pd.DataFrame()
        
        # Step 3: Calculate position averages from window data
        self._calculate_window_position_averages(window_data, start_year, end_year)
        
        # Step 4: Calculate window-specific player statistics
        player_window_stats = self._calculate_window_player_stats(window_data, start_year, end_year)
        
        # Step 4.5: Compute recency-weighted injury totals if raw injury events are available
        if not self.raw_injury_events.empty:
            print("Computing recency-weighted injury totals...")
            from recency import compute_recency_injury_totals
            
            recency_totals = compute_recency_injury_totals(
                self.raw_injury_events,
                eval_date,
                half_life_days=half_life_days
            )
            
            # Merge recency totals into player stats
            player_window_stats = player_window_stats.merge(
                recency_totals,
                left_on='Player_Clean',
                right_on='Player',
                how='left'
            )
            
            # Replace static totals with recency-weighted totals where available
            player_window_stats['Events_i'] = player_window_stats['Events_rec'].fillna(player_window_stats['Events_i'])
            player_window_stats['DaysMiss_i'] = player_window_stats['DaysMiss_rec'].fillna(player_window_stats['DaysMiss_i'])
            
            # Update InjMiss_i based on recency-weighted games missed
            if 'InjMiss_rec' in player_window_stats.columns:
                player_window_stats['InjMiss_i'] = player_window_stats['InjMiss_rec'].fillna(player_window_stats['InjMiss_i'])
            
            # Fill missing recency values with 0
            recency_cols = ['Events_rec', 'DaysMiss_rec', 'InjMiss_rec', 'Shock_rec']
            for col in recency_cols:
                if col in player_window_stats.columns:
                    player_window_stats[col] = player_window_stats[col].fillna(0)
        else:
            # Initialize recency columns with zeros if no raw events
            player_window_stats['Events_rec'] = 0
            player_window_stats['DaysMiss_rec'] = 0
            player_window_stats['InjMiss_rec'] = 0
            player_window_stats['Shock_rec'] = 0
        
        # Step 5: Validate data before IPI calculation
        validated_stats = self._validate_player_data(player_window_stats)
        if validated_stats.empty:
            print("No valid player data after validation")
            return pd.DataFrame()
        
        # Step 6: Calculate IPI (simple formula: availability + injury events)
        with_ipi = self._calculate_window_ipi_components(validated_stats, end_year)
        
        # Step 7: Generate window-specific output
        final_output = self._generate_window_output(with_ipi, end_year)
        
        print("=" * 60)
        print(f"NBA IPI Four-Season Window Analysis Complete!")
        print(f"Window: {start_year}-{end_year}")
        print(f"Analyzed {len(final_output)} players")
        print(f"Average IPI: {final_output['IPI_i'].mean():.1f}")
        print(f"IPI Range: {final_output['IPI_i'].min():.1f} - {final_output['IPI_i'].max():.1f}")
        
        return final_output
    
    def _filter_window_data(self, start_year: int, end_year: int) -> pd.DataFrame:
        """
        Filter season data to only include the specified window years.
        """
        print(f"Filtering data for {start_year}-{end_year} window...")
        
        window_seasons = []
        for year in range(start_year, end_year + 1):
            if year in self.season_data:
                df = self.season_data[year].copy()
                window_seasons.append(df)
                print(f"  Including {year}: {len(df)} players")
            else:
                print(f"  Missing data for {year}")
        
        if not window_seasons:
            return pd.DataFrame()
        
        combined_window = pd.concat(window_seasons, ignore_index=True)
        print(f"Combined window data: {len(combined_window)} player-season entries")
        
        return combined_window
    
    def _calculate_window_position_averages(self, window_data: pd.DataFrame, start_year: int, end_year: int):
        """
        Calculate position averages specifically for the window period.
        """
        print(f"Calculating position averages for {start_year}-{end_year}...")
        
        # Calculate average MPG by position for the window
        pos_avg = window_data.groupby('Pos')['MPG'].mean().to_dict()
        
        # Handle combined positions
        standardized_pos_avg = {}
        for pos, mpg in pos_avg.items():
            if '-' in pos:
                primary_pos = pos.split('-')[0]
                if primary_pos not in standardized_pos_avg:
                    standardized_pos_avg[primary_pos] = mpg
            else:
                standardized_pos_avg[pos] = mpg
        
        self.position_avg_mpg = standardized_pos_avg
        print(f"Window position averages: {standardized_pos_avg}")
    
    def _calculate_window_player_stats(self, window_data: pd.DataFrame, start_year: int, end_year: int) -> pd.DataFrame:
        """
        Calculate player statistics for the window period with proper injury data merging.
        """
        print("Calculating player statistics for window with proper injury merging...")
        
        # Merge window_data with injury data on both Player AND Season
        if not self.injury_data.empty:
            print("Merging season stats with injury data on Player and Season...")
            merged_data = window_data.merge(
                self.injury_data[['Player_Clean', 'Season', 'Events', 'DaysMiss']],
                on=['Player_Clean', 'Season'],
                how='left'
            )
            # Fill missing injury data with zeros
            merged_data['Events'] = merged_data['Events'].fillna(0)
            merged_data['DaysMiss'] = merged_data['DaysMiss'].fillna(0)
        else:
            print("No injury data available, using zeros for injury metrics...")
            merged_data = window_data.copy()
            merged_data['Events'] = 0
            merged_data['DaysMiss'] = 0
        
        player_stats = []
        
        for player in merged_data['Player_Clean'].unique():
            player_data = merged_data[merged_data['Player_Clean'] == player].copy()
            
            # Basic window totals
            total_games_played = int(player_data['G'].sum())
            seasons_in_window = len(player_data)
            
            # Calculate total possible games for the window
            total_possible_games = seasons_in_window * 82
            
            # Weighted average MPG (weight by games played)
            if player_data['G'].sum() > 0:
                weighted_mpg = (player_data['MPG'] * player_data['G']).sum() / player_data['G'].sum()
            else:
                weighted_mpg = 0
            
            # Get primary position (most common in window)
            primary_position = player_data['Pos'].mode().iloc[0] if len(player_data['Pos'].mode()) > 0 else 'Unknown'
            
            # Durability trend within the window
            if len(player_data) > 1:
                years = player_data['Season'].values
                gp_values = player_data['G'].values
                
                if len(set(years)) > 1:
                    slope, _, _, _, _ = linregress(years, gp_values)
                    durability_trend = slope
                else:
                    durability_trend = 0
            else:
                durability_trend = 0
            
            # Sum injury data across all seasons in window (cumulative counts)
            total_events = int(player_data['Events'].sum())
            total_days_missed = float(player_data['DaysMiss'].sum())
            
            # Calculate safe InjMiss_i
            max_possible_missed = total_possible_games - total_games_played
            
            # Estimate injury games from days (conservative: ~1 game per 3 days)
            estimated_inj_games = total_days_missed * 0.35
            
            # Apply safety bounds
            inj_miss_safe = min(max(estimated_inj_games, 0), max_possible_missed)
            
            player_stats.append({
                'Player_Clean': player,
                'Player': player_data['Player'].iloc[0],
                'Seasons': seasons_in_window,
                'GP_i': total_games_played,
                'G_i': total_possible_games,
                'MPG_i': weighted_mpg,
                'Primary_Position': primary_position,
                'beta_i': durability_trend,
                'Events_i': total_events,
                'DaysMiss_i': total_days_missed,
                'InjMiss_i': inj_miss_safe
            })
        
        result_df = pd.DataFrame(player_stats)
        print(f"Window player stats calculated for {len(result_df)} players")
        
        return result_df
    
    def _validate_player_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Run comprehensive sanity checks on player data before IPI calculation.
        """
        print("Running data validation checks...")
        
        valid_players = []
        invalid_count = 0
        
        for idx, row in df.iterrows():
            player = row['Player']
            gp_i = row['GP_i']
            g_i = row['G_i']
            inj_miss_i = row['InjMiss_i']
            events_i = row['Events_i']
            days_miss_i = row['DaysMiss_i']
            seasons = row['Seasons']
            
            # Run validation checks
            checks_passed = True
            issues = []
            
            # Check 1: 0 <= GP_i <= G_i
            if not (0 <= gp_i <= g_i):
                checks_passed = False
                issues.append(f"GP_i ({gp_i}) not in range [0, {g_i}]")
            
            # Check 2: 0 <= InjMiss_i <= G_i
            if not (0 <= inj_miss_i <= g_i):
                checks_passed = False
                issues.append(f"InjMiss_i ({inj_miss_i}) not in range [0, {g_i}]")
            
            # Check 3: Events_i is integer and >= 0
            if not (isinstance(events_i, (int, np.integer)) and events_i >= 0):
                checks_passed = False
                issues.append(f"Events_i ({events_i}) not a non-negative integer")
            
            # Check 4: DaysMiss_i >= 0
            if not (days_miss_i >= 0):
                checks_passed = False
                issues.append(f"DaysMiss_i ({days_miss_i}) is negative")
            
            # Check 5: DaysMiss_i <= 365 * T + 30 (reasonable upper bound)
            max_days = 365 * seasons + 30
            if not (days_miss_i <= max_days):
                checks_passed = False
                issues.append(f"DaysMiss_i ({days_miss_i}) exceeds reasonable limit ({max_days})")
            
            if checks_passed:
                valid_players.append(row)
            else:
                invalid_count += 1
                print(f"INVALID: {player} - {'; '.join(issues)}")
        
        valid_df = pd.DataFrame(valid_players)
        print(f"Validation complete: {len(valid_df)} valid players, {invalid_count} invalid players removed")
        
        return valid_df
    
    def _calculate_window_ipi_components(self, df: pd.DataFrame, end_year: int) -> pd.DataFrame:
        """
        Calculate simple IPI for window-specific data.
        
        Formula:
        - Availability: A_i = GP_i / G_i
        - Availability IPI: AvailIPI_i = 100 * (1 - A_i)
        - Final IPI: IPI_i = AvailIPI_i + E_i (capped at 100)
        """
        print("Calculating window IPI (simple availability-based)...")
        
        # Step 1: Calculate Availability
        df['A_i'] = df['GP_i'] / df['G_i']
        df['A_i'] = df['A_i'].clip(0, 1)  # Cap at 1.0
        
        # Step 2: Convert availability to risk score
        df['AvailIPI_i'] = 100 * (1 - df['A_i'])
        
        # Step 3: Add injury event penalty (+1 per event)
        df['IPI_i'] = df['AvailIPI_i'] + df['Events_i']
        
        # Step 4: Cap at 100
        df['IPI_i'] = df['IPI_i'].clip(0, 100)
        
        # Store raw IPI for compatibility
        df['IPI_raw'] = df['IPI_i'].copy()
        df['IPI_Final'] = df['IPI_i'].copy()
        
        # Handle any infinite or NaN values
        df['A_i'] = df['A_i'].fillna(0)
        df['AvailIPI_i'] = df['AvailIPI_i'].fillna(0)
        df['IPI_i'] = df['IPI_i'].fillna(0)
        df['IPI_i'] = df['IPI_i'].replace([np.inf, -np.inf], 0)
        
        print("Window IPI calculated (simple formula)")
        return df
    
    def _calculate_workload_factor_window(self, row) -> float:
        """
        Calculate workload factor for window data.
        """
        player_mpg = row.get('MPG_i', 0)
        position = row.get('Primary_Position', 'PG')
        
        if '-' in position:
            position = position.split('-')[0]
        
        position_avg = self.position_avg_mpg.get(position, 25.0)
        
        # The position averages from the window calculation are ratios, not actual MPG
        # Let's use a more reasonable baseline
        baseline_mpg = 25.0  # Reasonable NBA average
        
        if player_mpg > 0:
            return player_mpg / baseline_mpg
        else:
            return 0.1
    
    def _generate_window_output(self, df: pd.DataFrame, end_year: int) -> pd.DataFrame:
        """
        Generate final output DataFrame for the window analysis.
        """
        print("Generating window-specific output...")
        
        # Select and rename columns for final output
        output_cols = [
            'Player_Clean',
            'Player',
            'GP_i',
            'G_i', 
            'InjMiss_i',
            'Events_i',
            'DaysMiss_i',
            'MPG_i',
            'beta_i',
            'IPI_raw',
            'IPI_Final'
        ]
        
        final_df = df[output_cols].copy()
        final_df.columns = [
            'Player_Clean',
            'Player',
            'GP_i',
            'G_i',
            'InjMiss_i', 
            'Events_i',
            'DaysMiss_i',
            'MPG_i',
            'beta_i',
            'IPI_raw',
            'IPI_i'
        ]
        
        # Add EndYear column
        final_df['EndYear'] = end_year
        
        # Reorder columns to match specification
        final_df = final_df[[
            'Player_Clean', 'Player', 'EndYear', 'GP_i', 'G_i', 'InjMiss_i', 
            'Events_i', 'DaysMiss_i', 'MPG_i', 'beta_i', 'IPI_raw', 'IPI_i'
        ]]
        
        # Round numerical columns
        numerical_cols = ['GP_i', 'G_i', 'InjMiss_i', 'Events_i', 'DaysMiss_i', 'MPG_i', 'beta_i', 'IPI_raw', 'IPI_i']
        for col in numerical_cols:
            if col in final_df.columns:
                final_df[col] = final_df[col].round(2)
        
        # Sort by IPI descending (highest risk first), then by GP_i descending
        final_df = final_df.sort_values(['IPI_i', 'GP_i'], ascending=[False, False]).reset_index(drop=True)
        
        print(f"Window output generated: {len(final_df)} players")
        return final_df

    def run_full_analysis(self) -> pd.DataFrame:
        """
        Run the complete IPI analysis pipeline (legacy method for career-long analysis).
        
        Returns:
            Final DataFrame with IPI scores for all players
        """
        print("Starting NBA IPI Analysis...")
        print("=" * 50)
        
        # Step 1: Load all data
        self.load_season_files()
        self.load_draft_files()
        self.load_injury_data_full()
        
        # Step 2: Merge datasets
        merged_data = self.merge_all_data()
        if merged_data.empty:
            print("No data to analyze")
            return pd.DataFrame()
        
        # Step 3: Calculate position averages
        self.calculate_position_averages()
        
        # Step 4: Calculate IPI (simple formula: availability + injury events)
        with_ipi = self.calculate_ipi_components()
        
        # Step 5: Generate final output
        final_output = self.generate_final_output(with_ipi)
        
        # Step 10: Filter to include all players mentioned in injury history CSV
        print(f"\nFiltering results to include all players mentioned in injury history...")
        print(f"Before filtering: {len(final_output)} players")
        
        # Filter: keep all players who appear in the injury history CSV
        filtered_output = final_output[final_output['Player_Clean'].isin(self.injury_history_players)].copy()
        print(f"After injury history filtering: {len(filtered_output)} players from injury history")
        
        # Filter out low minute players (less than 12 MPG)
        min_mpg_threshold = 12.0
        before_mpg_filter = len(filtered_output)
        filtered_output = filtered_output[filtered_output['MPG_i'] >= min_mpg_threshold].copy()
        print(f"After low minute filter (>= {min_mpg_threshold} MPG): {len(filtered_output)} players ({before_mpg_filter - len(filtered_output)} removed)")
        
        print("=" * 50)
        print("NBA IPI Analysis Complete!")
        print(f"Analyzed {len(filtered_output)} players with injury history")
        print(f"Average IPI: {filtered_output['IPI'].mean():.1f}")
        print(f"IPI Range: {filtered_output['IPI'].min():.1f} - {filtered_output['IPI'].max():.1f}")
        
        return filtered_output


def main():
    """
    Main function to run both windowed and full career NBA IPI analysis.
    """
    # Initialize calculator
    calculator = NBAIPICalculator()
    
    print("Running NBA IPI Analysis - Both Windowed and Full Career")
    print("=" * 70)
    
    # Run windowed analysis for 2017-2020
    end_year = 2020
    start_year = 2017
    
    print("\n1. Running Four-Season Window Evaluation (2017-2020)")
    print("=" * 60)
    
    windowed_results = calculator.run_windowed_analysis(end_year=end_year, window_size=4)
    
    if not windowed_results.empty:
        # Clean data - ensure no NaN or inf values
        numerical_cols = ['GP_i', 'G_i', 'InjMiss_i', 'Events_i', 'DaysMiss_i', 'MPG_i', 'beta_i', 'IPI_i']
        for col in numerical_cols:
            windowed_results[col] = windowed_results[col].fillna(0)
            windowed_results[col] = windowed_results[col].replace([np.inf, -np.inf], 0)
        
        # Display top 20 most injury prone players
        print(f"\nTop 20 Most Injury Prone Players ({start_year}-{end_year} Four-Season Window):")
        print("-" * 100)
        print(windowed_results.head(20).to_string(index=False))
        
        # Display top 20 most durable players (bottom 20 by IPI)
        print(f"\nTop 20 Most Durable Players ({start_year}-{end_year} Four-Season Window):")
        print("-" * 100)
        print(windowed_results.tail(20).to_string(index=False))
        
        # Filter results to include all players mentioned in injury history CSV
        print(f"\nFiltering results to include all players mentioned in injury history...")
        print(f"Before filtering: {len(windowed_results)} players")
        
        # Filter: keep all players who appear in the injury history CSV
        filtered_windowed = windowed_results[windowed_results['Player_Clean'].isin(calculator.injury_history_players)].copy()
        print(f"After injury history filtering: {len(filtered_windowed)} players from injury history")
        
        # Filter out low minute players (less than 12 MPG)
        min_mpg_threshold = 12.0
        before_mpg_filter = len(filtered_windowed)
        filtered_windowed = filtered_windowed[filtered_windowed['MPG_i'] >= min_mpg_threshold].copy()
        print(f"After low minute filter (>= {min_mpg_threshold} MPG): {len(filtered_windowed)} players ({before_mpg_filter - len(filtered_windowed)} removed)")
        
        # Save filtered results to CSV with descriptive filename
        output_file = f"ipi_results_4yr_window.csv"
        # Drop Player_Clean column before saving (internal use only)
        csv_output = filtered_windowed.drop('Player_Clean', axis=1, errors='ignore')
        csv_output.to_csv(output_file, index=False)
        print(f"\nFiltered results saved to {output_file}")
        print(f"Total players with injury history: {len(filtered_windowed)}")
        
        # Summary statistics
        print(f"\nSummary Statistics for {start_year}-{end_year} Four-Season Window:")
        print("-" * 50)
        print(f"Average IPI: {filtered_windowed['IPI_i'].mean():.2f}")
        print(f"Median IPI: {filtered_windowed['IPI_i'].median():.2f}")
        print(f"IPI Range: {filtered_windowed['IPI_i'].min():.2f} - {filtered_windowed['IPI_i'].max():.2f}")
        print(f"Average Games Played: {filtered_windowed['GP_i'].mean():.1f}")
        print(f"Average Minutes Per Game: {filtered_windowed['MPG_i'].mean():.1f}")
        
        # Players with significant injury concerns (IPI > 80)
        high_risk = filtered_windowed[filtered_windowed['IPI_i'] > 80]
        print(f"Players with High Injury Risk (IPI > 80): {len(high_risk)}")
        
        # Players with excellent durability (IPI < 30)
        low_risk = filtered_windowed[filtered_windowed['IPI_i'] < 30]
        print(f"Players with Excellent Durability (IPI < 30): {len(low_risk)}")
    
    # Run full career analysis
    print("\n\n2. Running Full Career Analysis")
    print("=" * 60)
    
    # Create a new calculator instance for the full analysis
    full_calculator = NBAIPICalculator()
    career_results = full_calculator.run_full_analysis()
    
    if not career_results.empty:
        # Clean data - ensure no NaN or inf values
        career_numerical_cols = ['GP_i', 'InjMiss_i', 'Events_i', 'DaysMiss_i', 'MPG_i', 'beta_i', 'IPI']
        for col in career_numerical_cols:
            career_results[col] = career_results[col].fillna(0)
            career_results[col] = career_results[col].replace([np.inf, -np.inf], 0)
        
        # Save career results to NBA_IPI_Results.csv
        # Drop Player_Clean column before saving (internal use only)
        csv_output = career_results.drop('Player_Clean', axis=1, errors='ignore')
        csv_output.to_csv("NBA_IPI_Results.csv", index=False)
        print(f"\nFull career results saved to NBA_IPI_Results.csv")
        print(f"Total players with injury history: {len(career_results)}")
        
        # Display top 20 most injury prone players (career)
        print(f"\nTop 20 Most Injury Prone Players (Career):")
        print("-" * 100)
        print(career_results.head(20).to_string(index=False))
        
        # Summary statistics for career analysis
        print(f"\nSummary Statistics for Full Career Analysis:")
        print("-" * 50)
        print(f"Average IPI: {career_results['IPI'].mean():.2f}")
        print(f"Median IPI: {career_results['IPI'].median():.2f}")
        print(f"IPI Range: {career_results['IPI'].min():.2f} - {career_results['IPI'].max():.2f}")
        print(f"Average Games Played: {career_results['GP_i'].mean():.1f}")
        print(f"Average Minutes Per Game: {career_results['MPG_i'].mean():.1f}")
        
        # Players with significant injury concerns (IPI > 80)
        career_high_risk = career_results[career_results['IPI'] > 80]
        print(f"Players with High Injury Risk (IPI > 80): {len(career_high_risk)}")
        
        # Players with excellent durability (IPI < 30)
        career_low_risk = career_results[career_results['IPI'] < 30]
        print(f"Players with Excellent Durability (IPI < 30): {len(career_low_risk)}")
    
    return windowed_results, career_results


if __name__ == "__main__":
    windowed_results, career_results = main()