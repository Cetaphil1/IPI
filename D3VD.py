"""
🏀 NBA Dream Team Builder with Injury Analysis
A Streamlit app for building your ultimate NBA team within salary cap constraints
with advanced injury risk analysis and player comparison features
"""

import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import numpy as np
from scipy import stats
from datetime import datetime, timedelta
import os
import sys

# Import daily IPI memory model
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from daily_ipi_memory import (
    compute_lambda_decay,
    compute_injury_shock,
    build_daily_memory_timeline,
    convert_memory_to_ipi
)

# ============================================================================
# ✏️ SHELDON: EDIT THIS SECTION (Week 1)
# ============================================================================
st.set_page_config(
    page_title="D3VD - NBA Dream Team Builder",
    page_icon="🏀",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Set your salary cap limit (in dollars)
SALARY_CAP = 154647000 # ← Try changing this number!

# How many players on your team?
TEAM_SIZE = 15  # ← Start with 5, can increase later


# ⭐ WEEK 2 TASK: Add 3 more players here by copying the format above!
# Example:
# 'Player Name': {'salary': 25000000, 'ppg': 18.5, 'position': 'G', 'team': 'LAL'},

# ============================================================================
# 🔒 ADVANCED SECTION (Don't edit yet - we'll work on this together later!)
# ============================================================================
# ============================================================================
# EMBEDDED CSV (PASTED AS PROVIDED)
# ============================================================================


 
data_stats = pd.read_csv("Stats.csv")
data_contract = pd.read_csv("NBA_contracts.csv")
Data_contract = data_contract[["Player","2025-26"]]
NBA_merged = pd.merge(data_stats, Data_contract, on="Player", how="inner")


# Custom CSS for pure black theme
st.markdown("""
    <style>
    /* Main background - pure black */
    .stApp {
        background-color: #000000;
    }
    
    /* Sidebar background - pure black */
    .css-1d391kg {
        background-color: #000000;
    }
    
    /* Main content area - pure black */
    .main .block-container {
        background-color: #000000;
        color: #ffffff;
    }
    
    /* Text color - white for visibility */
    .stMarkdown, .stText, h1, h2, h3, p, div {
        color: #ffffff !important;
    }
    
    .big-font {
        font-size:25px !important;
        font-weight: bold;
        color: #ffffff !important;
    }
    .metric-box {
        background-color: #1a1a1a;
        padding: 20px;
        border-radius: 10px;
        text-align: center;
        border: 1px solid #333333;
    }
    
    /* Dataframe styling for dark theme */
    .dataframe {
        background-color: #1a1a1a;
        color: #ffffff;
    }
    
    /* Selectbox and input styling */
    .stSelectbox > div > div {
        background-color: #1a1a1a;
        color: #ffffff;
    }
    </style>
    """, unsafe_allow_html=True)

# ============================================================================
# MAIN APP
# ============================================================================

# Load injury data
@st.cache_data
def load_injury_data():
    """Load and process injury prone index data"""
    try:
        # Load both windowed and career IPI data
        windowed_ipi = pd.read_csv("ipi_results_4yr_window.csv")
        career_ipi = pd.read_csv("NBA_IPI_Results.csv")
        
        # Add data source column
        windowed_ipi['Data_Source'] = 'Windowed (2017-2020)'
        career_ipi['Data_Source'] = 'Career'
        
        # Standardize column names
        if 'IPI_i' in windowed_ipi.columns:
            windowed_ipi['IPI'] = windowed_ipi['IPI_i']
        if 'MPG_i' in windowed_ipi.columns:
            windowed_ipi['MPG'] = windowed_ipi['MPG_i']
        if 'MPG_i' in career_ipi.columns:
            career_ipi['MPG'] = career_ipi['MPG_i']
            
        return windowed_ipi, career_ipi
    except FileNotFoundError as e:
        st.error(f"Injury data files not found: {e}")
        return pd.DataFrame(), pd.DataFrame()

def find_comparable_players(player_name, ipi_data, n_similar=5):
    """Find players with similar injury risk profiles"""
    if player_name not in ipi_data['Player'].values:
        return pd.DataFrame()
    
    player_ipi = ipi_data[ipi_data['Player'] == player_name]['IPI'].iloc[0]
    player_mpg = ipi_data[ipi_data['Player'] == player_name]['MPG'].iloc[0]
    
    # Calculate similarity score based on IPI and MPG
    ipi_data = ipi_data.copy()
    ipi_data['IPI_diff'] = abs(ipi_data['IPI'] - player_ipi)
    ipi_data['MPG_diff'] = abs(ipi_data['MPG'] - player_mpg)
    
    # Weighted similarity score (IPI more important than MPG)
    ipi_data['Similarity_Score'] = (ipi_data['IPI_diff'] * 0.7) + (ipi_data['MPG_diff'] * 0.3)
    
    # Exclude the player themselves and get most similar
    similar_players = ipi_data[ipi_data['Player'] != player_name].nsmallest(n_similar, 'Similarity_Score')
    
    return similar_players[['Player', 'IPI', 'MPG', 'Events_i', 'DaysMiss_i']]

def get_ipi_percentile(player_ipi, ipi_data):
    """Calculate what percentile a player's IPI score represents"""
    percentile = (ipi_data['IPI'] < player_ipi).mean() * 100
    return percentile

def calculate_player_ipi_over_time(player_name):
    """Calculate a player's cumulative retrospective IPI on a daily basis throughout their career.
    
    Each point represents IPI calculated from career start up to that day, including time since last injury.
    """
    try:
        from datetime import datetime, timedelta
        
        # Load comprehensive injury data
        injury_full = pd.read_csv("NBAPlayerInjuryFull.csv")
        
        # Load season stats to get playing time data
        season_files = ['2010.csv', '2011.csv', '2012.csv', '2013.csv', '2014.csv', 
                       '2015.csv', '2016.csv', '2017.csv', '2018.csv', '2019.csv', '2020.csv']
        
        all_seasons = []
        for year_file in season_files:
            try:
                df = pd.read_csv(year_file)
                year = int(year_file.split('.')[0])
                df['Season'] = year
                all_seasons.append(df)
            except FileNotFoundError:
                continue
        
        if not all_seasons:
            return pd.DataFrame()
        
        season_data = pd.concat(all_seasons, ignore_index=True)
        
        # Standardize player names
        def standardize_name(name):
            if pd.isna(name):
                return ""
            import re
            name = re.sub(r'[*]', '', str(name))
            name_replacements = {'Jr.': 'Jr', 'Sr.': 'Sr', 'III': 'III', 'II': 'II'}
            for old, new in name_replacements.items():
                name = name.replace(old, new)
            return ' '.join(name.split()).strip()
        
        season_data['Player_Clean'] = season_data['Player'].apply(standardize_name)
        
        # Filter for the specific player
        player_seasons = season_data[season_data['Player_Clean'] == standardize_name(player_name)]
        
        if player_seasons.empty:
            return pd.DataFrame()
        
        # Process injury data for this player
        injury_full['Date'] = pd.to_datetime(injury_full['Date'], errors='coerce')
        
        # Get injury events for this player (check both Relinquished and Acquired columns)
        player_injuries_relinquished = injury_full[
            injury_full['Relinquished'].fillna('').apply(standardize_name) == standardize_name(player_name)
        ]
        player_injuries_acquired = injury_full[
            injury_full['Acquired'].fillna('').apply(standardize_name) == standardize_name(player_name)
        ]
        player_injuries = pd.concat([player_injuries_relinquished, player_injuries_acquired]).drop_duplicates()
        player_injuries = player_injuries.sort_values('Date').reset_index(drop=True)
        
        # Extract actual injury dates (when player was placed on IL or had injury)
        injury_dates = []
        for _, injury_row in player_injuries.iterrows():
            notes = str(injury_row.get('Notes', '')).lower()
            date = injury_row.get('Date')
            if pd.notna(date) and any(keyword in notes for keyword in ['placed on il', 'injury', 'sprained', 'strained', 'torn', 'fractured']):
                injury_dates.append(date)
        
        injury_dates = sorted(set(injury_dates))  # Unique, sorted injury dates
        
        # Get date range from player's career
        min_year = int(player_seasons['Season'].min())
        max_year = int(player_seasons['Season'].max())
        
        # Create daily periods starting from October (NBA season start)
        career_start = datetime(min_year, 10, 1)
        end_date = datetime(max_year + 1, 6, 30)
        
        # Generate all days in the range (sample every day)
        daily_periods = []
        current_date = career_start
        
        while current_date <= end_date:
            daily_periods.append(current_date)
            current_date = current_date + timedelta(days=1)
        
        # Calculate cumulative IPI for each day (from career start to that day)
        ipi_by_day = []
        
        for day_date in daily_periods:
            # Get ALL injuries from career start to this day
            cumulative_injuries = player_injuries[
                (player_injuries['Date'] >= career_start) & 
                (player_injuries['Date'] <= day_date)
            ]
            
            # Count cumulative injury events and days missed
            cumulative_events = 0
            cumulative_days_missed = 0
            
            for _, injury_row in cumulative_injuries.iterrows():
                notes = str(injury_row.get('Notes', '')).lower()
                if any(keyword in notes for keyword in ['placed on il', 'injury', 'sprained', 'strained', 'torn', 'fractured']):
                    cumulative_events += 1
                    # Estimate days missed based on injury type
                    if 'sprained' in notes or 'strained' in notes:
                        cumulative_days_missed += 10
                    elif 'torn' in notes or 'fractured' in notes:
                        cumulative_days_missed += 30
                    else:
                        cumulative_days_missed += 15
            
            # Calculate time since last injury (in days)
            days_since_last_injury = None
            last_injury_date = None
            if injury_dates:
                # Find the most recent injury before or on this day
                recent_injuries = [d for d in injury_dates if d <= day_date]
                if recent_injuries:
                    last_injury_date = max(recent_injuries)
                    days_since_last_injury = (day_date - last_injury_date).days
                else:
                    # No injuries yet - use career start as reference
                    days_since_last_injury = (day_date - career_start).days
            else:
                # No injuries at all - use career start as reference
                days_since_last_injury = (day_date - career_start).days
            
            # Get ALL seasons from career start to this day
            day_year = day_date.year
            if day_date.month >= 10:
                last_season_year = day_year + 1
            else:
                last_season_year = day_year
            
            cumulative_seasons = player_seasons[player_seasons['Season'] <= last_season_year]
            
            if not cumulative_seasons.empty:
                # Calculate cumulative stats
                total_games_played = cumulative_seasons['G'].sum()
                total_seasons_count = len(cumulative_seasons)
                total_possible_games = total_seasons_count * 82  # ~82 games per season
                
                # Average MPG across cumulative career
                total_mp = cumulative_seasons['MP'].sum()
                avg_mpg = total_mp / total_games_played if total_games_played > 0 else 0
                if avg_mpg > 50:  # If it's total minutes, convert to per game
                    avg_mpg = total_mp / total_games_played if total_games_played > 0 else 0
                
                # NEW SIMPLE IPI FORMULA:
                # Step 1: Calculate Availability
                availability = total_games_played / total_possible_games if total_possible_games > 0 else 1.0
                availability = min(availability, 1.0)
                
                # Step 2: Convert availability to risk score
                avail_ipi = 100 * (1 - availability)
                
                # Step 3: Add injury event penalty (+1 per event)
                period_ipi = avail_ipi + cumulative_events
                
                # Step 4: Cap at 100
                period_ipi = min(period_ipi, 100)
                
                # OLD COMPLEX FORMULA (kept as comment for reference):
                # # Calculate IPI components (cumulative from career start)
                # # 1. Availability (A_i) = GP / Total Possible Games
                # availability = total_games_played / total_possible_games if total_possible_games > 0 else 1.0
                # availability = min(availability, 1.0)
                # 
                # # 2. Injury Games Rate (I_i) = Estimated InjMiss / Total Possible Games
                # estimated_injury_games = cumulative_days_missed / 2.5  # ~1 game per 2.5 days
                # injury_rate = estimated_injury_games / total_possible_games if total_possible_games > 0 else 0
                # 
                # # 3. Injury Frequency (F_i) = Events / Seasons
                # frequency = cumulative_events / total_seasons_count if total_seasons_count > 0 else 0
                # 
                # # 4. Recovery Severity (R_i) = DaysMiss / Events
                # recovery_severity = cumulative_days_missed / cumulative_events if cumulative_events > 0 else 0
                # 
                # # 5. Time Since Last Injury (T_i) - NEW COMPONENT
                # # More days since last injury = lower risk (recovery factor)
                # # Normalize: 0-365 days maps to 1.0-0.0 (more days = lower risk score)
                # # After 365 days, continue to reduce risk but at diminishing rate
                # if days_since_last_injury >= 365:
                #     time_factor = 0.0  # Fully recovered after 1 year
                # else:
                #     time_factor = 1.0 - (days_since_last_injury / 365.0)  # Linear decay over 1 year
                # 
                # # Normalize components to 0-1 scale
                # a_norm = 1 - availability  # Lower availability = higher risk
                # i_norm = min(injury_rate * 2, 1.0)  # Scale injury rate
                # f_norm = min(frequency / 5, 1.0)  # Scale frequency (max ~5 events/season)
                # r_norm = min(recovery_severity / 30, 1.0)  # Scale recovery (max ~30 days/event)
                # t_norm = time_factor  # Time since last injury (already 0-1)
                # 
                # # Weighted IPI calculation (including time since last injury)
                # # Time factor reduces risk (subtracted from total)
                # raw_ipi = (1.6 * a_norm + 1.4 * i_norm + 1.2 * f_norm + 0.9 * r_norm - 0.8 * t_norm)
                # 
                # # Ensure non-negative
                # raw_ipi = max(0, raw_ipi)
                # 
                # # Scale to 0-100 range
                # period_ipi = min(max(raw_ipi * 12.5, 0), 100)
                
                # Get injuries on this specific day for display
                day_injuries = player_injuries[player_injuries['Date'] == day_date]
                day_events = len(day_injuries)
                day_days = 0
                for _, row in day_injuries.iterrows():
                    notes = str(row.get('Notes', '')).lower()
                    if any(keyword in notes for keyword in ['placed on il', 'injury', 'sprained', 'strained', 'torn', 'fractured']):
                        if 'sprained' in notes or 'strained' in notes:
                            day_days += 10
                        elif 'torn' in notes or 'fractured' in notes:
                            day_days += 30
                        else:
                            day_days += 15
                
                ipi_by_day.append({
                    'Date': day_date,
                    'IPI': round(period_ipi, 1),
                    'Games_Est': round(total_games_played, 0),
                    'MPG': round(avg_mpg, 1),
                    'Injury_Events': day_events,  # Events on this day (for display)
                    'Est_Days_Missed': day_days,  # Days on this day (for display)
                    'Cumulative_Events': cumulative_events,  # Total from career start
                    'Cumulative_Days': cumulative_days_missed,  # Total from career start
                    'Days_Since_Last_Injury': days_since_last_injury if days_since_last_injury is not None else 0,
                    'Availability': round(availability * 100, 1),
                    'Seasons': total_seasons_count
                })
        
        if not ipi_by_day:
            return pd.DataFrame()
        
        df_days = pd.DataFrame(ipi_by_day)
        
        # Return daily data points
        return df_days.sort_values('Date')
    
    except Exception as e:
        st.error(f"Error calculating IPI over time: {e}")
        import traceback
        st.error(traceback.format_exc())
        return pd.DataFrame()

def calculate_daily_ipi_memory(player_name, half_life_days=180.0):
    """
    Calculate daily IPI using memory decay model.
    
    Memory accumulates on injury start dates and decays exponentially.
    IPI is computed from memory using bell curve scaling.
    
    Returns DataFrame with columns: date, memory, ipi_daily, injury_event_start, days_out, shock
    """
    try:
        # Load comprehensive injury data
        injury_full = pd.read_csv("NBAPlayerInjuryFull.csv")
        
        # Load season stats to get career dates
        season_files = ['2010.csv', '2011.csv', '2012.csv', '2013.csv', '2014.csv', 
                       '2015.csv', '2016.csv', '2017.csv', '2018.csv', '2019.csv', '2020.csv']
        
        all_seasons = []
        for year_file in season_files:
            try:
                df = pd.read_csv(year_file)
                year = int(year_file.split('.')[0])
                df['Season'] = year
                all_seasons.append(df)
            except FileNotFoundError:
                continue
        
        if not all_seasons:
            return pd.DataFrame()
        
        season_data = pd.concat(all_seasons, ignore_index=True)
        
        # Standardize player names
        def standardize_name(name):
            if pd.isna(name):
                return ""
            import re
            name = re.sub(r'[*]', '', str(name))
            name_replacements = {'Jr.': 'Jr', 'Sr.': 'Sr', 'III': 'III', 'II': 'II'}
            for old, new in name_replacements.items():
                name = name.replace(old, new)
            return ' '.join(name.split()).strip()
        
        season_data['Player_Clean'] = season_data['Player'].apply(standardize_name)
        
        # Filter for the specific player
        player_seasons = season_data[season_data['Player_Clean'] == standardize_name(player_name)]
        
        if player_seasons.empty:
            return pd.DataFrame()
        
        # Get career date range
        min_year = int(player_seasons['Season'].min())
        max_year = int(player_seasons['Season'].max())
        start_date = datetime(min_year, 10, 1)
        end_date = datetime(max_year + 1, 6, 30)
        
        # Process injury data for this player
        injury_full['Date'] = pd.to_datetime(injury_full['Date'], errors='coerce')
        
        # Get injury events (start dates only)
        player_injuries_relinquished = injury_full[
            injury_full['Relinquished'].fillna('').apply(standardize_name) == standardize_name(player_name)
        ]
        player_injuries_acquired = injury_full[
            injury_full['Acquired'].fillna('').apply(standardize_name) == standardize_name(player_name)
        ]
        
        # Build injury events DataFrame with start dates and days missed
        injury_events = []
        injury_pairs = {}  # Track start-end pairs
        
        # Process relinquished (injury starts)
        for _, row in player_injuries_relinquished.iterrows():
            notes = str(row.get('Notes', '')).lower()
            date = row.get('Date')
            if pd.notna(date) and any(keyword in notes for keyword in ['placed on il', 'injury', 'sprained', 'strained', 'torn', 'fractured']):
                injury_pairs[date] = {'start': date, 'end': None, 'notes': notes}
        
        # Process acquired (injury ends/returns)
        for _, row in player_injuries_acquired.iterrows():
            notes = str(row.get('Notes', '')).lower()
            date = row.get('Date')
            if pd.notna(date) and any(keyword in notes for keyword in ['activated from il', 'returned', 'restored']):
                # Find closest start date before this return
                for start_date_injury in sorted(injury_pairs.keys(), reverse=True):
                    if start_date_injury < date and injury_pairs[start_date_injury]['end'] is None:
                        injury_pairs[start_date_injury]['end'] = date
                        break
        
        # Build injury events list
        for start_date_injury, info in injury_pairs.items():
            if start_date_injury >= start_date and start_date_injury <= end_date:
                end_date_injury = info['end']
                if end_date_injury and pd.notna(end_date_injury):
                    days_out = max(1, (end_date_injury - start_date_injury).days)
                else:
                    # Estimate based on injury type
                    notes = info['notes']
                    if 'torn' in notes or 'fractured' in notes:
                        days_out = 30
                    elif 'sprained' in notes or 'strained' in notes:
                        days_out = 10
                    else:
                        days_out = 15
                
                # Extract injury type from notes
                notes_lower = info['notes']
                if 'torn' in notes_lower or 'fractured' in notes_lower:
                    injury_type = 'major'
                elif 'sprained' in notes_lower or 'strained' in notes_lower:
                    injury_type = 'moderate'
                else:
                    injury_type = None
                
                injury_events.append({
                    'StartDate': start_date_injury,
                    'DaysMiss': days_out,
                    'InjuryType': injury_type,
                    'BodyPart': None  # Could extract from notes if available
                })
        
        injury_events_df = pd.DataFrame(injury_events)
        
        # Build daily memory timeline
        memory_timeline = build_daily_memory_timeline(
            player_name=player_name,
            injury_events=injury_events_df,
            start_date=start_date,
            end_date=end_date,
            half_life_days=half_life_days
        )
        
        if memory_timeline.empty:
            return pd.DataFrame()
        
        # Compute global memory stats for bell curve scaling
        # For now, compute from this player's timeline (will improve later with all players)
        global_mean = memory_timeline['memory'].mean()
        global_std = memory_timeline['memory'].std()
        
        # Convert memory to IPI
        daily_ipi_df = convert_memory_to_ipi(
            memory_timeline,
            global_mean=global_mean,
            global_std=global_std,
            use_global=True
        )
        
        # Ensure IPI increases on injury start dates (fix bug)
        # On injury start, memory increases, so IPI should increase
        # Verify this is working correctly
        for idx in range(1, len(daily_ipi_df)):
            if daily_ipi_df.iloc[idx]['injury_event_start']:
                prev_ipi = daily_ipi_df.iloc[idx-1]['ipi_daily']
                curr_ipi = daily_ipi_df.iloc[idx]['ipi_daily']
                # If IPI decreased, it's a bug - ensure it increases
                if curr_ipi < prev_ipi:
                    # This shouldn't happen with proper memory model, but ensure it
                    daily_ipi_df.iloc[idx, daily_ipi_df.columns.get_loc('ipi_daily')] = max(prev_ipi, curr_ipi)
        
        return daily_ipi_df
    
    except Exception as e:
        st.error(f"Error calculating daily IPI memory: {e}")
        import traceback
        st.error(traceback.format_exc())
        return pd.DataFrame()

def injury_timeline_538_style(df, player_name=""):
    """
    Create a FiveThirtyEight-style two-panel injury timeline chart.
    
    Expected DataFrame columns:
    - 'Date': datetime column with daily dates
    - 'IPI': Cumulative retrospective IPI (from career start to that day, including time since last injury)
    - 'Injury_Events': number of injury events on that day (for display)
    - 'Est_Days_Missed': estimated days missed on that day (for display)
    - 'Days_Since_Last_Injury': days since the last injury (for tooltips)
    - Optional: 'Games_Est', 'MPG', 'Availability', 'Cumulative_Events', 'Cumulative_Days' for tooltips
    
    Returns a Plotly figure with two subplots sharing x-axis.
    """
    if df.empty:
        return None
    
    # Ensure Date is datetime
    df = df.copy()
    df['Date'] = pd.to_datetime(df['Date'])
    df = df.sort_values('Date')
    
    # Create subplots with shared x-axis
    fig = make_subplots(
        rows=2, cols=1,
        shared_xaxes=True,
        vertical_spacing=0.08,
        row_heights=[0.35, 0.65],  # Top panel smaller for injury spikes
        subplot_titles=('Injury Events & Days Missed', 'Injury Prone Index (IPI)'),
        specs=[[{"secondary_y": False}], [{"secondary_y": False}]]
    )
    
    # FiveThirtyEight color scheme
    ACCENT_COLOR = '#008ED4'  # FiveThirtyEight blue
    INJURY_COLOR = '#E85D75'  # Subtle red/pink for injuries
    GRID_COLOR = '#E0E0E0'    # Light gray
    TEXT_COLOR = '#1A1A1A'    # Dark text
    
    # TOP PANEL: Injury events and days missed (bar/spike chart)
    # Use days missed as the primary metric, with injury events as secondary
    max_days = df['Est_Days_Missed'].max() if 'Est_Days_Missed' in df.columns else 0
    max_events = df['Injury_Events'].max() if 'Injury_Events' in df.columns else 0
    
    # Add bars for days missed (primary)
    if 'Est_Days_Missed' in df.columns and max_days > 0:
        fig.add_trace(
            go.Bar(
                x=df['Date'],
                y=df['Est_Days_Missed'],
                name='Days Missed',
                marker_color=INJURY_COLOR,
                marker_line_width=0,
                opacity=0.7,
                hovertemplate=(
                    '<b>%{x|%b %d, %Y}</b><br>' +
                    'Days Missed (on this day): %{y:.0f}<br>' +
                    '<extra></extra>'
                ),
                showlegend=False
            ),
            row=1, col=1
        )
    
    # Add smaller bars or spikes for injury events (if available)
    if 'Injury_Events' in df.columns and max_events > 0:
        # Scale injury events to be visible but not dominant
        event_height = df['Injury_Events'] * (max_days / max(max_events, 1)) * 0.3 if max_days > 0 else df['Injury_Events']
        fig.add_trace(
            go.Bar(
                x=df['Date'],
                y=event_height,
                name='Injury Events',
                marker_color='#FF6B6B',
                marker_line_width=0,
                opacity=0.5,
                hovertemplate=(
                    '<b>%{x|%b %d, %Y}</b><br>' +
                    'Injury Events: %{customdata}<br>' +
                    '<extra></extra>'
                ),
                customdata=df['Injury_Events'],
                showlegend=False
            ),
            row=1, col=1
        )
    
    # BOTTOM PANEL: IPI line chart (cumulative retrospective)
    if 'IPI' in df.columns:
        fig.add_trace(
            go.Scatter(
                x=df['Date'],
                y=df['IPI'],
                mode='lines',
                name='IPI (Cumulative)',
                line=dict(color=ACCENT_COLOR, width=2.5),
                hovertemplate=(
                    '<b>%{x|%b %d, %Y}</b><br>' +
                    'Cumulative IPI: %{y:.1f}<br>' +
                    '<extra></extra>'
                ),
                showlegend=False
            ),
            row=2, col=1
        )
    
    # Identify key events for vertical reference lines
    key_events = []
    
    # Major injuries (high days missed or multiple events)
    if 'Est_Days_Missed' in df.columns:
        major_injuries = df[df['Est_Days_Missed'] >= df['Est_Days_Missed'].quantile(0.9)]
        for _, row in major_injuries.iterrows():
            if row['Est_Days_Missed'] > 20:  # Significant injury threshold
                key_events.append({
                    'date': row['Date'],
                    'label': f"Injury ({int(row['Est_Days_Missed'])} days)",
                    'type': 'injury'
                })
    
    # Returns from injury (sharp drop in days missed after high period)
    if 'Est_Days_Missed' in df.columns and len(df) > 1:
        df_sorted = df.sort_values('Date')
        for i in range(1, len(df_sorted)):
            prev_days = df_sorted.iloc[i-1]['Est_Days_Missed']
            curr_days = df_sorted.iloc[i]['Est_Days_Missed']
            if prev_days > 15 and curr_days < 5:  # Return from injury
                key_events.append({
                    'date': df_sorted.iloc[i]['Date'],
                    'label': 'Return',
                    'type': 'return'
                })
    
    # IPI spikes (significant increases in cumulative IPI)
    if 'IPI' in df.columns and len(df) > 2:
        df_sorted = df.sort_values('Date')
        for i in range(1, len(df_sorted) - 1):
            prev_ipi = df_sorted.iloc[i-1]['IPI']
            curr_ipi = df_sorted.iloc[i]['IPI']
            next_ipi = df_sorted.iloc[i+1]['IPI']
            if curr_ipi - prev_ipi > 10 and curr_ipi > 70:  # Significant increase
                key_events.append({
                    'date': df_sorted.iloc[i]['Date'],
                    'label': 'Risk Increase',
                    'type': 'spike'
                })
    
    # Add vertical reference lines for key events
    for event in key_events[:10]:  # Limit to 10 most important events
        # Add to both panels
        for row in [1, 2]:
            fig.add_vline(
                x=event['date'],
                line_dash="dash",
                line_color="#666666",
                line_width=1,
                opacity=0.6,
                row=row, col=1
            )
        
        # Add label above top panel
        # Get max value from top panel for positioning
        max_y_top = df['Est_Days_Missed'].max() if 'Est_Days_Missed' in df.columns else 10
        fig.add_annotation(
            x=event['date'],
            y=max_y_top * 1.1,  # Position above the max value
            text=event['label'],
            showarrow=False,
            font=dict(size=9, color=TEXT_COLOR),
            bgcolor='white',
            bordercolor='#666666',
            borderwidth=1,
            borderpad=2,
            xanchor='center',
            row=1, col=1
        )
    
    # Add horizontal reference lines for risk zones (bottom panel only)
    risk_zones = [
        {'y': 30, 'label': 'Durable', 'color': '#4CAF50'},
        {'y': 50, 'label': 'Medium Risk', 'color': '#FF9800'},
        {'y': 70, 'label': 'High Risk', 'color': '#F44336'}
    ]
    
    for zone in risk_zones:
        fig.add_hline(
            y=zone['y'],
            line_dash="dot",
            line_color=zone['color'],
            line_width=1,
            opacity=0.4,
            row=2, col=1,
            annotation_text=zone['label'],
            annotation_position="left",
            annotation=dict(font=dict(size=9, color=zone['color']))
        )
    
    # Update layout - FiveThirtyEight style
    fig.update_layout(
        height=700,
        plot_bgcolor='white',
        paper_bgcolor='white',
        font=dict(family='Arial, sans-serif', size=11, color=TEXT_COLOR),
        title=dict(
            text=f"<b>{player_name}</b> - Injury Risk Timeline" if player_name else "Injury Risk Timeline",
            font=dict(size=16, color=TEXT_COLOR),
            x=0.5,
            xanchor='center',
            pad=dict(b=20)
        ),
        hovermode='x unified',
        showlegend=False,
        margin=dict(l=60, r=40, t=80, b=60)
    )
    
    # Update x-axis (shared, shown on bottom panel)
    fig.update_xaxes(
        showgrid=True,
        gridcolor=GRID_COLOR,
        gridwidth=1,
        zeroline=False,
        showline=True,
        linecolor=GRID_COLOR,
        linewidth=1,
        tickfont=dict(size=10, color=TEXT_COLOR),
        title_text="",
        row=1, col=1
    )
    fig.update_xaxes(
        showgrid=True,
        gridcolor=GRID_COLOR,
        gridwidth=1,
        zeroline=False,
        showline=True,
        linecolor=GRID_COLOR,
        linewidth=1,
        tickfont=dict(size=10, color=TEXT_COLOR),
        title_text="Date",
        row=2, col=1
    )
    
    # Update y-axes
    fig.update_yaxes(
        showgrid=True,
        gridcolor=GRID_COLOR,
        gridwidth=1,
        zeroline=False,
        showline=True,
        linecolor=GRID_COLOR,
        linewidth=1,
        tickfont=dict(size=10, color=TEXT_COLOR),
        title_text="Days Missed",
        row=1, col=1
    )
    fig.update_yaxes(
        showgrid=True,
        gridcolor=GRID_COLOR,
        gridwidth=1,
        zeroline=False,
        showline=True,
        linecolor=GRID_COLOR,
        linewidth=1,
        tickfont=dict(size=10, color=TEXT_COLOR),
        title_text="Injury Prone Index",
        range=[0, 100],
        row=2, col=1
    )
    
    # Update subplot titles
    fig.update_annotations(font=dict(size=12, color=TEXT_COLOR))
    
    return fig

def ipi_distribution_view(df_all, player_name):
    """
    Create a FiveThirtyEight-style dot plot showing IPI distribution.
    Each player is represented as a dot, stacked vertically to show density.
    
    Parameters:
    - df_all: DataFrame with columns:
        * 'Player' (or 'player'): player names
        * 'IPI' (or 'ipi_value'): IPI values
        * Optional: 'Pos' (position), 'Team' (team name)
    - player_name: Name of the selected player to highlight
    
    Returns a Plotly figure with dot plot distribution.
    """
    if df_all.empty:
        return None
    
    # Standardize column names
    df = df_all.copy()
    if 'Player' not in df.columns and 'player' in df.columns:
        df['Player'] = df['player']
    if 'IPI' not in df.columns and 'ipi_value' in df.columns:
        df['IPI'] = df['ipi_value']
    
    if 'Player' not in df.columns or 'IPI' not in df.columns:
        return None
    
    # Remove any rows with missing IPI values
    df = df.dropna(subset=['IPI', 'Player'])
    
    if df.empty:
        return None
    
    # FiveThirtyEight color scheme
    PLAYER_COLOR = '#008ED4'  # FiveThirtyEight blue for selected player
    LIGHT_GREY = '#CCCCCC'     # Light grey for players below threshold
    DARK_BLUE = '#1A4A7A'      # Dark blue for players above threshold
    TEXT_COLOR = '#1A1A1A'     # Dark text
    THRESHOLD = 70             # High-risk threshold
    
    # Calculate key metrics
    league_avg = df['IPI'].mean()
    
    # Get selected player data
    selected_player_data = df[df['Player'] == player_name]
    
    if selected_player_data.empty:
        return None
    
    player_ipi = selected_player_data['IPI'].iloc[0]
    
    # Determine risk tier for subtext
    if player_ipi < 40:
        risk_tier = "durable"
    elif player_ipi < 60:
        risk_tier = "medium risk"
    elif player_ipi < 70:
        risk_tier = "elevated risk"
    else:
        risk_tier = "high risk"
    
    # Sample fewer players for cleaner visualization
    # Take every 3rd player to reduce density
    df_sampled = df.iloc[::3].copy()  # Every 3rd player
    # Always include the selected player
    if player_name not in df_sampled['Player'].values:
        selected_row = df[df['Player'] == player_name]
        if not selected_row.empty:
            df_sampled = pd.concat([df_sampled, selected_row]).drop_duplicates(subset=['Player'])
    
    # Show sampled players (not all players)
    # Separate players by threshold
    below_threshold = df_sampled[df_sampled['IPI'] < THRESHOLD].copy()
    above_threshold = df_sampled[df_sampled['IPI'] >= THRESHOLD].copy()
    
    # Create bins for stacking dots (bin size of 0.5 IPI units)
    bin_size = 0.5
    ipi_min = max(0, df_sampled['IPI'].min() - 2)
    ipi_max = min(100, df_sampled['IPI'].max() + 2)
    bins = np.arange(ipi_min, ipi_max + bin_size, bin_size)
    
    def calculate_y_positions(ipi_values, bins, dot_size=8):
        """Calculate y-positions for dots to create stacked effect without overlap"""
        # Create a mapping of IPI values to their positions
        # Use a more precise approach: track exact positions to avoid overlap
        ipi_to_positions = {}  # Maps IPI value to list of y-positions already used
        
        y_positions = []
        min_spacing = (dot_size / 8.0) + 0.5  # Increased spacing for more spread out layout
        
        for ipi in ipi_values:
            # Round IPI to nearest 0.1 for binning (more precise than 0.5 bins)
            rounded_ipi = round(ipi, 1)
            
            # Initialize if this IPI value hasn't been seen
            if rounded_ipi not in ipi_to_positions:
                ipi_to_positions[rounded_ipi] = []
            
            # Find the next available y-position that doesn't overlap
            existing_positions = ipi_to_positions[rounded_ipi]
            
            if not existing_positions:
                # First dot at this IPI value - place at y=0
                y_pos = 0.0
            else:
                # Find the highest existing position and place above it
                max_existing = max(existing_positions)
                y_pos = max_existing + min_spacing
            
            y_positions.append(y_pos)
            ipi_to_positions[rounded_ipi].append(y_pos)
        
        return np.array(y_positions)
    
    # Create figure
    fig = go.Figure()
    
    # Calculate positions for sampled players together to ensure no overlap
    # This ensures the selected player is positioned correctly relative to others
    all_players_df = df_sampled.copy()
    all_players_y = calculate_y_positions(all_players_df['IPI'].values, bins, dot_size=8)
    
    # Center the y-positions around 0 (x-axis in the middle)
    # Find the midpoint and subtract it from all positions
    if len(all_players_y) > 0:
        midpoint = (all_players_y.min() + all_players_y.max()) / 2
        all_players_y = all_players_y - midpoint
    
    all_players_df['y_position'] = all_players_y
    
    # Create position mapping for selected player
    player_y_position = None
    if not selected_player_data.empty:
        player_row = all_players_df[all_players_df['Player'] == player_name]
        if not player_row.empty:
            player_y_position = player_row['y_position'].iloc[0]
    
    # Add dots for players below threshold (light grey) - exclude selected player
    below_threshold_others = below_threshold[below_threshold['Player'] != player_name] if not selected_player_data.empty else below_threshold
    if not below_threshold_others.empty:
        below_y = all_players_df[all_players_df['Player'].isin(below_threshold_others['Player'])]['y_position'].values
        fig.add_trace(go.Scatter(
            x=below_threshold_others['IPI'],
            y=below_y,
            mode='markers',
            name='Below threshold',
            marker=dict(
                color=LIGHT_GREY,
                size=8,
                opacity=0.6,
                line=dict(width=0)
            ),
            hovertemplate=(
                '<b>%{customdata}</b><br>' +
                'IPI: %{x:.1f}<br>' +
                '<extra></extra>'
            ),
            customdata=below_threshold_others['Player'],
            showlegend=False
        ))
    
    # Add dots for players above threshold (dark blue) - exclude selected player
    above_threshold_others = above_threshold[above_threshold['Player'] != player_name] if not selected_player_data.empty else above_threshold
    if not above_threshold_others.empty:
        above_y = all_players_df[all_players_df['Player'].isin(above_threshold_others['Player'])]['y_position'].values
        fig.add_trace(go.Scatter(
            x=above_threshold_others['IPI'],
            y=above_y,
            mode='markers',
            name='Above threshold',
            marker=dict(
                color=DARK_BLUE,
                size=8,
                opacity=0.7,
                line=dict(width=0)
            ),
            hovertemplate=(
                '<b>%{customdata}</b><br>' +
                'IPI: %{x:.1f}<br>' +
                '<extra></extra>'
            ),
            customdata=above_threshold_others['Player'],
            showlegend=False
        ))
    
    # Highlight selected player with larger dot and label
    if not selected_player_data.empty and player_y_position is not None:
        # Add highlighted dot
        fig.add_trace(go.Scatter(
            x=[player_ipi],
            y=[player_y_position],
            mode='markers+text',
            name=player_name,
            marker=dict(
                color=PLAYER_COLOR,
                size=16,
                opacity=1.0,
                line=dict(width=3, color='white')
            ),
            text=[player_name],
            textposition="top center",
            textfont=dict(size=12, color=PLAYER_COLOR, family="Arial, sans-serif"),
            hovertemplate=(
                '<b>%{customdata}</b><br>' +
                'IPI: %{x:.1f}<br>' +
                '<extra></extra>'
            ),
            customdata=[player_name],
            showlegend=False
        ))
    
    # Add vertical reference lines
    # 1. League average
    fig.add_vline(
        x=league_avg,
        line_dash="dot",
        line_color="#999999",
        line_width=1.5,
        opacity=0.7,
        annotation_text=f"Current NBA average: {league_avg:.1f}",
        annotation_position="top",
        annotation=dict(
            font=dict(size=10, color=TEXT_COLOR),
            bgcolor='white',
            bordercolor='#999999',
            borderwidth=1,
            borderpad=3
        )
    )
    
    # 2. High-risk threshold
    fig.add_vline(
        x=THRESHOLD,
        line_dash="dot",
        line_color=DARK_BLUE,
        line_width=1.5,
        opacity=0.8,
        annotation_text=f"NBA'S {THRESHOLD}-POINT CUTOFF High-risk threshold",
        annotation_position="top",
        annotation=dict(
            font=dict(size=10, color=DARK_BLUE),
            bgcolor='white',
            bordercolor=DARK_BLUE,
            borderwidth=1,
            borderpad=3
        )
    )
    
    # Count players above threshold for title
    above_count = len(above_threshold)
    
    # Create title and subtitle
    title_text = f"How {player_name} compares to the league"
    subtitle_text = f"Most players cluster around {league_avg:.1f} IPI. {player_name} sits at {player_ipi:.1f}, which is in the {risk_tier} range."
    
    # Calculate symmetric range around 0 (x-axis in the middle)
    # Find the maximum absolute y-value and create symmetric range
    if len(all_players_y) > 0:
        max_abs_y = max(abs(all_players_y.min()), abs(all_players_y.max()))
        max_abs_y = max_abs_y + 1.5  # Add more padding for spread out layout
    else:
        max_abs_y = 2.0
    
    # Update layout - FiveThirtyEight style
    fig.update_layout(
        height=600,
        plot_bgcolor='white',
        paper_bgcolor='white',
        font=dict(family='Arial, sans-serif', size=11, color=TEXT_COLOR),
        title=dict(
            text=f"<b>{title_text}</b><br><sub>{subtitle_text}</sub>",
            font=dict(size=14, color=TEXT_COLOR),
            x=0.5,
            xanchor='center',
            pad=dict(b=15, t=10)
        ),
        hovermode='closest',
        showlegend=False,
        margin=dict(l=60, r=40, t=100, b=50)
    )
    
    # Update axes
    fig.update_xaxes(
        title_text="IPI (INJURY PRONE INDEX)",
        showgrid=True,
        gridcolor='#E0E0E0',
        gridwidth=1,
        zeroline=True,  # Show x-axis line at y=0
        zerolinecolor='#999999',
        zerolinewidth=1.5,
        showline=True,
        linecolor='#E0E0E0',
        linewidth=1,
        tickfont=dict(size=10, color=TEXT_COLOR),
        title_font=dict(size=11, color=TEXT_COLOR),
        range=[ipi_min, ipi_max]
    )
    
    # Hide y-axis (no labels needed for dot plot) but center x-axis
    fig.update_yaxes(
        showgrid=False,
        showticklabels=False,
        showline=False,
        range=[-max_abs_y, max_abs_y]  # Symmetric range around 0
    )
    
    return fig

def create_ipi_timeline_chart(player_name, ipi_timeline):
    """Create an interactive, visually appealing timeline chart with enhanced styling"""
    if ipi_timeline.empty:
        return None
    
    fig = go.Figure()
    
    # Enhanced color zones with gradients
    fig.add_hrect(y0=0, y1=30, fillcolor="rgba(34, 197, 94, 0.15)", line_width=0, 
                  annotation_text="🟢 Very Durable", annotation_position="left")
    fig.add_hrect(y0=30, y1=50, fillcolor="rgba(156, 163, 175, 0.15)", line_width=0,
                  annotation_text="🔵 Durable", annotation_position="left")
    fig.add_hrect(y0=50, y1=70, fillcolor="rgba(234, 179, 8, 0.15)", line_width=0,
                  annotation_text="🟡 Average Risk", annotation_position="left")
    fig.add_hrect(y0=70, y1=100, fillcolor="rgba(239, 68, 68, 0.15)", line_width=0,
                  annotation_text="🔴 High Risk", annotation_position="left")
    
    # Add the raw monthly IPI data points with color-coded markers
    if 'IPI' in ipi_timeline.columns:
        # Color code markers based on IPI value
        marker_colors = []
        marker_sizes = []
        for ipi_val in ipi_timeline['IPI']:
            if ipi_val < 30:
                marker_colors.append('#22c55e')  # Green
                marker_sizes.append(6)
            elif ipi_val < 50:
                marker_colors.append('#60a5fa')  # Blue
                marker_sizes.append(5)
            elif ipi_val < 70:
                marker_colors.append('#fbbf24')  # Yellow
                marker_sizes.append(6)
            else:
                marker_colors.append('#ef4444')  # Red
                marker_sizes.append(7)
        
        fig.add_trace(go.Scatter(
            x=ipi_timeline['Date'],
            y=ipi_timeline['IPI'],
            mode='markers+lines',
            name='📊 Weekly IPI',
            line=dict(color='rgba(255, 182, 193, 0.3)', width=1.5, dash='dot'),
            marker=dict(
                size=marker_sizes,
                color=marker_colors,
                opacity=0.7,
                line=dict(width=1, color='#ffffff')
            ),
            hovertemplate=(
                '<b>📅 Week:</b> %{x|%b %d, %Y}<br>' +
                '<b>🏥 Weekly IPI:</b> <span style="color:%{marker.color}">%{y:.1f}</span><br>' +
                '<b>🎮 Games (Est):</b> %{customdata[0]:.1f}<br>' +
                '<b>⏱️ Minutes/Game:</b> %{customdata[1]:.1f}<br>' +
                '<b>⚠️ Injury Events:</b> %{customdata[2]}<br>' +
                '<b>🗓️ Days Missed:</b> %{customdata[3]}<br>' +
                '<b>✅ Availability:</b> %{customdata[4]:.1f}%<br>' +
                '<extra></extra>'
            ),
            customdata=ipi_timeline[['Games_Est', 'MPG', 'Injury_Events', 'Est_Days_Missed', 'Availability']].values,
            showlegend=True
        ))
    
    # Add the 3-month moving average with gradient effect
    if 'IPI_3MA' in ipi_timeline.columns:
        # Create gradient colors for the moving average line
        ma_colors = []
        for ipi_val in ipi_timeline['IPI_3MA']:
            if ipi_val < 30:
                ma_colors.append('#22c55e')  # Green
            elif ipi_val < 50:
                ma_colors.append('#60a5fa')  # Blue
            elif ipi_val < 70:
                ma_colors.append('#fbbf24')  # Yellow
            else:
                ma_colors.append('#ef4444')  # Red
        
        fig.add_trace(go.Scatter(
            x=ipi_timeline['Date'],
            y=ipi_timeline['IPI_3MA'],
            mode='lines+markers',
            name='📈 3-Week Moving Average',
            line=dict(color='#ff6b6b', width=4, shape='spline'),
            marker=dict(
                size=10,
                color=ma_colors,
                opacity=0.9,
                line=dict(width=2, color='#ffffff'),
                symbol='circle'
            ),
            hovertemplate=(
                '<b>📅 Week:</b> %{x|%b %d, %Y}<br>' +
                '<b>📈 3-Week Moving Avg:</b> <span style="color:%{marker.color};font-size:16px;font-weight:bold">%{y:.1f}</span><br>' +
                '<extra></extra>'
            ),
            showlegend=True
        ))
        
        # Add annotations for best and worst periods
        best_idx = ipi_timeline['IPI_3MA'].idxmin()
        worst_idx = ipi_timeline['IPI_3MA'].idxmax()
        
        best_period = ipi_timeline.loc[best_idx]
        worst_period = ipi_timeline.loc[worst_idx]
        
        # Best period annotation
        fig.add_annotation(
            x=best_period['Date'],
            y=best_period['IPI_3MA'],
            text=f"⭐ Best<br>{best_period['Period']}<br>IPI: {best_period['IPI_3MA']:.1f}",
            showarrow=True,
            arrowhead=2,
            arrowcolor='#22c55e',
            bgcolor='rgba(34, 197, 94, 0.8)',
            bordercolor='#ffffff',
            borderwidth=2,
            font=dict(color='#ffffff', size=10),
            ay=-40
        )
        
        # Worst period annotation (only if significantly different)
        if worst_period['IPI_3MA'] - best_period['IPI_3MA'] > 15:
            fig.add_annotation(
                x=worst_period['Date'],
                y=worst_period['IPI_3MA'],
                text=f"⚠️ Worst<br>{worst_period['Period']}<br>IPI: {worst_period['IPI_3MA']:.1f}",
                showarrow=True,
                arrowhead=2,
                arrowcolor='#ef4444',
                bgcolor='rgba(239, 68, 68, 0.8)',
                bordercolor='#ffffff',
                borderwidth=2,
                font=dict(color='#ffffff', size=10),
                ay=40
            )
        
        # Add visual markers for months with injury events
        if 'Injury_Events' in ipi_timeline.columns:
            injury_months = ipi_timeline[ipi_timeline['Injury_Events'] > 0]
            if not injury_months.empty:
                # Position markers at the IPI value for that month
                injury_y_values = injury_months['IPI_3MA'] if 'IPI_3MA' in injury_months.columns else injury_months['IPI']
        fig.add_trace(go.Scatter(
                    x=injury_months['Date'],
                    y=injury_y_values,
                    mode='markers',
                    name='⚠️ Injury Events',
                    marker=dict(
                        size=injury_months['Injury_Events'] * 8 + 15,
                        color='#ef4444',
                        opacity=0.6,
                        symbol='triangle-down',
                        line=dict(width=2, color='#ffffff')
                    ),
            hovertemplate=(
                        '<b>⚠️ Injury Event</b><br>' +
                        '<b>Week:</b> %{x|%b %d, %Y}<br>' +
                        '<b>Events:</b> %{customdata[0]}<br>' +
                        '<b>Days Missed:</b> %{customdata[1]}<br>' +
                '<extra></extra>'
            ),
                    customdata=injury_months[['Injury_Events', 'Est_Days_Missed']].values,
            showlegend=True
        ))
    
    # Enhanced reference lines with better styling
    fig.add_hline(
        y=50, 
        line_dash="dash", 
        line_color="#ffffff", 
        line_width=2,
        opacity=0.6,
        annotation_text="⚖️ League Average (50)",
        annotation_position="right",
        annotation=dict(font=dict(color='#ffffff', size=11))
    )
    fig.add_hline(
        y=70, 
        line_dash="dot", 
        line_color="#fbbf24", 
        line_width=2,
        opacity=0.7,
        annotation_text="⚠️ High Risk Threshold (70)",
        annotation_position="right",
        annotation=dict(font=dict(color='#fbbf24', size=11))
    )
    
    # Add trend indicator
    if len(ipi_timeline) > 1 and 'IPI_3MA' in ipi_timeline.columns:
        first_val = ipi_timeline['IPI_3MA'].iloc[0]
        last_val = ipi_timeline['IPI_3MA'].iloc[-1]
        trend = "📉 Improving" if last_val < first_val else "📈 Declining"
        trend_color = '#22c55e' if last_val < first_val else '#ef4444'
        
        fig.add_annotation(
            xref="paper", yref="paper",
            x=0.02, y=0.98,
            text=f"<b>{trend}</b><br>Change: {last_val - first_val:+.1f}",
            showarrow=False,
            bgcolor=trend_color,
            bordercolor='#ffffff',
            borderwidth=2,
            font=dict(color='#ffffff', size=12),
            align="left"
        )
    
    # Enhanced layout with better styling
    fig.update_layout(
        title=dict(
            text=f"🏥 <b>{player_name}</b> - Injury Risk Timeline<br><sub>Cumulative Retrospective IPI (from career start)</sub>",
            font=dict(size=20, color='#ffffff'),
            x=0.5,
            xanchor='center'
        ),
        xaxis=dict(
            title=dict(text="📅 3-Month Period", font=dict(size=14, color='#ffffff')),
            gridcolor='#333333',
            gridwidth=1,
            showgrid=True,
            zeroline=False,
            tickfont=dict(color='#ffffff', size=11)
        ),
        yaxis=dict(
            title=dict(text="🏥 Injury Prone Index (IPI)", font=dict(size=14, color='#ffffff')),
            range=[0, 100],
            gridcolor='#333333',
            gridwidth=1,
            showgrid=True,
            zeroline=False,
            tickfont=dict(color='#ffffff', size=11)
        ),
        height=600,
        hovermode='x unified',
        showlegend=True,
        legend=dict(
            yanchor="top",
            y=0.98,
            xanchor="left",
            x=0.02,
            bgcolor='rgba(0, 0, 0, 0.7)',
            bordercolor='#ffffff',
            borderwidth=1,
            font=dict(color='#ffffff', size=11)
        ),
        plot_bgcolor='#000000',
        paper_bgcolor='#000000',
        font=dict(color='#ffffff', family="Arial, sans-serif"),
        margin=dict(l=60, r=60, t=100, b=60)
    )
    
    return fig

# Load injury data
windowed_ipi, career_ipi = load_injury_data()

# Title and description
st.title("NBA Injury Risk Analysis")
st.markdown("### Advanced injury risk analysis and player comparisons")
st.markdown("---")

# Sidebar (placeholder for future features)
st.sidebar.header("Settings")
st.sidebar.markdown("---")
# Sidebar content will be added later

# Add injury analysis section
st.markdown("## Injury Risk Analysis")

# Create tabs for different features
analysis_tab1, analysis_tab2 = st.tabs(["Player Search & Analysis", "Team Injury Overview"])

with analysis_tab1:
    if not windowed_ipi.empty and not career_ipi.empty:
        st.subheader("Search Player Injury Profile")
        
        # Player search
        all_players = list(set(windowed_ipi['Player'].tolist() + career_ipi['Player'].tolist()))
        selected_player = st.selectbox(
            "Search for a player to analyze their injury risk:",
            options=[''] + sorted(all_players),
            help="Select a player to see their IPI timeline, injury prone index, comparable players, and risk percentile"
        )
        
        if selected_player:
            # First show the IPI timeline chart
            st.markdown("<h3 style='text-align: center;'>IPI Timeline</h3>", unsafe_allow_html=True)
            
            with st.spinner("Calculating IPI over time..."):
                ipi_timeline = calculate_player_ipi_over_time(selected_player)
            
            if not ipi_timeline.empty:
                # Calculate key metrics for summary cards
                ipi_col = 'IPI'  # Use cumulative IPI
                current_ipi = ipi_timeline[ipi_col].iloc[-1]
                avg_ipi = ipi_timeline[ipi_col].mean()
                best_ipi = ipi_timeline[ipi_col].min()
                worst_ipi = ipi_timeline[ipi_col].max()
                trend_val = ipi_timeline[ipi_col].iloc[-1] - ipi_timeline[ipi_col].iloc[0]
                
                # Visual summary cards
                st.markdown("### Quick Stats")
                col1, col2, col3, col4 = st.columns(4)
                
                with col1:
                    risk_color = '#22c55e' if current_ipi < 50 else '#fbbf24' if current_ipi < 70 else '#ef4444'
                    st.markdown(f"""
                    <div style="background-color: {risk_color}15; border: 2px solid {risk_color}; 
                                border-radius: 10px; padding: 15px; text-align: center;">
                        <h3 style="color: {risk_color}; margin: 0;">Current IPI</h3>
                        <h2 style="color: {risk_color}; margin: 5px 0;">{current_ipi:.1f}</h2>
                        <p style="color: #1A1A1A; font-size: 12px; margin: 0;">Current Cumulative IPI</p>
                    </div>
                    """, unsafe_allow_html=True)
                
                with col2:
                    st.markdown(f"""
                    <div style="background-color: #60a5fa15; border: 2px solid #60a5fa; 
                                border-radius: 10px; padding: 15px; text-align: center;">
                        <h3 style="color: #60a5fa; margin: 0;">Career Average</h3>
                        <h2 style="color: #60a5fa; margin: 5px 0;">{avg_ipi:.1f}</h2>
                        <p style="color: #1A1A1A; font-size: 12px; margin: 0;">Overall Risk Level</p>
                    </div>
                    """, unsafe_allow_html=True)
                
                with col3:
                    st.markdown(f"""
                    <div style="background-color: #22c55e15; border: 2px solid #22c55e; 
                                border-radius: 10px; padding: 15px; text-align: center;">
                        <h3 style="color: #22c55e; margin: 0;">Best Period</h3>
                        <h2 style="color: #22c55e; margin: 5px 0;">{best_ipi:.1f}</h2>
                        <p style="color: #1A1A1A; font-size: 12px; margin: 0;">Lowest Risk</p>
                    </div>
                    """, unsafe_allow_html=True)
                
                with col4:
                    trend_color = '#22c55e' if trend_val < 0 else '#ef4444'
                    trend_symbol = "-" if trend_val < 0 else "+"
                    st.markdown(f"""
                    <div style="background-color: {trend_color}15; border: 2px solid {trend_color}; 
                                border-radius: 10px; padding: 15px; text-align: center;">
                        <h3 style="color: {trend_color}; margin: 0;">Trend</h3>
                        <h2 style="color: {trend_color}; margin: 5px 0;">{trend_symbol}{trend_val:.1f}</h2>
                        <p style="color: #1A1A1A; font-size: 12px; margin: 0;">Since Start</p>
                    </div>
                    """, unsafe_allow_html=True)
                
                st.markdown("<br>", unsafe_allow_html=True)
                
                # Use FiveThirtyEight-style chart
                timeline_fig = injury_timeline_538_style(ipi_timeline, player_name=selected_player)
                if timeline_fig:
                    st.plotly_chart(timeline_fig, use_container_width=True)
                
                # Add IPI distribution view
                if not career_ipi.empty:
                    st.markdown("<br>", unsafe_allow_html=True)
                    distribution_fig = ipi_distribution_view(career_ipi, selected_player)
                    if distribution_fig:
                        st.plotly_chart(distribution_fig, use_container_width=True)
                
                # Show timeline data table
                with st.expander("View Daily IPI Data"):
                    display_df = ipi_timeline.copy()
                    if 'Date' in display_df.columns:
                        display_df['Date'] = display_df['Date'].dt.strftime('%b %d, %Y')
                    
                    # Format columns for display
                    format_dict = {
                        'MPG': '{:.1f}',
                        'Availability': '{:.1f}%',
                        'Games_Est': '{:.1f}'
                    }
                    
                    if 'IPI' in display_df.columns:
                        format_dict['IPI'] = '{:.1f}'
                    
                    st.dataframe(
                        display_df.style.format(format_dict),
                        use_container_width=True
                    )
                    
                    # Timeline insights
                    if len(ipi_timeline) > 1:
                        # Use cumulative IPI
                        ipi_col = 'IPI'
                        
                        best_period = ipi_timeline.loc[ipi_timeline[ipi_col].idxmin()]
                        worst_period = ipi_timeline.loc[ipi_timeline[ipi_col].idxmax()]
                        
                        first_value = ipi_timeline[ipi_col].iloc[0]
                        last_value = ipi_timeline[ipi_col].iloc[-1]
                        trend = "improving" if last_value < first_value else "declining"
                        
                        st.markdown("#### Timeline Insights (Cumulative Retrospective):")
                        # Format dates nicely
                        best_date = best_period['Date'].strftime('%b %d, %Y') if 'Date' in best_period else 'N/A'
                        worst_date = worst_period['Date'].strftime('%b %d, %Y') if 'Date' in worst_period else 'N/A'
                        st.markdown(f"**Best Day:** {best_date} (IPI: {best_period[ipi_col]:.1f})")
                        st.markdown(f"**Worst Day:** {worst_date} (IPI: {worst_period[ipi_col]:.1f})")
                        st.markdown(f"**Career Trend:** {trend.title()} injury risk over time")
                        
                        # Calculate additional metrics
                        avg_ipi = ipi_timeline[ipi_col].mean()
                        ipi_volatility = ipi_timeline[ipi_col].std()
                        healthy_days = (ipi_timeline[ipi_col] < 50).sum()
                        
                        col_a, col_b, col_c = st.columns(3)
                        with col_a:
                            st.metric("Career Avg IPI", f"{avg_ipi:.1f}", 
                                     help="Average cumulative IPI across all days")
                        with col_b:
                            st.metric("IPI Volatility", f"{ipi_volatility:.1f}", 
                                     help="Standard deviation - higher = more inconsistent")
                        with col_c:
                            st.metric("Healthy Days", f"{healthy_days}/{len(ipi_timeline)}",
                                     help="Days with cumulative IPI < 50")
                        
                        st.info("**Note**: The chart shows cumulative retrospective IPI calculated from career start up to each day. Each point represents the player's injury risk based on all data from the beginning of their career to that point in time, including time since last injury.")
            else:
                st.info("No season-by-season data available for this player")
            
            st.markdown("---")
            
            col1, col2 = st.columns(2)
            
            with col1:
                st.markdown("### Windowed Analysis (2017-2020)")
                if selected_player in windowed_ipi['Player'].values:
                    player_data = windowed_ipi[windowed_ipi['Player'] == selected_player].iloc[0]
                    
                    # Main metrics
                    st.metric("Injury Prone Index", f"{player_data['IPI']:.1f}", 
                             help="0-100 scale: Lower = More Durable, Higher = More Injury Prone")
                    
                    col1a, col1b = st.columns(2)
                    with col1a:
                        st.metric("Minutes/Game", f"{player_data['MPG']:.1f}")
                        st.metric("Injury Events", f"{int(player_data['Events_i'])}")
                    with col1b:
                        percentile = get_ipi_percentile(player_data['IPI'], windowed_ipi)
                        st.metric("Risk Percentile", f"{percentile:.1f}%", 
                                 help="What % of players have lower injury risk")
                        st.metric("Days Missed", f"{int(player_data['DaysMiss_i'])}")
                    
                    # Risk level indicator
                    if player_data['IPI'] < 30:
                        st.success("**Very Durable** - Low injury risk")
                    elif player_data['IPI'] < 50:
                        st.info("**Durable** - Below average injury risk")
                    elif player_data['IPI'] < 70:
                        st.warning("**Average Risk** - Moderate injury concerns")
                    elif player_data['IPI'] < 85:
                        st.warning("**High Risk** - Significant injury concerns")
                    else:
                        st.error("**Very High Risk** - Major injury concerns")
                    
                    # Find comparable players
                    st.markdown("### Similar Players (Windowed)")
                    similar_players = find_comparable_players(selected_player, windowed_ipi)
                    if not similar_players.empty:
                        st.dataframe(
                            similar_players.style.format({
                                'IPI': '{:.1f}',
                                'MPG': '{:.1f}',
                                'Events_i': '{:.0f}',
                                'DaysMiss_i': '{:.0f}'
                            }),
                            use_container_width=True
                        )
                else:
                    st.info("Player not found in windowed analysis data")
            
            with col2:
                st.markdown("### Career Analysis")
                if selected_player in career_ipi['Player'].values:
                    player_data = career_ipi[career_ipi['Player'] == selected_player].iloc[0]
                    
                    # Main metrics
                    st.metric("Injury Prone Index", f"{player_data['IPI']:.1f}",
                             help="0-100 scale: Lower = More Durable, Higher = More Injury Prone")
                    
                    col2a, col2b = st.columns(2)
                    with col2a:
                        st.metric("Minutes/Game", f"{player_data['MPG']:.1f}")
                        st.metric("Injury Events", f"{int(player_data['Events_i'])}")
                    with col2b:
                        percentile = get_ipi_percentile(player_data['IPI'], career_ipi)
                        st.metric("Risk Percentile", f"{percentile:.1f}%",
                                 help="What % of players have lower injury risk")
                        st.metric("Days Missed", f"{int(player_data['DaysMiss_i'])}")
                    
                    # Risk level indicator
                    if player_data['IPI'] < 30:
                        st.success("**Very Durable** - Low injury risk")
                    elif player_data['IPI'] < 50:
                        st.info("**Durable** - Below average injury risk")
                    elif player_data['IPI'] < 70:
                        st.warning("**Average Risk** - Moderate injury concerns")
                    elif player_data['IPI'] < 85:
                        st.warning("**High Risk** - Significant injury concerns")
                    else:
                        st.error("**Very High Risk** - Major injury concerns")
                    
                    # Find comparable players
                    st.markdown("### Similar Players (Career)")
                    similar_players = find_comparable_players(selected_player, career_ipi)
                    if not similar_players.empty:
                        st.dataframe(
                            similar_players.style.format({
                                'IPI': '{:.1f}',
                                'MPG': '{:.1f}',
                                'Events_i': '{:.0f}',
                                'DaysMiss_i': '{:.0f}'
                            }),
                            use_container_width=True
                        )
                else:
                    st.info("Player not found in career analysis data")
    else:
        st.error("Injury data not available. Please ensure IPI result files are in the directory.")

with analysis_tab2:
    if not windowed_ipi.empty:
        st.subheader("Injury Risk Distribution")
        
        # IPI distribution histogram
        fig_dist = px.histogram(
            windowed_ipi, 
            x='IPI', 
            nbins=30,
            title="Distribution of Injury Prone Index Scores (2017-2020)",
            labels={'IPI': 'Injury Prone Index', 'count': 'Number of Players'},
            color_discrete_sequence=['#FF6B6B']
        )
        fig_dist.add_vline(x=windowed_ipi['IPI'].mean(), line_dash="dash", 
                          annotation_text=f"Average: {windowed_ipi['IPI'].mean():.1f}")
        fig_dist.update_layout(
            plot_bgcolor='#000000',
            paper_bgcolor='#000000',
            font=dict(color='#ffffff'),
            xaxis=dict(gridcolor='#333333'),
            yaxis=dict(gridcolor='#333333')
        )
        st.plotly_chart(fig_dist, use_container_width=True)
        
        # Risk categories
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            low_risk = (windowed_ipi['IPI'] < 30).sum()
            st.metric("Very Durable", low_risk, f"{low_risk/len(windowed_ipi)*100:.1f}%")
        with col2:
            med_low_risk = ((windowed_ipi['IPI'] >= 30) & (windowed_ipi['IPI'] < 50)).sum()
            st.metric("Durable", med_low_risk, f"{med_low_risk/len(windowed_ipi)*100:.1f}%")
        with col3:
            med_risk = ((windowed_ipi['IPI'] >= 50) & (windowed_ipi['IPI'] < 70)).sum()
            st.metric("Average Risk", med_risk, f"{med_risk/len(windowed_ipi)*100:.1f}%")
        with col4:
            high_risk = (windowed_ipi['IPI'] >= 70).sum()
            st.metric("High Risk", high_risk, f"{high_risk/len(windowed_ipi)*100:.1f}%")

st.markdown("---")

