"""
🏀 NBA Dream Team Builder with Injury Analysis
A Streamlit app for building your ultimate NBA team within salary cap constraints
with advanced injury risk analysis and player comparison features
"""

import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import numpy as np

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
    """Calculate a player's IPI using 3-month periods with moving averages"""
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
        
        # Get date range from player's career
        min_year = int(player_seasons['Season'].min())
        max_year = int(player_seasons['Season'].max())
        
        # Create monthly periods starting from October (NBA season start)
        start_date = datetime(min_year, 10, 1)
        end_date = datetime(max_year + 1, 6, 30)
        
        # Generate all months in the range
        monthly_periods = []
        current_date = start_date
        
        while current_date <= end_date:
            # Calculate end of month
            if current_date.month == 12:
                next_month = datetime(current_date.year + 1, 1, 1)
            else:
                next_month = datetime(current_date.year, current_date.month + 1, 1)
            
            monthly_periods.append({
                'start': current_date,
                'end': next_month - timedelta(days=1),
                'label': f"{current_date.strftime('%b %Y')}"
            })
            
            # Move to next month
            current_date = next_month
        
        # Calculate IPI for each month
        ipi_by_month = []
        
        for month_period in monthly_periods:
            month_start = month_period['start']
            month_end = month_period['end']
            
            # Get injuries in this month
            month_injuries = player_injuries[
                (player_injuries['Date'] >= month_start) & 
                (player_injuries['Date'] <= month_end)
            ]
            
            # Count injury events
            injury_events = 0
            days_missed = 0
            
            for _, injury_row in month_injuries.iterrows():
                notes = str(injury_row.get('Notes', '')).lower()
                if any(keyword in notes for keyword in ['placed on il', 'injury', 'sprained', 'strained', 'torn', 'fractured']):
                    injury_events += 1
                    # Estimate days missed based on injury type
                    if 'sprained' in notes or 'strained' in notes:
                        days_missed += 10
                    elif 'torn' in notes or 'fractured' in notes:
                        days_missed += 30
                    else:
                        days_missed += 15
            
            # Determine which season this month belongs to
            month_year = month_start.year
            if month_start.month >= 10:
                season_year = month_year + 1
            else:
                season_year = month_year
            
            # Get player's season stats
            season_stats = player_seasons[player_seasons['Season'] == season_year]
            
            if not season_stats.empty:
                season_row = season_stats.iloc[0]
                games_played = season_row.get('G', 0)
                mpg = season_row.get('MP', 0)
                if mpg > 50:  # Total minutes, convert to per game
                    mpg = mpg / games_played if games_played > 0 else 0
                
                # Estimate games in this month (roughly 8-10 games per month)
                games_in_month = min(10, games_played / 8.2)  # ~8.2 months per season
                
                # Calculate availability for this month
                availability = max(0, 1 - (days_missed / (games_in_month * 1.5)))
                
                # Calculate IPI for this month
                base_ipi = 50
                availability_penalty = (1 - availability) * 30
                frequency_penalty = min(injury_events * 20, 30)  # Higher penalty for monthly
                rate_penalty = min((days_missed / max(games_in_month, 1)) * 25, 20)
                
                month_ipi = base_ipi + availability_penalty + frequency_penalty + rate_penalty
                month_ipi = min(max(month_ipi, 0), 100)
                
                ipi_by_month.append({
                    'Period': month_period['label'],
                    'Date': month_start,
                    'IPI': round(month_ipi, 1),
                    'Games_Est': round(games_in_month, 1),
                    'MPG': round(mpg, 1),
                    'Injury_Events': injury_events,
                    'Est_Days_Missed': days_missed,
                    'Availability': round(availability * 100, 1)
                })
        
        if not ipi_by_month:
            return pd.DataFrame()
        
        df_months = pd.DataFrame(ipi_by_month)
        
        # Apply 3-month moving average to the monthly data points
        df_months['IPI_3MA'] = df_months['IPI'].rolling(window=3, center=True, min_periods=1).mean()
        
        return df_months.sort_values('Date')
    
    except Exception as e:
        st.error(f"Error calculating IPI over time: {e}")
        import traceback
        st.error(traceback.format_exc())
        return pd.DataFrame()

def create_ipi_timeline_chart(player_name, ipi_timeline):
    """Create an interactive timeline chart of player's IPI over time with monthly data points and 3-month moving average"""
    if ipi_timeline.empty:
        return None
    
    fig = go.Figure()
    
    # Add the raw monthly IPI data points (lighter, smaller markers)
    if 'IPI' in ipi_timeline.columns:
        fig.add_trace(go.Scatter(
            x=ipi_timeline['Date'],
            y=ipi_timeline['IPI'],
            mode='markers+lines',
            name='Monthly IPI',
            line=dict(color='#FFB6C1', width=1, dash='dot'),
            marker=dict(size=5, color='#FFB6C1', opacity=0.6),
            hovertemplate=(
                '<b>Month:</b> %{x|%b %Y}<br>' +
                '<b>Monthly IPI:</b> %{y:.1f}<br>' +
                '<b>Games (Est):</b> %{customdata[0]:.1f}<br>' +
                '<b>Minutes/Game:</b> %{customdata[1]:.1f}<br>' +
                '<b>Injury Events:</b> %{customdata[2]}<br>' +
                '<b>Est. Days Missed:</b> %{customdata[3]}<br>' +
                '<b>Availability:</b> %{customdata[4]:.1f}%<br>' +
                '<extra></extra>'
            ),
            customdata=ipi_timeline[['Games_Est', 'MPG', 'Injury_Events', 'Est_Days_Missed', 'Availability']].values,
            showlegend=True
        ))
    
    # Add the 3-month moving average (main line, bold)
    if 'IPI_3MA' in ipi_timeline.columns:
        fig.add_trace(go.Scatter(
            x=ipi_timeline['Date'],
            y=ipi_timeline['IPI_3MA'],
            mode='lines+markers',
            name='3-Month Moving Average',
            line=dict(color='#FF6B6B', width=3),
            marker=dict(size=8, color='#FF6B6B'),
            hovertemplate=(
                '<b>Month:</b> %{x|%b %Y}<br>' +
                '<b>3-Month Moving Avg IPI:</b> %{y:.1f}<br>' +
                '<extra></extra>'
            ),
            showlegend=True
        ))
    else:
        # Fallback if moving average not calculated
        fig.add_trace(go.Scatter(
            x=ipi_timeline['Date'],
            y=ipi_timeline['IPI'],
            mode='lines+markers',
            name='IPI Score',
            line=dict(color='#FF6B6B', width=3),
            marker=dict(size=8, color='#FF6B6B'),
            hovertemplate=(
                '<b>Month:</b> %{x|%b %Y}<br>' +
                '<b>IPI Score:</b> %{y:.1f}<br>' +
                '<b>Games (Est):</b> %{customdata[0]:.1f}<br>' +
                '<b>Minutes/Game:</b> %{customdata[1]:.1f}<br>' +
                '<b>Injury Events:</b> %{customdata[2]}<br>' +
                '<b>Est. Days Missed:</b> %{customdata[3]}<br>' +
                '<b>Availability:</b> %{customdata[4]:.1f}%<br>' +
                '<extra></extra>'
            ),
            customdata=ipi_timeline[['Games_Est', 'MPG', 'Injury_Events', 'Est_Days_Missed', 'Availability']].values,
            showlegend=True
        ))
    
    # Add reference lines
    fig.add_hline(y=50, line_dash="dash", line_color="gray", 
                  annotation_text="League Average", annotation_position="bottom right")
    fig.add_hline(y=70, line_dash="dot", line_color="orange", 
                  annotation_text="High Risk Threshold", annotation_position="top right")
    
    # Color zones
    fig.add_hrect(y0=0, y1=30, fillcolor="green", opacity=0.1, line_width=0)
    fig.add_hrect(y0=30, y1=50, fillcolor="gray", opacity=0.1, line_width=0)  # Changed from blue to gray
    fig.add_hrect(y0=50, y1=70, fillcolor="yellow", opacity=0.1, line_width=0)
    fig.add_hrect(y0=70, y1=100, fillcolor="red", opacity=0.1, line_width=0)
    
    fig.update_layout(
        title=f"🏥 {player_name} - Injury Prone Index Over Time (Monthly Data with 3-Month Moving Average)",
        xaxis_title="Month",
        yaxis_title="Injury Prone Index (IPI)",
        yaxis=dict(range=[0, 100], gridcolor='#333333'),
        height=500,
        hovermode='x unified',
        showlegend=True,
        legend=dict(yanchor="top", y=0.99, xanchor="left", x=0.01),
        plot_bgcolor='#000000',
        paper_bgcolor='#000000',
        font=dict(color='#ffffff'),
        xaxis=dict(gridcolor='#333333')
    )
    
    return fig

# Load injury data
windowed_ipi, career_ipi = load_injury_data()

# Title and description
st.title("🏀 NBA Dream Team Builder with Injury Analysis")
st.markdown("### Build your ultimate NBA lineup while staying under the salary cap!")
st.markdown("### 🏥 Now featuring advanced injury risk analysis and player comparisons")
st.markdown("---")

# Convert player data to DataFrame for easier manipulation
df = NBA_merged
df = df.reset_index()
df["2025-26"] = df["2025-26"].replace(r"[\$,]", "", regex=True).astype(float)
df = df.sort_values(by="Player")
# Sidebar for team selection
st.sidebar.header("🎯 Build Your Team")
st.sidebar.markdown(f"**Salary Cap:** ${SALARY_CAP:,.0f}")
st.sidebar.markdown(f"**Team Size:** {TEAM_SIZE} players")
st.sidebar.markdown("---")

# Player selection
selected_players = st.sidebar.multiselect(
    "Select your players:",
    options=df['Player'].tolist(),
    help="Choose players for your dream team"
)

# Add injury analysis section
st.markdown("## 🏥 Injury Risk Analysis")

# Create tabs for different features
analysis_tab1, analysis_tab2 = st.tabs(["🔍 Player Search & Analysis", "📊 Team Injury Overview"])

with analysis_tab1:
    if not windowed_ipi.empty and not career_ipi.empty:
        st.subheader("🔍 Search Player Injury Profile")
        
        # Player search
        all_players = list(set(windowed_ipi['Player'].tolist() + career_ipi['Player'].tolist()))
        selected_player = st.selectbox(
            "Search for a player to analyze their injury risk:",
            options=[''] + sorted(all_players),
            help="Select a player to see their IPI timeline, injury prone index, comparable players, and risk percentile"
        )
        
        if selected_player:
            st.info("💡 **New Feature**: Monthly IPI data points with 3-month moving average! Each data point represents one month. The bold red line shows the smoothed 3-month moving average trend, while the light pink dots show individual monthly IPI values. Hover over any point for detailed information.")
            # First show the IPI timeline chart
            st.markdown("### 📈 IPI Timeline")
            
            with st.spinner("Calculating IPI over time..."):
                ipi_timeline = calculate_player_ipi_over_time(selected_player)
            
            if not ipi_timeline.empty:
                timeline_fig = create_ipi_timeline_chart(selected_player, ipi_timeline)
                if timeline_fig:
                    st.plotly_chart(timeline_fig, use_container_width=True)
                
                # Show timeline data table
                with st.expander("📊 View Monthly Data"):
                    display_df = ipi_timeline.copy()
                    if 'Date' in display_df.columns:
                        display_df['Date'] = display_df['Date'].dt.strftime('%b %Y')
                    
                    # Format columns for display
                    format_dict = {
                        'MPG': '{:.1f}',
                        'Availability': '{:.1f}%',
                        'Games_Est': '{:.1f}'
                    }
                    
                    if 'IPI' in display_df.columns:
                        format_dict['IPI'] = '{:.1f}'
                    if 'IPI_3MA' in display_df.columns:
                        format_dict['IPI_3MA'] = '{:.1f}'
                    
                    st.dataframe(
                        display_df.style.format(format_dict),
                        use_container_width=True
                    )
                    
                    # Timeline insights
                    if len(ipi_timeline) > 1:
                        # Use moving average if available, otherwise use raw IPI
                        ipi_col = 'IPI_3MA' if 'IPI_3MA' in ipi_timeline.columns else 'IPI'
                        
                        best_period = ipi_timeline.loc[ipi_timeline[ipi_col].idxmin()]
                        worst_period = ipi_timeline.loc[ipi_timeline[ipi_col].idxmax()]
                        
                        first_value = ipi_timeline[ipi_col].iloc[0]
                        last_value = ipi_timeline[ipi_col].iloc[-1]
                        trend = "improving" if last_value < first_value else "declining"
                        
                        st.markdown("#### 🔍 Timeline Insights (3-Month Moving Average):")
                        st.markdown(f"**Best Month:** {best_period['Period']} (IPI: {best_period[ipi_col]:.1f})")
                        st.markdown(f"**Worst Month:** {worst_period['Period']} (IPI: {worst_period[ipi_col]:.1f})")
                        st.markdown(f"**Career Trend:** {trend.title()} injury risk over time")
                        
                        # Calculate additional metrics
                        avg_ipi = ipi_timeline[ipi_col].mean()
                        ipi_volatility = ipi_timeline[ipi_col].std()
                        healthy_months = (ipi_timeline[ipi_col] < 50).sum()
                        
                        col_a, col_b, col_c = st.columns(3)
                        with col_a:
                            st.metric("📊 Career Avg IPI (MA)", f"{avg_ipi:.1f}", 
                                     help="Average of 3-month moving average")
                        with col_b:
                            st.metric("📈 IPI Volatility", f"{ipi_volatility:.1f}", 
                                     help="Standard deviation - higher = more inconsistent")
                        with col_c:
                            st.metric("✅ Healthy Months", f"{healthy_months}/{len(ipi_timeline)}",
                                     help="Months with moving average IPI < 50")
                        
                        st.info("💡 **Note**: The chart shows monthly IPI data points (light pink dots) and the 3-month moving average trend line (bold red) for smoother visualization. Each point represents one month of data.")
            else:
                st.info("No season-by-season data available for this player")
            
            st.markdown("---")
            
            col1, col2 = st.columns(2)
            
            with col1:
                st.markdown("### 📊 Windowed Analysis (2017-2020)")
                if selected_player in windowed_ipi['Player'].values:
                    player_data = windowed_ipi[windowed_ipi['Player'] == selected_player].iloc[0]
                    
                    # Main metrics
                    st.metric("🏥 Injury Prone Index", f"{player_data['IPI']:.1f}", 
                             help="0-100 scale: Lower = More Durable, Higher = More Injury Prone")
                    
                    col1a, col1b = st.columns(2)
                    with col1a:
                        st.metric("⏰ Minutes/Game", f"{player_data['MPG']:.1f}")
                        st.metric("📅 Injury Events", f"{int(player_data['Events_i'])}")
                    with col1b:
                        percentile = get_ipi_percentile(player_data['IPI'], windowed_ipi)
                        st.metric("📈 Risk Percentile", f"{percentile:.1f}%", 
                                 help="What % of players have lower injury risk")
                        st.metric("🗓️ Days Missed", f"{int(player_data['DaysMiss_i'])}")
                    
                    # Risk level indicator
                    if player_data['IPI'] < 30:
                        st.success("🟢 **Very Durable** - Low injury risk")
                    elif player_data['IPI'] < 50:
                        st.info("🔵 **Durable** - Below average injury risk")
                    elif player_data['IPI'] < 70:
                        st.warning("🟡 **Average Risk** - Moderate injury concerns")
                    elif player_data['IPI'] < 85:
                        st.warning("🟠 **High Risk** - Significant injury concerns")
                    else:
                        st.error("🔴 **Very High Risk** - Major injury concerns")
                    
                    # Find comparable players
                    st.markdown("### 👥 Similar Players (Windowed)")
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
                st.markdown("### 📊 Career Analysis")
                if selected_player in career_ipi['Player'].values:
                    player_data = career_ipi[career_ipi['Player'] == selected_player].iloc[0]
                    
                    # Main metrics
                    st.metric("🏥 Injury Prone Index", f"{player_data['IPI']:.1f}",
                             help="0-100 scale: Lower = More Durable, Higher = More Injury Prone")
                    
                    col2a, col2b = st.columns(2)
                    with col2a:
                        st.metric("⏰ Minutes/Game", f"{player_data['MPG']:.1f}")
                        st.metric("📅 Injury Events", f"{int(player_data['Events_i'])}")
                    with col2b:
                        percentile = get_ipi_percentile(player_data['IPI'], career_ipi)
                        st.metric("📈 Risk Percentile", f"{percentile:.1f}%",
                                 help="What % of players have lower injury risk")
                        st.metric("🗓️ Days Missed", f"{int(player_data['DaysMiss_i'])}")
                    
                    # Risk level indicator
                    if player_data['IPI'] < 30:
                        st.success("🟢 **Very Durable** - Low injury risk")
                    elif player_data['IPI'] < 50:
                        st.info("🔵 **Durable** - Below average injury risk")
                    elif player_data['IPI'] < 70:
                        st.warning("🟡 **Average Risk** - Moderate injury concerns")
                    elif player_data['IPI'] < 85:
                        st.warning("🟠 **High Risk** - Significant injury concerns")
                    else:
                        st.error("🔴 **Very High Risk** - Major injury concerns")
                    
                    # Find comparable players
                    st.markdown("### 👥 Similar Players (Career)")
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
            
            # Add bar chart under the injury profile
            st.markdown("---")
            st.markdown("### 📊 Injury Metrics Comparison")
            
            # Collect data for bar chart
            chart_data = []
            
            if selected_player in windowed_ipi['Player'].values:
                windowed_data = windowed_ipi[windowed_ipi['Player'] == selected_player].iloc[0]
                chart_data.append({
                    'Metric': 'IPI',
                    'Windowed (2017-2020)': windowed_data['IPI'],
                    'Category': 'IPI Score'
                })
                chart_data.append({
                    'Metric': 'Injury Events',
                    'Windowed (2017-2020)': windowed_data['Events_i'],
                    'Category': 'Events'
                })
                chart_data.append({
                    'Metric': 'Days Missed',
                    'Windowed (2017-2020)': windowed_data['DaysMiss_i'],
                    'Category': 'Days'
                })
                chart_data.append({
                    'Metric': 'MPG',
                    'Windowed (2017-2020)': windowed_data['MPG'],
                    'Category': 'Minutes'
                })
            
            if selected_player in career_ipi['Player'].values:
                career_data = career_ipi[career_ipi['Player'] == selected_player].iloc[0]
                if chart_data:
                    chart_data[0]['Career'] = career_data['IPI']
                    chart_data[1]['Career'] = career_data['Events_i']
                    chart_data[2]['Career'] = career_data['DaysMiss_i']
                    chart_data[3]['Career'] = career_data['MPG']
                else:
                    chart_data.append({
                        'Metric': 'IPI',
                        'Career': career_data['IPI'],
                        'Category': 'IPI Score'
                    })
                    chart_data.append({
                        'Metric': 'Injury Events',
                        'Career': career_data['Events_i'],
                        'Category': 'Events'
                    })
                    chart_data.append({
                        'Metric': 'Days Missed',
                        'Career': career_data['DaysMiss_i'],
                        'Category': 'Days'
                    })
                    chart_data.append({
                        'Metric': 'MPG',
                        'Career': career_data['MPG'],
                        'Category': 'Minutes'
                    })
            
            if chart_data:
                chart_df = pd.DataFrame(chart_data)
                
                # Split metrics into two groups
                rates_metrics = ['IPI', 'MPG']
                totals_metrics = ['Injury Events', 'Days Missed']
                
                rates_df = chart_df[chart_df['Metric'].isin(rates_metrics)].copy()
                totals_df = chart_df[chart_df['Metric'].isin(totals_metrics)].copy()
                
                # Chart A: Rates and per game (IPI, MPG)
                if not rates_df.empty:
                    fig_rates = go.Figure()
                    
                    if 'Windowed (2017-2020)' in rates_df.columns:
                        fig_rates.add_trace(go.Bar(
                            name='Windowed (2017-2020)',
                            x=rates_df['Metric'],
                            y=rates_df['Windowed (2017-2020)'],
                            marker_color='#4ECDC4',
                            text=rates_df['Windowed (2017-2020)'].apply(lambda x: f'{x:.1f}' if pd.notna(x) else ''),
                            textposition='outside'
                        ))
                    
                    if 'Career' in rates_df.columns:
                        fig_rates.add_trace(go.Bar(
                            name='Career',
                            x=rates_df['Metric'],
                            y=rates_df['Career'],
                            marker_color='#FF6B6B',
                            text=rates_df['Career'].apply(lambda x: f'{x:.1f}' if pd.notna(x) else ''),
                            textposition='outside'
                        ))
                    
                    fig_rates.update_layout(
                        title=f"{selected_player} - Rates and Per Game",
                        xaxis_title="Metric",
                        yaxis_title="Value",
                        barmode='group',
                        height=400,
                        plot_bgcolor='#000000',
                        paper_bgcolor='#000000',
                        font=dict(color='#ffffff'),
                        xaxis=dict(gridcolor='#333333'),
                        yaxis=dict(
                            gridcolor='#333333',
                            tickformat='.1f'
                        ),
                        legend=dict(
                            yanchor="top",
                            y=0.99,
                            xanchor="left",
                            x=0.01
                        )
                    )
                    
                    st.plotly_chart(fig_rates, use_container_width=True)
                
                # Chart B: Totals (Injury Events, Days Missed)
                if not totals_df.empty:
                    fig_totals = go.Figure()
                    
                    if 'Windowed (2017-2020)' in totals_df.columns:
                        fig_totals.add_trace(go.Bar(
                            name='Windowed (2017-2020)',
                            x=totals_df['Metric'],
                            y=totals_df['Windowed (2017-2020)'],
                            marker_color='#4ECDC4',
                            text=totals_df['Windowed (2017-2020)'].apply(lambda x: f'{int(x)}' if pd.notna(x) else ''),
                            textposition='outside'
                        ))
                    
                    if 'Career' in totals_df.columns:
                        fig_totals.add_trace(go.Bar(
                            name='Career',
                            x=totals_df['Metric'],
                            y=totals_df['Career'],
                            marker_color='#FF6B6B',
                            text=totals_df['Career'].apply(lambda x: f'{int(x)}' if pd.notna(x) else ''),
                            textposition='outside'
                        ))
                    
                    fig_totals.update_layout(
                        title=f"{selected_player} - Totals",
                        xaxis_title="Metric",
                        yaxis_title="Value",
                        barmode='group',
                        height=400,
                        plot_bgcolor='#000000',
                        paper_bgcolor='#000000',
                        font=dict(color='#ffffff'),
                        xaxis=dict(gridcolor='#333333'),
                        yaxis=dict(
                            gridcolor='#333333',
                            tickformat='d'
                        ),
                        legend=dict(
                            yanchor="top",
                            y=0.99,
                            xanchor="left",
                            x=0.01
                        )
                    )
                    
                    st.plotly_chart(fig_totals, use_container_width=True)
            else:
                st.info("No data available for bar chart")
    else:
        st.error("Injury data not available. Please ensure IPI result files are in the directory.")

with analysis_tab2:
    if not windowed_ipi.empty:
        st.subheader("📊 Injury Risk Distribution")
        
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
            st.metric("🟢 Very Durable", low_risk, f"{low_risk/len(windowed_ipi)*100:.1f}%")
        with col2:
            med_low_risk = ((windowed_ipi['IPI'] >= 30) & (windowed_ipi['IPI'] < 50)).sum()
            st.metric("🔵 Durable", med_low_risk, f"{med_low_risk/len(windowed_ipi)*100:.1f}%")
        with col3:
            med_risk = ((windowed_ipi['IPI'] >= 50) & (windowed_ipi['IPI'] < 70)).sum()
            st.metric("🟡 Average Risk", med_risk, f"{med_risk/len(windowed_ipi)*100:.1f}%")
        with col4:
            high_risk = (windowed_ipi['IPI'] >= 70).sum()
            st.metric("🔴 High Risk", high_risk, f"{high_risk/len(windowed_ipi)*100:.1f}%")

st.markdown("---")

# Main content area
if not selected_players:
    # Show instructions when no players selected
    st.info("👈 Select players from the sidebar to build your team!")
    
    # Show available players table
    st.subheader("📊 Available Players")
    st.dataframe(
        df.style.format({'2025-26': '${:,.0f}', 'PTS': '{:.1f}'}),
        use_container_width=True,
        height=400
    )
else:
    # Get selected team data
    team_df = df[df['Player'].isin(selected_players)]
    
    # Calculate team statistics
    total_salary = team_df['2025-26'].sum()
    cap_space = SALARY_CAP - total_salary
    avg_ppg = team_df['PTS'].mean()
    total_ppg = team_df['PTS'].sum()
    
    # Check if over cap
    over_cap = total_salary > SALARY_CAP
    
    # Display metrics in columns
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric(
            "💰 Total Salary",
            f"${total_salary:,.1f}",
        )
    
    with col2:
        st.metric(
            "📊 Avg PPG",
            f"{avg_ppg:.2f}",
        )
    
    with col3:
        st.metric(
            "🔥 Total PPG",
            f"{total_ppg:.2f}",
        )
    
    with col4:
        st.metric(
            "👥 Players",
            f"{len(selected_players)}/{TEAM_SIZE}",
            delta=f"{TEAM_SIZE - len(selected_players)} spots left" if len(selected_players) < TEAM_SIZE else "Team Full!"
        )
    
    # Salary cap status
    st.markdown("---")
    if over_cap:
        st.error(f"⚠️ **OVER THE SALARY CAP!** You need to cut ${abs(cap_space):,.0f}")
    else:
        st.success(f"✅ **Under the cap!** You have ${cap_space:,.0f} remaining")
    
    # Show warning if team not full
    if len(selected_players) < TEAM_SIZE:
        st.warning(f"⚡ You still need {TEAM_SIZE - len(selected_players)} more player(s) to complete your roster")
    
    st.markdown("---")
    
    # Create visualizations in tabs
    tab1, tab2, tab3, tab4 = st.tabs(["📊 Team Stats", "💵 Salary Breakdown", "📋 Roster Details", "🏥 Team Injury Risk"])
    
    with tab1:
        # Points Per Game Chart
        fig_ppg = px.bar(
            team_df,
            x='Player',
            y='PTS',
            color='PTS',
            title="🏀 Your Team's Scoring Power (Points Per Game)",
            labels={'PTS': 'Points Per Game'},
            color_continuous_scale='Reds'
        )
        fig_ppg.update_layout(
            showlegend=False, 
            height=400,
            plot_bgcolor='#000000',
            paper_bgcolor='#000000',
            font=dict(color='#ffffff'),
            xaxis=dict(gridcolor='#333333'),
            yaxis=dict(gridcolor='#333333')
        )
        st.plotly_chart(fig_ppg, use_container_width=True)
        
        # Position breakdown
        position_counts = team_df['Pos'].value_counts()
        fig_position = px.pie(
            values=position_counts.values,
            names=position_counts.index,
            title="👥 Team Position Distribution",
            color_discrete_sequence=px.colors.sequential.RdBu
        )
        fig_position.update_layout(
            plot_bgcolor='#000000',
            paper_bgcolor='#000000',
            font=dict(color='#ffffff')
        )
        st.plotly_chart(fig_position, use_container_width=True)
    
    with tab2:
        # Salary Distribution Chart
        fig_salary = px.bar(
            team_df,
            x='Player',
            y='2025-26',
            title="💰 Team Salary Distribution",
            labels={'2025-26': 'Salary ($)'},
          
        )
        fig_salary.update_layout(
            showlegend=False, 
            height=400,
            plot_bgcolor='#000000',
            paper_bgcolor='#000000',
            font=dict(color='#ffffff'),
            xaxis=dict(gridcolor='#333333'),
            yaxis=dict(gridcolor='#333333')
        )
        st.plotly_chart(fig_salary, use_container_width=True)
        
        # Salary cap gauge
        fig_gauge = go.Figure(go.Indicator(
            mode="gauge+number+delta",
            value=total_salary,
            domain={'x': [0, 1], 'y': [0, 1]},
            title={'text': "Salary Cap Usage"},
            delta={'reference': SALARY_CAP},
            gauge={
                'axis': {'range': [None, SALARY_CAP * 1.2]},
                'bar': {'color': "darkred" if over_cap else "darkgreen"},
                'steps': [
                    {'range': [0, SALARY_CAP], 'color': "lightgray"},
                ],
                'threshold': {
                    'line': {'color': "red", 'width': 4},
                    'thickness': 0.75,
                    'value': SALARY_CAP
                }
            }
        ))
        fig_gauge.update_layout(
            plot_bgcolor='#000000',
            paper_bgcolor='#000000',
            font=dict(color='#ffffff')
        )
        st.plotly_chart(fig_gauge, use_container_width=True)
    
    with tab3:
        # Detailed roster table
        st.subheader("Your Complete Roster")
        roster_display = team_df.copy()
        roster_display['2025-26'] = roster_display['2025-26'].apply(lambda x: f"${x:,.0f}")
        roster_display['PTS'] = roster_display['PTS'].apply(lambda x: f"{x:.1f}")
        st.dataframe(
            roster_display,
            use_container_width=True,
            hide_index=True
        )
        
        # Add some team insights
        st.markdown("### 🎯 Team Insights")
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown(f"**Highest Paid Player:** {team_df.loc[team_df['2025-26'].idxmax(), 'Player']}")
            st.markdown(f"**Top Scorer:** {team_df.loc[team_df['PTS'].idxmax(), 'Player']}")
        
        with col2:
            st.markdown(f"**Bargain Player:** {team_df.loc[team_df['2025-26'].idxmin(), 'Player']}")
            st.markdown(f"**Value Rating:** {'⭐' * min(5, int(total_ppg / 20))}")
    
    with tab4:
        # Team injury risk analysis
        st.subheader("🏥 Your Team's Injury Risk Profile")
        
        if not windowed_ipi.empty:
            # Get injury data for selected players
            team_injury_data = []
            for player in selected_players:
                if player in windowed_ipi['Player'].values:
                    player_data = windowed_ipi[windowed_ipi['Player'] == player].iloc[0]
                    team_injury_data.append({
                        'Player': player,
                        'IPI': player_data['IPI'],
                        'Risk_Level': 'Very Durable' if player_data['IPI'] < 30 else
                                    'Durable' if player_data['IPI'] < 50 else
                                    'Average Risk' if player_data['IPI'] < 70 else
                                    'High Risk',
                        'Events': player_data['Events_i'],
                        'Days_Missed': player_data['DaysMiss_i'],
                        'MPG': player_data['MPG']
                    })
            
            if team_injury_data:
                team_injury_df = pd.DataFrame(team_injury_data)
                
                # Team injury metrics
                avg_team_ipi = team_injury_df['IPI'].mean()
                high_risk_players = (team_injury_df['IPI'] >= 70).sum()
                
                col1, col2, col3, col4 = st.columns(4)
                with col1:
                    st.metric("📊 Team Avg IPI", f"{avg_team_ipi:.1f}")
                with col2:
                    league_avg = windowed_ipi['IPI'].mean()
                    delta = avg_team_ipi - league_avg
                    st.metric("📈 vs League Avg", f"{delta:+.1f}", 
                             help=f"League average: {league_avg:.1f}")
                with col3:
                    st.metric("⚠️ High Risk Players", high_risk_players)
                with col4:
                    total_days_missed = team_injury_df['Days_Missed'].sum()
                    st.metric("🗓️ Total Days Missed", f"{int(total_days_missed)}")
                
                # Team risk level
                if avg_team_ipi < 40:
                    st.success("🟢 **Very Durable Team** - Excellent injury profile!")
                elif avg_team_ipi < 55:
                    st.info("🔵 **Durable Team** - Good injury profile")
                elif avg_team_ipi < 65:
                    st.warning("🟡 **Average Risk Team** - Monitor injury concerns")
                else:
                    st.error("🔴 **High Risk Team** - Significant injury concerns")
                
                # Individual player risk visualization
                fig_team_ipi = px.bar(
                    team_injury_df,
                    x='Player',
                    y='IPI',
                    color='IPI',
                    title="🏥 Individual Player Injury Risk Scores",
                    labels={'IPI': 'Injury Prone Index'},
                    color_continuous_scale='RdYlGn_r'
                )
                fig_team_ipi.add_hline(y=windowed_ipi['IPI'].mean(), line_dash="dash",
                                      annotation_text=f"League Avg: {windowed_ipi['IPI'].mean():.1f}")
                fig_team_ipi.update_layout(
                    plot_bgcolor='#000000',
                    paper_bgcolor='#000000',
                    font=dict(color='#ffffff'),
                    xaxis=dict(gridcolor='#333333'),
                    yaxis=dict(gridcolor='#333333')
                )
                st.plotly_chart(fig_team_ipi, use_container_width=True)
                
                # Detailed team injury table
                st.subheader("📋 Team Injury Risk Breakdown")
                display_df = team_injury_df.copy()
                display_df['IPI'] = display_df['IPI'].apply(lambda x: f"{x:.1f}")
                display_df['Events'] = display_df['Events'].apply(lambda x: f"{int(x)}")
                display_df['Days_Missed'] = display_df['Days_Missed'].apply(lambda x: f"{int(x)}")
                display_df['MPG'] = display_df['MPG'].apply(lambda x: f"{x:.1f}")
                
                st.dataframe(
                    display_df,
                    use_container_width=True,
                    hide_index=True
                )
                
                # Risk recommendations
                st.markdown("### 💡 Injury Risk Recommendations")
                if high_risk_players > 2:
                    st.warning("⚠️ Consider diversifying your roster with more durable players")
                elif high_risk_players == 0:
                    st.success("✅ Excellent! Your team has no high-risk players")
                
                if avg_team_ipi > 65:
                    st.warning("💊 Consider having strong medical staff and load management strategies")
                
            else:
                st.info("No injury data available for selected players")
        else:
            st.error("Injury data not loaded")

# Footer
st.markdown("---")
st.markdown("""
### 💡 Features Available:
✅ **Salary Cap Management** - Stay within budget constraints  
✅ **Advanced Injury Analysis** - Search players and analyze injury risk  
✅ **Player Comparisons** - Find similar players based on injury profiles  
✅ **Risk Percentiles** - See how players rank against the league  
✅ **Team Injury Assessment** - Evaluate your team's overall injury risk  

### 🔮 Future Enhancements:
**Step 1:** Add position requirements (2 guards, 2 forwards, 1 center)  
**Step 2:** Compare your team to real NBA teams  
**Step 3:** Add player chemistry bonuses and advanced stats!  
**Step 4:** Injury prediction models for upcoming seasons
""")

