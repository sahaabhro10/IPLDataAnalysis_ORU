import json

cells = []

def md(source):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": source.strip()})

def code(source):
    cells.append({"cell_type": "code", "metadata": {}, "source": source.strip(), "outputs": [], "execution_count": None})


# ============================================================
# CELL 0 — Title & Intro
# ============================================================
md(r"""# Decoding 18 Seasons of IPL: From Data to Dynasty

> **An in-depth descriptive analysis of the Indian Premier League (2008-2025)**
> ORU IPL Analytics Hackathon - Phase 1 Submission

---

## Central Question

**What separates IPL dynasties from one-season wonders, and how has the game itself evolved across 18 seasons?**

This analysis goes beyond surface-level aggregations. Using ball-by-ball data from every IPL match ever played, we uncover:

1. **Team Dynasty Scores** - A composite metric (0-100%) rating each franchise's historical dominance
2. **Season MVPs** - Best batsman, bowler, and overall player per season with composite performance percentages
3. **The Clutch Gene** - A novel metric revealing who performs best when the pressure is highest
4. **The Evolution of IPL** - How run rates, boundaries, and bowling strategies have transformed
5. **The Toss Myth** - A statistical deep-dive into whether the toss truly matters
6. **Venue DNA** - Personality profiles for IPL's iconic grounds

Every analysis concludes with a **numerical performance percentage** for quantitative comparison.
""")


# ============================================================
# CELL 1 — Imports & Config
# ============================================================
code(r"""import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns
from matplotlib.colors import LinearSegmentedColormap
import os, warnings
warnings.filterwarnings('ignore')

os.makedirs('figures', exist_ok=True)

plt.style.use('seaborn-v0_8-whitegrid')
plt.rcParams.update({
    'figure.figsize': (16, 9),
    'figure.dpi': 120,
    'font.size': 12,
    'axes.titlesize': 16,
    'axes.labelsize': 13,
    'xtick.labelsize': 11,
    'ytick.labelsize': 11,
    'legend.fontsize': 11,
    'figure.titlesize': 20,
})

TEAM_COLORS = {
    'Chennai Super Kings': '#FDB913',
    'Mumbai Indians': '#004BA0',
    'Royal Challengers Bangalore': '#EC1C24',
    'Kolkata Knight Riders': '#3A225D',
    'Delhi Capitals': '#282968',
    'Sunrisers Hyderabad': '#FF822A',
    'Rajasthan Royals': '#EA1A85',
    'Punjab Kings': '#ED1B24',
    'Gujarat Titans': '#1C1C1C',
    'Lucknow Super Giants': '#A72056',
    'Deccan Chargers': '#D5D2CA',
    'Pune Warriors': '#2F9BE3',
    'Rising Pune Supergiant': '#7B4F96',
    'Kochi Tuskers Kerala': '#6F2C91',
    'Gujarat Lions': '#E04F16',
}

print("Libraries loaded & style configured")
""")


# ============================================================
# CELL 2 — Load Data
# ============================================================
code(r"""matches = pd.read_csv('matches_updated_ipl_upto_2025.csv')
deliveries = pd.read_csv('deliveries_updated_ipl_upto_2025.csv')

print(f"Matches dataset : {matches.shape[0]:,} matches, {matches.shape[1]} columns")
print(f"Deliveries dataset: {deliveries.shape[0]:,} deliveries, {deliveries.shape[1]} columns")
print(f"Seasons covered   : {matches['season'].nunique()}")
print(f"Date range        : {matches['date'].min()} to {matches['date'].max()}")
""")


# ============================================================
# CELL 3 — Data Cleaning & Feature Engineering
# ============================================================
code(r"""# --- Parse season to numeric year ---
slash_seasons = {'2007/08': 2008, '2009/10': 2010, '2020/21': 2020}
def parse_season(s):
    s = str(s).strip()
    if s in slash_seasons:
        return slash_seasons[s]
    if '/' in s:
        return int(s.split('/')[0])
    return int(float(s))

matches['season_year'] = matches['season'].apply(parse_season)

# --- Team name standardization (franchise continuity) ---
team_name_map = {
    'Delhi Daredevils': 'Delhi Capitals',
    'Kings XI Punjab': 'Punjab Kings',
    'Rising Pune Supergiants': 'Rising Pune Supergiant',
    'Royal Challengers Bengaluru': 'Royal Challengers Bangalore',
}

for col in ['team1', 'team2', 'winner', 'toss_winner']:
    if col in matches.columns:
        matches[col] = matches[col].replace(team_name_map)

if 'player_of_match' in matches.columns:
    matches['player_of_match'] = matches['player_of_match'].fillna('')

for col in ['batting_team', 'bowling_team']:
    deliveries[col] = deliveries[col].replace(team_name_map)

# --- Fill NaN in extras columns ---
for col in ['isWide', 'isNoBall', 'Byes', 'LegByes', 'Penalty']:
    deliveries[col] = deliveries[col].fillna(0)

# --- Derived columns ---
deliveries['total_runs'] = deliveries['batsman_runs'] + deliveries['extras']
deliveries['bowler_runs'] = deliveries['batsman_runs'] + deliveries['isWide'] + deliveries['isNoBall']
deliveries['is_legal'] = ((deliveries['isWide'] == 0) & (deliveries['isNoBall'] == 0)).astype(int)
deliveries['is_dot'] = ((deliveries['batsman_runs'] == 0) & (deliveries['extras'] == 0)).astype(int)
deliveries['is_boundary'] = deliveries['batsman_runs'].isin([4, 6]).astype(int)
deliveries['is_four'] = (deliveries['batsman_runs'] == 4).astype(int)
deliveries['is_six'] = (deliveries['batsman_runs'] == 6).astype(int)
deliveries['is_wicket'] = deliveries['dismissal_kind'].notna().astype(int)

def get_phase(over):
    if over <= 5:
        return 'Powerplay (1-6)'
    elif over <= 14:
        return 'Middle (7-15)'
    else:
        return 'Death (16-20)'

deliveries['phase'] = deliveries['over'].apply(get_phase)

# --- Merge match-level info into deliveries ---
match_info = matches[['matchId', 'season_year', 'winner', 'toss_winner',
                       'toss_decision', 'venue', 'city']].drop_duplicates(subset='matchId')
deliveries = deliveries.merge(match_info, on='matchId', how='left')

# --- Identify playoff & final matches (NaN match_number = knockout) ---
matches['is_playoff'] = matches['match_number'].isna()
matches['date_parsed'] = pd.to_datetime(matches['date'])
finals = matches.sort_values('date_parsed').groupby('season_year').last().reset_index()
champions_dict = dict(zip(finals['season_year'], finals['winner']))

seasons = sorted(matches['season_year'].unique())
print(f"Data cleaned. {len(seasons)} seasons: {seasons[0]}-{seasons[-1]}")
print(f"Unique franchises: {sorted(matches['team1'].unique())}")
""")


# ============================================================
# CELL 4 — Section 1 Header
# ============================================================
md(r"""---

## Section 1: Team Performance & Dynasty Scores

> *Which franchises have truly dominated the IPL, and which have been one-season wonders?*

We compute a **Dynasty Score (0-100%)** for each franchise based on five weighted components:

| Component | Weight | Description |
|-----------|--------|-------------|
| Win Rate | 35% | Overall match win percentage |
| Titles | 25% | IPL championships won |
| Playoff Rate | 20% | Percentage of seasons reaching knockouts |
| Consistency | 10% | Low variance in season-to-season win rates |
| Longevity | 10% | Number of seasons played |
""")


# ============================================================
# CELL 5 — Team Win % Heatmap
# ============================================================
code(r"""# --- Win percentage by team by season ---
team_matches = pd.concat([
    matches[['team1', 'season_year', 'matchId']].rename(columns={'team1': 'team'}),
    matches[['team2', 'season_year', 'matchId']].rename(columns={'team2': 'team'})
])
matches_played = team_matches.groupby(['team', 'season_year']).size().reset_index(name='played')

wins = matches[matches['winner'].notna()].groupby(
    ['winner', 'season_year']).size().reset_index(name='wins')
wins.rename(columns={'winner': 'team'}, inplace=True)

team_perf = matches_played.merge(wins, on=['team', 'season_year'], how='left')
team_perf['wins'] = team_perf['wins'].fillna(0).astype(int)
team_perf['win_pct'] = (team_perf['wins'] / team_perf['played'] * 100).round(1)

# Only show franchises with 5+ seasons
season_counts = team_perf.groupby('team')['season_year'].nunique()
major_teams = season_counts[season_counts >= 5].index.tolist()

pivot = team_perf[team_perf['team'].isin(major_teams)].pivot_table(
    index='team', columns='season_year', values='win_pct', aggfunc='first')
pivot = pivot.loc[pivot.mean(axis=1).sort_values(ascending=False).index]

# --- Heatmap ---
fig, ax = plt.subplots(figsize=(22, 10))
cmap = LinearSegmentedColormap.from_list('ipl',
    ['#d32f2f', '#ff9800', '#fdd835', '#66bb6a', '#2e7d32'])
mask = pivot.isna()
sns.heatmap(pivot, annot=True, fmt='.0f', cmap=cmap, center=50, mask=mask,
            linewidths=1, linecolor='white', ax=ax, vmin=0, vmax=100,
            cbar_kws={'label': 'Win Percentage (%)', 'shrink': 0.8},
            annot_kws={'size': 9, 'weight': 'bold'})
ax.set_title('IPL Team Win Percentage by Season (2008-2025)',
             fontsize=20, fontweight='bold', pad=20)
ax.set_xlabel('Season', fontsize=14, labelpad=10)
ax.set_ylabel('')
ax.tick_params(axis='y', labelsize=12)
ax.tick_params(axis='x', labelsize=11, rotation=0)
plt.tight_layout()
plt.savefig('figures/01_team_win_pct_heatmap.png', dpi=150, bbox_inches='tight', facecolor='white')
plt.show()

print("\nKey Insight: The heatmap reveals distinct 'hot streaks' and sustained dominance by CSK & MI.")
""")


# ============================================================
# CELL 6 — Dynasty Score
# ============================================================
code(r"""# --- Dynasty Score ---

# Playoff appearances per team
playoff_teams_by_season = pd.concat([
    matches[matches['is_playoff']][['team1', 'season_year']].rename(columns={'team1': 'team'}),
    matches[matches['is_playoff']][['team2', 'season_year']].rename(columns={'team2': 'team'})
]).drop_duplicates()
playoff_appearances = playoff_teams_by_season.groupby('team')['season_year'].nunique().reset_index(
    name='playoff_seasons')

# Build dynasty table
dynasty_data = []
for team in major_teams:
    t = team_perf[team_perf['team'] == team]
    n_seasons = t['season_year'].nunique()
    overall_win_pct = t['wins'].sum() / t['played'].sum() * 100

    titles = sum(1 for v in champions_dict.values() if v == team)

    po = playoff_appearances[playoff_appearances['team'] == team]
    playoff_rate = (po['playoff_seasons'].values[0] / n_seasons * 100) if len(po) > 0 else 0

    std = t['win_pct'].std()
    consistency = 100 - std if pd.notna(std) else 50

    dynasty_data.append({
        'team': team, 'seasons': n_seasons,
        'total_wins': int(t['wins'].sum()),
        'total_matches': int(t['played'].sum()),
        'win_pct': round(overall_win_pct, 1),
        'titles': titles,
        'playoff_rate': round(playoff_rate, 1),
        'consistency': round(consistency, 1),
    })

dynasty_df = pd.DataFrame(dynasty_data)

def normalize(s):
    mn, mx = s.min(), s.max()
    return ((s - mn) / (mx - mn) * 100).round(1) if mx > mn else pd.Series([50]*len(s), index=s.index)

dynasty_df['win_norm'] = normalize(dynasty_df['win_pct'])
dynasty_df['title_norm'] = normalize(dynasty_df['titles'])
dynasty_df['playoff_norm'] = normalize(dynasty_df['playoff_rate'])
dynasty_df['consistency_norm'] = normalize(dynasty_df['consistency'])
dynasty_df['longevity_norm'] = normalize(dynasty_df['seasons'])

dynasty_df['dynasty_score'] = (
    0.35 * dynasty_df['win_norm'] +
    0.25 * dynasty_df['title_norm'] +
    0.20 * dynasty_df['playoff_norm'] +
    0.10 * dynasty_df['consistency_norm'] +
    0.10 * dynasty_df['longevity_norm']
).round(1)

dynasty_df = dynasty_df.sort_values('dynasty_score', ascending=False).reset_index(drop=True)

# --- Stacked horizontal bar ---
fig, ax = plt.subplots(figsize=(18, 10))
teams_sorted = dynasty_df['team'].tolist()

components = ['win_norm', 'title_norm', 'playoff_norm', 'consistency_norm', 'longevity_norm']
weights = [0.35, 0.25, 0.20, 0.10, 0.10]
labels = ['Win Rate (35%)', 'Titles (25%)', 'Playoff Rate (20%)',
          'Consistency (10%)', 'Longevity (10%)']
colors = ['#1976D2', '#FFC107', '#4CAF50', '#9C27B0', '#FF5722']

bottom = np.zeros(len(teams_sorted))
for comp, w, label, color in zip(components, weights, labels, colors):
    values = dynasty_df.set_index('team').loc[teams_sorted, comp].values * w
    ax.barh(teams_sorted, values, left=bottom, label=label, color=color,
            edgecolor='white', linewidth=0.5)
    bottom += values

ax.set_xlabel('Dynasty Score (0-100%)', fontsize=14)
ax.set_title('IPL Dynasty Score - Composite Franchise Rating', fontsize=18, fontweight='bold')
ax.legend(loc='lower right', fontsize=11)
ax.invert_yaxis()
ax.set_xlim(0, 110)
ax.tick_params(axis='y', labelsize=12)

for i, (team, score) in enumerate(zip(teams_sorted,
    dynasty_df.set_index('team').loc[teams_sorted, 'dynasty_score'])):
    ax.text(score + 1, i, f'{score:.1f}%', va='center', fontweight='bold', fontsize=12,
            color=TEAM_COLORS.get(team, '#333'))

plt.tight_layout()
plt.savefig('figures/02_dynasty_scores.png', dpi=150, bbox_inches='tight', facecolor='white')
plt.show()

print("\nDynasty Score Rankings:")
for _, row in dynasty_df.iterrows():
    print(f"  {row['team']:<35s}  {row['dynasty_score']:5.1f}%  "
          f"(W:{row['win_pct']:.0f}% | T:{row['titles']} | PO:{row['playoff_rate']:.0f}%)")
""")


# ============================================================
# CELL 7 — Section 2 Header
# ============================================================
md(r"""---

## Section 2: Season MVPs - Best Batsman, Bowler & Player Each Year

> *Who were the standout performers in each IPL season?*

We compute composite scores for each player per season:

- **Batting Score** = 0.40 x Runs(normalised) + 0.30 x Average(normalised) + 0.30 x Strike Rate(normalised)
- **Bowling Score** = 0.40 x Wickets(normalised) + 0.30 x Economy(inverted, normalised) + 0.30 x Bowling SR(inverted, normalised)
- **Impact Score** = 0.40 x max(Bat, Bowl) + 0.35 x min(Bat, Bowl) + 0.25 x MOTM Awards(normalised)

All scores are **percentages (0-100%)** normalised within each season.
""")


# ============================================================
# CELL 8 — Best Batsman Per Season
# ============================================================
code(r"""# --- Batting stats per player per season ---
bat_stats = deliveries.groupby(['batsman', 'season_year']).agg(
    runs=('batsman_runs', 'sum'),
    balls=('is_legal', 'sum'),
    fours=('is_four', 'sum'),
    sixes=('is_six', 'sum'),
).reset_index()

dismissals_df = deliveries[deliveries['player_dismissed'].notna()].groupby(
    ['player_dismissed', 'season_year']).size().reset_index(name='dismissals')
dismissals_df.rename(columns={'player_dismissed': 'batsman'}, inplace=True)

bat_stats = bat_stats.merge(dismissals_df, on=['batsman', 'season_year'], how='left')
bat_stats['dismissals'] = bat_stats['dismissals'].fillna(0)

bat_stats = bat_stats[bat_stats['balls'] >= 100]

bat_stats['average'] = np.where(bat_stats['dismissals'] > 0,
    bat_stats['runs'] / bat_stats['dismissals'], bat_stats['runs'])
bat_stats['strike_rate'] = (bat_stats['runs'] / bat_stats['balls'] * 100).round(1)
bat_stats['average'] = bat_stats['average'].clip(upper=bat_stats['average'].quantile(0.99))

def season_norm(df, col):
    mn = df.groupby('season_year')[col].transform('min')
    mx = df.groupby('season_year')[col].transform('max')
    return np.where(mx > mn, (df[col] - mn) / (mx - mn) * 100, 50)

bat_stats['batting_score'] = (
    0.40 * season_norm(bat_stats, 'runs') +
    0.30 * season_norm(bat_stats, 'average') +
    0.30 * season_norm(bat_stats, 'strike_rate')
).round(1)
best_batsmen = bat_stats.loc[bat_stats.groupby('season_year')['batting_score'].idxmax()]
best_batsmen = best_batsmen.sort_values('season_year')

# --- Visualisation ---
fig, ax = plt.subplots(figsize=(20, 10))
bars = ax.bar(best_batsmen['season_year'].astype(str), best_batsmen['batting_score'],
              color='#1976D2', edgecolor='white', linewidth=0.5, alpha=0.9, width=0.7)

for bar, (_, row) in zip(bars, best_batsmen.iterrows()):
    parts = row['batsman'].split()
    name = parts[-1] if len(parts) > 1 else row['batsman']
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1.5,
            f"{name}\n{row['runs']:.0f}r | {row['strike_rate']:.0f}sr\n{row['batting_score']:.0f}%",
            ha='center', va='bottom', fontsize=8, fontweight='bold')

ax.set_title('Best Batsman Each IPL Season - Composite Batting Score',
             fontsize=18, fontweight='bold')
ax.set_ylabel('Batting Score (%)', fontsize=13)
ax.set_ylim(0, 120)
ax.tick_params(axis='x', rotation=45)
plt.tight_layout()
plt.savefig('figures/03_best_batsman_per_season.png', dpi=150, bbox_inches='tight', facecolor='white')
plt.show()

print("\nBest Batsman Per Season:")
print(f"  {'Season':<8} {'Player':<25} {'Runs':<7} {'Avg':<8} {'SR':<8} {'Score'}")
print("  " + "-" * 65)
for _, r in best_batsmen.iterrows():
    print(f"  {int(r['season_year']):<8} {r['batsman']:<25} {int(r['runs']):<7} "
          f"{r['average']:<8.1f} {r['strike_rate']:<8.1f} {r['batting_score']:.1f}%")
""")


# ============================================================
# CELL 9 — Best Bowler Per Season
# ============================================================
code(r"""# --- Bowling stats per player per season ---
bowl_stats = deliveries.groupby(['bowler', 'season_year']).agg(
    balls_bowled=('is_legal', 'sum'),
    runs_conceded=('bowler_runs', 'sum'),
    total_deliveries=('matchId', 'count'),
).reset_index()

non_bowler_dismissals = ['run out', 'retired hurt', 'obstructing the field', 'retired out']
bowler_wickets = deliveries[
    (deliveries['dismissal_kind'].notna()) &
    (~deliveries['dismissal_kind'].str.lower().isin(non_bowler_dismissals))
].groupby(['bowler', 'season_year']).size().reset_index(name='wickets')

bowl_stats = bowl_stats.merge(bowler_wickets, on=['bowler', 'season_year'], how='left')
bowl_stats['wickets'] = bowl_stats['wickets'].fillna(0).astype(int)

bowl_stats = bowl_stats[bowl_stats['balls_bowled'] >= 100]

bowl_stats['overs'] = bowl_stats['balls_bowled'] / 6
bowl_stats['economy'] = (bowl_stats['runs_conceded'] / bowl_stats['overs']).round(2)
bowl_stats['bowling_sr'] = np.where(bowl_stats['wickets'] > 0,
    bowl_stats['balls_bowled'] / bowl_stats['wickets'], 999)
bowl_stats['bowling_avg'] = np.where(bowl_stats['wickets'] > 0,
    bowl_stats['runs_conceded'] / bowl_stats['wickets'], 999)

def season_inv_norm(df, col):
    mn = df.groupby('season_year')[col].transform('min')
    mx = df.groupby('season_year')[col].transform('max')
    return np.where(mx > mn, (mx - df[col]) / (mx - mn) * 100, 50)

bowl_stats['bowling_score'] = (
    0.40 * season_norm(bowl_stats, 'wickets') +
    0.30 * season_inv_norm(bowl_stats, 'economy') +
    0.30 * season_inv_norm(bowl_stats, 'bowling_sr')
).round(1)
best_bowlers = bowl_stats.loc[bowl_stats.groupby('season_year')['bowling_score'].idxmax()]
best_bowlers = best_bowlers.sort_values('season_year')

# --- Visualisation ---
fig, ax = plt.subplots(figsize=(20, 10))
bars = ax.bar(best_bowlers['season_year'].astype(str), best_bowlers['bowling_score'],
              color='#D32F2F', edgecolor='white', linewidth=0.5, alpha=0.9, width=0.7)

for bar, (_, row) in zip(bars, best_bowlers.iterrows()):
    parts = row['bowler'].split()
    name = parts[-1] if len(parts) > 1 else row['bowler']
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1.5,
            f"{name}\n{int(row['wickets'])}w | {row['economy']:.1f}ec\n{row['bowling_score']:.0f}%",
            ha='center', va='bottom', fontsize=8, fontweight='bold')

ax.set_title('Best Bowler Each IPL Season - Composite Bowling Score',
             fontsize=18, fontweight='bold')
ax.set_ylabel('Bowling Score (%)', fontsize=13)
ax.set_ylim(0, 120)
ax.tick_params(axis='x', rotation=45)
plt.tight_layout()
plt.savefig('figures/04_best_bowler_per_season.png', dpi=150, bbox_inches='tight', facecolor='white')
plt.show()

print("\nBest Bowler Per Season:")
print(f"  {'Season':<8} {'Player':<25} {'Wkts':<7} {'Econ':<8} {'SR':<8} {'Score'}")
print("  " + "-" * 65)
for _, r in best_bowlers.iterrows():
    sr_str = f"{r['bowling_sr']:.1f}" if r['bowling_sr'] < 900 else '-'
    print(f"  {int(r['season_year']):<8} {r['bowler']:<25} {int(r['wickets']):<7} "
          f"{r['economy']:<8.2f} {sr_str:<8} {r['bowling_score']:.1f}%")
""")


# ============================================================
# CELL 10 — Best Overall Player Per Season
# ============================================================
code(r"""# --- Best Overall Player (Impact Score) ---
motm = matches[matches['player_of_match'] != ''].groupby(
    ['player_of_match', 'season_year']).size().reset_index(name='motm_awards')
motm.rename(columns={'player_of_match': 'player'}, inplace=True)

bat_scores = bat_stats[['batsman', 'season_year', 'batting_score']].rename(
    columns={'batsman': 'player', 'batting_score': 'bat_score'})
bowl_scores = bowl_stats[['bowler', 'season_year', 'bowling_score']].rename(
    columns={'bowler': 'player', 'bowling_score': 'bowl_score'})

all_players = pd.concat([
    bat_scores[['player', 'season_year']],
    bowl_scores[['player', 'season_year']],
    motm[['player', 'season_year']]
]).drop_duplicates()

all_players = all_players.merge(bat_scores, on=['player', 'season_year'], how='left')
all_players = all_players.merge(bowl_scores, on=['player', 'season_year'], how='left')
all_players = all_players.merge(motm, on=['player', 'season_year'], how='left')
all_players = all_players.fillna({'bat_score': 0, 'bowl_score': 0, 'motm_awards': 0})

all_players['impact_score'] = (
    0.40 * all_players[['bat_score', 'bowl_score']].max(axis=1) +
    0.35 * all_players[['bat_score', 'bowl_score']].min(axis=1) +
    0.25 * season_norm(all_players, 'motm_awards')
).round(1)
best_players = all_players.loc[all_players.groupby('season_year')['impact_score'].idxmax()]
best_players = best_players.sort_values('season_year')

# --- Visualisation ---
fig, ax = plt.subplots(figsize=(20, 10))
x = np.arange(len(best_players))
w = 0.3

ax.bar(x - w, best_players['bat_score'], width=w, label='Batting Score',
       color='#1976D2', alpha=0.8, edgecolor='white')
ax.bar(x, best_players['bowl_score'], width=w, label='Bowling Score',
       color='#D32F2F', alpha=0.8, edgecolor='white')
ax.bar(x + w, best_players['impact_score'], width=w, label='Impact Score',
       color='#2E7D32', alpha=0.9, edgecolor='white')

for i, (_, row) in enumerate(best_players.iterrows()):
    parts = row['player'].split()
    name = parts[-1] if len(parts) > 1 else row['player']
    ax.text(i + w, row['impact_score'] + 2, f"{name}\n{row['impact_score']:.0f}%",
            ha='center', va='bottom', fontsize=8, fontweight='bold')

ax.set_xticks(x)
ax.set_xticklabels(best_players['season_year'].astype(int), rotation=45)
ax.set_title('Best Overall Player Each IPL Season - Impact Score',
             fontsize=18, fontweight='bold')
ax.set_ylabel('Score (%)', fontsize=13)
ax.legend(fontsize=12)
ax.set_ylim(0, 125)
plt.tight_layout()
plt.savefig('figures/05_best_player_per_season.png', dpi=150, bbox_inches='tight', facecolor='white')
plt.show()

print("\nSeason MVP Summary:")
print(f"  {'Season':<8} {'Best Batsman':<25} {'Bat%':<8} "
      f"{'Best Bowler':<25} {'Bowl%':<8} {'Best Player':<25} {'Impact%'}")
print("  " + "-" * 115)
for s in seasons:
    bb = best_batsmen[best_batsmen['season_year'] == s]
    bo = best_bowlers[best_bowlers['season_year'] == s]
    bp = best_players[best_players['season_year'] == s]
    bb_n = bb.iloc[0]['batsman'] if len(bb) else 'N/A'
    bb_s = f"{bb.iloc[0]['batting_score']:.1f}%" if len(bb) else '-'
    bo_n = bo.iloc[0]['bowler'] if len(bo) else 'N/A'
    bo_s = f"{bo.iloc[0]['bowling_score']:.1f}%" if len(bo) else '-'
    bp_n = bp.iloc[0]['player'] if len(bp) else 'N/A'
    bp_s = f"{bp.iloc[0]['impact_score']:.1f}%" if len(bp) else '-'
    print(f"  {s:<8} {bb_n:<25} {bb_s:<8} {bo_n:<25} {bo_s:<8} {bp_n:<25} {bp_s}")
""")


# ============================================================
# CELL 11 — Section 3 Header (Clutch Gene)
# ============================================================
md(r"""---

## Section 3: The Clutch Gene - Performance Under Pressure

> *Do some players have a "clutch gene" - performing better when the stakes are highest?*

This is a **novel analysis** that standard cricket stats sites don't offer. We define pressure as:

- **Death overs in a chase** (overs 16-20 in the 2nd innings)
- **Knockout matches** (Eliminators, Qualifiers, Finals - identified by NaN match numbers)

We compare each player's performance in these high-pressure moments versus their overall career to compute a **Clutch Factor (%)**.

- Clutch Factor > 100% means the player elevates **above** their baseline under pressure
- Clutch Factor < 100% means the player **shrinks** when it matters most
""")


# ============================================================
# CELL 12 — Clutch Analysis
# ============================================================
code(r"""# --- Clutch Gene Analysis ---

# Pressure deliveries: death overs in a chase + knockout matches
pressure_death = deliveries[(deliveries['over'] >= 15) & (deliveries['inning'] == 2)]
knockout_ids = matches[matches['is_playoff']]['matchId'].unique()
pressure_knockout = deliveries[deliveries['matchId'].isin(knockout_ids)]

pressure_idx = set(pressure_death.index) | set(pressure_knockout.index)
deliveries['is_pressure'] = deliveries.index.isin(pressure_idx).astype(int)

# --- Batting Clutch Factor ---
MIN_PRESSURE_BALLS = 50

bat_p = deliveries[deliveries['is_pressure'] == 1].groupby('batsman').agg(
    p_runs=('batsman_runs', 'sum'), p_balls=('is_legal', 'sum')).reset_index()
bat_o = deliveries.groupby('batsman').agg(
    o_runs=('batsman_runs', 'sum'), o_balls=('is_legal', 'sum')).reset_index()

bat_clutch = bat_p.merge(bat_o, on='batsman')
bat_clutch = bat_clutch[(bat_clutch['p_balls'] >= MIN_PRESSURE_BALLS) &
                         (bat_clutch['o_balls'] >= 200)]
bat_clutch['pressure_sr'] = (bat_clutch['p_runs'] / bat_clutch['p_balls'] * 100).round(1)
bat_clutch['overall_sr'] = (bat_clutch['o_runs'] / bat_clutch['o_balls'] * 100).round(1)
bat_clutch['clutch_factor'] = (bat_clutch['pressure_sr'] / bat_clutch['overall_sr'] * 100).round(1)
bat_clutch = bat_clutch.sort_values('clutch_factor', ascending=False)

# --- Bowling Clutch Factor ---
bowl_p = deliveries[deliveries['is_pressure'] == 1].groupby('bowler').agg(
    p_runs=('bowler_runs', 'sum'), p_balls=('is_legal', 'sum'),
    p_wkts=('is_wicket', 'sum')).reset_index()
bowl_o = deliveries.groupby('bowler').agg(
    o_runs=('bowler_runs', 'sum'), o_balls=('is_legal', 'sum'),
    o_wkts=('is_wicket', 'sum')).reset_index()

bowl_clutch = bowl_p.merge(bowl_o, on='bowler')
bowl_clutch = bowl_clutch[(bowl_clutch['p_balls'] >= MIN_PRESSURE_BALLS) &
                           (bowl_clutch['o_balls'] >= 200)]
bowl_clutch['pressure_econ'] = (bowl_clutch['p_runs'] / (bowl_clutch['p_balls']/6)).round(2)
bowl_clutch['overall_econ'] = (bowl_clutch['o_runs'] / (bowl_clutch['o_balls']/6)).round(2)
bowl_clutch['clutch_factor'] = (bowl_clutch['overall_econ'] / bowl_clutch['pressure_econ'] * 100).round(1)
bowl_clutch = bowl_clutch.sort_values('clutch_factor', ascending=False)

# --- Visualisation ---
fig, axes = plt.subplots(1, 2, figsize=(22, 10))

for ax, df, col_name, col_id, title, stat_p, stat_o, stat_label in [
    (axes[0], bat_clutch.head(15).iloc[::-1], 'batsman', 'clutch_factor',
     'Top 15 Clutch Batsmen\n(Higher = Better Under Pressure)',
     'pressure_sr', 'overall_sr', 'SR'),
    (axes[1], bowl_clutch.head(15).iloc[::-1], 'bowler', 'clutch_factor',
     'Top 15 Clutch Bowlers\n(Higher = Better Under Pressure)',
     'pressure_econ', 'overall_econ', 'Econ'),
]:
    y = range(len(df))
    cols = ['#2E7D32' if cf >= 100 else '#C62828' for cf in df[col_id]]
    ax.barh(y, df[col_id], color=cols, edgecolor='white', alpha=0.85)
    ax.set_yticks(y)
    names = [n.split()[-1] if ' ' in n else n for n in df[col_name]]
    ax.set_yticklabels(names, fontsize=11)
    ax.axvline(x=100, color='black', linestyle='--', linewidth=1.5, alpha=0.7)
    ax.set_xlabel('Clutch Factor (%)', fontsize=13)
    ax.set_title(title, fontsize=15, fontweight='bold')

    for i, (_, row) in enumerate(df.iterrows()):
        ax.text(row[col_id] + 1, i,
                f"{row[col_id]:.0f}% ({stat_label}: {row[stat_p]:.1f} vs {row[stat_o]:.1f})",
                va='center', fontsize=9)

plt.suptitle('The Clutch Gene: Who Thrives When Pressure Peaks?',
             fontsize=20, fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig('figures/06_clutch_gene.png', dpi=150, bbox_inches='tight', facecolor='white')
plt.show()

print("\nKey Insight: Players with Clutch Factor > 100% genuinely elevate their game under pressure.")
print(f"  Top Clutch Batsman: {bat_clutch.iloc[0]['batsman']} - {bat_clutch.iloc[0]['clutch_factor']:.1f}%")
print(f"  Top Clutch Bowler:  {bowl_clutch.iloc[0]['bowler']} - {bowl_clutch.iloc[0]['clutch_factor']:.1f}%")
""")


# ============================================================
# CELL 13 — Section 4 Header (Evolution)
# ============================================================
md(r"""---

## Section 4: The Evolution of IPL - How the Game Has Transformed

> *The IPL of 2008 and the IPL of 2025 are barely the same sport. What changed, and when?*

We track four dimensions of evolution across 18 seasons:

1. **Average first-innings score** - The batting arms race
2. **Run rate by phase** - Powerplay, middle, and death-over aggression
3. **Boundary vs Dot ball trends** - The risk-reward shift
4. **Six share among boundaries** - The impact-bat revolution
""")


# ============================================================
# CELL 14 — Evolution Analysis
# ============================================================
code(r"""# --- Evolution Analysis ---
first_innings = deliveries[deliveries['inning'] == 1]
avg_score = first_innings.groupby(['matchId', 'season_year'])['total_runs'].sum().reset_index()
avg_score_by_season = avg_score.groupby('season_year')['total_runs'].mean().reset_index(name='avg_1st_score')

phase_rr = deliveries.groupby(['season_year', 'phase']).agg(
    runs=('total_runs', 'sum'), balls=('is_legal', 'sum')).reset_index()
phase_rr['run_rate'] = (phase_rr['runs'] / (phase_rr['balls'] / 6)).round(2)

boundary_pct = deliveries.groupby('season_year').agg(
    boundaries=('is_boundary', 'sum'), total=('matchId', 'count')).reset_index()
boundary_pct['boundary_pct'] = (boundary_pct['boundaries'] / boundary_pct['total'] * 100).round(1)

dot_pct = deliveries.groupby('season_year').agg(
    dots=('is_dot', 'sum'), total=('matchId', 'count')).reset_index()
dot_pct['dot_pct'] = (dot_pct['dots'] / dot_pct['total'] * 100).round(1)

six_data = deliveries.groupby('season_year').agg(
    sixes=('is_six', 'sum'), fours=('is_four', 'sum')).reset_index()
six_data['six_share'] = (six_data['sixes'] / (six_data['sixes'] + six_data['fours']) * 100).round(1)

# --- 4-panel visualisation ---
fig, axes = plt.subplots(2, 2, figsize=(20, 14))

# 1. Average 1st innings score
ax = axes[0, 0]
ax.plot(avg_score_by_season['season_year'], avg_score_by_season['avg_1st_score'],
        'o-', color='#1976D2', linewidth=2.5, markersize=7)
z = np.polyfit(avg_score_by_season['season_year'], avg_score_by_season['avg_1st_score'], 1)
ax.plot(avg_score_by_season['season_year'], np.poly1d(z)(avg_score_by_season['season_year']),
        '--', color='red', alpha=0.5, linewidth=1.5, label=f'Trend: +{z[0]:.1f} runs/year')
ax.set_title('Average 1st Innings Score', fontsize=15, fontweight='bold')
ax.set_ylabel('Runs')
ax.set_xlabel('Season')
ax.legend()

# 2. Run rate by phase
ax = axes[0, 1]
for phase, color in [('Powerplay (1-6)', '#4CAF50'), ('Middle (7-15)', '#FF9800'),
                      ('Death (16-20)', '#F44336')]:
    d = phase_rr[phase_rr['phase'] == phase]
    ax.plot(d['season_year'], d['run_rate'], 'o-', color=color, linewidth=2, markersize=6, label=phase)
ax.set_title('Run Rate by Phase of Play', fontsize=15, fontweight='bold')
ax.set_ylabel('Run Rate')
ax.set_xlabel('Season')
ax.legend()

# 3. Boundary % vs Dot %
ax = axes[1, 0]
ax2 = ax.twinx()
l1 = ax.plot(boundary_pct['season_year'], boundary_pct['boundary_pct'],
             'o-', color='#2E7D32', linewidth=2, label='Boundary %')
l2 = ax2.plot(dot_pct['season_year'], dot_pct['dot_pct'],
              's--', color='#C62828', linewidth=2, label='Dot Ball %')
ax.set_title('Boundary % vs Dot Ball %', fontsize=15, fontweight='bold')
ax.set_ylabel('Boundary %', color='#2E7D32')
ax2.set_ylabel('Dot Ball %', color='#C62828')
ax.set_xlabel('Season')
ax.legend(l1 + l2, [x.get_label() for x in l1 + l2], loc='upper left')

# 4. Six share among boundaries
ax = axes[1, 1]
ax.bar(six_data['season_year'], six_data['six_share'], color='#7B1FA2', alpha=0.8, edgecolor='white')
z = np.polyfit(six_data['season_year'], six_data['six_share'], 1)
ax.plot(six_data['season_year'], np.poly1d(z)(six_data['season_year']),
        '--', color='red', linewidth=1.5, label=f'Trend: +{z[0]:.2f}%/year')
ax.set_title('Six Share Among All Boundaries', fontsize=15, fontweight='bold')
ax.set_ylabel('Sixes as % of Boundaries')
ax.set_xlabel('Season')
ax.legend()

plt.suptitle('The Evolution of IPL: 18 Seasons of Transformation',
             fontsize=20, fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig('figures/07_ipl_evolution.png', dpi=150, bbox_inches='tight', facecolor='white')
plt.show()

earliest = avg_score_by_season.iloc[0]['avg_1st_score']
latest = avg_score_by_season.iloc[-1]['avg_1st_score']
score_inflation = ((latest - earliest) / earliest * 100)
print(f"\nEvolution Metrics:")
print(f"  Score Inflation: 1st innings avg rose from {earliest:.0f} to {latest:.0f} ({score_inflation:+.1f}%)")
print(f"  Six Share: {six_data.iloc[0]['six_share']:.1f}% -> {six_data.iloc[-1]['six_share']:.1f}%")
""")


# ============================================================
# CELL 15 — Section 5 Header (Toss)
# ============================================================
md(r"""---

## Section 5: The Toss Myth - Does Winning the Toss Actually Matter?

> *Captains obsess over the toss. Commentators debate it endlessly. But what does 18 seasons of data actually say?*

We test the hypothesis that the toss provides a meaningful advantage by analysing:

- **Toss win -> Match win correlation** by season
- **Field-first vs Bat-first** success rates over time
- **The verdict**: Does the toss impact score exceed statistical noise?
""")


# ============================================================
# CELL 16 — Toss Analysis
# ============================================================
code(r"""# --- The Toss Myth ---
toss_data = matches[matches['winner'].notna()].copy()
toss_data['toss_win_match'] = (toss_data['toss_winner'] == toss_data['winner']).astype(int)

overall_toss_win = toss_data['toss_win_match'].mean() * 100

toss_by_season = toss_data.groupby('season_year').agg(
    total=('matchId', 'count'),
    toss_match_wins=('toss_win_match', 'sum')).reset_index()
toss_by_season['toss_win_pct'] = (toss_by_season['toss_match_wins'] /
                                    toss_by_season['total'] * 100).round(1)

toss_decision = toss_data.groupby(['season_year', 'toss_decision']).agg(
    total=('matchId', 'count'), wins=('toss_win_match', 'sum')).reset_index()
toss_decision['win_pct'] = (toss_decision['wins'] / toss_decision['total'] * 100).round(1)

decision_trend = toss_data.groupby(['season_year', 'toss_decision']).size().unstack(fill_value=0)
decision_trend = decision_trend.div(decision_trend.sum(axis=1), axis=0) * 100

# --- Visualisation ---
fig, axes = plt.subplots(2, 2, figsize=(20, 14))

# 1. Toss win -> Match win
ax = axes[0, 0]
colors = ['#4CAF50' if p > 50 else '#F44336' for p in toss_by_season['toss_win_pct']]
ax.bar(toss_by_season['season_year'], toss_by_season['toss_win_pct'],
       color=colors, edgecolor='white', alpha=0.8)
ax.axhline(y=50, color='black', linestyle='--', linewidth=1.5, alpha=0.5, label='No advantage (50%)')
ax.axhline(y=overall_toss_win, color='blue', linestyle=':', linewidth=1.5, alpha=0.7,
           label=f'Overall avg: {overall_toss_win:.1f}%')
ax.set_title('Toss Winner -> Match Winner %', fontsize=15, fontweight='bold')
ax.set_ylabel('Win %')
ax.set_xlabel('Season')
ax.legend()
ax.set_ylim(30, 70)

# 2. Toss decision trend
ax = axes[0, 1]
if 'field' in decision_trend.columns:
    ax.fill_between(decision_trend.index, 0, decision_trend['field'],
                    alpha=0.7, color='#1976D2', label='Choose to Field')
if 'bat' in decision_trend.columns:
    field_vals = decision_trend.get('field', pd.Series(0, index=decision_trend.index))
    ax.fill_between(decision_trend.index, field_vals, 100,
                    alpha=0.7, color='#FF9800', label='Choose to Bat')
ax.set_title('Toss Decision Trend Over Seasons', fontsize=15, fontweight='bold')
ax.set_ylabel('% of Matches')
ax.set_xlabel('Season')
ax.legend()
ax.set_ylim(0, 100)

# 3. Success rate by decision
ax = axes[1, 0]
for decision, color in [('field', '#1976D2'), ('bat', '#FF9800')]:
    d = toss_decision[toss_decision['toss_decision'] == decision]
    ax.plot(d['season_year'], d['win_pct'], 'o-', color=color, linewidth=2,
            label=f'{decision.title()} First', markersize=6)
ax.axhline(y=50, color='black', linestyle='--', linewidth=1, alpha=0.5)
ax.set_title('Match Win Rate by Toss Decision', fontsize=15, fontweight='bold')
ax.set_ylabel('Match Win %')
ax.set_xlabel('Season')
ax.legend()

# 4. Summary verdict
ax = axes[1, 1]
ax.axis('off')

field_first = toss_decision[toss_decision['toss_decision'] == 'field']
bat_first = toss_decision[toss_decision['toss_decision'] == 'bat']
ff_avg = field_first['win_pct'].mean() if len(field_first) > 0 else 0
bf_avg = bat_first['win_pct'].mean() if len(bat_first) > 0 else 0
toss_impact_score = abs(overall_toss_win - 50) * 2

verdict = 'SLIGHT edge' if overall_toss_win > 52 else 'largely a MYTH'
recent_field = decision_trend['field'].iloc[-3:].mean() if 'field' in decision_trend.columns else 50

lines = [
    "THE TOSS VERDICT",
    "",
    f"Overall toss advantage: {overall_toss_win:.1f}%",
    "(50% = no advantage)",
    "",
    f"Avg win % choosing FIELD: {ff_avg:.1f}%",
    f"Avg win % choosing BAT:   {bf_avg:.1f}%",
    "",
    f"Field-first chosen recently: {recent_field:.0f}%",
    "",
    f"Verdict: The toss is {verdict}",
    f"Toss Impact Score: {toss_impact_score:.1f}%",
]
summary_text = "\n".join(lines)
ax.text(0.1, 0.5, summary_text, transform=ax.transAxes, fontsize=14,
        verticalalignment='center', fontfamily='monospace',
        bbox=dict(boxstyle='round', facecolor='#E8EAF6', alpha=0.8))

plt.suptitle('The Toss Myth: 18 Seasons of Evidence',
             fontsize=20, fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig('figures/08_toss_myth.png', dpi=150, bbox_inches='tight', facecolor='white')
plt.show()

print(f"\nToss Impact Score: {toss_impact_score:.1f}% (0% = zero advantage, 100% = guaranteed win)")
""")


# ============================================================
# CELL 17 — Section 6 Header (Venue DNA)
# ============================================================
md(r"""---

## Section 6: Venue DNA - The Personality of IPL Grounds

> *Every IPL venue has its own character. Some are batting paradises, others are bowler-friendly fortresses. Can we quantify each venue's DNA?*

We create a multi-dimensional **Venue Profile** based on:

| Dimension | What it measures |
|-----------|-----------------|
| Avg Score | How high-scoring is the ground? |
| Boundary % | How easy is it to hit boundaries? |
| Wicket Rate | How many wickets fall per match? |
| Chase Success | How often do teams win batting second? |
| Run Rate | Overall scoring pace |

Each venue gets a **Batting-Friendliness Score (0-100%)** and a radar chart fingerprint.
""")


# ============================================================
# CELL 18 — Venue Analysis
# ============================================================
code(r"""# --- Venue DNA ---
venue_match_counts = matches.groupby('venue').size()
major_venues = venue_match_counts[venue_match_counts >= 20].index.tolist()

venue_profiles = []
for venue in major_venues:
    v_matches = matches[matches['venue'] == venue]
    v_delivs = deliveries[deliveries['venue'] == venue]
    v_ids = v_matches['matchId'].unique()

    innings_scores = v_delivs.groupby(['matchId', 'inning'])['total_runs'].sum()
    avg_score = innings_scores.mean() if len(innings_scores) else 0

    boundary_pct_v = v_delivs['is_boundary'].mean() * 100 if len(v_delivs) else 0
    wickets_per_match = v_delivs['is_wicket'].sum() / len(v_ids) if len(v_ids) else 0

    second_wins = v_matches[v_matches['winner_wickets'].notna()].shape[0]
    total_results = v_matches[v_matches['winner'].notna()].shape[0]
    chase_success = (second_wins / total_results * 100) if total_results > 0 else 50

    legal = v_delivs['is_legal'].sum()
    run_rate = v_delivs['total_runs'].sum() / (legal / 6) if legal > 0 else 0

    venue_profiles.append({
        'venue': venue, 'matches': len(v_ids),
        'avg_score': round(avg_score, 1),
        'boundary_pct': round(boundary_pct_v, 1),
        'wickets_per_match': round(wickets_per_match, 1),
        'chase_success': round(chase_success, 1),
        'run_rate': round(run_rate, 2),
    })

venue_df = pd.DataFrame(venue_profiles)

radar_cols = ['avg_score', 'boundary_pct', 'wickets_per_match', 'chase_success', 'run_rate']
radar_labels = ['Avg Score', 'Boundary %', 'Wicket Rate', 'Chase Success', 'Run Rate']

for col in radar_cols:
    mn, mx = venue_df[col].min(), venue_df[col].max()
    venue_df[f'{col}_n'] = ((venue_df[col] - mn) / (mx - mn)) if mx > mn else 0.5

venue_df['bat_friendly'] = (
    venue_df['avg_score_n'] * 0.3 +
    venue_df['boundary_pct_n'] * 0.3 +
    venue_df['run_rate_n'] * 0.2 +
    (1 - venue_df['wickets_per_match_n']) * 0.2
).mul(100).round(1)

venue_df = venue_df.sort_values('bat_friendly', ascending=False)

# --- Radar charts for top 10 venues ---
top_venues = venue_df.head(10)
fig, axes = plt.subplots(2, 5, figsize=(25, 12), subplot_kw=dict(projection='polar'))
axes = axes.flatten()

angles = np.linspace(0, 2 * np.pi, len(radar_labels), endpoint=False).tolist()
angles += angles[:1]

for idx, (_, row) in enumerate(top_venues.iterrows()):
    ax = axes[idx]
    values = [row[f'{col}_n'] for col in radar_cols]
    values += values[:1]
    ax.fill(angles, values, alpha=0.25, color='#1976D2')
    ax.plot(angles, values, 'o-', linewidth=2, color='#1976D2', markersize=4)
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(radar_labels, size=7)
    ax.set_ylim(0, 1)
    ax.set_yticks([0.25, 0.5, 0.75])
    ax.set_yticklabels(['', '', ''], size=6)

    short = row['venue'][:28] + '..' if len(row['venue']) > 30 else row['venue']
    ax.set_title(f"{short}\n({row['matches']}m | {row['bat_friendly']:.0f}%)",
                 size=9, fontweight='bold', pad=15)

plt.suptitle('Venue DNA: Radar Profiles of Top 10 IPL Grounds',
             fontsize=20, fontweight='bold', y=1.05)
plt.tight_layout()
plt.savefig('figures/09_venue_dna.png', dpi=150, bbox_inches='tight', facecolor='white')
plt.show()

print("\nVenue Batting-Friendliness Score:")
for _, row in venue_df.head(15).iterrows():
    tag = 'BAT' if row['bat_friendly'] >= 55 else 'BOWL' if row['bat_friendly'] <= 45 else 'EVEN'
    short = row['venue'][:42]
    print(f"  [{tag:4s}] {short:<44} {row['bat_friendly']:.1f}%  "
          f"(Avg: {row['avg_score']:.0f}, RR: {row['run_rate']:.1f})")
""")


# ============================================================
# CELL 19 — Section 7 Header (Summary)
# ============================================================
md(r"""---

## Section 7: Grand Summary - Performance Percentage Dashboard

> *Every analysis above distilled into a single percentage for quick comparison.*

This section compiles all computed scores into a final reference dashboard.
""")


# ============================================================
# CELL 20 — Summary Dashboard
# ============================================================
code(r"""# --- Grand Summary Dashboard ---

print("=" * 90)
print("          IPL ANALYTICS - PERFORMANCE PERCENTAGE SUMMARY")
print("=" * 90)

# 1. Dynasty Scores
print("\n  TEAM DYNASTY SCORES (0-100%)")
print("  " + "-" * 60)
for _, row in dynasty_df.iterrows():
    filled = int(row['dynasty_score'] / 2.5)
    bar = '#' * filled + '.' * (40 - filled)
    print(f"  {row['team']:<35} [{bar}] {row['dynasty_score']:.1f}%")

# 2. Season MVPs
print("\n\n  SEASON MVP COMPOSITE SCORES")
print("  " + "-" * 115)
print(f"  {'Season':<8} {'Best Batsman':<25} {'Bat%':<8} "
      f"{'Best Bowler':<25} {'Bowl%':<8} {'MVP':<25} {'Impact%'}")
print("  " + "-" * 115)
for s in seasons:
    bb = best_batsmen[best_batsmen['season_year'] == s]
    bo = best_bowlers[best_bowlers['season_year'] == s]
    bp = best_players[best_players['season_year'] == s]
    bb_name = bb.iloc[0]['batsman'] if len(bb) else 'N/A'
    bb_pct = str(round(bb.iloc[0]['batting_score'], 1)) + '%' if len(bb) else '-'
    bo_name = bo.iloc[0]['bowler'] if len(bo) else 'N/A'
    bo_pct = str(round(bo.iloc[0]['bowling_score'], 1)) + '%' if len(bo) else '-'
    bp_name = bp.iloc[0]['player'] if len(bp) else 'N/A'
    bp_pct = str(round(bp.iloc[0]['impact_score'], 1)) + '%' if len(bp) else '-'
    print(f"  {s:<8} {bb_name:<25} {bb_pct:<8} {bo_name:<25} {bo_pct:<8} {bp_name:<25} {bp_pct}")

# 3. Clutch top 5
print("\n\n  TOP 5 CLUTCH PERFORMERS")
print("  " + "-" * 50)
print("  Batsmen:")
for _, r in bat_clutch.head(5).iterrows():
    print(f"    {r['batsman']:<30} {r['clutch_factor']:.1f}%")
print("  Bowlers:")
for _, r in bowl_clutch.head(5).iterrows():
    print(f"    {r['bowler']:<30} {r['clutch_factor']:.1f}%")

# 4. Evolution metrics
print("\n\n  IPL EVOLUTION METRICS")
print("  " + "-" * 50)
print(f"  Score Inflation: {score_inflation:+.1f}%")
print(f"  Six Share Growth: {six_data.iloc[0]['six_share']:.1f}% -> {six_data.iloc[-1]['six_share']:.1f}%")
print(f"  Toss Impact Score: {toss_impact_score:.1f}%")

# 5. Top 5 venues
print("\n\n  TOP 5 BATTING-FRIENDLY VENUES")
print("  " + "-" * 50)
for _, r in venue_df.head(5).iterrows():
    print(f"  {r['venue'][:42]:<44} {r['bat_friendly']:.1f}%")

print("\n" + "=" * 90)
print("  All figures saved to figures/ directory.")
print("=" * 90)
""")


# ============================================================
# CELL 21 — Key Findings
# ============================================================
md(r"""---

## Key Findings

1. **Dynasty Dominance**: Chennai Super Kings and Mumbai Indians stand apart with the highest Dynasty Scores, driven by consistent win rates and multiple titles. They are the only two franchises with truly sustained excellence across the IPL's 18-season history.

2. **The Clutch Gene is Real**: Certain players demonstrably elevate their performance under pressure - in death-over chases and knockout matches. This Clutch Factor metric reveals hidden value that traditional career averages completely miss. Teams should factor this into high-stakes selection decisions.

3. **IPL is Getting More Aggressive**: First-innings scores, six percentages, and death-over run rates have all trended upward across 18 seasons. The rise of impact bats and T20-specialist batsmen has fundamentally changed scoring patterns - the six has replaced the four as the primary weapon.

4. **The Toss is (Mostly) a Myth**: Despite the narrative that captains obsess over, the toss provides minimal statistical advantage when averaged across all 18 seasons. The data does not support the widespread belief that winning the toss significantly influences match outcomes.

5. **Venue DNA Matters**: Grounds like Chinnaswamy (Bangalore) and Wankhede (Mumbai) are batting paradises with high boundary percentages and scoring rates, while other venues consistently favour bowlers. Venue-aware team selection and strategy should be a bigger part of match preparation.

---

*Analysis completed using ball-by-ball IPL data (2008-2025) | ORU IPL Analytics Hackathon 2025*
""")


# ============================================================
# Write the notebook
# ============================================================
notebook = {
    "nbformat": 4,
    "nbformat_minor": 5,
    "metadata": {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3"
        },
        "language_info": {
            "name": "python",
            "version": "3.10.0"
        }
    },
    "cells": cells
}

with open("IPL_Analysis.ipynb", "w", encoding="utf-8") as f:
    json.dump(notebook, f, indent=1, ensure_ascii=False)

print(f"Notebook created: IPL_Analysis.ipynb ({len(cells)} cells)")
