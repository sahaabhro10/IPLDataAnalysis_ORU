# Decoding 18 Seasons of IPL: From Data to Dynasty

> **An in-depth descriptive analysis of the Indian Premier League (2008-2025)**
> ORU IPL Analytics Hackathon - Phase 1 Submission

---

## Central Question

**What separates IPL dynasties from one-season wonders, and how has the game itself evolved across 18 seasons?**

Using ball-by-ball data from all 1,169 IPL matches (278,000+ deliveries), this analysis goes beyond standard aggregations to answer questions that typical cricket stats sites never ask.

---

## Key Findings

### 1. CSK and MI are the undisputed IPL dynasties

Using a composite **Dynasty Score** (weighted by win rate, titles, playoff rate, consistency, and longevity), Chennai Super Kings (97.5%) and Mumbai Indians (90.7%) are in a league of their own. KKR (67.4%) rounds out the top tier with 3 titles, while RCB (58.2%) stays relevant through consistent playoff qualification despite just 1 championship.

### 2. The Clutch Gene is real and measurable

Some players genuinely perform *better* under pressure. By comparing strike rates and economy rates in high-pressure situations (death-over chases + knockout matches) against career baselines, we found players like MS Bisla (163.2% clutch factor) and BA Stokes (160.7%) dramatically elevate their game when it matters most. This metric reveals hidden value that traditional averages completely miss.

### 3. The IPL has fundamentally changed

First-innings scores have risen by **17.3%** from an average of 161 (2008) to 189 (2025). The six's share among all boundaries jumped from 26.8% to 36.5%, reflecting the impact-bat revolution. Death-over run rates have climbed steadily, while powerplay aggression has remained surprisingly stable.

### 4. The toss is mostly a myth

Despite the narrative, the toss provides a **Toss Impact Score of just 3.1%** (where 0% = no advantage and 100% = guaranteed win). Averaged across 18 seasons, the toss winner wins only ~51.6% of matches. The data does not support the widespread belief that the toss significantly determines outcomes.

### 5. Venue DNA shapes outcomes more than people think

Eden Gardens, Kolkata (91.6% batting-friendliness) and Arun Jaitley Stadium, Delhi (82.7%) are batting paradises, while Chepauk (23.0%) and Sharjah (22.6%) consistently favour bowlers. These venue profiles should inform team selection and strategy far more than they currently do.

---

## Analysis Structure

| Section | What It Covers | Key Metric |
|---------|---------------|------------|
| Team Dynasty Scores | Win rate heatmap + composite franchise rating | Dynasty Score (0-100%) |
| Season MVPs | Best batsman, bowler, and overall player per year | Batting/Bowling/Impact Score (0-100%) |
| The Clutch Gene | Pressure performance vs baseline | Clutch Factor (>100% = better under pressure) |
| IPL Evolution | Score inflation, boundary trends, phase-wise run rates | Score Inflation % |
| The Toss Myth | Toss-match win correlation, decision trends | Toss Impact Score (0-100%) |
| Venue DNA | Radar charts + batting-friendliness scores for grounds | Batting-Friendliness (0-100%) |

---

## Visualisations

All 9 figures are saved in the `figures/` directory:

| # | File | Description |
|---|------|-------------|
| 1 | `01_team_win_pct_heatmap.png` | Team win percentage by season (colour-coded heatmap) |
| 2 | `02_dynasty_scores.png` | Composite Dynasty Score with component breakdown |
| 3 | `03_best_batsman_per_season.png` | Top batsman each season with composite score |
| 4 | `04_best_bowler_per_season.png` | Top bowler each season with composite score |
| 5 | `05_best_player_per_season.png` | Season MVP with batting/bowling/impact breakdown |
| 6 | `06_clutch_gene.png` | Top 15 clutch batsmen and bowlers |
| 7 | `07_ipl_evolution.png` | 4-panel evolution: scores, phases, boundaries, sixes |
| 8 | `08_toss_myth.png` | 4-panel toss analysis with verdict |
| 9 | `09_venue_dna.png` | Radar charts for top 10 IPL venues |

---

## How to Run

### Prerequisites

```bash
pip install pandas numpy matplotlib seaborn jupyter
```

### Run the Notebook

```bash
jupyter notebook IPL_Analysis.ipynb
```

Then run all cells in order (Cell > Run All).

### Run as a Script (headless)

```bash
python run_analysis.py
```

This executes all analysis cells and saves figures to `figures/` without a GUI.

---

## Data

- **`matches_updated_ipl_upto_2025.csv`** - Match-level data (1,169 matches): teams, venues, toss, results, officials
- **`deliveries_updated_ipl_upto_2025.csv`** - Ball-by-ball data (278,205 deliveries): batsman runs, extras, dismissals, bowling

Covers all 18 IPL seasons from the inaugural 2007/08 season through 2025.

---

## Methodology

- **Team name standardisation**: Delhi Daredevils -> Delhi Capitals, Kings XI Punjab -> Punjab Kings (franchise continuity)
- **Season parsing**: Special handling for split-year seasons (2007/08 -> 2008, 2009/10 -> 2010, 2020/21 -> 2020)
- **Composite scores**: All percentage scores use min-max normalisation within each season to enable fair cross-season comparison
- **Batting Score** = 0.40 x Runs + 0.30 x Average + 0.30 x Strike Rate (all normalised)
- **Bowling Score** = 0.40 x Wickets + 0.30 x Economy (inv) + 0.30 x Bowling SR (inv)
- **Dynasty Score** = 0.35 x Win Rate + 0.25 x Titles + 0.20 x Playoff Rate + 0.10 x Consistency + 0.10 x Longevity
- **Clutch Factor** = Pressure Performance / Overall Performance x 100%
- **Minimum thresholds**: 100 balls faced/bowled per season for batting/bowling rankings; 50 pressure balls for clutch analysis

---

## Project Structure

```
IPL_Project_ORU/
├── IPL_Analysis.ipynb                    # Main analysis notebook (22 cells)
├── run_analysis.py                       # Headless execution script
├── create_notebook.py                    # Notebook generator
├── requirements.txt                      # Python dependencies
├── README.md                             # This file
├── figures/                              # Generated visualisations
│   ├── 01_team_win_pct_heatmap.png
│   ├── 02_dynasty_scores.png
│   ├── 03_best_batsman_per_season.png
│   ├── 04_best_bowler_per_season.png
│   ├── 05_best_player_per_season.png
│   ├── 06_clutch_gene.png
│   ├── 07_ipl_evolution.png
│   ├── 08_toss_myth.png
│   └── 09_venue_dna.png
├── matches_updated_ipl_upto_2025.csv     # Match data
├── deliveries_updated_ipl_upto_2025.csv  # Ball-by-ball data
├── matches_updated_mens_ipl.csv          # Alternate match data
├── deliveries_updated_mens_ipl.csv       # Alternate delivery data
└── IPL_ball_by_ball_updated.csv          # Alternate ball-by-ball format
```

---

*Built with Python, pandas, matplotlib, and seaborn.*
