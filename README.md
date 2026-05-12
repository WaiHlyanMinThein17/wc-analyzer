# WC 2022 Player Style Analyzer

![License: GPL v3](https://img.shields.io/badge/License-GPLv3-blue.svg)
![Python](https://img.shields.io/badge/Python-3.12-blue)
![Nix](https://img.shields.io/badge/Nix-Flakes-blue)

An end-to-end data science pipeline that clusters 613 World Cup 2022 players 
into 6 playing-style archetypes using K-Means clustering on StatsBomb event data, 
visualized through an interactive Dash dashboard.

## Features
- **Data Pipeline** — fetches and processes all 64 WC 2022 matches from StatsBomb open data
- **17 per-90 features** — xG, progressive passes, defensive actions, possession metrics
- **K-Means clustering** — 6 playing-style archetypes with PCA visualization
- **Interactive Dashboard** — radar charts, PCA scatter plot, filters by nation/position/archetype
- **Reproducible Environment** — Nix flakes for zero-dependency-conflict setup

## Archetypes
| Cluster | Archetype            | Description                                 |
|---------|----------------------|---------------------------------------------|
| 0       | Goal Threat          | High xG, shots, progressive carries         |
| 1       | Deep-Lying Playmaker | High pass completion, low defensive actions |
| 2       | Press Machine        | High pressures, defensive actions           |
| 3       | Defensive Anchor     | High tackles, interceptions, clearances     |
| 4       | Creative Dribbler    | High dribbles, progressive carries          |
| 5       | Box-to-Box           | Balanced across all metrics                 |

## Tech Stack
- **Data:** StatsBomb open data (free official football event data)
- **Pipeline:** Python, Pandas, Requests
- **ML:** Scikit-learn (K-Means, PCA, StandardScaler)
- **Dashboard:** Dash, Plotly
- **Environment:** Nix flakes

## Usage

### With Nix (recommended)
```bash
nix develop
python scraper.py        # fetch and clean data (~2 min)
python analysis.py       # cluster and PCA
python app.py            # launch dashboard at localhost:8050
```

### Without Nix
```bash
pip install pandas scikit-learn plotly dash requests beautifulsoup4
python scraper.py
python analysis.py
python app.py
```

## Data Source
[StatsBomb Open Data](https://github.com/statsbomb/open-data) — 
free official football event data used by professional clubs and analysts.

## License
This project is licensed under the GNU General Public License v3.0 — see [LICENSE](LICENSE) for details.