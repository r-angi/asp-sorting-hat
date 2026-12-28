# Quick Start Guide

## Installation

```bash
pip install -r requirements.txt
```

## Basic Usage

```bash
# Run with default settings
python main.py -y 2026

# Specify centers with crew counts
python main.py -y 2026 --centers Fayette:11 Kanawha:12 Nicholas:11 Leslie:11

# Skip the friend cluster images
python main.py -y 2026 --no-cluster-analysis
```

## Required Files

Place these CSV files in `data/clean/`:

1. **`buddies_YEAR.csv`** - Youth information and friend preferences
2. **`crews_YEAR.csv`** - Adult assignments to centers/crews
3. **`historical_crews.csv`** - Past crew assignments (optional)

## New Features (2026)

- **`--centers`** - Specify centers and crew counts (e.g., `Fayette:11`)
- **Supervision Groups** - Add `supervision_group` column (max 2 per center per group)
- **Anti-Buddy Lists** - Add `anti_buddy` column (pipe-separated names)
- **Adult Friend Groups** - Add `friend_group` column to the crews CSV (same label means same center)
- **Flexible Adults** - Leave `Crew` blank for algorithm assignment

## Output

Each run writes a new folder, `data/results/YEAR/v1`, `v2` and so on:

- **`assignments_YEAR.csv`** - Everyone's center and crew
- **`needs_a_look_YEAR.png`** - Youth to check by hand
- **`cluster_analysis_YEAR.png`** - How each friend cluster did
- **`cluster_roster_YEAR.png`** - Every youth and their buddies, colored by center
- **`adult_roster_YEAR.png`** - Every leader, colored by center
- **`center_dashboard_YEAR.png`** - Totals and balance by center

## Troubleshooting

**Missing dependencies?**
```bash
pip install -r requirements.txt
```

**Need help?** See `README.md` for complete documentation.

