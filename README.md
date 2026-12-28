# Crew Assignment System

This system optimizes the assignment of youth to crews within different centers using Google's OR-Tools CP-SAT solver.

> **Quick Start:** See [`QUICKSTART.md`](QUICKSTART.md) for installation and basic usage.

## Background

[Jesse Lee ASP](https://jesseleeasp.org/) is an organization based out of
[Jesse Lee Memorial UMC](https://jesseleechurch.com/) in Ridgefield, CT that runs a youth mission trip to Appalachia
every year through [Appalachia Service Project (ASP)](https://asphome.org/). Hundreds of youth volunteers join each year
and need to be assigned to crews across multiple centers with adult leaders. The crew assignment problem is solved
through this algorithm.

## Overview

The system takes youth preferences (buddy forms) and assigns each youth to a crew within a center while optimizing for:
- Friend preferences
- Gender diversity within crews (youth)
- Year diversity within crews
- Veteran/New youth balance within crews
- Gender, year, and veteran/new balance across centers vs a proportional-by-crew-count target (`center_*_weight` knobs)
- Adult-leader gender and veteran/new balance on each crew (when leader metadata is present)

## Constraints

1. **Basic Assignment**
   - Each youth must be assigned to exactly one crew within one center
   - Each crew must stay within minimum and maximum **total** headcount (configurable via `min_crew_size` and `max_crew_size`): everyone on the crew counts, including youth, pre-placed leaders, and any flexible leaders the solver assigns
   - Each crew must have 2–3 adults total (configurable via `min_adults_per_crew` and `max_adults_per_crew`)
   - Every crew must include **at least one** leader with role `Adult` (treated as the “driver” minimum). `Young Adult` leaders alone do not satisfy this rule, regardless of their placement mode
   - Adults and Young Adults share the same placement modes: fully pre-assigned (Center + Crew), center-only (Center, blank Crew), or fully unassigned (both blank). The solver picks any unspecified center/crew

2. **Family Constraints**
   - Youth must be in the same center as their parent (if they have one)
   - Youth cannot be in the same crew as their parent
   - Siblings must be assigned to the same center
   - Siblings cannot be in the same crew (to encourage independence)

3. **Friend Management**
   - Buddy choices cannot be on the same crew as the picker — applies uniformly whether the picked person is a roster youth or an Adult / Young Adult on the crews CSV (the youth still gets a leader they like at their worksite without being directly supervised by them)
   - At least one buddy choice must be at the youth's center — applies uniformly whether the picked person is a roster youth or an Adult / Young Adult on the crews CSV
   - Anti-buddies cannot be at the same center (enforces separation)

4. **Historical Constraints**
   - Youth cannot repeat under any **past leader** (`Adult` or `Young Adult` from `historical_crews.csv`) they already crewed with

5. **Supervision Groups**
   - Maximum of 2 youth per center from each supervision group
   - Multiple groups can exist (A, B, C, etc.), each with independent limits

6. **Adult Friend Groups**
   - Leaders with the same `friend_group` label are assigned to the same center. They can be on any crew there
   - The solver picks the center. If one member already has a Center, the whole group goes there
   - The run stops with an error when members of one group have different Centers
   - Leaders with a blank `friend_group` are free agents

## Optimization Objectives

The system optimizes multiple objectives with configurable weights:

1. **Friend preferences (youth roster and leaders)** — `friend_weight` (default 3) / `adult_friend_weight` (defaults to `friend_weight`)
   - The "at least one pick at the youth's center" rule above is hard for both buddy-roster picks and leader picks; weights below are the soft tie-breaker that decides *which* of multiple eligible centers the solver prefers when freedom remains.
   - **Youth / Young Adult on the buddy roster**: first / second / third choice in the same center earns +4 / +2 / +1 points (each multiplied by `friend_weight`).
   - **Adult / Young Adult on `crews_YEAR.csv` only** (leader name used as a buddy pick): +4 / +2 / +1 points × `adult_friend_weight`. As above, both the same-center hard rule and the different-crew separation rule apply uniformly to leader picks.
   - Printed friend scores cover matches between people with buddy forms, including Young Adults. Picks of leaders without a buddy form count in the objective but not in that summary.

2. **Youth Gender Diversity** (`gender_weight`, default=2)
   - Rewards crews that have a balanced male/female ratio among youth
   - Uses minimum of M/F count as the score

3. **Year Diversity** (`year_weight`, default=1)
   - Rewards crews that have representation from different years
   - +1 point for each year level (Fr/So/Jr/Sr) represented in the crew

4. **Youth Veteran/New Balance** (`history_weight`, default=1)
   - Rewards crews that have a mix of veteran and new youth
   - Uses minimum of vet/new count as the score

5. **Center-level youth proportional balance** — separate weights per dimension (`center_gender_weight`, `center_year_weight`, `center_history_weight`, each default **1**)
   - Goals: keep each demographic bucket roughly proportional to fleet-wide fractions *per crew share* across centers — e.g. avoid one center accumulating most freshmen or males while others do not (soft objective, not a hard cap).
   - For each demographic value (e.g. `M` / `F`, each year `Fr..Sr`, `V` / `N`), the fleet count is split into integer **targets** per center using **largest-remainder apportionment** by crew counts so targets sum to the fleet bucket total.
   - The objective penalizes **`weight × (4 / bucket_count) × deviation`** summed over centers and buckets, where `deviation` is absolute error vs that target (`bucket_count` is 2 for gender/history, 4 for year so the knobs are comparable). Penalties subtract from `Maximize` (the solver minimizes total deviation weighted this way). Defaults intentionally act as a **subtle** tie-break vs crew-level diversity — raise each `center_*_weight` to 2–3 when you want a stronger proportional pull across centers.

6. **Adult Leader Gender Balance** (`adult_gender_weight`, default=1)
   - Rewards balanced male/female leadership on each crew when the crews CSV supplies a `gender` value for the leaders placed on that crew
   - Missing gender metadata is skipped so legacy CSVs still solve

7. **Adult Leader Veteran/New Balance** (`adult_history_weight`, default=1)
   - Rewards mixing veteran and new adults on a crew when the crews CSV supplies a `V`/`N` `history` value
   - Missing history metadata is skipped

## Preparing clean data

Raw exports often need normalization and should be validated before running the solver.

1. **Normalize crews CSV** (column aliases, name casing, optional adult metadata):

   ```bash
   # Preferred: raw → clean for a given year
   python src/crew_csv_normalize.py --year 2026

   # Or normalize a specific file (default: overwrite in place; use -o for a copy)
   python src/crew_csv_normalize.py path/to/crews.csv -o path/to/out.csv
   ```

   Default paths: reads `data/raw/crews_{year}_raw.csv`, writes `data/clean/crews_{year}.csv`.

2. **Validate clean buddies + crews** (required columns, name hygiene, crew codes, cross-file checks):

   ```bash
   python src/validate_clean_data.py -y 2026
   ```

   Uses `data/clean/crews_{year}.csv` and `data/clean/buddies_{year}.csv` by default. Exits with status 1 if validation errors are found.

## Input Requirements

The solver reads these CSVs from `data/clean/`. Each file has a header row, and column names are case-sensitive.

| File | Required | One row per | Columns |
|------|----------|-------------|---------|
| `buddies_YEAR.csv` | Yes | Person with a buddy form | `name,history,gender,year,first_choice,second_choice,third_choice,siblings,parent_name,supervision_group,anti_buddy` |
| `crews_YEAR.csv` | Yes | Adult or Young Adult leader | `name,Center,Crew,role,history,gender,parent,friend_group` |
| `historical_crews.csv` | No | Person per past trip | `name,crew_year,is_leader` |

Names must match exactly across files. Separate several names in one cell with a pipe, for example `Tom Smith|Ann Smith`. Leave a cell blank when there is no value.

### 1. Buddy Forms (`buddies_YEAR.csv`)

Contains youth information and friend preferences.

**Example:**
```csv
name,history,gender,year,first_choice,second_choice,third_choice,siblings,parent_name,supervision_group,anti_buddy
John Smith,V,M,Jr,Jane Doe,Bob Wilson,Mary Jane,Sarah Smith,Tom Smith,A,Mike Brown|Chris Lee
Jane Doe,N,F,So,John Smith,,,,,B,
Bob Wilson,V,M,Sr,John Smith,Jane Doe,,,,A,
Sarah Smith,N,F,Fr,,,,,Tom Smith,,
Mary Jane,V,F,Jr,Jane Doe,John Smith,Bob Wilson,,,,
Mike Brown,V,M,So,Chris Lee,,,,,,
Chris Lee,N,M,So,Mike Brown,,,,,,
```

**Column descriptions:**

| Column | Required | Description |
|--------|----------|-------------|
| name | Yes | Full name of youth |
| history | Yes | V (veteran) or N (new) |
| gender | Yes | M or F |
| year | Yes | Fr/So/Jr/Sr |
| first_choice | No | First preference: full name of another youth on the buddy roster, or full name of an Adult / Young Adult on `crews_YEAR.csv` |
| second_choice | No | Same as `first_choice` |
| third_choice | No | Same as `first_choice` |
| siblings | No | Pipe-separated sibling names |
| parent_name | No | Pipe-separated parent names (must exist in crews CSV) |
| supervision_group | No | Group identifier (A, B, C, etc.) for max 2 per center constraint |
| anti_buddy | No | Pipe-separated names of people who cannot be at the same center |

### 2. Crew Assignments (`crews_YEAR.csv`)

Contains adult and Young Adult assignments to centers and crews. Optional columns `history` and `gender` are **recommended for Adult and Young Adult rows** so the model can apply adult diversity objectives and the “at least one Adult per crew” rule uses accurate role data. Values may be left blank; unknown values are ignored rather than guessed.

**Example:**
```csv
name,Center,Crew,role,history,gender,parent,friend_group
Glenn Smith,Fayette,F01,Adult,V,M,,
Sandy Carpenter,Fayette,F02,Adult,N,F,,
Tom Smith,Fayette,F02,Adult,V,M,,
Matt Carpenter,Fayette,F01,Young Adult,N,M,,
John Doe,Fayette,,Adult,V,M,,
Jane Smith,,,Adult,N,F,,
Pete Nichols,Kanawha,K01,Adult,V,M,,
Amy Lane,,,Adult,V,F,,Hikers
Ben Ortiz,,,Adult,N,M,,Hikers
Cara Webb,,,Adult,V,F,,Hikers
```

**Column descriptions:**

| Column | Required | Description |
|--------|----------|-------------|
| name | Yes | Full name of adult |
| Center | No | Center name (e.g., Fayette, Kanawha, Nicholas, Leslie). If blank, algorithm assigns center and crew |
| Crew | No | Crew identifier (e.g., F01, K02). If blank, algorithm assigns to a crew |
| role | Yes | Adult, Young Adult, or Youth |
| history | No | V or N (veteran/new), for leaders |
| gender | No | M or F (Male/Female accepted; normalized internally), for leaders |
| parent | No | Pipe-separated parent names when relevant for an adult row |
| friend_group | No | Any label, spelled the same way for all leaders who must be at the same center, e.g. `Hikers`. One group per leader. Blank means free agent |

**Leader assignment modes (apply to both Adult and Young Adult rows):**

1. **Fully pre-assigned** (Center + Crew specified): leader is fixed to that specific crew
   - Example: `Glenn Smith,Fayette,F01,Adult`
   - Example: `Matt Carpenter,Fayette,F01,Young Adult`
2. **Center-only** (Center specified, Crew blank): algorithm assigns to any crew in that center
   - Example: `John Doe,Fayette,,Adult`
   - Example: `Casey Lopez,Fayette,,Young Adult`
3. **Unassigned** (Center and Crew both blank): algorithm assigns to any crew in any center
   - Example: `Jane Smith,,,Adult`
   - Example: `Sam Wright,,,Young Adult`

**Notes:**
- Young Adults are leaders. They fill an adult spot on a crew, but only `Adult` rows satisfy the per-crew driver minimum
- A Young Adult can also be on the buddy form. They still get one spot, as a leader, and their picks, siblings, parents, anti-buddies and supervision group all apply to it. They do not count toward youth headcount or youth diversity, and the past-leader rule does not apply to them
- When a Young Adult's `gender` or `history` is blank on the crews CSV, the value from their buddy form is used
- Rules between two people who are both pre-placed on a crew are skipped, because the CSV already made that choice
- The run stops with an error when a leader has a Crew but no Center, is pre-placed on a crew that does not exist, or is center-only at a center with no known crews. It also stops when a pre-placed new leader is on a crew that no known vet can join
- `main.py` prints each friend group and its size at the start. A group of size 1 often means a misspelled label
- A friend group must fit in the open leader spots at one center, with at most 3 leaders per crew. Otherwise the run is infeasible
- Children go to their parent's center, so a friend group of parents also brings its children there. The run is also infeasible if those children break another rule, such as the supervision group limit
- When a run is infeasible, `main.py` spends up to 20 seconds looking for friend groups to clear so that the roster can be solved. If it names none, check the other rules first
- All leaders (Adult and Young Adult, regardless of placement mode) count toward the 2–3 adults per crew totals
- `main.py` only loads **`Adult` and `Young Adult`** rows from this file. Optional **`Youth`** rows are supported in validation/normalization for roster-style exports; they are not consumed by the solver entrypoint

### 3. Historical Crews (`historical_crews.csv`)

Optional. One row per person on past trips; the solver derives **`past_leaders`** per buddy-roster youth from leaders who shared the same **`crew_year`**. **`is_leader`** is **`true`** for both **Adult** and **Young Adult** roster rows (**`false`** for youth participants).

If a workbook still labels that column **`is_adult`**, it is renamed to **`is_leader`** on load (unchanged booleans).

**Example:**

```csv
name,crew_year,is_leader
John Smith,F01 2024,false
Glenn Smith,F01 2024,true
Alex Kim,F01 2024,true
Jane Doe,K02 2023,false
```

**Column descriptions:**

| Column | Required | Description |
|--------|----------|-------------|
| name | Yes | Full name |
| crew_year | Yes | Crew plus trip year (e.g. `F01 2024`) |
| is_leader | Yes | **`true`** for trip leaders (**Adult** / **Young Adult**) used in **`past_leaders`**; **`false`** for roster youth |

#### Refreshing history after a trip

Append rows into `data/clean/historical_crews.csv` (deduped **`name`** + **`crew_year`** + **`is_leader`**).

**From solver output** (`assignments_<year>.csv` defaults: **2025 → `v2`**, others → **`v1`** unless you override):

```bash
python scripts/append_assignments_to_historical.py --year Y
# Optional: --assignments path/to/file.csv --historical path/to/historical_crews.csv --dry-run
```

**Vendor raw roster** (`data/raw/historical_crews_<year>_raw.csv`, various column layouts):

```bash
python scripts/import_historical_raw_crews.py --year Y        # preview
python scripts/import_historical_raw_crews.py --year Y --write
```

## Output

Each successful **solver run** allocates the next unused version folder under **`data/results/<YEAR>/`**: `v1`, `v2`, … (existing `v*` directories bump the counter so runs do not overwrite each other).

Under that folder, `main.py` writes:

- **`assignments_{YEAR}.csv`** — roster with columns: `Center`, `Crew`, `Name`, `Role`, `Gender`, `Year`, `History` (adult rows echo leader metadata when known)
- **`center_dashboard_{YEAR}.png`** — dashboard figure (every successful solve)
- **`adult_roster_{YEAR}.png`** — every leader, colored by center: friend groups first, then the free agents at each center (every successful solve)

These three are also written by default. Pass **`--no-cluster-analysis`** on a full solve to skip them:

- **`needs_a_look_{YEAR}.png`** — youth to check by hand: pairs who picked each other but are at different centers, youth whose first buddy is at another center, and youth with nobody else from their friend cluster
- **`cluster_analysis_{YEAR}.png`** — one row per friend cluster, worst result first, with the number of youth at each center
- **`cluster_roster_{YEAR}.png`** — one row per buddy form, grouped by friend cluster and colored by center

**Re-analysis** (**`--cluster-analysis-only`**) reads **`data/results/<YEAR>/<version>/assignments_{YEAR}.csv`** (see [Usage](#usage)), prints friend scores, and regenerates the dashboard and cluster visuals in that folder.

Console output still includes center/crew breakdowns, diversity and friend-fulfillment summaries, and friend scores.

## Configuration

Adjustable parameters in the `Config` class (`src/config.py`):

- `min_crew_size` / `max_crew_size` — total people per crew, youth plus leaders (defaults 5–7)
- `min_adults_per_crew` / `max_adults_per_crew` — leader counts per crew (defaults 2–3)
- `friend_weight` — buddy-roster friend same-center preferences (default 3)
- `adult_friend_weight` — same-center preference toward a leader named on the crews CSV (default: same as `friend_weight`)
- `gender_weight` — youth gender diversity (default 2)
- `year_weight` — youth year diversity (default 1)
- `history_weight` — youth veteran/new mix (default 1)
- `center_gender_weight` / `center_year_weight` / `center_history_weight` — center-vs-fleet proportional balance penalties for youth gender, year, and history (default 1 each; see Optimization Objectives §5)
- `center_balance_softness` — multiplies every friend, crew and leader term, but not the center penalties (default 4, so center balance has a quarter of its nominal weight)
- `adult_gender_weight` — adult leader gender balance (default 1)
- `adult_history_weight` — adult leader veteran/new balance (default 1)
- `solver_max_time_seconds` / `solver_num_workers` / `solver_relative_gap_limit` / `solver_log_progress` — CP-SAT runtime knobs

## Usage

### Versioned results and `--version`

- **Normal solve:** outputs go to **`data/results/<year>/vN/`** with the next free `N` (`v1`, `v2`, …). Do not pass **`--version`** here; the CLI rejects it without **`--cluster-analysis-only`**.
- **Re-analysis:** **`--cluster-analysis-only`** requires **`--version`** to pick the run folder. Accepts e.g. **`v1`**, **`1`**, or **`V2`** (normalized to `v1`, `v2`, …). It loads **`data/results/<year>/<version>/assignments_<year>.csv`**, prints assignments and friend scores, and regenerates the dashboard and cluster plots in that same folder.

### Basic usage

```bash
# Run with default settings (centers and crews extracted from adults CSV)
# Artifacts land under data/results/2026/vN/ (next unused vN)
python main.py -y 2026

# Specify centers with crew counts
python main.py -y 2026 --centers Fayette:11 Kanawha:12 Nicholas:11 Leslie:11

# Specify centers only (crew counts from CSV)
python main.py -y 2026 --centers Fayette Kanawha Nicholas Leslie

# Mixed: some with counts, some from CSV
python main.py -y 2026 --centers Fayette:11 Kanawha Nicholas:11 Leslie

# Re-score an existing run (no solver): --version selects data/results/<year>/vN/
python main.py -y 2026 --cluster-analysis-only --version v1
python main.py -y 2026 --cluster-analysis-only --version 2   # same as --version v2

# Full solve: dashboard + cluster PNGs run by default
python main.py -y 2026 --centers Fayette:11 Kanawha:12

# Skip cluster detection / cluster PNG on a full solve only (dashboard still runs)
python main.py -y 2026 --no-cluster-analysis

# Rebuild dashboard + cluster PNGs for a locked v1 run (manual / curated workbook)
python main.py -y 2026 --cluster-analysis-only --version v1
```

### Cluster analysis

On a **full solve**, friend cluster detection and visualization run **by default**:

- Detects friend communities using the Louvain method. The same buddy forms always give the same clusters
- Marks each cluster by its friend points, the share of the possible 4 / 2 / 1 buddy points it got: **Good** (75% or more), **OK** (60% or more) or **Needs a look**
- Writes the "needs a look", cluster and roster images listed under [Output](#output)

Pass **`--no-cluster-analysis`** to skip cluster output (the dashboard, adult roster and printed friend scores still run). **`--analyze-clusters`** remains accepted for backward compatibility but is redundant (hidden from **`--help`**).

With **`--cluster-analysis-only`**, cluster analysis always runs using the CSV in the **`--version`** folder.

## Feature summary

- **Configurable centers** — CLI center list with optional per-center crew counts
- **Flexible leader placement** — Adults and Young Adults can be fully pre-assigned, center-only, or fully unassigned; the solver fills blanks
- **Driver / Adult minimum** — At least one `Adult` leader per crew (Young Adults never satisfy this rule)
- **Leader metadata** — Optional `history` / `gender` on crews CSV is loaded directly onto each `Adult` / `YoungAdult` model and powers adult-side objectives and the per-crew Adult-driver minimum
- **Adult friend groups** — Keep labeled groups of leaders at one center
- **Supervision groups** — Cap youth per group per center
- **Anti-buddy lists** — Keep named youth at different centers
- **Validation & normalization** — `validate_clean_data` and `crew_csv_normalize` for repeatable data prep
- **History** — Refresh `historical_crews.csv` after a trip (assignments CSV or vendor raw); see [Refreshing history after a trip](#refreshing-history-after-a-trip)
- **Versioned runs** — each solve writes under `data/results/<year>/vN/`; `--cluster-analysis-only --version vN` re-reads that folder and refreshes dashboard and cluster outputs
