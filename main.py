"""Crew assignment optimizer entry point.

Two paths:

1. ``python main.py -y 2026`` — build the CP-SAT model and solve; friend cluster
   analysis and PNGs run by default (pass ``--no-cluster-analysis`` to skip).
2. ``python main.py -y 2026 --cluster-analysis-only --version v1`` — skip the solver and re-score
   ``data/results/<year>/vN/assignments_<year>.csv`` for dashboard / cluster
   output (PNG exports are regenerated in that same ``vN`` folder).

Fresh solver writes land under ``data/results/<year>/vN`` with the next unused
integer ``N`` (``v1``, ``v2``, …).
"""

import argparse
import re
from collections import Counter
from collections.abc import Sequence
from pathlib import Path

import polars as pl
from ortools.sat.python import cp_model

from src.analysis import (
    calculate_friend_match_buckets,
    calculate_friend_scores,
    print_crew_assignments,
    status_to_string,
)
from src.assignments import (
    Assignments,
    extract_assignments,
    load_assignments_from_csv,
    synthesize_centers_from_assignments,
)
from src.clustering import analyze_clusters
from src.config import CenterConfig, Config
from src.dashboard import render_center_dashboard
from src.data_loaders import (
    all_friends_are_valid,
    all_parents_are_valid,
    fill_young_adults_from_buddy_forms,
    get_centers_from_adults_df,
    get_historical_youth_leaders,
    get_youth_from_buddy_form_df,
)
from src.linear_program.infeasibility import find_blocking_friend_groups
from src.linear_program.lp_model import create_crew_assignment_model
from src.models import Center, Leader, Youth
from src.roster_images import render_adult_roster
from src.writer import write_results_to_csv

CLEAN_DATA_DIR: Path = Path('./data/clean')
RESULTS_DIR: Path = Path('./data/results')


def normalize_run_version_label(version_arg: str) -> str:
    """Normalize CLI ``version`` into a directory basename ``v1``, ``v2``, …

    Accepts ``1`` or ``01`` → ``v1``, and ``v2`` / ``V2`` → ``v2``.
    """
    raw = version_arg.strip()
    if not raw:
        raise ValueError('Version label cannot be empty.')
    m_digit = re.fullmatch(r'(\d+)', raw)
    if m_digit:
        return f'v{int(m_digit.group(1), 10)}'
    m_v = re.fullmatch(r'[vV](\d+)', raw)
    if m_v:
        return f'v{int(m_v.group(1), 10)}'
    raise ValueError(f'Invalid version {version_arg!r}; expected e.g. v1 or 1.')


def allocate_next_versioned_run_dir(results_base: Path, year: int) -> Path:
    """Create and return ``results_base / <year> / vN`` with the smallest unused ``N``, starting at 1 (``v1``, ``v2``, …).

    Existing sibling directories whose names match ``v`` + digits (e.g. ``v12``)
    bump the allocated version so repeated runs never overwrite prior outputs.
    """
    year_dir = results_base / str(year)
    year_dir.mkdir(parents=True, exist_ok=True)

    highest = 0
    for entry in year_dir.iterdir():
        if not entry.is_dir():
            continue
        m = re.fullmatch(r'v(\d+)', entry.name, flags=re.ASCII)
        if not m:
            continue
        highest = max(highest, int(m.group(1)))

    run_dir = year_dir / f'v{highest + 1}'
    run_dir.mkdir(parents=False)
    return run_dir


def _write_reports(
    year: int,
    run_dir: Path,
    assignments: Assignments,
    youth_list: list[Youth],
    leaders: Sequence[Leader],
    centers: list[Center],
    *,
    include_clusters: bool,
) -> None:
    """Print the summaries and render every image for one run folder."""
    assignments_csv = run_dir / f'assignments_{year}.csv'
    name_to_center = assignments.name_to_center
    center_names = [center.name for center in centers]

    print_crew_assignments(assignments, youth_list, centers)

    friend_scores, average_score = calculate_friend_scores(youth_list, name_to_center, center_names)
    buddy_match_counts = calculate_friend_match_buckets(youth_list, name_to_center, center_names)
    render_center_dashboard(
        assignments_csv=assignments_csv,
        output_path=run_dir / f'center_dashboard_{year}.png',
        year=year,
        friend_scores=friend_scores,
        buddy_match_counts=buddy_match_counts,
    )

    render_adult_roster(run_dir / f'adult_roster_{year}.png', leaders, assignments, centers)

    if include_clusters:
        analyze_clusters(
            youth_list,
            assignments,
            centers,
            year=year,
            output_dir=str(run_dir),
            assignments_csv=assignments_csv,
        )

    print('=' * 50)
    print('Algorithm Friend Scores:')
    print(f'Center scores: {friend_scores}')
    print(f'Average score: {average_score}')


def analyze_existing_assignments(
    year: int,
    youth_list: list[Youth],
    leaders: Sequence[Leader],
    centers: list[Center],
    *,
    version_label: str,
    results_root: Path = RESULTS_DIR,
) -> None:
    """Re-score placements from ``results/<year>/<version>/assignments_<year>.csv`` without solving."""
    print('\n' + '=' * 50)
    print('ANALYZING EXISTING ASSIGNMENTS (--cluster-analysis-only)')
    print('=' * 50)

    run_dir = results_root / str(year) / version_label
    assignments_csv = run_dir / f'assignments_{year}.csv'
    print(f'Source CSV: {assignments_csv}')

    assignments = load_assignments_from_csv(assignments_csv, youth_list, centers)
    if not centers:
        centers = synthesize_centers_from_assignments(assignments)
        synthesized = [(c.name, [crew.name for crew in c.crews]) for c in centers]
        print(f'Centers (synthesized from assignments workbook): {synthesized}')

    print(f'\nRegenerating dashboard and cluster visuals under {run_dir}')
    _write_reports(year, run_dir, assignments, youth_list, leaders, centers, include_clusters=True)


def _configure_solver(cfg: Config) -> cp_model.CpSolver:
    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = cfg.solver_max_time_seconds
    solver.parameters.num_search_workers = cfg.solver_num_workers
    solver.parameters.log_search_progress = cfg.solver_log_progress
    solver.parameters.relative_gap_limit = cfg.solver_relative_gap_limit
    return solver


def run_optimization(
    year: int,
    youth_list: list[Youth],
    centers: list[Center],
    center_only_adults: Sequence[Leader],
    unassigned_adults: Sequence[Leader],
    analyze_clusters_flag: bool,
    cfg: Config | None = None,
) -> None:
    """Run the optimization and optionally analyze clusters."""
    cfg = cfg or Config()

    model, person_crew, adult_crew = create_crew_assignment_model(
        cfg,
        youth_list,
        centers,
        center_only_adults,
        unassigned_adults,
    )

    solver = _configure_solver(cfg)
    status = solver.Solve(model)

    if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        print(f'No solution found. Status: {status_to_string(status)}')
        if status == cp_model.INFEASIBLE:
            blocking_groups = find_blocking_friend_groups(model, cfg.solver_num_workers)
            if blocking_groups:
                print(f'Clearing these friend groups on the crews CSV makes the roster solvable: {blocking_groups}')
        print('Statistics:')
        print(solver.ResponseStats())
        return

    print(f'Solution found! Status: {status_to_string(status)}')
    run_dir = allocate_next_versioned_run_dir(RESULTS_DIR, year)
    print(f'\nWriting run artifacts under {run_dir}')

    assignments = extract_assignments(solver, person_crew, adult_crew, centers)
    preassigned_leaders = [leader for center in centers for crew in center.crews for leader in crew.adults]
    leaders = [*preassigned_leaders, *center_only_adults, *unassigned_adults]
    write_results_to_csv(assignments, youth_list, leaders, centers, run_dir / f'assignments_{year}.csv')

    _write_reports(year, run_dir, assignments, youth_list, leaders, centers, include_clusters=analyze_clusters_flag)


def _parse_cli_run_version(version_raw: str) -> str:
    try:
        return normalize_run_version_label(version_raw)
    except ValueError as e:
        raise argparse.ArgumentTypeError(str(e)) from e


def main() -> None:
    parser = argparse.ArgumentParser(description='Run crew assignment optimization')
    parser.add_argument('-y', '--year', type=int, required=True, help='Year for the crew assignments')
    parser.add_argument(
        '--centers', nargs='*', help='Center specifications in format "CenterName:CrewCount" or "CenterName" (e.g., Fayette:11 Kanawha:12)'
    )
    parser.add_argument(
        '--no-cluster-analysis',
        action='store_true',
        help=(
            'On a full solver run only: skip friend cluster detection and cluster PNG output '
            '(dashboard and friend-score printing still run). Cannot be combined with '
            '--cluster-analysis-only.'
        ),
    )
    parser.add_argument(
        '--analyze-clusters',
        action='store_true',
        help=argparse.SUPPRESS,
    )
    parser.add_argument(
        '--cluster-analysis-only',
        action='store_true',
        help=(
            'Skip optimization; read data/results/<year>/<version>/assignments_<year>.csv '
            'and regenerate dashboard + cluster visuals + friend scores in that folder (requires --version).'
        ),
    )
    parser.add_argument(
        '--version',
        metavar='VN',
        default=None,
        type=_parse_cli_run_version,
        help=(
            'With --cluster-analysis-only: subdirectory under data/results/<year>/, '
            'e.g. v1 or 2 (required there). Ignored during a normal solver run.'
        ),
    )

    args = parser.parse_args()

    year = args.year
    center_specs = args.centers
    cluster_analysis_only = args.cluster_analysis_only
    analyze_clusters_flag = not args.no_cluster_analysis

    if args.version is not None and not cluster_analysis_only:
        parser.error('--version is only used with --cluster-analysis-only.')

    if cluster_analysis_only and args.version is None:
        parser.error('--cluster-analysis-only requires --version (e.g. --version v1).')

    if cluster_analysis_only and args.no_cluster_analysis:
        parser.error(
            '--no-cluster-analysis applies only to full solver runs; '
            'omit it when using --cluster-analysis-only.'
        )

    if args.analyze_clusters and args.no_cluster_analysis:
        parser.error('Cannot combine --analyze-clusters with --no-cluster-analysis.')

    center_configs = None
    if center_specs:
        center_configs = [CenterConfig.parse(s) for s in center_specs]
        print(f'Center configurations: {[(c.name, c.crew_count) for c in center_configs]}')

    adult_crew_df = pl.read_csv(CLEAN_DATA_DIR / f'crews_{year}.csv', infer_schema=False).filter(pl.col('role') != 'Youth')
    youth_df = pl.read_csv(CLEAN_DATA_DIR / f'buddies_{year}.csv')
    youth_list = get_youth_from_buddy_form_df(youth_df)
    centers, center_only_adults, unassigned_adults = get_centers_from_adults_df(adult_crew_df, center_configs)
    pre_placed_leaders = [leader for center in centers for crew in center.crews for leader in crew.adults]
    all_leaders = [*pre_placed_leaders, *center_only_adults, *unassigned_adults]
    fill_young_adults_from_buddy_forms(all_leaders, youth_list)

    historical_path = CLEAN_DATA_DIR / 'historical_crews.csv'
    if historical_path.is_file():
        historical_youth_leaders = get_historical_youth_leaders(pl.read_csv(historical_path))
        for youth in youth_list:
            if youth.name in historical_youth_leaders:
                youth.past_leaders = historical_youth_leaders[youth.name]
    else:
        print(f'No historical crews file at {historical_path}; skipping past-leader exclusions.')

    all_parents_are_valid(youth_df, adult_crew_df)
    leader_names_raw = adult_crew_df['name'].drop_nulls().to_list()
    leader_names_unique = sorted({str(x) for x in leader_names_raw})
    all_friends_are_valid(youth_list, leader_names_unique)

    youth_name_set = {y.name for y in youth_list}
    leader_set = set(leader_names_unique)
    adult_only_buddy_picks = sum(
        1
        for y in youth_list
        for choice in (y.first_choice, y.second_choice, y.third_choice)
        if choice and choice in leader_set and choice not in youth_name_set
    )

    print('\nInitial Data:')
    print(f'Buddy picks referencing Adult/YA leaders (not buddy-roster youths): {adult_only_buddy_picks}')
    print(f'Buddy forms: {len(youth_list)}')
    print(f'Youth with parents: {len([y for y in youth_list if y.parent_name])}')
    print(f'Youth with siblings: {len([y for y in youth_list if y.siblings_list])}')
    print(f'Centers: {[(c.name, len(c.crews)) for c in centers]}')
    if center_only_adults:
        print(f'Center-only leaders (algorithm assigns crew): {len(center_only_adults)}')
    if unassigned_adults:
        print(f'Unassigned leaders (algorithm assigns center & crew): {len(unassigned_adults)}')
    friend_group_sizes = Counter(leader.friend_group for leader in all_leaders if leader.friend_group)
    print(f'Adult friend groups (name: size): {dict(friend_group_sizes)}')

    if cluster_analysis_only:
        retro_label = args.version
        assert retro_label is not None
        analyze_existing_assignments(year, youth_list, all_leaders, centers, version_label=retro_label)
    else:
        run_optimization(
            year,
            youth_list,
            centers,
            center_only_adults,
            unassigned_adults,
            analyze_clusters_flag,
        )


if __name__ == '__main__':
    main()
