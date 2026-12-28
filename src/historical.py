"""Append finalized assignments workbooks to ``data/clean/historical_crews.csv``.

Rows have three columns: ``name``, ``crew_year`` and ``is_leader``. Whole rows
are deduplicated, so re-runs are idempotent.
"""

from pathlib import Path

import polars as pl


def ensure_historical_leader_column(df: pl.DataFrame) -> pl.DataFrame:
    """Return a frame with ``is_leader`` present, accepting legacy ``is_adult`` header."""
    if 'is_leader' in df.columns:
        return df
    if 'is_adult' in df.columns:
        return df.rename({'is_adult': 'is_leader'})
    raise ValueError(
        "historical crews frame must include an 'is_leader' column (or legacy 'is_adult'); "
        f"got columns {df.columns!r}"
    )


def default_versioned_assignments_path(year: int, *, results_root: Path | str = './data/results') -> Path:
    """Path to the default archival assignments workbook for ``year``.

    Uses ``results/<year>/v1/assignments_<year>.csv``, except ``2025`` uses
    ``v2`` (finalized roster) alongside solver output in ``v1``.
    """
    root = Path(results_root)
    version = 'v2' if year == 2025 else 'v1'
    return root / str(year) / version / f'assignments_{year}.csv'


def assignments_final_to_historical_df(assignments_df: pl.DataFrame, year: int) -> pl.DataFrame:
    """Map assignments workbook rows into ``historical_crews`` columns.

    Rows with blank ``Crew`` are skipped (e.g. unassigned placeholders).

    Trip leaders (``Role`` of ``Adult`` or ``Young Adult``) become ``is_leader`` true;
    ``Youth`` is false.
    """
    required = {'Name', 'Crew', 'Role'}
    missing = required - set(assignments_df.columns)
    if missing:
        raise ValueError(f'assignments CSV missing columns: {sorted(missing)}')
    if year <= 1900:
        raise ValueError(f'year must be plausible, got {year}')

    y = str(year)
    normalized = assignments_df.with_columns(
        crew_str=pl.col('Crew').cast(pl.Utf8).str.strip_chars(),
        name_clean=pl.col('Name').cast(pl.Utf8).str.replace(r'\s+', ' ').str.strip_chars(),
        role_clean=pl.col('Role').cast(pl.Utf8).str.strip_chars(),
    ).filter(pl.col('crew_str').is_not_null() & (pl.col('crew_str') != ''))

    return normalized.with_columns(
        pl.concat_str([pl.col('crew_str'), pl.lit(y)], separator=' ').alias('crew_year'),
        pl.col('role_clean').is_in(['Adult', 'Young Adult']).alias('is_leader'),
    ).select(pl.col('name_clean').alias('name'), pl.col('crew_year'), pl.col('is_leader'))


def append_assignments_final_to_historical(
    year: int,
    *,
    assignments_path: str | Path | None = None,
    historical_path: str | Path | None = None,
    dry_run: bool = False,
) -> pl.DataFrame:
    """Append rows from the versioned assignments workbook into ``historical_crews.csv``.

    De-duplicates on ``(name, crew_year, is_leader)`` after merge. When ``historical_path`` is
    missing, it is created with the new rows only (unless ``dry_run``).

    Args:
        year: Trip year appended to ``crew_year`` (e.g. crew ``F01`` → ``F01 2025``).
        assignments_path: Optional path; default :func:`default_versioned_assignments_path`.
        historical_path: Optional path; default ``./data/clean/historical_crews.csv``.
        dry_run: If true, compute the merged frame but do not write.

    Returns:
        The merged Polars dataframe (same as would be/was written).

    Raises:
        FileNotFoundError: Assignments CSV is missing.
        ValueError: Missing required columns or invalid year.
    """
    assign_path = Path(assignments_path) if assignments_path else default_versioned_assignments_path(year)
    hist_path = Path(historical_path) if historical_path else Path('./data/clean/historical_crews.csv')

    if not assign_path.is_file():
        raise FileNotFoundError(f'Assignments file not found: {assign_path}')

    assignments_df = pl.read_csv(assign_path)
    historical_df = assignments_final_to_historical_df(assignments_df, year)

    if hist_path.is_file():
        existing_df = ensure_historical_leader_column(pl.read_csv(hist_path))
        merged = pl.concat([existing_df, historical_df]).unique()
    else:
        merged = historical_df.unique()

    hist_path.parent.mkdir(parents=True, exist_ok=True)
    if not dry_run:
        merged.write_csv(hist_path)

    return merged
