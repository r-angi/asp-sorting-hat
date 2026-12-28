"""Write final assignments to a CSV."""

from pathlib import Path

import polars as pl

from src.assignments import Assignments, Placement
from src.models import Center, Leader, Youth


def _row(placement: Placement, person: Youth | Leader, year: str) -> dict[str, str]:
    center_name, crew_name = placement
    return {
        'Center': center_name,
        'Crew': crew_name,
        'Name': person.name,
        'Role': person.role,
        'Gender': person.gender or '',
        'Year': year,
        'History': person.history or '',
    }


def write_results_to_csv(
    assignments: Assignments,
    youth_list: list[Youth],
    leaders: list[Leader],
    centers: list[Center],
    output_file: Path,
) -> None:
    """Emit one row per placed person, grouped by crew with youth first."""
    rows: list[dict[str, str]] = []
    for center in centers:
        for crew in center.crews:
            placement = (center.name, crew.name)
            rows += [_row(placement, y, y.year) for y in youth_list if assignments.youth.get(y.name) == placement]
            rows += [_row(placement, a, '') for a in leaders if assignments.leaders.get(a.name) == placement]

    pl.DataFrame(rows).write_csv(output_file)
    print(f'\nResults written to {output_file}')
