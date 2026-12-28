"""Final placements, read from a solved model or a saved assignments CSV."""

from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import polars as pl
from ortools.sat.python import cp_model

from src.linear_program.context import AdultCrewVars, PersonCrewVars
from src.models import Center, Crew, Youth

type Placement = tuple[str, str]


@dataclass(frozen=True)
class Assignments:
    """Maps each placed person to ``(center, crew)``.

    Youth and leaders are kept apart so a name on both rosters keeps both placements.
    """

    youth: dict[str, Placement]
    leaders: dict[str, Placement]

    @property
    def youth_centers(self) -> dict[str, str]:
        return {name: center for name, (center, _crew) in self.youth.items()}

    @property
    def name_to_center(self) -> dict[str, str]:
        everyone = self.leaders | self.youth
        return {name: center for name, (center, _crew) in everyone.items()}


def extract_assignments(
    solver: cp_model.CpSolver,
    person_crew: PersonCrewVars,
    adult_crew: AdultCrewVars,
    centers: list[Center],
) -> Assignments:
    """Read every placement from a solved model, including pre-placed leaders."""
    fixed_leaders = {
        leader.name: (center.name, crew.name) for center in centers for crew in center.crews for leader in crew.adults
    }
    placed_leaders = {name: (center, crew) for (name, center, crew), var in adult_crew.items() if solver.Value(var)}
    youth = {name: (center, crew) for (name, center, crew), var in person_crew.items() if solver.Value(var)}
    return Assignments(youth=youth, leaders=fixed_leaders | placed_leaders)


def load_assignments_from_csv(
    assignments_csv: Path,
    youth_list: list[Youth],
    centers: list[Center],
) -> Assignments:
    """Load a saved assignments workbook.

    When ``centers`` is non-empty, rows whose ``(Center, Crew)`` it does not contain
    are skipped as typos. Youth who are not on the buddy roster are skipped too.
    """
    if not assignments_csv.is_file():
        raise FileNotFoundError(
            f'Assignments CSV not found: {assignments_csv}. '
            'Solve first to populate data/results/<year>/vN/assignments_<year>.csv, '
            'or pass matching --year and --cluster-analysis-only --version vN.'
        )
    assignments_df = pl.read_csv(assignments_csv).with_columns(
        pl.col('Center').cast(pl.Utf8, strict=False),
        pl.col('Crew').cast(pl.Utf8, strict=False),
    )
    youth_names = {y.name for y in youth_list}
    valid_placements = {(center.name, crew.name) for center in centers for crew in center.crews}

    assignments = Assignments(youth={}, leaders={})
    for row in assignments_df.iter_rows(named=True):
        name, placement = row['Name'], (row['Center'], row['Crew'])
        if not all(placement) or (valid_placements and placement not in valid_placements):
            continue
        if row['Role'] != 'Youth':
            assignments.leaders[name] = placement
        elif name in youth_names:
            assignments.youth[name] = placement
    return assignments


def synthesize_centers_from_assignments(assignments: Assignments) -> list[Center]:
    """Rebuild the center and crew names when the crews CSV places no leader on a crew."""
    crews_by_center: dict[str, set[str]] = defaultdict(set)
    for center, crew in [*assignments.youth.values(), *assignments.leaders.values()]:
        crews_by_center[center].add(crew)
    return [
        Center(name=center, crews=[Crew(name=crew) for crew in sorted(crews)])
        for center, crews in sorted(crews_by_center.items())
    ]
