"""Leaders who share a friend group land at the same center."""

import polars as pl
import pytest
from ortools.sat.python import cp_model

from src.assignments import Assignments, extract_assignments
from src.config import CenterConfig, Config
from src.data_loaders import get_centers_from_adults_df
from src.linear_program.infeasibility import find_blocking_friend_groups
from src.linear_program.lp_model import create_crew_assignment_model
from src.models import Youth

CENTERS = [CenterConfig('Alpha', 5), CenterConfig('Beta', 5)]
FREE_AGENTS = [(f'Adult {i} Free', '', '', 'Adult', '') for i in range(5)]


def _group(size: int, center: str = '') -> list[tuple[str, ...]]:
    """Members' names sort between the free agents' names."""
    return [(f'Adult {i} Group', center if i == 0 else '', '', 'Adult', 'Hikers') for i in range(size)]


def _build(rows: list[tuple[str, ...]], youth: list[Youth], **limits: int) -> tuple:
    crews = pl.DataFrame(rows, schema=['name', 'Center', 'Crew', 'role', 'friend_group'], orient='row')
    centers, center_only, unassigned = get_centers_from_adults_df(crews, CENTERS)
    cfg = Config(**{'min_crew_size': 1, 'min_adults_per_crew': 1, 'max_adults_per_crew': 2, **limits})
    return centers, *create_crew_assignment_model(cfg, youth, centers, center_only, unassigned)


def _solve(rows: list[tuple[str, ...]], youth: list[Youth], **limits: int) -> Assignments | None:
    centers, model, person_crew, adult_crew = _build(rows, youth, **limits)
    solver = cp_model.CpSolver()
    solver.parameters.num_search_workers = 4
    if solver.Solve(model) not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        return None
    return extract_assignments(solver, person_crew, adult_crew, centers)


def _youth(name: str, **form: str) -> Youth:
    return Youth(name=name, year='Sr', gender='F', history='V', **form)


def _centers_of(placed: Assignments, suffix: str) -> set[str]:
    return {center for name, (center, _crew) in placed.leaders.items() if name.endswith(suffix)}


@pytest.mark.parametrize('fixed_center', ['', 'Alpha', 'Beta'])
def test_group_of_ten_shares_a_center(fixed_center: str) -> None:
    """Ten members fill one center exactly, so the five free agents must take the other."""
    placed = _solve([*_group(10, fixed_center), *FREE_AGENTS], [])

    assert placed is not None
    group_centers = _centers_of(placed, 'Group')
    assert len(group_centers) == 1
    assert group_centers <= {fixed_center or 'Alpha', fixed_center or 'Beta'}
    assert _centers_of(placed, 'Free') == {'Alpha', 'Beta'} - group_centers


def test_pre_placed_member_pulls_the_group() -> None:
    fixed = ('Pat', 'Beta', 'B01', 'Adult', 'Hikers')
    placed = _solve([fixed, *_group(4), *FREE_AGENTS, ('Extra', '', '', 'Adult', '')], [])
    assert placed is not None and _centers_of(placed, 'Group') == {'Beta'}


def test_members_at_different_centers_raise() -> None:
    rows = [*_group(3, 'Alpha'), ('Pat', 'Beta', 'B01', 'Adult', 'Hikers')]
    with pytest.raises(ValueError, match="'Hikers' has leaders at different centers.*Pat.*Adult 0 Group"):
        _solve(rows, [])


def test_youth_rules_follow_the_group() -> None:
    """Yan is in the group with Kid's parent, so Kid and Yan's buddy pick join the group's center."""
    yan = ('Yan', '', '', 'Young Adult', 'Hikers')
    youth = [_youth('Kid', parent_name='Adult 0 Group'), _youth('Yan', first_choice='Pal'), _youth('Pal')]
    placed = _solve([yan, *_group(5), *FREE_AGENTS], youth)

    assert placed is not None
    centers = {placed.name_to_center[name] for name in ('Yan', 'Kid', 'Pal', 'Adult 0 Group')}
    assert len(centers) == 1


def _members(label: str, size: int) -> list[tuple[str, ...]]:
    return [(f'{label} {i}', '', '', 'Adult', label) for i in range(size)]


@pytest.mark.parametrize(
    ('rows', 'expected'),
    [
        ([*_members('Big', 11), *_members('Small', 3)], ['Big']),
        ([*_members('One', 6), *_members('Three', 6), *_members('Two', 6)], ['One', 'Three', 'Two']),
        ([*_members('Small', 3)], []),
    ],
    ids=['too big for a center', 'only conflict together', 'not the cause'],
)
def test_infeasible_run_names_the_blocking_groups(rows: list[tuple[str, ...]], expected: list[str]) -> None:
    """Each center holds at most ten leaders."""
    _centers, model, _person_crew, _adult_crew = _build(rows, [])
    assert find_blocking_friend_groups(model, num_workers=4) == expected


@pytest.mark.parametrize(('raw', 'expected'), [(' Hikers ', 'Hikers'), (2, '2'), (0, '0'), ('  ', None), (None, None)])
def test_friend_group_label_is_loaded(raw: object, expected: str | None) -> None:
    crews = pl.DataFrame({'name': ['Pat'], 'Center': [''], 'Crew': [''], 'role': ['Adult'], 'friend_group': [raw]})
    _centers, _center_only, unassigned = get_centers_from_adults_df(crews, CENTERS)
    assert unassigned[0].friend_group == expected
