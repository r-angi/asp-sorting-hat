"""Young Adults fill a leader spot on a crew, and their buddy form still counts."""

import polars as pl
import pytest
from ortools.sat.python import cp_model

from src.analysis import calculate_buddy_weights_by_name
from src.assignments import Assignments, extract_assignments
from src.config import CenterConfig, Config
from src.data_loaders import fill_young_adults_from_buddy_forms, get_centers_from_adults_df
from src.linear_program.lp_model import create_crew_assignment_model
from src.models import Adult, YoungAdult, Youth
from src.writer import write_results_to_csv

YA_PLACEMENTS = [('Beta', 'B01'), ('Beta', ''), ('', '')]


def _crews(ya_center: str, ya_crew: str) -> pl.DataFrame:
    rows = [(f'Driver {crew}', center, crew, 'Adult') for center, crew in
            (('Alpha', 'A01'), ('Alpha', 'A02'), ('Beta', 'B01'), ('Beta', 'B02'))]
    rows.append(('Yan', ya_center, ya_crew, 'Young Adult'))
    return pl.DataFrame(rows, schema=['name', 'Center', 'Crew', 'role'], orient='row')


def _youth(name: str, **form: object) -> Youth:
    return Youth(name=name, year='Sr', gender='F', history='V', **form)


def _solve(crews: pl.DataFrame, youth: list[Youth], **limits: int) -> tuple[int, Assignments | None]:
    centers, center_only, unassigned = get_centers_from_adults_df(crews)
    cfg = Config(**{'min_crew_size': 1, 'max_crew_size': 4, 'min_adults_per_crew': 1, 'max_adults_per_crew': 2, **limits})
    model, person_crew, adult_crew = create_crew_assignment_model(cfg, youth, centers, center_only, unassigned)
    solver = cp_model.CpSolver()
    solver.parameters.num_search_workers = 4
    status = solver.Solve(model)
    if status == cp_model.INFEASIBLE:
        return status, None
    return status, extract_assignments(solver, person_crew, adult_crew, centers)


@pytest.mark.parametrize(('center', 'crew'), YA_PLACEMENTS)
def test_buddy_form_applies_to_the_leader_spot(center: str, crew: str) -> None:
    """Yan's pick and anti-buddy both follow the one crew Yan leads."""
    youth = [_youth('Yan', first_choice='Pal', anti_buddy='Foe'), _youth('Pal'), _youth('Foe')]
    _status, placed = _solve(_crews(center, crew), youth)

    assert placed is not None
    assert set(placed.youth) == {'Pal', 'Foe'}
    yan_center, yan_crew = placed.leaders['Yan']
    assert yan_center == (center or yan_center) and yan_crew == (crew or yan_crew)
    assert placed.youth['Pal'][0] == yan_center and placed.youth['Pal'][1] != yan_crew
    assert placed.youth['Foe'][0] != yan_center
    assert calculate_buddy_weights_by_name(youth, placed.name_to_center)['Yan'] == 4.0


@pytest.mark.parametrize(('center', 'crew'), YA_PLACEMENTS)
def test_young_adult_counts_once_toward_crew_size(center: str, crew: str) -> None:
    """Four drivers, Yan and three youth fill four crews of two exactly."""
    youth = [_youth('Yan'), _youth('One'), _youth('Two'), _youth('Three')]
    status, _placed = _solve(_crews(center, crew), youth, min_crew_size=2, max_crew_size=2)
    assert status == cp_model.OPTIMAL


def test_young_adult_may_lead_with_a_past_leader() -> None:
    youth = [_youth('Yan', past_leaders=['Driver B01'])]
    _status, placed = _solve(_crews('Beta', 'B01'), youth)
    assert placed is not None and placed.leaders['Yan'] == ('Beta', 'B01')


@pytest.mark.parametrize(
    'form',
    [
        {'parent_name': 'Driver B01'},
        {'first_choice': 'Driver B01'},
        {'first_choice': 'Driver A01'},
        {'first_choice': 'Yui'},
        {'siblings': 'Yui'},
        {'anti_buddy': 'Yui'},
    ],
)
def test_rules_between_two_pre_placed_people_are_skipped(form: dict[str, str]) -> None:
    """Yan and Yui are both fixed to B01, so their forms cannot make the roster infeasible."""
    yui = pl.DataFrame({'name': ['Yui'], 'Center': ['Beta'], 'Crew': ['B01'], 'role': ['Young Adult']})
    crews = pl.concat([_crews('Beta', 'B01'), yui])
    _status, placed = _solve(crews, [_youth('Yan', **form), _youth('Yui')], max_adults_per_crew=3)
    assert placed is not None


def test_pre_placed_siblings_may_be_at_different_centers() -> None:
    yui = pl.DataFrame({'name': ['Yui'], 'Center': ['Alpha'], 'Crew': ['A01'], 'role': ['Young Adult']})
    crews = pl.concat([_crews('Beta', 'B01'), yui])
    _status, placed = _solve(crews, [_youth('Yan', siblings='Yui'), _youth('Yui', siblings='Yan')])
    assert placed is not None


def test_pre_placed_young_adult_still_repels_a_youth_who_picks_them() -> None:
    _status, placed = _solve(_crews('Beta', 'B01'), [_youth('Yan'), _youth('Pal', first_choice='Yan')])
    assert placed is not None and placed.youth['Pal'] == ('Beta', 'B02')


@pytest.mark.parametrize(
    ('leader', 'expected'),
    [
        (YoungAdult(name='Yan'), ('F', 'V')),
        (YoungAdult(name='Yan', gender='M'), ('M', 'V')),
        (YoungAdult(name='Yan', history='N'), ('F', 'N')),
        (YoungAdult(name='No Form'), (None, None)),
        (Adult(name='Yan'), (None, None)),
    ],
)
def test_buddy_form_fills_only_blank_details(leader: Adult | YoungAdult, expected: tuple[str | None, str | None]) -> None:
    fill_young_adults_from_buddy_forms([leader], [_youth('Yan')])
    assert (leader.gender, leader.history) == expected


def test_new_pre_placed_leader_without_a_possible_vet_names_the_crew() -> None:
    history = pl.when(pl.col('name') == 'Yan').then(pl.lit('N')).alias('history')
    with pytest.raises(ValueError, match=r"Beta/B01.*'Yan'"):
        _solve(_crews('Beta', 'B01').with_columns(history), [])


def test_results_csv_lists_young_adult_once(tmp_path) -> None:
    crews = _crews('Beta', 'B01')
    youth = [_youth('Yan', first_choice='Pal'), _youth('Pal')]
    _status, placed = _solve(crews, youth)
    centers, _, _ = get_centers_from_adults_df(crews)
    leaders = [leader for center in centers for crew in center.crews for leader in crew.adults]

    assert placed is not None
    write_results_to_csv(placed, youth, leaders, centers, tmp_path / 'out.csv')
    roles = pl.read_csv(tmp_path / 'out.csv').filter(pl.col('Name') == 'Yan')['Role'].to_list()
    assert roles == ['Young Adult']


@pytest.mark.parametrize(
    ('leader', 'configs', 'message'),
    [
        (('', 'A01'), None, r"Crew but no Center.*'Yan'"),
        (('Alpha', 'A05'), [CenterConfig('Alpha', 2), CenterConfig('Beta', 2)], r'Yan \(Alpha/A05\)'),
    ],
)
def test_loader_rejects_leaders_it_cannot_place(
    leader: tuple[str, str], configs: list[CenterConfig] | None, message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        get_centers_from_adults_df(_crews(*leader), configs)


@pytest.mark.parametrize('configs', [None, [CenterConfig('Alpha'), CenterConfig('Beta'), CenterConfig('Gamma')]])
def test_center_without_crews_names_the_center(configs: list[CenterConfig] | None) -> None:
    centers, center_only, unassigned = get_centers_from_adults_df(_crews('Gamma', ''), configs)
    with pytest.raises(ValueError, match=r'Gamma.*--centers Gamma:'):
        create_crew_assignment_model(Config(), [], centers, center_only, unassigned)
