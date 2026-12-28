"""Tests for friend clustering, the lists behind the images, and the images themselves."""

from pathlib import Path

import pytest

from src.analysis import (
    SplitPair,
    calculate_friend_point_shares,
    find_alone_in_cluster,
    find_missed_first_choices,
    find_split_mutual_pairs,
)
from src.assignments import Assignments
from src.clustering import analyze_clusters, community_louvain, detect_friend_clusters
from src.models import Adult, Center, Crew, Youth, YoungAdult
from src.roster_images import render_adult_roster


def _youth(name: str, first: str | None = None, second: str | None = None, third: str | None = None, **kw) -> Youth:
    return Youth(
        name=name, year='Fr', gender='F', history='N', first_choice=first, second_choice=second, third_choice=third, **kw
    )


ROSTER = [
    _youth('Alice', 'Bob', 'Cara', parent_name='Pat', siblings='Bob|Cara'),
    _youth('Bob', 'Alice'),
    _youth('Cara', 'Dana', 'Alice', 'Bob'),
    _youth('Dana', 'Pat', 'Cara'),
    _youth('Eve', 'Pat'),
]
LEADERS = [Adult(name='Pat', friend_group='Hikers'), Adult(name='Quinn', friend_group='Hikers'), YoungAdult(name='Yael')]
CENTERS = [Center(name='West', crews=[Crew(name='W1')]), Center(name='East', crews=[Crew(name='E1')])]
ASSIGNMENTS = Assignments(
    youth={
        'Alice': ('West', 'W1'), 'Bob': ('West', 'W1'), 'Cara': ('East', 'E1'), 'Dana': ('East', 'E1'), 'Eve': ('East', 'E1'),
    },
    leaders={'Pat': ('West', 'W1'), 'Quinn': ('West', 'W1'), 'Yael': ('East', 'E1')},
)
NAME_TO_CENTER = ASSIGNMENTS.name_to_center


@pytest.mark.parametrize('names', [['A', 'B', 'C'], ['B', 'C', 'A']])
def test_mutual_picks_add_up_in_any_row_order(names: list[str], monkeypatch: pytest.MonkeyPatch) -> None:
    youth = {'A': _youth('A', 'B'), 'B': _youth('B', 'C', None, 'A'), 'C': _youth('C')}
    graphs = []
    monkeypatch.setattr(community_louvain, 'best_partition', lambda graph, **_: graphs.append(graph))

    detect_friend_clusters([youth[name] for name in names])

    assert graphs[0]['A']['B']['weight'] == 5
    assert graphs[0]['B']['C']['weight'] == 4


def test_clusters_are_the_same_on_every_run_and_in_any_row_order() -> None:
    size = 60
    youth_list = [_youth(f'Y{i}', f'Y{i * 7 % size}', f'Y{(i + 1) % size}', f'Y{(i * i + 3) % size}') for i in range(size)]

    expected = detect_friend_clusters(youth_list)

    assert all(detect_friend_clusters(youth_list) == expected for _ in range(5))
    assert detect_friend_clusters(youth_list[::-1]) == expected


def test_split_pairs_lists_only_mutual_picks_at_different_centers() -> None:
    assert find_split_mutual_pairs(ROSTER, NAME_TO_CENTER) == [
        SplitPair('Alice', 'Cara', 'second_choice', 'second_choice'),
    ]


def test_missed_first_choices_include_leader_picks_and_sort_by_score() -> None:
    missed = find_missed_first_choices(ROSTER, NAME_TO_CENTER)
    assert [youth.name for youth in missed] == ['Eve', 'Dana']


def test_alone_in_cluster_ignores_clusters_of_one() -> None:
    labels = {'Alice': 'C1', 'Bob': 'C1', 'Cara': 'C1', 'Dana': 'C2', 'Eve': 'C3'}
    assert find_alone_in_cluster(labels, NAME_TO_CENTER) == ['Cara']


def test_friend_point_share_counts_only_picks_with_a_buddy_form() -> None:
    labels = {'Alice': 'C1', 'Bob': 'C1', 'Cara': 'C1', 'Dana': 'C1', 'Eve': 'C2'}
    # Earned: Alice 4, Bob 4, Cara 4, Dana 2. Possible: Alice 6, Bob 4, Cara 7, Dana 2.
    assert calculate_friend_point_shares(ROSTER, NAME_TO_CENTER, labels) == {'C1': pytest.approx(14 / 19), 'C2': None}


def test_every_image_is_written(tmp_path: Path) -> None:
    analyze_clusters(ROSTER, ASSIGNMENTS, CENTERS, year=2026, output_dir=str(tmp_path))
    render_adult_roster(tmp_path / 'adult_roster_2026.png', LEADERS, ASSIGNMENTS, CENTERS)

    image_names = {path.name for path in tmp_path.iterdir() if path.stat().st_size > 2000}
    assert image_names == {
        'needs_a_look_2026.png', 'cluster_analysis_2026.png', 'cluster_roster_2026.png', 'adult_roster_2026.png',
    }
