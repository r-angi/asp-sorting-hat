"""The roster, cluster, "needs a look" and adult images written for each run."""

from collections import defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from textwrap import fill

from src.analysis import (
    calculate_buddy_weights_by_name,
    calculate_friend_point_shares,
    find_alone_in_cluster,
    find_missed_first_choices,
    find_split_mutual_pairs,
)
from src.assignments import Assignments, Placement
from src.models import Center, Leader, Youth
from src.table_images import UNKNOWN_FILL, Block, Cell, Table, cell, center_colors, render_tables

# Share of friend points earned. Below OK_SHARE a cluster is marked "Needs a look".
GOOD_SHARE = 0.75
OK_SHARE = 0.60

_GOOD_FILL = '#BFE5C4'
_OK_FILL = '#FBE7A6'
_BAD_FILL = '#F6B8B0'
_WORST_FILL = '#C62F2F'
_NEUTRAL_FILL = '#EEF1F4'

_NAME_WIDTH = 1.65
_CHOICE_LABELS = {'first_choice': '1st', 'second_choice': '2nd', 'third_choice': '3rd'}


class _People:
    """Looks up where people were placed and draws them in their center's color."""

    def __init__(self, assignments: Assignments, centers: Sequence[Center]) -> None:
        self.placements: dict[str, Placement] = assignments.leaders | assignments.youth
        self.colors = center_colors([center.name for center in centers])

    def fill(self, name: str) -> str:
        center = self.placements[name][0] if name in self.placements else None
        return self.colors.get(center, UNKNOWN_FILL) if center else UNKNOWN_FILL

    def name(self, name: str | None, *, bold: bool = False) -> Cell:
        return cell(name, self.fill(name), bold=bold) if name else cell('')

    def names(self, names: Sequence[str]) -> Cell:
        lines = tuple((name, self.fill(name)) for name in names if name)
        return Cell(lines=lines) if lines else cell('')

    def center(self, name: str) -> Cell:
        center = self.placements[name][0] if name in self.placements else 'Not placed'
        return cell(center, self.fill(name))

    def crew(self, name: str) -> Cell:
        crew = self.placements[name][1] if name in self.placements else ''
        return cell(crew, self.fill(name))


def _score_cell(name: str, scores: Mapping[str, float], missed_first_choice: set[str]) -> Cell:
    if name not in scores:
        return cell('')
    score = int(scores[name])
    if name not in missed_first_choice:
        return cell(score, _NEUTRAL_FILL, bold=True)
    fill = _WORST_FILL if score <= 1 else _BAD_FILL
    return cell(score, fill, bold=True)


def _members_by_label(cluster_labels: Mapping[str, str]) -> dict[str, list[str]]:
    """Cluster label to sorted member names, in label order (C1, C2, ...)."""
    members: dict[str, list[str]] = defaultdict(list)
    for name in sorted(cluster_labels):
        members[cluster_labels[name]].append(name)
    ordered_labels = sorted(members, key=lambda label: int(label[1:]))
    return {label: members[label] for label in ordered_labels}


def render_youth_roster(
    output_path: Path,
    youth_list: list[Youth],
    assignments: Assignments,
    centers: list[Center],
    cluster_labels: Mapping[str, str],
) -> None:
    """One row per buddy form, grouped by friend cluster, then by center."""
    people = _People(assignments, centers)
    center_order = list(people.colors)
    name_to_center = assignments.name_to_center
    scores = calculate_buddy_weights_by_name(youth_list, name_to_center)
    missed_youth = find_missed_first_choices(youth_list, name_to_center)
    missed_first_choice = {youth.name for youth in missed_youth}
    youth_by_name = {youth.name: youth for youth in youth_list}

    blocks = []
    for label, members in _members_by_label(cluster_labels).items():
        placed = [name for center in center_order for name in members if name_to_center.get(name) == center]
        not_placed = [name for name in members if name_to_center.get(name) not in center_order]
        rows = []
        for name in [*placed, *not_placed]:
            youth = youth_by_name[name]
            rows.append([
                _score_cell(name, scores, missed_first_choice),
                people.name(name, bold=True),
                people.center(name),
                people.crew(name),
                people.name(youth.first_choice),
                people.name(youth.second_choice),
                people.name(youth.third_choice),
                people.names(youth.parent_names_list),
                people.names(youth.siblings_list),
            ])
        blocks.append(Block(rows=rows, label=label))

    columns = [
        ('Score', 0.55),
        ('Name', _NAME_WIDTH),
        ('Center', 0.95),
        ('Crew', 0.6),
        ('First buddy', _NAME_WIDTH),
        ('Second buddy', _NAME_WIDTH),
        ('Third buddy', _NAME_WIDTH),
        ('Parent', _NAME_WIDTH),
        ('Siblings', _NAME_WIDTH),
    ]
    table = Table(title='', columns=columns, blocks=blocks, label_column=('Cluster', 0.7))
    notes = [
        'Each name is colored by the center that person is at. A buddy in the same color as the youth is a match.',
        'Score: 4 points for the first buddy at the same center, 2 for the second, 1 for the third. The most is 7.',
        'An adult picked as a buddy adds no points.',
        'A red score means the first buddy is at another center. Dark red means a score of 0 or 1.',
    ]
    render_tables(output_path, 'Youth roster by friend cluster', notes, [table], people.colors)


def _cluster_status(share: float | None) -> tuple[str, str]:
    if share is None:
        return 'No youth picks', _NEUTRAL_FILL
    if share >= GOOD_SHARE:
        return 'Good', _GOOD_FILL
    if share >= OK_SHARE:
        return 'OK', _OK_FILL
    return 'Needs a look', _BAD_FILL


def render_cluster_summary(
    output_path: Path,
    youth_list: list[Youth],
    assignments: Assignments,
    centers: list[Center],
    cluster_labels: Mapping[str, str],
) -> None:
    """One row per friend cluster: how well it did and how many youth went to each center."""
    people = _People(assignments, centers)
    name_to_center = assignments.name_to_center
    shares = calculate_friend_point_shares(youth_list, name_to_center, cluster_labels)

    clusters = _members_by_label(cluster_labels)
    # Clusters without youth picks have no share and sort last.
    worst_first = sorted(clusters, key=lambda label: 2.0 if shares[label] is None else shares[label])
    rows = []
    for label in worst_first:
        members = clusters[label]
        share = shares[label]
        status, status_fill = _cluster_status(share)
        share_text = '' if share is None else f'{share:.0%}'
        row = [
            cell(label, bold=True),
            cell(len(members)),
            cell(share_text, status_fill, bold=True),
            cell(status, status_fill, bold=True),
        ]
        for center_name, color in people.colors.items():
            count = sum(name_to_center.get(name) == center_name for name in members)
            is_alone = count == 1 and len(members) > 1
            count_text = '1 (alone)' if is_alone else count
            row.append(cell(count_text, color, bold=True) if count else cell(''))
        rows.append(row)

    columns = [('Cluster', 0.75), ('Youth', 0.65), ('Friend points', 1.1), ('Result', 1.2)]
    columns += [(center_name, 1.05) for center_name in people.colors]
    table = Table(title='', columns=columns, blocks=[Block(rows=rows)])
    notes = [
        'The clusters that did worst are at the top.',
        'Friend points: the share of the points for buddy picks that the cluster got (4, 2 and 1 per youth).',
        f'Good is {GOOD_SHARE:.0%} or more. OK is {OK_SHARE:.0%} or more. Anything lower needs a look.',
        'The colored cells show how many youth went to each center. Fewer colors means less splitting.',
    ]
    render_tables(output_path, 'Where each friend cluster went', notes, [table], people.colors)


def render_needs_a_look(
    output_path: Path,
    youth_list: list[Youth],
    assignments: Assignments,
    centers: list[Center],
    cluster_labels: Mapping[str, str],
) -> None:
    """List the youth someone may want to check or move by hand."""
    people = _People(assignments, centers)
    name_to_center = assignments.name_to_center
    scores = calculate_buddy_weights_by_name(youth_list, name_to_center)

    split_pairs = find_split_mutual_pairs(youth_list, name_to_center)
    pair_rows = [
        [
            people.name(pair.first),
            people.crew(pair.first),
            people.name(pair.second),
            people.crew(pair.second),
            cell(f'{_CHOICE_LABELS[pair.first_picked_as]} and {_CHOICE_LABELS[pair.second_picked_as]}'),
        ]
        for pair in split_pairs
    ]
    pair_columns = [('Youth', _NAME_WIDTH), ('Crew', 0.6), ('Youth', _NAME_WIDTH), ('Crew', 0.6), ('Picks', 1.0)]

    missed_youth = find_missed_first_choices(youth_list, name_to_center)
    missed_names = {youth.name for youth in missed_youth}
    missed_rows = [
        [
            _score_cell(youth.name, scores, missed_names),
            people.name(youth.name),
            people.crew(youth.name),
            people.name(youth.first_choice),
            people.crew(youth.first_choice or ''),
        ]
        for youth in missed_youth
    ]
    missed_columns = [
        ('Score', 0.55), ('Youth', _NAME_WIDTH), ('Crew', 0.6), ('First buddy', _NAME_WIDTH), ('Crew', 0.6),
    ]

    alone_names = find_alone_in_cluster(cluster_labels, name_to_center)
    alone_rows = [[people.name(name), people.crew(name), cell(cluster_labels[name])] for name in alone_names]
    alone_columns = [('Youth', _NAME_WIDTH), ('Crew', 0.6), ('Cluster', 0.75)]

    tables = [
        _list_table('Picked each other, now apart', pair_columns, pair_rows),
        _list_table('First buddy is at another center', missed_columns, missed_rows),
        _list_table('Only one from their cluster', alone_columns, alone_rows),
    ]
    notes = [
        'Youth to check, and maybe move by hand. Each name is colored by the center that person is at.',
        'Score: 4 points for the first buddy at the same center, 2 for the second, 1 for the third. Lowest scores first.',
        'An adult picked as a buddy adds no points.',
    ]
    render_tables(output_path, 'Needs a look', notes, tables, people.colors)


def _list_table(title: str, columns: list[tuple[str, float]], rows: list[list[Cell]]) -> Table:
    blocks = [Block(rows=rows)] if rows else []
    return Table(title=f'{title} ({len(rows)})', columns=columns, blocks=blocks)


def render_adult_roster(
    output_path: Path,
    leaders: Sequence[Leader],
    assignments: Assignments,
    centers: list[Center],
) -> None:
    """Friend groups on the left, then the free agents at each center."""
    people = _People(assignments, centers)
    leader_by_name = {leader.name: leader for leader in leaders}
    friend_groups: dict[str, list[str]] = defaultdict(list)
    free_agents: dict[str, list[str]] = {center.name: [] for center in centers}
    placed_leaders = sorted(assignments.leaders, key=lambda name: (assignments.leaders[name], name))
    for name in placed_leaders:
        leader = leader_by_name.get(name)
        if leader is not None and leader.friend_group:
            friend_groups[leader.friend_group].append(name)
        else:
            free_agents[assignments.leaders[name][0]].append(name)

    def role_cell(name: str) -> Cell:
        leader = leader_by_name.get(name)
        return cell(leader.role if leader else '')

    tables = []
    if friend_groups:
        largest_first = sorted(friend_groups.items(), key=lambda item: (-len(item[1]), item[0]))
        blocks = [
            Block(
                label=fill(f'{group} ({len(names)})', width=15),
                rows=[[people.name(n, bold=True), role_cell(n), people.center(n), people.crew(n)] for n in names],
            )
            for group, names in largest_first
        ]
        columns = [('Name', _NAME_WIDTH), ('Role', 1.0), ('Center', 0.95), ('Crew', 0.6)]
        tables.append(Table(title='Friend groups', columns=columns, blocks=blocks, label_column=('Group', 1.2)))
    for center_name, names in free_agents.items():
        rows = [[people.name(n, bold=True), role_cell(n), people.crew(n)] for n in names]
        free_agent_columns = [('Name', _NAME_WIDTH), ('Role', 1.0), ('Crew', 0.6)]
        tables.append(_list_table(f'Free agents: {center_name}', free_agent_columns, rows))

    notes = ['Each name is colored by the center that person is at. A friend group should be all one color.']
    render_tables(output_path, 'Adult roster', notes, tables, people.colors)
