"""Analysis and console reporting helpers for crew assignments."""

from typing import TypedDict

from ortools.sat.python import cp_model

from src.assignments import Assignments
from src.models import Center, Youth
from src.schema import FRIEND_CHOICE_WEIGHTS

BUDDY_MATCH_BUCKETS: tuple[int, ...] = (0, 1, 2, 3)


class CenterSummary(TypedDict):
    total_youth: int
    total_adults: int
    years: dict[str, int]
    gender: dict[str, int]
    history: dict[str, int]
    friend_score: float


def _percent(count: int, total: int) -> float:
    return round(count / total * 100, 1) if total else 0.0


def matched_choices_by_name(youth_list: list[Youth], name_to_center: dict[str, str]) -> dict[str, list[str]]:
    """Map everyone placed with a buddy form to the choice fields whose pick landed at their center.

    Only picks who also have a buddy form count, so picks of ``Adult`` leaders are ignored.
    """
    centers_with_form = {youth.name: name_to_center[youth.name] for youth in youth_list if youth.name in name_to_center}
    return {
        youth.name: [
            choice
            for choice in FRIEND_CHOICE_WEIGHTS
            if centers_with_form.get(getattr(youth, choice)) == centers_with_form[youth.name]
        ]
        for youth in youth_list
        if youth.name in centers_with_form
    }


def calculate_buddy_weights_by_name(youth_list: list[Youth], name_to_center: dict[str, str]) -> dict[str, float]:
    """Map each placed youth to their summed same-center buddy weight (0 to 7)."""
    matches = matched_choices_by_name(youth_list, name_to_center)
    return {name: float(sum(FRIEND_CHOICE_WEIGHTS[choice] for choice in choices)) for name, choices in matches.items()}


def calculate_buddy_weight_samples(
    youth_list: list[Youth], name_to_center: dict[str, str], center_names: list[str]
) -> tuple[dict[str, list[float]], list[float]]:
    """Buddy weight of every placed youth, grouped by center and overall."""
    weights = calculate_buddy_weights_by_name(youth_list, name_to_center)
    by_center: dict[str, list[float]] = {center: [] for center in center_names}
    for name, weight in weights.items():
        by_center[name_to_center[name]].append(weight)
    return by_center, list(weights.values())


def calculate_friend_scores(
    youth_list: list[Youth], name_to_center: dict[str, str], center_names: list[str]
) -> tuple[dict[str, float], float]:
    """Mean buddy weight per placed youth at each center, and the mean over the whole roster."""
    by_center, overall = calculate_buddy_weight_samples(youth_list, name_to_center, center_names)
    scores = {center: round(sum(weights) / len(weights), 2) if weights else 0.0 for center, weights in by_center.items()}
    average = round(sum(overall) / len(youth_list), 2) if youth_list else 0.0
    return scores, average


def calculate_friend_choice_stats(youth_list: list[Youth], name_to_center: dict[str, str]) -> dict[str, float]:
    """Percent of youth whose 1st / 2nd / 3rd choice friend lands at the same center."""
    matches = matched_choices_by_name(youth_list, name_to_center).values()
    total = len(youth_list)
    stats = {f'{choice}_pct': _percent(sum(choice in m for m in matches), total) for choice in FRIEND_CHOICE_WEIGHTS}
    stats['multiple_friends_pct'] = _percent(sum(len(m) > 1 for m in matches), total)
    return stats


def calculate_first_choice_same_center_pct_by_center(
    youth_list: list[Youth], name_to_center: dict[str, str], center_names: list[str]
) -> tuple[dict[str, float], float]:
    """Percent of placed youth whose first choice shares their center, by center and overall."""
    matches = matched_choices_by_name(youth_list, name_to_center)
    matched_by_center: dict[str, list[bool]] = {center: [] for center in center_names}
    for name, choices in matches.items():
        matched_by_center[name_to_center[name]].append('first_choice' in choices)

    pct_by_center = {center: _percent(sum(matched), len(matched)) for center, matched in matched_by_center.items()}
    matched_overall = sum('first_choice' in choices for choices in matches.values())
    return pct_by_center, _percent(matched_overall, len(matches))


def calculate_friend_match_buckets(
    youth_list: list[Youth], name_to_center: dict[str, str], center_names: list[str]
) -> dict[str, dict[int, int]]:
    """Count the youth at each center with 0, 1, 2 and 3 same-center buddy matches."""
    buckets = {center: dict.fromkeys(BUDDY_MATCH_BUCKETS, 0) for center in center_names}
    for name, choices in matched_choices_by_name(youth_list, name_to_center).items():
        buckets[name_to_center[name]][len(choices)] += 1
    return buckets


def print_crew_assignments(assignments: Assignments, youth_list: list[Youth], centers: list[Center]) -> None:
    """Print full assignment / diversity / friend-choice breakdown to stdout."""
    name_to_center = assignments.name_to_center
    center_names = [center.name for center in centers]
    friend_scores, _ = calculate_friend_scores(youth_list, name_to_center, center_names)

    center_stats: dict[str, CenterSummary] = {}

    for center in centers:
        print(f'\nCenter {center.name}:')
        summary: CenterSummary = {
            'total_youth': 0,
            'total_adults': 0,
            'years': {'Fr': 0, 'So': 0, 'Jr': 0, 'Sr': 0},
            'gender': {'M': 0, 'F': 0},
            'history': {'V': 0, 'N': 0},
            'friend_score': friend_scores[center.name],
        }
        center_stats[center.name] = summary

        for crew in center.crews:
            placement = (center.name, crew.name)
            crew_youth = [youth for youth in youth_list if assignments.youth.get(youth.name) == placement]
            crew_adults = [name for name, placed in assignments.leaders.items() if placed == placement]

            year_counts: dict[str, int] = {}
            gender_counts: dict[str, int] = {}
            history_counts: dict[str, int] = {}
            for y in crew_youth:
                year_counts[y.year] = year_counts.get(y.year, 0) + 1
                gender_counts[y.gender] = gender_counts.get(y.gender, 0) + 1
                history_counts[y.history] = history_counts.get(y.history, 0) + 1
                summary['years'][y.year] = summary['years'].get(y.year, 0) + 1
                summary['gender'][y.gender] = summary['gender'].get(y.gender, 0) + 1
                summary['history'][y.history] = summary['history'].get(y.history, 0) + 1

            print(f'  {crew.name}:')
            print(f'    Youth: {[y.name for y in crew_youth]}')
            print(f'    Adults: {crew_adults}')
            print(f'    Years: {year_counts}')
            print(f'    Gender (M/F): {gender_counts}')
            print(f'    History (vet/new): {history_counts}')

            summary['total_youth'] += len(crew_youth)
            summary['total_adults'] += len(crew_adults)

    print('\n=== Summary Statistics ===')
    total_youth = sum(s['total_youth'] for s in center_stats.values())
    total_adults = sum(s['total_adults'] for s in center_stats.values())

    print('\nOverall Totals:')
    print(f'Total Youth: {total_youth}')
    print(f'Total Adults: {total_adults}')
    print(f'Total Participants: {total_youth + total_adults}')

    friend_stats = calculate_friend_choice_stats(youth_list, name_to_center)
    print('\nFriend Choice Statistics:')
    print(f'Youth with first choice friend: {friend_stats["first_choice_pct"]}%')
    print(f'Youth with second choice friend: {friend_stats["second_choice_pct"]}%')
    print(f'Youth with third choice friend: {friend_stats["third_choice_pct"]}%')
    print(f'Youth with multiple friends: {friend_stats["multiple_friends_pct"]}%')

    print('\nCenter-by-Center Statistics:')
    for center_name, stats in center_stats.items():
        print(f'\n{center_name}:')
        total = stats['total_youth'] + stats['total_adults']
        print(f'  Total Participants: {total}')
        print(f'  Youth: {stats["total_youth"]}, Adults: {stats["total_adults"]}')
        print(f'  Friend Score: {stats["friend_score"]:.2f}')
        print(f'  Years: {stats["years"]}')
        print(f'  Gender: {stats["gender"]}')
        print(f'  History: {stats["history"]}')


def status_to_string(status: int) -> str:
    """Map an OR-Tools CP-SAT status code to its human-readable name."""
    if status == cp_model.OPTIMAL:
        return 'OPTIMAL'
    if status == cp_model.FEASIBLE:
        return 'FEASIBLE'
    if status == cp_model.INFEASIBLE:
        return 'INFEASIBLE'
    if status == cp_model.MODEL_INVALID:
        return 'MODEL_INVALID'
    return 'UNKNOWN'
