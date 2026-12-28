"""Build the CP-SAT crew-assignment model.

The model is constructed sparsely: ``person_crew`` only contains Booleans for
``(youth, center, crew)`` triples a youth could legally land on, given parent
/ past-leader / sibling constraints. ``constraints.py`` covers the rules that
depend on where the solver places a leader.

``at_center`` and ``leader_at_center`` map ``(name, center)`` to one BoolVar (or
a constant), and every constraint and objective that asks "is this person at
this center?" reads them.

All helpers receive a single ``ModelContext`` (built once here, passed through
unchanged); no helper needs to know about siblings of its parameters.
"""

from collections.abc import Sequence
from typing import cast

from ortools.sat.python import cp_model

from src.config import Config
from src.linear_program.adult_placement import build_adult_buddy_placement_map
from src.linear_program.constraints import (
    add_one_crew_per_youth,
    assign_center_only_adults,
    assign_unassigned_adults,
    break_symmetry_unassigned_adults,
    enforce_anti_buddy_constraint,
    enforce_crew_headcount,
    enforce_driver_per_crew,
    enforce_friend_center_constraint,
    enforce_friend_group_center_constraint,
    enforce_friend_separation_constraint,
    enforce_leader_crew_separation_constraint,
    enforce_new_requires_vet,
    enforce_parent_center_constraint,
    enforce_sibling_center_constraint,
    enforce_sibling_crew_separation_constraint,
    enforce_supervision_group_limit,
)
from src.linear_program.context import (
    AdultCrewVars,
    AtCenterMap,
    EligibilityMap,
    ModelContext,
    PersonCrewVars,
)
from src.linear_program.objectives import (
    ObjectiveTerm,
    add_adult_leader_gender_objectives,
    add_adult_leader_history_objectives,
    add_center_gender_diversity_objectives,
    add_center_history_diversity_objectives,
    add_center_year_diversity_objectives,
    add_friend_preference_objectives,
    add_gender_diversity_objectives,
    add_history_diversity_objectives,
    add_year_diversity_objectives,
)
from src.models import Center, Leader, PlacementMode, Youth


def _build_leader_feasible_centers(
    centers: list[Center],
    center_only_adults: Sequence[Leader] | None = None,
    unassigned_adults: Sequence[Leader] | None = None,
) -> dict[str, set[str]]:
    """Map every leader name to the set of centers they could land at.

    - FIXED (pre-placed in ``crew.adults``) → ``{center.name}``.
    - CENTER_ONLY (``fixed_center`` set, crew solver-decided) → ``{fixed_center}``.
    - UNASSIGNED (no fixed center) → copy of every configured center (copied per
      leader so entries are never accidentally aliased).

    Used by :func:`_compute_eligibility` to intersect a youth's allowed centers
    across all of their parents without raising on parents whose center is still
    a solver decision.
    """
    all_centers = {c.name for c in centers}

    feasible: dict[str, set[str]] = {}
    for center in centers:
        for crew in center.crews:
            for leader in crew.adults:
                feasible[leader.name] = {center.name}
    for leader in center_only_adults or []:
        if leader.fixed_center is None:
            continue
        feasible.setdefault(leader.name, {leader.fixed_center})
    for leader in unassigned_adults or []:
        feasible.setdefault(leader.name, set(all_centers))
    return feasible


def _compute_eligibility(
    youth_list: list[Youth],
    centers: list[Center],
    leader_feasible_centers: dict[str, set[str]],
    young_adults: set[str],
    pre_placed: set[str],
) -> EligibilityMap:
    """Return ``{youth_name: [(center, crew), ...]}`` of legal placements per youth.

    Eligibility prunes ``(center, crew)`` pairs that hard constraints would force
    to zero anyway:

    - **Parent center**: youth restricted to the intersection of every parent's
      feasible center set. FIXED / CENTER_ONLY parents contribute a single
      center; UNASSIGNED parents contribute every center (the runtime
      :func:`enforce_parent_center_constraint` ties youth-at-center to the
      parent's solver-chosen center).
    - **Parents and past leaders**: any crew with a pre-placed one is excluded.
      :func:`enforce_leader_crew_separation_constraint` covers solver-placed ones.
    - **Siblings**: each youth's eligible centers are intersected (transitively)
      with every sibling's, so the sibling-center constraint never has to compare
      across centers neither youth could reach.
    - **Young Adults**: limited to their placement on the crews CSV. A pre-placed
      one keeps exactly that crew.

    An empty list is allowed (the solver then reports infeasibility via the
    ``add_one_crew_per_youth`` constraint).
    """
    youth_dict = {y.name: y for y in youth_list}
    all_centers = {c.name for c in centers}

    allowed_centers: dict[str, set[str]] = {}
    for y in youth_list:
        own_centers = leader_feasible_centers[y.name] if y.name in young_adults else all_centers
        if y.name in pre_placed:
            allowed_centers[y.name] = own_centers
            continue

        if y.parent_names_list:
            parents_feasible: list[set[str]] = []
            for parent in y.parent_names_list:
                feasible = leader_feasible_centers.get(parent)
                if feasible is None:
                    raise ValueError(
                        f'Parent {parent!r} not found among any leaders for {y.name!r}'
                    )
                parents_feasible.append(feasible)
            allowed_centers[y.name] = set.intersection(own_centers, *parents_feasible)
        else:
            allowed_centers[y.name] = own_centers

    changed = True
    while changed:
        changed = False
        for y in youth_list:
            sibs = [s for s in y.siblings_list if s in youth_dict]
            if not sibs or y.name in pre_placed:
                continue
            shared = set(allowed_centers[y.name])
            for sib in sibs:
                shared &= allowed_centers[sib]
            if shared != allowed_centers[y.name]:
                allowed_centers[y.name] = shared
                changed = True

    eligibility: EligibilityMap = {}
    for y in youth_list:
        parents = set(y.parent_names_list)
        past = set(y.past_leaders)
        keys: list[tuple[str, str]] = []
        for center in centers:
            if center.name not in allowed_centers[y.name]:
                continue
            for crew in center.crews:
                names = crew.adult_names
                if y.name in pre_placed:
                    if y.name in names:
                        keys.append((center.name, crew.name))
                    continue
                if past & names:
                    continue
                if parents & names:
                    continue
                keys.append((center.name, crew.name))
        eligibility[y.name] = keys

    return eligibility


def _build_at_center(
    model: cp_model.CpModel,
    crew_vars: PersonCrewVars | AdultCrewVars,
    names: list[str],
    centers: list[Center],
) -> AtCenterMap:
    """Map ``(name, center name)`` to a BoolVar, or ``0`` when the person has no crew variable there."""
    at_center: AtCenterMap = {}
    for name in names:
        for center in centers:
            keys = [(name, center.name, crew.name) for crew in center.crews]
            center_vars = [crew_vars[key] for key in keys if key in crew_vars]
            if not center_vars:
                at_center[(name, center.name)] = 0
                continue
            present = model.NewBoolVar(f'{name}_at_{center.name}')
            model.Add(sum(center_vars) == present)
            at_center[(name, center.name)] = present
    return at_center


def _build_person_crew(
    model: cp_model.CpModel,
    youth_list: list[Youth],
    eligibility: EligibilityMap,
    adult_crew: AdultCrewVars,
    young_adults: set[str],
) -> PersonCrewVars:
    """Allocate one BoolVar per eligible (youth, center, crew) triple.

    A Young Adult the solver places reuses their ``adult_crew`` variables, so their
    buddy form and their leader spot always resolve to the same crew.
    """
    person_crew: PersonCrewVars = {}
    for y in youth_list:
        for center_name, crew_name in eligibility[y.name]:
            key = (y.name, center_name, crew_name)
            if y.name in young_adults and key in adult_crew:
                person_crew[key] = adult_crew[key]
                continue
            person_crew[key] = model.NewBoolVar(f'person_{y.name}_center_{center_name}_crew_{crew_name}')
    return person_crew


def _build_adult_crew(
    model: cp_model.CpModel,
    centers: list[Center],
    centers_by_name: dict[str, Center],
    center_only_leaders: list[Leader],
    unassigned_leaders: list[Leader],
) -> AdultCrewVars:
    """Allocate adult_crew BoolVars: center-only restricted to one center, others everywhere."""
    centers_without_crews = sorted(
        {
            leader.fixed_center
            for leader in center_only_leaders
            if leader.fixed_center is not None
            and (leader.fixed_center not in centers_by_name or not centers_by_name[leader.fixed_center].crews)
        }
    )
    if centers_without_crews:
        raise ValueError(
            f'Leaders are assigned to centers with no known crews: {centers_without_crews}. '
            f'Set the crew count for each, e.g. --centers {centers_without_crews[0]}:11'
        )

    adult_crew: AdultCrewVars = {}
    for leader in center_only_leaders:
        assert leader.fixed_center is not None
        center = centers_by_name[leader.fixed_center]
        for crew in center.crews:
            adult_crew[(leader.name, center.name, crew.name)] = model.NewBoolVar(
                f'adult_{leader.name}_center_{center.name}_crew_{crew.name}'
            )
    for leader in unassigned_leaders:
        for center in centers:
            for crew in center.crews:
                adult_crew[(leader.name, center.name, crew.name)] = model.NewBoolVar(
                    f'adult_{leader.name}_center_{center.name}_crew_{crew.name}'
                )
    return adult_crew


def create_crew_assignment_model(
    cfg: Config,
    youth_list: list[Youth],
    centers: list[Center],
    center_only_adults: Sequence[Leader] | None = None,
    unassigned_adults: Sequence[Leader] | None = None,
) -> tuple[cp_model.CpModel, PersonCrewVars, AdultCrewVars]:
    """Build the CP-SAT model for a crew-assignment run.

    ``Adult`` and ``YoungAdult`` instances are the source of truth for leader
    metadata (role / gender / history); the previous ``leader_info`` sidecar is
    gone. Pre-assigned leaders live inside ``crew.adults``; flexible leaders are
    passed via ``center_only_adults`` (CENTER_ONLY placement) and
    ``unassigned_adults`` (UNASSIGNED placement). Both pools may contain Adult
    or Young Adult rows; only ``role == 'Adult'`` satisfies the per-crew driver
    minimum.

    Returns ``(model, person_crew, adult_crew)``. ``person_crew`` is sparse: only
    eligible ``(youth, center, crew)`` triples have a Boolean — callers should
    use ``person_crew.get(key, 0)`` (or ``key in person_crew``) when iterating
    arbitrary triples. Young Adults with a buddy form are leaders, so they are
    found in ``adult_crew`` or ``crew.adults`` instead.
    """
    flex_center_only: list[Leader] = list(center_only_adults) if center_only_adults else []
    flex_unassigned: list[Leader] = list(unassigned_adults) if unassigned_adults else []

    print(f'Buddy forms: {len(youth_list)}')
    print(f'Centers: {[c.name for c in centers]}')
    print(f'Total crews: {sum(len(c.crews) for c in centers)}')
    if flex_center_only:
        print(f'Center-only leaders: {len(flex_center_only)}')
    if flex_unassigned:
        print(f'Unassigned leaders: {len(flex_unassigned)}')

    model = cp_model.CpModel()

    centers_by_name = {c.name: c for c in centers}
    leaders_by_name = build_adult_buddy_placement_map(centers, flex_center_only, flex_unassigned)
    form_names = {youth.name for youth in youth_list}
    young_adults = {name for name, a in leaders_by_name.items() if a.role == 'Young Adult' and name in form_names}
    pre_placed = {name for name in young_adults if leaders_by_name[name].placement == PlacementMode.FIXED}
    # Young Adults lead alongside their past leaders, so that rule does not apply to them.
    youth_list = [
        youth.model_copy(update={'past_leaders': []}) if youth.name in young_adults else youth for youth in youth_list
    ]

    leader_feasible_centers = _build_leader_feasible_centers(centers, flex_center_only, flex_unassigned)
    eligibility = _compute_eligibility(youth_list, centers, leader_feasible_centers, young_adults, pre_placed)
    adult_crew = _build_adult_crew(
        model, centers, centers_by_name, flex_center_only, flex_unassigned
    )
    person_crew = _build_person_crew(model, youth_list, eligibility, adult_crew, young_adults)
    youth_names = [youth.name for youth in youth_list]
    at_center = _build_at_center(model, person_crew, youth_names, centers)

    unassigned_names = [leader.name for leader in flex_unassigned]
    leader_at_center = _build_at_center(model, adult_crew, unassigned_names, centers)
    for leader in leaders_by_name.values():
        if leader.placement == PlacementMode.UNASSIGNED:
            continue
        for center in centers:
            leader_at_center[(leader.name, center.name)] = int(leader.fixed_center == center.name)

    ctx = ModelContext(
        cfg=cfg,
        model=model,
        youth_list=youth_list,
        regular_youth=[y for y in youth_list if y.name not in young_adults],
        pre_placed=pre_placed,
        youth_dict={y.name: y for y in youth_list},
        centers=centers,
        centers_by_name=centers_by_name,
        center_only_adults=flex_center_only,
        unassigned_adults=flex_unassigned,
        leaders_by_name=leaders_by_name,
        person_crew=person_crew,
        adult_crew=adult_crew,
        at_center=at_center,
        leader_at_center=leader_at_center,
    )

    add_one_crew_per_youth(ctx)
    enforce_leader_crew_separation_constraint(ctx)
    enforce_parent_center_constraint(ctx)
    enforce_sibling_center_constraint(ctx)
    enforce_sibling_crew_separation_constraint(ctx)
    enforce_friend_separation_constraint(ctx)
    enforce_friend_center_constraint(ctx)
    enforce_supervision_group_limit(ctx)
    enforce_anti_buddy_constraint(ctx)

    if flex_center_only:
        assign_center_only_adults(ctx)
    if flex_unassigned:
        assign_unassigned_adults(ctx)

    enforce_friend_group_center_constraint(ctx)
    enforce_crew_headcount(ctx)
    enforce_driver_per_crew(ctx)
    enforce_new_requires_vet(ctx)
    break_symmetry_unassigned_adults(ctx)

    softness = cfg.center_balance_softness
    non_center_terms: list[ObjectiveTerm] = [
        *add_friend_preference_objectives(ctx),
        *add_gender_diversity_objectives(ctx),
        *add_year_diversity_objectives(ctx),
        *add_history_diversity_objectives(ctx),
        *add_adult_leader_gender_objectives(ctx),
        *add_adult_leader_history_objectives(ctx),
    ]
    center_terms: list[ObjectiveTerm] = [
        *add_center_gender_diversity_objectives(ctx),
        *add_center_year_diversity_objectives(ctx),
        *add_center_history_diversity_objectives(ctx),
    ]
    scaled_non_center = [cast(ObjectiveTerm, softness * term) for term in non_center_terms]
    objective_terms: list[ObjectiveTerm] = [*scaled_non_center, *center_terms]

    model.Maximize(sum(objective_terms))

    youth_crew = {key: var for key, var in person_crew.items() if key[0] not in young_adults}
    return model, youth_crew, adult_crew


__all__: tuple[str, ...] = ('create_crew_assignment_model',)
