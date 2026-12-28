"""Explain an infeasible model by naming the friend groups that block it."""

from ortools.sat.python import cp_model

from src.linear_program.constraints import FRIEND_GROUP_PREFIX


def find_blocking_friend_groups(
    model: cp_model.CpModel, *, num_workers: int, max_seconds_per_group: float = 10.0
) -> list[str]:
    """Return a minimal set of friend groups that together conflict with the other rules.

    Drops one group at a time and leaves it out when the model is still infeasible.
    A group is also returned when its check runs out of time. An empty list means the
    model is infeasible without any friend group.
    """
    trial = model.Clone()
    trial.clear_objective()
    solver = cp_model.CpSolver()
    solver.parameters.num_search_workers = num_workers
    solver.parameters.max_time_in_seconds = max_seconds_per_group

    constraint_names = {constraint.name for constraint in trial.Proto().constraints}
    group_constraints = sorted(name for name in constraint_names if name.startswith(FRIEND_GROUP_PREFIX))

    blocking: list[str] = []
    for group_constraint in group_constraints:
        without_group = trial.Clone()
        for constraint in without_group.Proto().constraints:
            if constraint.name == group_constraint:
                constraint.clear_linear()
        if solver.Solve(without_group) == cp_model.INFEASIBLE:
            trial = without_group
        else:
            blocking.append(group_constraint.removeprefix(FRIEND_GROUP_PREFIX))
    return blocking
