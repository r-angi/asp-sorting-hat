"""Explain an infeasible model by naming the friend groups that block it."""

from typing import Final

from ortools.sat.python import cp_model

from src.linear_program.constraints import FRIEND_GROUP_PREFIX

MAX_SECONDS: Final[float] = 20.0


def find_blocking_friend_groups(model: cp_model.CpModel, num_workers: int) -> list[str]:
    """Return friend groups that make the model solvable when cleared, as few as the time limit allows.

    An empty list means no solution was found even with every friend group cleared.
    """
    trial = model.Clone()
    trial.clear_objective()
    kept: dict[str, cp_model.IntVar] = {}
    for constraint in trial.Proto().constraints:
        if not constraint.name.startswith(FRIEND_GROUP_PREFIX):
            continue
        group_name = constraint.name.removeprefix(FRIEND_GROUP_PREFIX)
        if group_name not in kept:
            kept[group_name] = trial.NewBoolVar(f'keep_{group_name}')
        group_index = kept[group_name].Index()
        constraint.enforcement_literal.append(group_index)
    if not kept:
        return []
    groups_kept = sum(kept.values())
    trial.Maximize(groups_kept)

    solver = cp_model.CpSolver()
    solver.parameters.num_search_workers = num_workers
    solver.parameters.max_time_in_seconds = MAX_SECONDS
    status = solver.Solve(trial)
    if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        return []
    return sorted(name for name, keep in kept.items() if not solver.Value(keep))
