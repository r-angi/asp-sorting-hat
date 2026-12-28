"""Bundle of every input/derivation needed to build the CP-SAT model.

A single ``ModelContext`` flows through every constraint and objective helper,
replacing the previous 6-8 parameter signatures. All lookups are precomputed
once during construction so helpers stay allocation-free.
"""

from dataclasses import dataclass

from ortools.sat.python import cp_model

from src.config import Config
from src.models import Center, Leader, Youth

PersonCrewVars = dict[tuple[str, str, str], cp_model.IntVar]
AdultCrewVars = dict[tuple[str, str, str], cp_model.IntVar]
AtCenterMap = dict[tuple[str, str], cp_model.IntVar | int]
EligibilityMap = dict[str, list[tuple[str, str]]]


@dataclass(slots=True)
class ModelContext:
    """All state needed by constraint and objective helpers.

    Construct once at the top of ``create_crew_assignment_model`` after the
    sparse Booleans and center-presence maps are built; pass to every helper.

    ``youth_list`` holds everyone with a buddy form. ``regular_youth`` leaves out
    the Young Adults among them, who fill a leader spot on their crew.
    ``pre_placed`` names the Young Adults whose crew is fixed on the crews CSV.
    """

    cfg: Config
    model: cp_model.CpModel
    youth_list: list[Youth]
    regular_youth: list[Youth]
    pre_placed: set[str]
    youth_dict: dict[str, Youth]
    centers: list[Center]
    centers_by_name: dict[str, Center]
    center_only_adults: list[Leader]
    unassigned_adults: list[Leader]
    leaders_by_name: dict[str, Leader]
    person_crew: PersonCrewVars
    adult_crew: AdultCrewVars
    at_center: AtCenterMap
    leader_at_center: AtCenterMap
