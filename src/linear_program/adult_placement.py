"""Map adult / Young Adult names to how their (center, crew) is decided in CP-SAT."""

from src.models import Center, Leader


def build_adult_buddy_placement_map(
    centers: list[Center],
    center_only_leaders: list[Leader],
    unassigned_leaders: list[Leader],
) -> dict[str, Leader]:
    """Name-keyed map of every Adult / Young Adult appearing in any placement bucket.

    Replaces the old ``AdultBuddyPlacement`` sidecar — :class:`Adult` and
    :class:`YoungAdult` already encode their placement (``placement``,
    ``fixed_center``, ``fixed_crew``), so we just key the same instance by name.

    Raises:
        ValueError: Same name appears in incompatible buckets / fixed crews.
    """
    out: dict[str, Leader] = {}

    def merge(leader: Leader, *, bucket: str) -> None:
        existing = out.get(leader.name)
        if existing is None:
            out[leader.name] = leader
            return
        if (
            existing.placement == leader.placement
            and existing.fixed_center == leader.fixed_center
            and getattr(existing, 'fixed_crew', None) == getattr(leader, 'fixed_crew', None)
        ):
            return
        raise ValueError(
            f"Leader {leader.name!r} appears twice with different placement "
            f"(prev={existing.placement}/{existing.fixed_center}; new={bucket})"
        )

    for center in centers:
        for crew in center.crews:
            for leader in crew.adults:
                merge(leader, bucket=f"crew {crew.name!r}")

    for leader in center_only_leaders:
        merge(leader, bucket="center_only_leaders")

    for leader in unassigned_leaders:
        merge(leader, bucket="unassigned_leaders")

    return out
