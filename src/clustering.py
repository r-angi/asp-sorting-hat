from collections import defaultdict
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import networkx as nx  # type: ignore[import-untyped]
import polars as pl
from community import community_louvain  # type: ignore

from src.analysis import calculate_buddy_weights_by_name
from src.assignments import Assignments
from src.models import Center, Youth
from src.roster_images import render_cluster_summary, render_needs_a_look, render_youth_roster
from src.schema import FRIEND_CHOICE_WEIGHTS

__all__ = (
    'analyze_clusters',
    'detect_friend_clusters',
    'merge_friend_clusters_into_assignments_csv',
)


def detect_friend_clusters(youth_list: list[Youth]) -> dict[str, int]:
    """Detect friend clusters using Louvain community detection.

    Uses only buddy form friend choices — completely independent of assignments.
    Edges are restricted to roster youth on both ends so leader picks (which
    appear in friend choice fields) do not introduce phantom nodes that would
    distort cluster sizes and cohesion scores.
    When two youth pick each other, their edge gets the sum of both weights.
    The fixed seed and sorted names give the same clusters on every run, in any row order.
    Returns mapping of youth name -> cluster_id.
    """
    roster: set[str] = {y.name for y in youth_list}
    G = nx.Graph()

    youth_by_name = sorted(youth_list, key=lambda youth: youth.name)
    for youth in youth_by_name:
        G.add_node(youth.name)
        for choice, weight in FRIEND_CHOICE_WEIGHTS.items():
            friend = getattr(youth, choice)
            if friend and friend in roster:
                other_pick_weight = G.get_edge_data(youth.name, friend, default={}).get('weight', 0)
                G.add_edge(youth.name, friend, weight=other_pick_weight + weight)

    return community_louvain.best_partition(G, weight='weight', random_state=0)


def _friend_cluster_column_maps(
    clusters: dict[str, int],
    cohesion: dict[str, dict[str, Any]],
) -> tuple[dict[str, str], dict[str, str]]:
    """Map youth name → (viz-style label ``C{N}``, Louvain id string).

    ``N`` ranks clusters by descending size — the same labels as the cluster images.
    """
    cluster_sizes = sorted(cohesion.items(), key=lambda x: x[1]['size'], reverse=True)
    cluster_keys_ordered = [cid for cid, _ in cluster_sizes]
    label_rank = {ck: i + 1 for i, ck in enumerate(cluster_keys_ordered)}
    display_by_name: dict[str, str] = {}
    raw_by_name: dict[str, str] = {}
    for name, nid in clusters.items():
        key = f'cluster_{nid}'
        rank = label_rank.get(key)
        if rank is None:
            continue
        display_by_name[name] = f'C{rank}'
        raw_by_name[name] = str(nid)
    return display_by_name, raw_by_name


def merge_friend_clusters_into_assignments_csv(
    path: Path | str,
    clusters: dict[str, int],
    cohesion: dict[str, dict[str, Any]],
    buddy_weights_by_name: Mapping[str, float] | None = None,
) -> None:
    """Add or replace ``FriendCluster`` / ``FriendClusterId`` (+ optional ``BuddyWeight``).

    ``Adult`` rows, and Young Adults without a buddy form, get empty strings.

    ``BuddyWeight`` holds the summed same-center roster buddy preference weights
    (4+2+1) when ``buddy_weights_by_name`` is supplied; otherwise that column is
    omitted entirely.
    """
    if not cohesion:
        return
    csv_path = Path(path)
    if not csv_path.is_file():
        return

    df = pl.read_csv(csv_path)
    extra_cols = {'FriendCluster', 'FriendClusterId', 'BuddyWeight'}
    drop_existing = [c for c in df.columns if c in extra_cols]
    if drop_existing:
        df = df.drop(drop_existing)

    display_map, raw_map = _friend_cluster_column_maps(clusters, cohesion)

    friend_cluster: list[str] = []
    friend_cluster_id: list[str] = []
    buddy_weights_col: list[str] | None = [] if buddy_weights_by_name is not None else None
    for row in df.iter_rows(named=True):
        role = row.get('Role')
        role_str = str(role).strip() if role is not None else ''
        name = row.get('Name')
        name_str = str(name).strip() if name is not None else ''
        if role_str == 'Adult':
            friend_cluster.append('')
            friend_cluster_id.append('')
            if buddy_weights_col is not None:
                buddy_weights_col.append('')
            continue
        friend_cluster.append(display_map.get(name_str, ''))
        friend_cluster_id.append(raw_map.get(name_str, ''))
        if buddy_weights_col is not None:
            assert buddy_weights_by_name is not None
            wt = buddy_weights_by_name.get(name_str)
            buddy_weights_col.append('' if wt is None else str(int(round(wt))))

    out_series: list[pl.Series] = [
        pl.Series('FriendCluster', friend_cluster, dtype=pl.Utf8),
        pl.Series('FriendClusterId', friend_cluster_id, dtype=pl.Utf8),
    ]
    if buddy_weights_col is not None:
        out_series.append(pl.Series('BuddyWeight', buddy_weights_col, dtype=pl.Utf8))

    out = df.with_columns(out_series)
    out.write_csv(csv_path)
    print(f'Assignments workbook updated with friend cluster columns: {csv_path}')


def calculate_cluster_cohesion(
    clusters: dict[str, int],
    name_to_center: dict[str, str],
) -> dict[str, dict[str, Any]]:
    """Analyze how well clusters were kept together in center assignments.

    Returns per-cluster metrics including:
      - cluster_size: Total members in cluster
      - center_distribution: {center_name: count} showing where members landed
      - cohesion_score: Fraction of cluster in the most common center
    """
    cluster_members: dict[int, list[str]] = defaultdict(list)
    for name, cluster_id in clusters.items():
        cluster_members[cluster_id].append(name)

    results = {}
    for cluster_id, members in cluster_members.items():
        center_counts: dict[str, int] = defaultdict(int)
        for name in members:
            if name in name_to_center:
                center_counts[name_to_center[name]] += 1

        max_in_center = max(center_counts.values()) if center_counts else 0
        results[f'cluster_{cluster_id}'] = {
            'size': len(members),
            'center_distribution': dict(center_counts),
            'cohesion_score': max_in_center / len(members) if members else 0,
        }

    return results


def analyze_clusters(
    youth_list: list[Youth],
    assignments: Assignments,
    centers: list[Center],
    year: int | None = None,
    output_dir: str = '.',
    *,
    assignments_csv: Path | str | None = None,
) -> dict[str, Any]:
    """Full cluster analysis pipeline.

    When ``assignments_csv`` points to an existing workbook, friend cluster ids are written to
    that file as ``FriendCluster`` (``C1``, ``C2``, … ordered by roster size — same numbering as the
    cluster roster visualization), ``FriendClusterId`` (Louvain partition id strings), and
    ``BuddyWeight`` (summed same-center roster buddy preference weight 4+2+1, when placements exist).
    """
    print('\n' + '=' * 50)
    print('CLUSTER ANALYSIS')
    print('=' * 50)

    clusters = detect_friend_clusters(youth_list)
    name_to_center = assignments.name_to_center
    cohesion = calculate_cluster_cohesion(clusters, name_to_center)

    if not cohesion:
        print('No friend clusters detected (empty youth list).')
        return {'num_clusters': 0, 'avg_cohesion': 0.0, 'cluster_details': {}}

    buddy_weights: dict[str, float] | None = None
    if centers:
        buddy_weights = calculate_buddy_weights_by_name(youth_list, name_to_center)
        cluster_labels, _ = _friend_cluster_column_maps(clusters, cohesion)
        out_base = Path(output_dir)
        suffix = f'_{year}' if year else ''
        render_needs_a_look(
            out_base / f'needs_a_look{suffix}.png', youth_list, assignments, centers, cluster_labels
        )
        render_cluster_summary(
            out_base / f'cluster_analysis{suffix}.png', youth_list, assignments, centers, cluster_labels
        )
        render_youth_roster(
            out_base / f'cluster_roster{suffix}.png', youth_list, assignments, centers, cluster_labels
        )
    else:
        print('Skipping cluster visualization: no centers available to plot against.')

    avg_cohesion = sum(c['cohesion_score'] for c in cohesion.values()) / len(cohesion)
    num_clusters = len(set(clusters.values()))

    print(f'\nNumber of friend clusters detected: {num_clusters}')
    print(f'Average cluster cohesion: {avg_cohesion:.1%}')
    print('\nCluster Details:')
    for cluster_id, data in sorted(cohesion.items(), key=lambda x: x[1]['size'], reverse=True):
        print(f'  {cluster_id}: {data["size"]} members, cohesion={data["cohesion_score"]:.1%}, distribution={data["center_distribution"]}')

    if assignments_csv is not None:
        merge_friend_clusters_into_assignments_csv(
            assignments_csv, clusters, cohesion, buddy_weights_by_name=buddy_weights,
        )

    return {
        'num_clusters': num_clusters,
        'avg_cohesion': avg_cohesion,
        'cluster_details': cohesion,
    }
