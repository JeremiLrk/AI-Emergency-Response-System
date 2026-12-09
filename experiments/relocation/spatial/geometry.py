"""Public city geometry and directed accessibility, independent of incident demand."""
from collections import Counter, defaultdict
from dataclasses import dataclass
from math import floor, inf, isfinite
from statistics import mean

from emergency_response.relocation import district


@dataclass(frozen=True)
class Regions:
    name: str
    members: dict
    assignment: dict
    staging: dict
    x_edges: tuple = ()
    y_edges: tuple = ()


def grid_index(value, lower, upper, size):
    """Interior boundaries go to the right/top, and the maximum stays in bounds."""
    if size < 1 or not lower <= value <= upper or lower >= upper:
        raise ValueError("Invalid grid coordinate or bounds")
    return min(size - 1, floor((value - lower) * size / (upper - lower)))


def medoid(ids, times):
    def rank(origin):
        values = [value for target in ids if isfinite(value := times.seconds(origin, target))]
        return len(ids) - len(values), mean(values) if values else inf, origin

    return min(ids, key=rank)


def partition(name, node_ids, assign, times, *, sites=None, x_edges=(), y_edges=()):
    members = {area: [] for area in node_ids}
    for node, area in sorted(assign.items()):
        members[area].append(node)
    staging = ({area: medoid(ids, times) for area, ids in members.items() if ids} if sites is None else sites)
    if any(site not in members[area] for area, site in staging.items()):
        raise ValueError("Staging nodes must belong to their region")
    return Regions(name, {key: tuple(value) for key, value in members.items()},
                   assign, staging, x_edges, y_edges)


def grid(nodes, size, times):
    low_x, high_x = min(n.x for n in nodes), max(n.x for n in nodes)
    low_y, high_y = min(n.y for n in nodes), max(n.y for n in nodes)
    edges = lambda lo, hi: tuple(lo + j * (hi - lo) / size for j in range(size + 1))
    cells = tuple((x, y) for y in range(size) for x in range(size))
    assign = {n.id: (grid_index(n.x, low_x, high_x, size), grid_index(n.y, low_y, high_y, size)) for n in nodes}
    return partition(f"grid_{size}x{size}", cells, assign, times,
                     x_edges=edges(low_x, high_x), y_edges=edges(low_y, high_y))


def representations(nodes, times, staging):
    district_map = partition("district", range(6), {n.id: district(n) for n in nodes}, times,
                             sites=dict(enumerate(staging)), x_edges=(0, 5000, 10000, 15000),
                             y_edges=(0, 5000, 10000))
    assignment = {n.id: min(staging, key=lambda origin: (times.seconds(origin, n.id), origin)) for n in nodes}
    if any(not isfinite(times.seconds(origin, node)) for node, origin in assignment.items()):
        raise ValueError("A node is unreachable from all district staging sites")
    neighborhoods = partition("graph_6", staging, assignment, times, sites={s: s for s in staging})
    return (district_map, *(grid(nodes, size, times) for size in (3, 5, 6)), neighborhoods)


def accessibility(regions, graph, times):
    outgoing = defaultdict(set)
    edge_count = Counter()
    for node, area in regions.assignment.items():
        for edge in graph.neighbors(node):
            target = regions.assignment[edge.target]
            if target != area:
                outgoing[area].add(target)
                edge_count[area] += 1
    nearest = {node: min(times.seconds(site, node) for site in regions.staging.values())
               for node in regions.assignment}
    rows = []
    for area, members in regions.members.items():
        site = regions.staging.get(area)
        if not members:
            rows.append({"representation": regions.name, "region": str(area), "node_count": 0})
            continue
        served = [duration for n in members if isfinite(duration := times.seconds(site, n))]
        local_from = [duration for n in members if isfinite(duration := times.seconds(n, site))]
        best = [nearest[n] for n in members if isfinite(nearest[n])]
        rows.append({"representation": regions.name, "region": str(area), "node_count": len(members),
                     "staging": site, "region_nodes_reached": len(served), "nodes_reaching_staging": len(local_from),
                     "mean_outbound_seconds": mean(served) if served else None,
                     "mean_inbound_seconds": mean(local_from) if local_from else None,
                     "worst_outbound_seconds": max(served, default=None),
                     "nearest_staging_mean_seconds": mean(best) if best else None,
                     "outbound_boundary_arcs": edge_count[area],
                     "outbound_neighbor_regions": len(outgoing[area]),
                     "nodes": " ".join(members)})
    finite = [duration for duration in nearest.values() if isfinite(duration)]
    summary = {"representation": regions.name, "regions": len(regions.members),
               "usable_regions": len(regions.staging), "empty_regions": len(regions.members) - len(regions.staging),
               "sparse_regions_1_to_3_nodes": sum(1 <= len(ids) <= 3 for ids in regions.members.values()),
               "road_nodes": len(nearest), "nodes_reached": len(finite),
               "nearest_staging_mean_seconds": mean(finite), "nearest_staging_max_seconds": max(finite),
               "nearest_staging_within_300_count": sum(duration <= 300 for duration in finite),
               "worst_node": max(nearest, key=nearest.get)}
    return rows, summary


def immediate_supply(responders, destination, times, threshold, required=()):
    """Count distinct available responders and coverage for a single incident."""
    reachable = tuple(r for r in responders if r.can_dispatch and r.location is not None
                      and times.seconds(r.location, destination) <= threshold)
    providers = Counter(skill for r in reachable for skill in r.capabilities)
    relevant = sum(bool(set(required) & r.capabilities) for r in reachable)
    return {"responders": len(reachable), "relevant_responders": relevant, "skill_providers": dict(providers),
            "complete_coverage": bool(required) and all(providers[skill] for skill in required)}
