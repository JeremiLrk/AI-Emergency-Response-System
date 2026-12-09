"""Small static SVG plots from the public map and one observed development day."""
from collections import Counter
from html import escape
from math import isfinite, sqrt

from .prediction import recent_counts

PALETTE = ("#f0f4f9", "#c5daec", "#83b4d7", "#387fac", "#18466a")
REACH = ("#167854", "#79a25f", "#dc9a39", "#a94e57", "#664075", "#777777")
DISTRICTS = ("#f4e3d3", "#e7eed7", "#dce9f5", "#ecdff1", "#d7eeee", "#faeccb")


def circle(x, y, radius, fill, stroke="none"):
    return f'<circle cx="{x:.2f}" cy="{y:.2f}" r="{radius}" fill="{fill}" stroke="{stroke}"/>'


def label(x, y, text, size=15):
    return f'<text x="{x}" y="{y}" font-size="{size}" fill="#17344a">{escape(text)}</text>'


def panel(nodes, roads, region, title, *, counts=None, scale=None, responders=(), reach=None):
    lx, hx = region.x_edges[0], region.x_edges[-1]
    ly, hy = region.y_edges[0], region.y_edges[-1]
    factor = min(380 / (hx - lx), 290 / (hy - ly))
    xy = lambda x, y: (34 + (x - lx) * factor, 42 + (hy - y) * factor)
    positions = {node.id: xy(node.x, node.y) for node in nodes}
    parts = [label(22, 23, title, 17)]
    columns = len(region.x_edges) - 1
    for iy, (bottom, top) in enumerate(zip(region.y_edges, region.y_edges[1:])):
        for ix, (left, right) in enumerate(zip(region.x_edges, region.x_edges[1:])):
            key = ix + iy * columns if region.name == "district" else (ix, iy)
            x, y = xy(left, top)
            fill = (DISTRICTS[key] if counts is None and region.name == "district" else PALETTE[
                min(4, int(4 * (counts or {}).get(key, 0) / max(1, scale or 1)))])
            parts.append(f'<rect x="{x}" y="{y}" width="{(right-left)*factor}" height="{(top-bottom)*factor}" '
                         f'fill="{fill}" stroke="#a9b5c3" stroke-width=".8"/>')
            if counts is not None:
                parts.append(label(round(x + 4), round(y + 14), str(counts.get(key, 0)), 10))
    for road in roads:
        x, y = positions[road.source]
        u, v = positions[road.target]
        parts.append(f'<line x1="{x:.1f}" y1="{y:.1f}" x2="{u:.1f}" y2="{v:.1f}" '
                     'stroke="#607384" stroke-opacity=".28" stroke-width=".9"/>')
    for node, (x, y) in positions.items():
        color = "#4a5b6b" if reach is None else REACH[reach[node]]
        parts.append(circle(x, y, 1.8 if reach is None else 3.5, color))
    for site, count in Counter(r.start_location for r in responders).items():
        x, y = positions[site]
        parts.append(circle(x, y, 2 + sqrt(count) * 2.5, "#a52b43", "white"))
    for site in region.staging.values():
        x, y = positions[site]
        parts.append(circle(x, y, 3.5, "#164e87" if counts is None else "#f5b04c", "white"))
    return "".join(parts)


def write_svg(path, panels, caption):
    width, height = 444 * len(panels), 358
    body = "".join(f'<g transform="translate({444*i},0)">{panel}</g>' for i, panel in enumerate(panels))
    path.write_text(f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
                    f'viewBox="0 0 {width} {height}" font-family="DejaVu Sans, sans-serif">'
                    f'<rect width="100%" height="100%" fill="white"/>{body}{label(22, 337, caption, 13)}</svg>',
                    encoding="utf-8")


def figures(output, scenario, regions, times):
    output.mkdir(parents=True, exist_ok=True)
    district, grid = regions[:2]
    base = (scenario.nodes, scenario.roads)
    write_svg(output / "city.svg", [
        panel(*base, district, "Six districts", responders=scenario.responders),
        panel(*base, grid, "3 × 3 geographic grid", responders=scenario.responders),
    ], "Blue marks staging nodes. Red size shows how many responders start at a node.")
    calls = Counter(grid.assignment[i.location] for i in scenario.incidents)
    critical = Counter(grid.assignment[i.location] for i in scenario.incidents if i.priority == "Critical")
    write_svg(output / "daily-demand.svg", [
        panel(*base, grid, "All released incidents", counts=calls, scale=max(calls.values(), default=0)),
        panel(*base, grid, "Critical incidents", counts=critical, scale=max(critical.values(), default=0)),
    ], f"{scenario.directory.name}. Counts cover a complete development day. Colour scales differ by panel.")
    windows = [(time, recent_counts(scenario.incidents, time, 1800, grid.assignment))
               for time in (7200, 14400, 21600)]
    peak = max((max(counts.values(), default=0) for _, counts in windows), default=0)
    write_svg(output / "recent-demand.svg", [
        panel(*base, grid, f"At {time//3600} hours", counts=counts, scale=peak) for time, counts in windows
    ], f"{scenario.directory.name}. Trailing 30-minute releases. All three panels use the same scale.")
    def bands(region):
        values = {n.id: min(times.seconds(site, n.id) for site in region.staging.values()) for n in scenario.nodes}
        return {key: (0 if t <= 120 else 1 if t <= 180 else 2 if t <= 240 else
                      3 if t <= 300 else 4 if isfinite(t) else 5) for key, t in values.items()}
    write_svg(output / "accessibility.svg", [
        panel(*base, district, "From six district staging nodes", reach=bands(district)),
        panel(*base, grid, "From 3 × 3 grid staging nodes", reach=bands(grid)),
    ], "Directed shortest path (s): dark green ≤120, light green ≤180, orange ≤240, red ≤300, plum >300.")
