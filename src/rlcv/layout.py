"""Propose column regions from Vision line boxes, and page-level detection.

The proposals only need to be good enough to save clicks in the annotation
UI — the human owns the final boxes. Strategy: split lines into display
(tall = headlines), wide (spanning multiple columns = bibliographies,
standfirsts) and body layers; cluster body lines into columns by
x-interval overlap; everything is padded and emitted in a guessed reading
order (headings first, then columns left to right).
"""

from __future__ import annotations

import os
import statistics
from dataclasses import dataclass, field

from .vision_ocr import Line

MIN_CONFIDENCE = 0.3
DISPLAY_HEIGHT_FACTOR = 2.2   # taller than this x median height -> headline
WIDE_WIDTH_FACTOR = 1.6       # wider than this x median width -> spans columns
COLUMN_OVERLAP = 0.5          # x-overlap/min-width to join a column cluster
TINY_REGION_LINES = 3         # clusters smaller than this propose as "skip"


@dataclass
class Region:
    x: float
    y: float
    w: float
    h: float
    type: str = "body"  # body | heading | meta | skip
    lines: list[Line] = field(default_factory=list)

    def as_dict(self) -> dict:
        return {
            "x": round(self.x, 4),
            "y": round(self.y, 4),
            "w": round(self.w, 4),
            "h": round(self.h, 4),
            "type": self.type,
        }


def _bbox(lines: list[Line], pad_x: float, pad_y: float) -> tuple[float, float, float, float]:
    x0 = min(l.x for l in lines) - pad_x
    y0 = min(l.y for l in lines) - pad_y
    x1 = max(l.x1 for l in lines) + pad_x
    y1 = max(l.y1 for l in lines) + pad_y
    x0, y0 = max(0.0, x0), max(0.0, y0)
    return x0, y0, min(1.0, x1) - x0, min(1.0, y1) - y0


def _x_overlap(a: Line, b: Line) -> float:
    lo, hi = max(a.x, b.x), min(a.x1, b.x1)
    if hi <= lo:
        return 0.0
    return (hi - lo) / max(1e-6, min(a.w, b.w))


def _cluster_columns(lines: list[Line]) -> list[list[Line]]:
    """Union-find on x-interval overlap."""
    parent = list(range(len(lines)))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(i: int, j: int) -> None:
        ri, rj = find(i), find(j)
        if ri != rj:
            parent[rj] = ri

    order = sorted(range(len(lines)), key=lambda i: lines[i].x)
    for a_idx in range(len(order)):
        i = order[a_idx]
        for b_idx in range(a_idx + 1, len(order)):
            j = order[b_idx]
            if lines[j].x > lines[i].x1:
                break
            if _x_overlap(lines[i], lines[j]) >= COLUMN_OVERLAP:
                union(i, j)

    groups: dict[int, list[Line]] = {}
    for i, line in enumerate(lines):
        groups.setdefault(find(i), []).append(line)
    return list(groups.values())


def _merge_adjacent_rows(lines: list[Line], gap_factor: float = 1.6) -> list[list[Line]]:
    """Group vertically-adjacent lines (used for display/wide layers)."""
    groups: list[list[Line]] = []
    for line in sorted(lines, key=lambda l: l.y):
        if groups:
            prev = groups[-1]
            prev_bottom = max(p.y1 for p in prev)
            limit = gap_factor * max(line.h, max(p.h for p in prev))
            if line.y - prev_bottom < limit:
                prev.append(line)
                continue
        groups.append([line])
    return groups


def propose_regions(lines: list[Line]) -> list[Region]:
    lines = [l for l in lines if l.confidence >= MIN_CONFIDENCE and l.text.strip()]
    if not lines:
        return []

    med_h = statistics.median(l.h for l in lines)
    med_w = statistics.median(l.w for l in lines)
    pad_x, pad_y = 0.6 * med_h, 0.8 * med_h

    display = [l for l in lines if l.h > DISPLAY_HEIGHT_FACTOR * med_h]
    rest = [l for l in lines if l.h <= DISPLAY_HEIGHT_FACTOR * med_h]
    wide = [l for l in rest if l.w > WIDE_WIDTH_FACTOR * med_w]
    body = [l for l in rest if l.w <= WIDE_WIDTH_FACTOR * med_w]

    regions: list[Region] = []
    for group in _merge_adjacent_rows(display):
        regions.append(Region(*_bbox(group, pad_x, pad_y), type="heading", lines=group))
    for group in _merge_adjacent_rows(wide):
        kind = "meta" if len(group) <= 8 else "body"
        regions.append(Region(*_bbox(group, pad_x, pad_y), type=kind, lines=group))
    for cluster in _cluster_columns(body):
        kind = "body" if len(cluster) >= TINY_REGION_LINES else "skip"
        regions.append(Region(*_bbox(cluster, pad_x, pad_y), type=kind, lines=cluster))

    def order_key(r: Region) -> tuple:
        rank = {"heading": 0, "meta": 1, "body": 2, "skip": 3}[r.type]
        return (rank, round(r.x, 2), r.y) if r.type in ("body", "skip") else (rank, round(r.y, 2), r.x)

    regions.sort(key=order_key)
    return regions


def detect_page(proj, page_id: str) -> int:
    """Re-propose regions for one page (used by both the CLI and the UI).

    Claude reads the page when an API key is available (understands ads,
    reading order, spreads); the geometric clustering above is the offline
    fallback. Set RLCV_NO_CLAUDE=1 to force geometric proposals."""
    from . import claude_layout, vision_ocr

    page = proj.page(page_id)
    lines = vision_ocr.recognize(
        proj.source_path(page_id),
        orientation=page["orientation"],
        level="accurate",
        languages=proj.languages(),
    )

    regions = None
    if not os.environ.get("RLCV_NO_CLAUDE") and claude_layout.available():
        regions = claude_layout.propose(proj, page_id, lines)
    if regions is None:
        regions = [
            {"id": f"r{i:02d}", **r.as_dict()}
            for i, r in enumerate(propose_regions(lines))
        ]

    page["regions"] = regions
    proj.save_page(page_id, page)
    return len(regions)
