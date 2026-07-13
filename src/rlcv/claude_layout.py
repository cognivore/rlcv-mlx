"""Layout analysis via the Claude API (the propscope pattern).

Claude looks at the page photo and returns the regions to OCR — in reading
order, with ads/images/headers/neighbouring pages marked skip. This is what
actually solves the "ads end up in the PDF" problem: the geometric proposals
in layout.py can't tell an advertisement from an article, Claude can.

Detection order (layout.detect_page): Claude when a key is available,
geometric proposals as the fallback. Claude's boxes are snapped to the
Vision line boxes afterwards, so coordinate precision comes from Vision and
semantics from Claude.

The API key resolves from ANTHROPIC_API_KEY, then from the rageveil entry
(a whitespace-separated key pool; first key wins) — mtgbrain-style
best-effort secrets, never stored in the repo.
"""

from __future__ import annotations

import base64
import json
import os
import statistics
import subprocess

from .vision_ocr import Line

MODEL = os.environ.get("RLCV_CLAUDE_MODEL", "claude-opus-4-8")
RAGEVEIL_ENTRY = os.environ.get(
    "RLCV_RAGEVEIL_ENTRY", "geosurge.ai/api.anthropic.com/onehr-cellvm/pool"
)

_SYSTEM = """\
You are the layout analyst of rlcv, a tool that turns photos of printed \
pages (magazines, newspapers, books) into single-column reading PDFs. Given \
a photo of a page, you return the set of rectangular regions an OCR engine \
should read, in reading order.

Region types:
- body: one column of running article text. One region per column — never \
merge columns.
- heading: display type — the article title, byline, section heads.
- meta: bibliographic blocks (the reviewed books' details), footnotes, \
standfirsts.
- skip: everything that must NOT flow into the reading text — \
advertisements, competition/promo boxes, photographs and illustrations with \
their captions, page headers/footers, page numbers, QR codes, and slivers \
of neighbouring pages at the photo's edges. When in doubt whether something \
is an ad, mark it skip.

Rules:
- Coordinates are normalized to the photo: x,y is the region's top-left \
corner, w,h its size, all in [0,1]. Draw boxes a touch loose — tight edges \
clip glyphs — but never so loose that a box swallows a neighbouring column.
- Order the array in reading order: title, byline, bibliographic blocks, \
then body columns left to right (top half before bottom half if columns \
are split by an inset). Put skip regions last.
- If the photo shows an open spread (two pages side by side), emit the left \
page's regions first, then the right page's, and never let one box span \
both pages.
- The photo may be rotated slightly or the paper curved; boxes are axis-\
aligned rectangles in photo space regardless.
- label: 2-5 words saying what the region is ("column 3", "LSE advert").

You may be given the geometric proposals of a simpler detector as a hint. \
Trust your own reading of the image over the hint — the hint routinely \
mislabels ads as text and bridges columns."""

_SCHEMA = {
    "type": "object",
    "properties": {
        "regions": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "x": {"type": "number"},
                    "y": {"type": "number"},
                    "w": {"type": "number"},
                    "h": {"type": "number"},
                    "type": {
                        "type": "string",
                        "enum": ["body", "heading", "meta", "skip"],
                    },
                    "label": {"type": "string"},
                },
                "required": ["x", "y", "w", "h", "type", "label"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["regions"],
    "additionalProperties": False,
}

_key_cache: str | None = None


def api_key() -> str | None:
    """ANTHROPIC_API_KEY (possibly a pool) or the rageveil pool entry."""
    global _key_cache
    if _key_cache:
        return _key_cache
    env = os.environ.get("ANTHROPIC_API_KEY", "").split()
    if env:
        _key_cache = env[0]
        return _key_cache
    try:
        out = subprocess.run(
            ["rageveil", "show", RAGEVEIL_ENTRY],
            capture_output=True,
            text=True,
            timeout=20,
        )
        keys = out.stdout.split()
        if out.returncode == 0 and keys:
            _key_cache = keys[0]
            return _key_cache
    except (OSError, subprocess.TimeoutExpired):
        pass
    return None


def available() -> bool:
    return api_key() is not None


def _clamp(v: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return max(lo, min(hi, v))


def _snap_to_lines(region: dict, lines: list[Line]) -> dict:
    """Fit a Claude box to the Vision lines it means. Claude gets the
    semantics right but its coordinates are approximate: seed with the lines
    whose centre falls inside the box, then grow vertically along the
    column — a line joins if it x-overlaps the seed span, isn't wider than
    the column (so a cross-column bibliography line can't join), and sits
    within a couple of line-heights of the current bounds. Recovers column
    tops/bottoms that Claude's box clipped, without swallowing neighbours."""
    rx, ry, rw, rh = region["x"], region["y"], region["w"], region["h"]
    picked = [
        l
        for l in lines
        if rx <= l.x + l.w / 2 <= rx + rw and ry <= l.y + l.h / 2 <= ry + rh
    ]
    if len(picked) < 2:
        return region
    med_h = statistics.median(l.h for l in picked)

    if region["type"] == "body":
        # grow strictly along the column: the x-anchor is FROZEN at the seed
        # span, so growth can't drift sideways and chain into a neighbouring
        # block (wide bibliography lines and ad copy fail the width/overlap
        # caps; a >1.8 line-height jump breaks the chain at block gaps)
        ax0 = min(l.x for l in picked)
        ax1 = max(l.x1 for l in picked)
        col_w = ax1 - ax0
        y0 = min(l.y for l in picked)
        y1 = max(l.y1 for l in picked)
        rest = [l for l in lines if l not in picked]
        grew = True
        while grew:
            grew = False
            for l in rest:
                ox = min(l.x1, ax1) - max(l.x, ax0)
                if ox < 0.85 * l.w or l.w > 1.1 * col_w:
                    continue
                if l.y > y1 + 1.8 * med_h or l.y1 < y0 - 1.8 * med_h:
                    continue
                picked.append(l)
                rest.remove(l)
                y0, y1 = min(y0, l.y), max(y1, l.y1)
                grew = True
                break

    pad = 0.7 * med_h
    x0 = min(l.x for l in picked)
    y0 = min(l.y for l in picked)
    x1 = max(l.x1 for l in picked)
    y1 = max(l.y1 for l in picked)
    return {**region,
            "x": round(_clamp(x0 - pad), 4), "y": round(_clamp(y0 - pad), 4),
            "w": round(_clamp(x1 - x0 + 2 * pad), 4),
            "h": round(_clamp(y1 - y0 + 2 * pad), 4)}


def propose(proj, page_id: str, lines: list[Line]) -> list[dict] | None:
    """Ask Claude for the page's regions; None when unavailable/failed
    (caller falls back to the geometric proposals)."""
    import anthropic

    key = api_key()
    if key is None:
        return None

    preview = proj.preview_path(page_id)
    if not preview.exists():
        proj.render_preview(page_id)
    image_data = base64.standard_b64encode(preview.read_bytes()).decode()

    from . import layout

    hint = [
        {**r.as_dict(), "label": r.type}
        for r in layout.propose_regions(lines)
    ]

    client = anthropic.Anthropic(api_key=key)
    try:
        response = client.messages.create(
            model=MODEL,
            max_tokens=16000,
            thinking={"type": "adaptive"},
            system=_SYSTEM,
            output_config={"format": {"type": "json_schema", "schema": _SCHEMA}},
            messages=[
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image",
                            "source": {
                                "type": "base64",
                                "media_type": "image/jpeg",
                                "data": image_data,
                            },
                        },
                        {
                            "type": "text",
                            "text": "Analyze this page photo and return the "
                            "regions to OCR. Geometric detector hint "
                            "(unreliable): "
                            + json.dumps(hint, ensure_ascii=False),
                        },
                    ],
                }
            ],
        )
    except anthropic.APIConnectionError:
        print("  claude: network unreachable — using geometric proposals")
        return None
    except anthropic.APIStatusError as e:
        print(f"  claude: API error {e.status_code} — using geometric proposals")
        return None

    if response.stop_reason == "refusal":
        print("  claude: refused — using geometric proposals")
        return None
    text = next((b.text for b in response.content if b.type == "text"), "")
    try:
        regions = json.loads(text)["regions"]
    except (json.JSONDecodeError, KeyError):
        print("  claude: unparseable response — using geometric proposals")
        return None

    out = []
    for i, r in enumerate(regions):
        r = {
            "id": f"c{i:02d}",
            "x": _clamp(float(r["x"])),
            "y": _clamp(float(r["y"])),
            "w": _clamp(float(r["w"]), 0.005),
            "h": _clamp(float(r["h"]), 0.005),
            "type": r["type"],
            "label": str(r.get("label", ""))[:60],
        }
        r["w"] = _clamp(r["w"], 0.005, 1.0 - r["x"])
        r["h"] = _clamp(r["h"], 0.005, 1.0 - r["y"])
        if r["type"] != "skip":
            r = _snap_to_lines(r, lines)
        out.append(r)
    return _split_wide_bodies(out, lines)


def _split_wide_bodies(regions: list[dict], lines: list[Line]) -> list[dict]:
    """Claude occasionally draws one box across two columns (its output
    varies run to run). Deterministic guard: a body box much wider than the
    page's typical column gets re-clustered geometrically and split."""
    from . import layout

    widths = [r["w"] for r in regions if r["type"] == "body"]
    if len(widths) < 3:
        return regions
    med_w = statistics.median(widths)

    out: list[dict] = []
    for r in regions:
        if r["type"] != "body" or r["w"] <= 1.55 * med_w:
            out.append(r)
            continue
        inside = [
            l
            for l in lines
            if r["x"] <= l.x + l.w / 2 <= r["x"] + r["w"]
            and r["y"] <= l.y + l.h / 2 <= r["y"] + r["h"]
        ]
        clusters = [c for c in layout._cluster_columns(inside) if len(c) >= 3]
        if len(clusters) < 2:
            out.append(r)
            continue
        clusters.sort(key=lambda c: min(l.x for l in c))
        med_h = statistics.median(l.h for l in inside)
        pad = 0.7 * med_h
        for j, c in enumerate(clusters):
            x0 = _clamp(min(l.x for l in c) - pad)
            y0 = _clamp(min(l.y for l in c) - pad)
            x1 = _clamp(max(l.x1 for l in c) + pad)
            y1 = _clamp(max(l.y1 for l in c) + pad)
            out.append({**r, "id": f"{r['id']}s{j}",
                        "label": f"{r['label']} ({j + 1})",
                        "x": round(x0, 4), "y": round(y0, 4),
                        "w": round(x1 - x0, 4), "h": round(y1 - y0, 4)})
    return out
