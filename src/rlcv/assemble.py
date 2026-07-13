"""Turn per-region OCR lines into flowing text (draft.md).

The hard-won part of the pipeline: rebuild paragraphs from line boxes
(indent + vertical-gap heuristics), undo end-of-line hyphenation, and
carry a paragraph across region and page boundaries when the previous one
ends mid-sentence and the next region starts unindented — which is exactly
what multi-column magazine bodies do.
"""

from __future__ import annotations

import re
import statistics
from dataclasses import dataclass

from .vision_ocr import Line

PARA_GAP_FACTOR = 1.45      # vertical gap > this x median line pitch -> new para
INDENT_EM = 0.55            # first-line indent > this x line height -> new para
MIN_CONFIDENCE = 0.32
TERMINAL_RE = re.compile(r"""[.!?…]["'”’»)\]]*$""")


def _filter_intruders(lines: list[Line]) -> list[Line]:
    """Drop fragments of neighbouring columns that leak into a rectangular
    box when the page is curved: on a bowed page a straight box that fits a
    column at one height clips the neighbour at another, and Vision returns
    the clipped starts/ends as short low-quality lines far from the column's
    median span."""
    if len(lines) < 6:
        return lines
    med_x0 = statistics.median(l.x for l in lines)
    med_x1 = statistics.median(l.x1 for l in lines)
    med_w = max(1e-6, med_x1 - med_x0)

    def keep(l: Line) -> bool:
        # much wider than the column: an ad banner or cross-column line the
        # box grazed (a body column is justified to a consistent width)
        if l.w > 1.3 * med_w:
            return False
        # ultra-narrow sliver with no sentence-final punctuation: the tail
        # of a neighbouring column's line caught by the box edge (a real
        # paragraph-final short line ends with punctuation)
        if l.w < 0.25 * med_w and not TERMINAL_RE.search(l.text):
            return False
        short = l.w < 0.55 * med_w
        # leaked fragments sit OUTSIDE the column's median span; a normal
        # short line (paragraph end) starts at the column's left edge
        if short and (l.x - med_x0) > 0.35 * med_w:   # right-neighbour leak
            return False
        if short and (med_x0 - l.x) > 0.35 * med_w:   # left-neighbour leak
            return False
        return True

    return [l for l in lines if keep(l)]


@dataclass
class Block:
    kind: str            # "h1" | "h2" | "meta" | "para"
    text: str
    open_start: bool = False   # started unindented (may continue previous para)
    open_end: bool = False     # ended mid-sentence (may continue in next region)


def _join(prev: str, nxt: str) -> str:
    """Append a line, resolving end-of-line hyphenation."""
    nxt = nxt.strip()
    if not prev:
        return nxt
    if prev.endswith("-") or prev.endswith("­"):
        stem = prev.rstrip("-­")
        # keep the hyphen when the next chunk looks like a proper compound
        # ("mid-Atlantic"); OCR'd soft breaks continue in lowercase
        if nxt and (nxt[0].islower() or nxt[0].isdigit()):
            return stem + nxt
        return stem + "-" + nxt
    return prev + " " + nxt


def _paragraphs(lines: list[Line]) -> list[tuple[str, bool, bool, float]]:
    """[(text, starts_indented, ends_full_width, mean_confidence)] for one
    region's lines (already y-sorted). ends_full_width means the paragraph's
    last line runs to the right edge — in justified columns that suggests it
    continues in the next column even when it happens to end on a full stop.
    mean_confidence lets the caller drop OCR-debris paragraphs."""
    if not lines:
        return []
    med_h = statistics.median(l.h for l in lines)
    pitches = [b.y - a.y for a, b in zip(lines, lines[1:]) if b.y > a.y]
    med_pitch = statistics.median(pitches) if pitches else med_h * 1.2
    left = statistics.median(l.x for l in lines)
    right = statistics.median(l.x1 for l in lines)

    paras: list[tuple[str, bool, bool, float]] = []
    cur, cur_indented = "", False
    cur_confs: list[float] = []
    prev: Line | None = None

    def flush() -> None:
        full = prev is not None and (right - prev.x1) < 0.8 * med_h
        conf = statistics.fmean(cur_confs) if cur_confs else 0.0
        paras.append((cur, cur_indented, full, conf))

    for line in lines:
        indented = (line.x - left) > INDENT_EM * med_h
        gap = prev is not None and (line.y - prev.y) > PARA_GAP_FACTOR * med_pitch
        # an indent only starts a paragraph after a short line — after a
        # full-width one it's drop-cap/figure wrap-around, not a break
        prev_short = prev is not None and (right - prev.x1) > 1.2 * med_h
        if cur and (gap or (indented and prev_short)):
            flush()
            cur, cur_indented, cur_confs = "", indented, []
        elif not cur:
            cur_indented = indented
        cur = _join(cur, line.text)
        cur_confs.append(line.confidence)
        prev = line
    if cur:
        flush()
    return paras


_WS_FIXES = [
    (re.compile(r"\s+"), " "),
    (re.compile(r"\s+([,.;:!?)\]”’»])"), r"\1"),
    (re.compile(r"([(\[“‘«])\s+"), r"\1"),
]


def _clean(text: str) -> str:
    for rx, rep in _WS_FIXES:
        text = rx.sub(rep, text)
    return text.strip()


def _blocks_from_vlm_text(rtype: str, text: str, seen_heading: bool) -> list[Block]:
    """VLM engines return flowing text; '⋯' markers (per the prompt contract)
    flag paragraphs that continue across a region boundary."""
    blocks: list[Block] = []
    for chunk in text.split("\n\n"):
        chunk = chunk.strip()
        if not chunk:
            continue
        open_start = chunk.startswith("⋯")
        open_end = chunk.endswith("⋯")
        chunk = chunk.strip("⋯ ").strip()
        if not chunk:
            continue
        if rtype == "heading":
            blocks.append(Block("h1" if not seen_heading else "h2", chunk))
            seen_heading = True
        elif rtype == "meta":
            blocks.append(Block("meta", chunk))
        else:
            blocks.append(Block("para", chunk, open_start=open_start,
                                open_end=open_end))
    return blocks


def blocks_for_page(ocr: dict) -> list[Block]:
    """ocr = {"regions": [{"id", "type", "lines": [...]}, ...]} in reading order."""
    blocks: list[Block] = []
    seen_heading = False
    seen_lines: set = set()  # overlapping boxes must not duplicate a line
    for region in ocr["regions"]:
        rtype = region["type"]
        if rtype == "skip":
            continue
        vlm_text = region.get("vlm_text")
        if vlm_text and (
            "\n\n" in vlm_text
            or len(vlm_text.split()) <= 150
            or not region.get("lines")
        ):
            # a long VLM correction with no paragraph breaks lost the page's
            # structure — prefer Vision's lines (indent/gap breaks) instead
            vlm_blocks = _blocks_from_vlm_text(rtype, vlm_text, seen_heading)
            seen_heading = seen_heading or any(
                b.kind in ("h1", "h2") for b in vlm_blocks
            )
            blocks.extend(vlm_blocks)
            continue
        lines = [Line(**l) for l in region["lines"]]
        lines = [
            l
            for l in lines
            if l.confidence >= MIN_CONFIDENCE
            # 1-char lines that aren't real words are edge/crease debris
            and not (
                len(l.text.strip()) <= 1
                and l.text.strip() not in ("I", "A", "a")
                and l.confidence < 0.8
            )
        ]
        fresh = []
        for l in lines:
            # coarse coordinates: the same physical line re-OCR'd through two
            # different ROIs shifts by more than round(3) tolerates
            key = (round(l.x, 2), round(l.y, 2), l.text)
            if key not in seen_lines:
                seen_lines.add(key)
                fresh.append(l)
        lines = fresh
        # note: lines stay in Vision's order — reading order on curved pages
        if rtype == "body":
            lines = _filter_intruders(lines)
        if not lines:
            continue
        if rtype == "heading":
            # a heading box mostly holds display type; clipped neighbours
            # come back as small low-confidence lines — drop them
            max_h = max(l.h for l in lines)
            lines = [
                l for l in lines if l.h >= 0.45 * max_h and l.confidence >= 0.5
            ] or lines
            # split a heading region on big vertical gaps (title vs byline)
            groups: list[list[Line]] = [[lines[0]]]
            for line in lines[1:]:
                prev = groups[-1][-1]
                if (line.y - prev.y1) > 0.9 * max(line.h, prev.h):
                    groups.append([line])
                else:
                    groups[-1].append(line)
            for group in groups:
                text = _clean(" ".join(l.text for l in group))
                if not text:
                    continue
                blocks.append(Block("h1" if not seen_heading else "h2", text))
                seen_heading = True
            continue
        paras = _paragraphs(lines)
        for i, (text, indented, full_width, conf) in enumerate(paras):
            text = _clean(text)
            if not text:
                continue
            if rtype == "meta":
                blocks.append(Block("meta", text))
            elif conf < 0.55:
                # OCR debris: where two column boxes overlap, the clipped
                # edge of the neighbour reads as low-confidence word salad
                continue
            elif (
                len(text.split()) <= 4
                and not TERMINAL_RE.search(text)
                and len(paras) > 1
            ):
                continue  # stray fragment ("ing", "ng") below the column
            else:
                last = i == len(paras) - 1
                blocks.append(
                    Block(
                        "para",
                        text,
                        open_start=(i == 0 and not indented),
                        # continues in the next column if it ends mid-sentence,
                        # or ends on a full-width line (justified columns);
                        # the stitch also requires the next region to start
                        # unindented, which disambiguates the full-width case
                        open_end=last
                        and (not TERMINAL_RE.search(text) or full_width),
                    )
                )
    return blocks


def merge_blocks(pages: list[list[Block]]) -> list[Block]:
    """Concatenate pages, stitching paragraphs split across regions/pages."""
    merged: list[Block] = []
    for page_blocks in pages:
        for block in page_blocks:
            prev = merged[-1] if merged else None
            if (
                block.kind == "para"
                and block.open_start
                and prev is not None
                and prev.kind == "para"
                and prev.open_end
            ):
                prev.text = _clean(_join(prev.text, block.text))
                prev.open_end = block.open_end
                continue
            merged.append(block)
    return merged


def to_markdown(blocks: list[Block]) -> str:
    out: list[str] = []
    for b in blocks:
        if b.kind == "h1":
            out.append(f"# {b.text}")
        elif b.kind == "h2":
            out.append(f"## {b.text}")
        elif b.kind == "meta":
            out.append(f"> {b.text}")
        else:
            out.append(b.text)
    return "\n\n".join(out) + "\n"
