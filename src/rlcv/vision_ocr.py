"""Apple Vision text recognition with sane coordinates.

Everything rlcv-facing uses normalized [0,1] rects with a TOP-LEFT origin
in the oriented image space; the bottom-left flips (and the ROI-relative
result space) are contained here.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import Quartz
import Vision
from Foundation import NSURL

from . import imaging


@dataclass
class Line:
    text: str
    confidence: float
    # normalized, top-left origin, full oriented-image coords
    x: float
    y: float
    w: float
    h: float

    @property
    def x1(self) -> float:
        return self.x + self.w

    @property
    def y1(self) -> float:
        return self.y + self.h


def _make_request(level: str, languages: tuple[str, ...]):
    req = Vision.VNRecognizeTextRequest.alloc().init()
    if level == "fast":
        req.setRecognitionLevel_(Vision.VNRequestTextRecognitionLevelFast)
    else:
        req.setRecognitionLevel_(Vision.VNRequestTextRecognitionLevelAccurate)
    req.setUsesLanguageCorrection_(level != "fast")
    req.setRecognitionLanguages_(list(languages))
    return req


def _run(handler, req) -> list:
    ok, err = handler.performRequests_error_([req], None)
    if not ok:
        raise RuntimeError(f"Vision request failed: {err}")
    return req.results() or []


def _observations_to_lines(
    results, roi: tuple[float, float, float, float] | None
) -> list[Line]:
    """Vision bboxes are bottom-left normalized — and relative to the ROI
    when one is set — so map them back to full-image top-left coords."""
    if roi is not None:
        rx, ry_top, rw, rh = roi
    lines: list[Line] = []
    for obs in results:
        cands = obs.topCandidates_(1)
        if not cands:
            continue
        cand = cands[0]
        bb = obs.boundingBox()
        bx, by, bw, bh = (
            bb.origin.x,
            bb.origin.y,
            bb.size.width,
            bb.size.height,
        )
        if roi is not None:
            bx = rx + bx * rw
            bw = bw * rw
            bh = bh * rh
            # bottom-left y within ROI -> bottom-left y within image
            by = (1.0 - ry_top - rh) + by * rh
        y_top = 1.0 - by - bh
        lines.append(
            Line(
                text=str(cand.string()),
                confidence=float(cand.confidence()),
                x=float(bx),
                y=float(y_top),
                w=float(bw),
                h=float(bh),
            )
        )
    return lines


def recognize(
    path: Path | str,
    orientation: int = 1,
    roi: tuple[float, float, float, float] | None = None,
    level: str = "accurate",
    languages: tuple[str, ...] = ("en-GB", "en-US"),
) -> list[Line]:
    """OCR a file (full resolution). `roi` = (x, y, w, h) normalized top-left."""
    handler = Vision.VNImageRequestHandler.alloc().initWithURL_orientation_options_(
        NSURL.fileURLWithPath_(str(path)), orientation, None
    )
    req = _make_request(level, languages)
    if roi is not None:
        x, y, w, h = roi
        # clamp: Vision throws on out-of-range ROIs
        x = max(0.0, min(1.0, x))
        y = max(0.0, min(1.0, y))
        w = max(0.001, min(1.0 - x, w))
        h = max(0.001, min(1.0 - y, h))
        req.setRegionOfInterest_(Quartz.CGRectMake(x, 1.0 - y - h, w, h))
        roi = (x, y, w, h)
    # keep Vision's own ordering: on tilted/curved pages it tracks reading
    # order far better than a naive y-sort (line boxes stop being monotonic)
    return _observations_to_lines(_run(handler, req), roi)


def recognize_cgimage(
    cgimage,
    orientation: int = 1,
    level: str = "fast",
    languages: tuple[str, ...] = ("en-GB", "en-US"),
) -> list[Line]:
    handler = (
        Vision.VNImageRequestHandler.alloc().initWithCGImage_orientation_options_(
            cgimage, orientation, None
        )
    )
    req = _make_request(level, languages)
    return _observations_to_lines(_run(handler, req), None)


def guess_orientation(
    path: Path | str, languages: tuple[str, ...] = ("en-GB", "en-US")
) -> int:
    """Try all four orientations on a thumbnail with the fast recognizer and
    keep the one that reads the most confident text. EXIF is ignored on
    purpose — face-down phone shots of flat pages get it wrong constantly."""
    def vote(level: str, max_px: int) -> tuple[int, float]:
        thumb = imaging.load_cgimage(path, max_px=max_px)
        best, best_score = 1, -1.0
        for o in imaging.ORIENTATIONS:
            try:
                lines = recognize_cgimage(thumb, orientation=o, level=level,
                                          languages=languages)
            except RuntimeError:
                continue
            # Vision reads sideways text anyway (per-line direction
            # detection), so raw hits don't discriminate — count only
            # HORIZONTAL line boxes, which dominate only when the assumed
            # orientation is right
            score = sum(
                len(l.text) * l.confidence for l in lines if l.w > 1.5 * l.h
            )
            if score > best_score:
                best, best_score = o, score
        return best, best_score

    best, score = vote("fast", 1400)
    if score < 300:  # tiny/distant text: fast pass is nearly blind, go slow
        best, _ = vote("accurate", 2400)
    return best
