"""rlcv command surface.

    rlcv import <photos...> --project <name>   copy + orient + propose columns
    rlcv serve <name> [--port N] [--open]      annotation UI
    rlcv detect <name> [--page page-003]       re-run column proposals
    rlcv ocr <name> [--engine vision|mlx]      OCR regions -> draft.md
    rlcv proof <name>                          MLX VLM cleanup of vision OCR
    rlcv build <name>                          draft.md -> out/<name>.pdf
    rlcv status <name>
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

from . import assemble, imaging, layout, vision_ocr
from .project import Project, default_projects_dir

OCR_ROI_PAD = 0.004  # loosen user boxes slightly so edge glyphs aren't cut


def _collect_sources(args: list[str]) -> list[Path]:
    files: list[Path] = []
    for arg in args:
        p = Path(arg).expanduser()
        if p.is_dir():
            found = sorted(
                f for f in p.iterdir()
                if f.suffix.lower() in imaging.SOURCE_EXTS and not f.name.startswith(".")
            )
            if not found:
                sys.exit(f"rlcv: no images (heic/jpg/png/tiff) in {p}")
            files.extend(found)
        elif p.is_file():
            files.append(p)
        else:
            sys.exit(f"rlcv: not a file or directory: {p}")
    return files


def cmd_import(args) -> None:
    files = _collect_sources(args.src)
    proj = Project.create(Path(args.projects_dir), args.project)
    print(f"importing {len(files)} page(s) into {proj.root}")
    for f in files:
        orientation = vision_ocr.guess_orientation(f, proj.languages())
        page_id = proj.add_page(f, orientation)
        proj.render_preview(page_id)
        n = 0 if args.no_detect else layout.detect_page(proj, page_id)
        turns = {1: "0°", 6: "90°", 3: "180°", 8: "270°"}[orientation]
        print(f"  {page_id}  {f.name}  rotate {turns}  {n} proposed region(s)")
    print(f"\nnext: just annotate {proj.name}")


def cmd_detect(args) -> None:
    proj = Project.open(Path(args.projects_dir), args.project)
    pages = [args.page] if args.page else proj.page_ids()
    for page_id in pages:
        n = layout.detect_page(proj, page_id)
        print(f"  {page_id}: {n} proposed region(s)")


def cmd_serve(args) -> None:
    from . import server

    proj = Project.open(Path(args.projects_dir), args.project)
    server.serve(proj, port=args.port, open_browser=args.open)


def _ocr_page_vision(proj: Project, page_id: str) -> dict:
    page = proj.page(page_id)
    out = {"engine": "vision", "regions": []}
    # skip regions double as a negative mask: a text box that grazes an ad
    # must not pull the ad's lines into the reading flow
    masks = [r for r in page.get("regions", []) if r["type"] == "skip"]

    def masked(l) -> bool:
        cx, cy = l.x + l.w / 2, l.y + l.h / 2
        return any(
            m["x"] <= cx <= m["x"] + m["w"] and m["y"] <= cy <= m["y"] + m["h"]
            for m in masks
        )

    for region in page.get("regions", []):
        entry = {"id": region["id"], "type": region["type"], "lines": []}
        if region["type"] != "skip":
            p = OCR_ROI_PAD
            roi = (
                region["x"] - p,
                region["y"] - p,
                region["w"] + 2 * p,
                region["h"] + 2 * p,
            )
            orientation = page["orientation"]
            # far page of a folded-open spread: rotated within the photo
            rot = int(region.get("rot") or (2 if region.get("flip") else 0))
            if rot:
                roi = imaging.rot_rect(roi, rot)
                orientation = imaging.add_turns(orientation, rot)
            lines = vision_ocr.recognize(
                proj.source_path(page_id),
                orientation=orientation,
                roi=roi,
                level="accurate",
                languages=proj.languages(),
            )
            entry["lines"] = [
                {
                    "text": l.text,
                    "confidence": round(l.confidence, 3),
                    "x": round(l.x, 5),
                    "y": round(l.y, 5),
                    "w": round(l.w, 5),
                    "h": round(l.h, 5),
                }
                for l in lines
                if not masked(l)
            ]
        out["regions"].append(entry)
    return out


def _assemble_draft(proj: Project) -> None:
    pages = []
    for page_id in proj.page_ids():
        ocr_file = proj.ocr_path(page_id)
        if not ocr_file.exists():
            continue
        pages.append(assemble.blocks_for_page(json.loads(ocr_file.read_text())))
    blocks = assemble.merge_blocks(pages)
    proj.draft_path.write_text(assemble.to_markdown(blocks))
    words = sum(len(b.text.split()) for b in blocks)
    print(f"wrote {proj.draft_path} ({len(blocks)} blocks, ~{words} words)")


def cmd_ocr(args) -> None:
    proj = Project.open(Path(args.projects_dir), args.project)
    page_ids = proj.page_ids()
    if not page_ids:
        sys.exit("rlcv: project has no pages")
    for page_id in page_ids:
        if args.engine == "mlx":
            from . import mlx_engine

            ocr = mlx_engine.ocr_page(proj, page_id)
        else:
            ocr = _ocr_page_vision(proj, page_id)
        ocr["generated"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
        proj.ocr_path(page_id).write_text(
            json.dumps(ocr, indent=2, ensure_ascii=False)
        )
        n = sum(1 for r in ocr["regions"] if r["type"] != "skip")
        print(f"  {page_id}: OCR'd {n} region(s) [{args.engine}]")
    _assemble_draft(proj)


def cmd_proof(args) -> None:
    from . import mlx_engine

    proj = Project.open(Path(args.projects_dir), args.project)
    changed = 0
    for page_id in proj.page_ids():
        ocr_file = proj.ocr_path(page_id)
        if not ocr_file.exists():
            sys.exit(f"rlcv: {page_id} has no OCR yet — run `rlcv ocr` first")
        ocr = json.loads(ocr_file.read_text())
        changed += mlx_engine.proof_page(proj, page_id, ocr)
        ocr_file.write_text(json.dumps(ocr, indent=2, ensure_ascii=False))
        print(f"  {page_id}: proofed")
    print(f"VLM adjusted {changed} region(s)")
    _assemble_draft(proj)


def cmd_build(args) -> None:
    from . import build_pdf

    proj = Project.open(Path(args.projects_dir), args.project)
    pdf = build_pdf.build(proj)
    print(f"wrote {pdf}")


def cmd_status(args) -> None:
    proj = Project.open(Path(args.projects_dir), args.project)
    meta = proj.meta()
    print(f"{proj.name}: “{meta.get('title', '')}” — {meta.get('author') or '(no author)'}")
    for page_id in proj.page_ids():
        page = proj.page(page_id)
        regions = page.get("regions", [])
        kinds = {}
        for r in regions:
            kinds[r["type"]] = kinds.get(r["type"], 0) + 1
        ocr = "ocr ✓" if proj.ocr_path(page_id).exists() else "ocr ✗"
        summary = " ".join(f"{v}×{k}" for k, v in sorted(kinds.items())) or "unannotated"
        print(f"  {page_id}: {summary}  [{ocr}]")
    print(f"  draft: {'✓' if proj.draft_path.exists() else '✗'}   pdf: {'✓' if proj.pdf_path.exists() else '✗'}")


def main() -> None:
    ap = argparse.ArgumentParser(prog="rlcv", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--projects-dir", default=str(default_projects_dir()))
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("import", help="import photos into a new project")
    p.add_argument("src", nargs="+")
    p.add_argument("--project", required=True)
    p.add_argument("--no-detect", action="store_true")
    p.set_defaults(fn=cmd_import)

    p = sub.add_parser("serve", help="annotation UI")
    p.add_argument("project")
    p.add_argument("--port", type=int, default=7333)
    p.add_argument("--open", action="store_true")
    p.set_defaults(fn=cmd_serve)

    p = sub.add_parser("detect", help="re-run column proposals")
    p.add_argument("project")
    p.add_argument("--page")
    p.set_defaults(fn=cmd_detect)

    p = sub.add_parser("ocr", help="OCR regions -> draft.md")
    p.add_argument("project")
    p.add_argument("--engine", choices=["vision", "mlx"], default="vision")
    p.set_defaults(fn=cmd_ocr)

    p = sub.add_parser("proof", help="MLX VLM cleanup of the vision OCR")
    p.add_argument("project")
    p.set_defaults(fn=cmd_proof)

    p = sub.add_parser("build", help="draft.md -> PDF")
    p.add_argument("project")
    p.set_defaults(fn=cmd_build)

    p = sub.add_parser("status", help="project status")
    p.add_argument("project")
    p.set_defaults(fn=cmd_status)

    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
