"""Project layout and persistence.

projects/<name>/
  meta.json            title/author/source/date/languages
  source/page-001.heic photos copied in import order (never mutated)
  pages/page-001.json  orientation + regions (the annotation state)
  pages/page-001.jpg   oriented preview for the UI
  pages/page-001.ocr.json
  crops/               region crops handed to the MLX engine
  draft.md             assembled text (hand-editable; build reads this)
  out/<name>.pdf
"""

from __future__ import annotations

import json
import os
import re
import shutil
import tempfile
from pathlib import Path

from . import imaging

PREVIEW_MAX_PX = 2000


def _write_json_atomic(path: Path, data: dict) -> None:
    fd, tmp = tempfile.mkstemp(dir=str(path.parent), suffix=".tmp")
    try:
        with os.fdopen(fd, "w") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except FileNotFoundError:
            pass
        raise


class Project:
    def __init__(self, root: Path):
        self.root = Path(root)

    @property
    def name(self) -> str:
        return self.root.name

    # -- construction ------------------------------------------------------

    @classmethod
    def create(cls, projects_dir: Path, name: str) -> "Project":
        name = re.sub(r"[^A-Za-z0-9._-]+", "-", name).strip("-") or "project"
        root = Path(projects_dir) / name
        if root.exists():
            raise FileExistsError(f"project already exists: {root}")
        for sub in ("source", "pages", "crops", "out"):
            (root / sub).mkdir(parents=True)
        proj = cls(root)
        proj.save_meta(
            {
                "title": name.replace("-", " ").title(),
                "author": "",
                "source": "",
                "date": "",
                "languages": ["en-GB", "en-US"],
            }
        )
        return proj

    @classmethod
    def open(cls, projects_dir: Path, name_or_path: str) -> "Project":
        p = Path(name_or_path).expanduser()
        if p.is_dir() and (p / "meta.json").exists():
            return cls(p)
        root = Path(projects_dir) / name_or_path
        if not (root / "meta.json").exists():
            raise FileNotFoundError(f"no such project: {name_or_path}")
        return cls(root)

    # -- meta ---------------------------------------------------------------

    def meta(self) -> dict:
        return json.loads((self.root / "meta.json").read_text())

    def save_meta(self, meta: dict) -> None:
        _write_json_atomic(self.root / "meta.json", meta)

    def languages(self) -> tuple[str, ...]:
        return tuple(self.meta().get("languages") or ["en-GB", "en-US"])

    # -- pages ---------------------------------------------------------------

    def page_ids(self) -> list[str]:
        return sorted(
            p.stem
            for p in (self.root / "pages").glob("page-*.json")
            if not p.name.endswith(".ocr.json")
        )

    def page_json_path(self, page_id: str) -> Path:
        return self.root / "pages" / f"{page_id}.json"

    def preview_path(self, page_id: str) -> Path:
        return self.root / "pages" / f"{page_id}.jpg"

    def ocr_path(self, page_id: str) -> Path:
        return self.root / "pages" / f"{page_id}.ocr.json"

    def page(self, page_id: str) -> dict:
        return json.loads(self.page_json_path(page_id).read_text())

    def save_page(self, page_id: str, data: dict) -> None:
        _write_json_atomic(self.page_json_path(page_id), data)

    def source_path(self, page_id: str) -> Path:
        return self.root / "source" / self.page(page_id)["source"]

    def add_page(self, src: Path, orientation: int) -> str:
        n = len(list((self.root / "source").iterdir())) + 1
        page_id = f"page-{n:03d}"
        dst = self.root / "source" / f"{page_id}{src.suffix.lower()}"
        shutil.copy2(src, dst)
        self.save_page(
            page_id,
            {
                "source": dst.name,
                "original_name": src.name,
                "orientation": orientation,
                "regions": [],
            },
        )
        return page_id

    def render_preview(self, page_id: str) -> tuple[int, int]:
        page = self.page(page_id)
        w, h = imaging.write_oriented_jpeg(
            self.root / "source" / page["source"],
            self.preview_path(page_id),
            page["orientation"],
            max_px=PREVIEW_MAX_PX,
        )
        page["preview_w"], page["preview_h"] = w, h
        self.save_page(page_id, page)
        return w, h

    # -- outputs --------------------------------------------------------------

    @property
    def draft_path(self) -> Path:
        return self.root / "draft.md"

    @property
    def pdf_path(self) -> Path:
        return self.root / "out" / f"{self.name}.pdf"


def default_projects_dir() -> Path:
    env = os.environ.get("RLCV_PROJECTS_DIR")
    if env:
        return Path(env).expanduser()
    # repo-local projects/ (gitignored), mtgbrain-style
    return Path(__file__).resolve().parents[2] / "projects"
