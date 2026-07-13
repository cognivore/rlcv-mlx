"""draft.md + meta.json -> single-column wide-margin PDF via typst.

Page geometry targets iPad reading: 135x180mm (3:4, the iPad screen ratio)
so a full page fills the screen with no zooming, generous side margins,
~60 characters per line, justified book-style paragraphs with first-line
indents. Text is injected as JSON strings, so OCR artefacts can never be
misread as typst markup.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

from .project import Project

TEMPLATE = """
#let data = json("body.json")
#let meta = data.meta

#set document(
  title: meta.title,
  author: if meta.author != "" { (meta.author,) } else { () },
)
#set page(
  width: 135mm,
  height: 180mm,
  margin: (x: 21mm, top: 15mm, bottom: 17mm),
)
#set text(font: ("Charter", "Georgia", "New Computer Modern"), size: 11.5pt,
  lang: "en", region: "GB")
#set par(justify: true, leading: 0.72em, spacing: 0.72em,
  first-line-indent: (amount: 1.15em, all: false))

// -- title page ---------------------------------------------------------
#page(numbering: none, margin: (x: 21mm, y: 30mm))[
  #set par(justify: false, first-line-indent: 0em)
  #v(1fr)
  #text(size: 21pt, weight: "bold")[#meta.title]
  #if meta.author != "" [
    #v(0.8em)
    #text(size: 13pt)[#meta.author]
  ]
  #v(2fr)
  #if meta.source != "" or meta.date != "" [
    #text(size: 9.5pt, fill: luma(35%))[
      #meta.source
      #if meta.source != "" and meta.date != "" [ #sym.dot.c ]
      #meta.date
    ]
  ]
]

#set page(numbering: "1")
#counter(page).update(1)

#show heading.where(level: 1): it => {
  set par(justify: false, first-line-indent: 0em)
  v(0.4em)
  text(size: 17pt, weight: "bold", it.body)
  v(0.9em)
}
#show heading.where(level: 2): it => {
  set par(justify: false, first-line-indent: 0em)
  text(size: 12.5pt, weight: "semibold", style: "italic", it.body)
  v(0.8em)
}

#for b in data.blocks {
  if b.kind == "h1" {
    heading(level: 1, b.text)
  } else if b.kind == "h2" {
    heading(level: 2, b.text)
  } else if b.kind == "meta" {
    block(inset: (left: 1.1em, right: 0.6em), width: 100%)[
      #set par(justify: false, first-line-indent: 0em)
      #set text(size: 9.8pt, style: "italic", fill: luma(22%))
      #b.text
    ]
    v(0.35em)
  } else {
    par(b.text)
  }
}
"""


def parse_draft(md: str) -> list[dict]:
    """Minimal markdown: #/## headings, > meta blocks, blank-line paragraphs."""
    blocks: list[dict] = []
    for chunk in md.split("\n\n"):
        chunk = chunk.strip()
        if not chunk:
            continue
        if chunk.startswith("## "):
            blocks.append({"kind": "h2", "text": chunk[3:].strip()})
        elif chunk.startswith("# "):
            blocks.append({"kind": "h1", "text": chunk[2:].strip()})
        elif chunk.startswith(">"):
            text = " ".join(
                line.lstrip("> ").strip() for line in chunk.splitlines()
            ).strip()
            if text:
                blocks.append({"kind": "meta", "text": text})
        else:
            blocks.append({"kind": "para", "text": " ".join(chunk.split())})
    return blocks


def build(project: Project) -> Path:
    if not project.draft_path.exists():
        raise FileNotFoundError(
            f"{project.draft_path} missing — run `rlcv ocr {project.name}` first"
        )
    meta = project.meta()
    blocks = parse_draft(project.draft_path.read_text())
    if not blocks:
        raise ValueError("draft.md is empty — nothing to typeset")

    workdir = project.root / "out" / ".build"
    workdir.mkdir(parents=True, exist_ok=True)
    (workdir / "body.json").write_text(
        json.dumps(
            {
                "meta": {
                    "title": meta.get("title") or project.name,
                    "author": meta.get("author") or "",
                    "source": meta.get("source") or "",
                    "date": meta.get("date") or "",
                },
                "blocks": blocks,
            },
            ensure_ascii=False,
        )
    )
    (workdir / "main.typ").write_text(TEMPLATE)

    project.pdf_path.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            "typst",
            "compile",
            "--root",
            str(workdir),
            str(workdir / "main.typ"),
            str(project.pdf_path),
        ],
        check=True,
    )
    return project.pdf_path
