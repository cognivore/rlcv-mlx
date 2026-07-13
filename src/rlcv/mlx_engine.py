"""Local VLM engine on MLX (optional: `uv sync --extra mlx`).

Two uses:
  - `rlcv ocr --engine mlx`  — transcribe each annotated region with the VLM
  - `rlcv proof`             — VLM-correct the Apple Vision OCR per region

Regions are cropped to JPEGs (crops/) and fed one at a time, which keeps
the model grounded — whole-photo VLM OCR invites hallucinated layout.
The prompt contract: blank lines separate paragraphs, and '⋯' marks a
paragraph that continues across a region boundary (assemble.py uses it to
stitch columns/pages).

First run downloads the model (~4-5 GB for the default Qwen2.5-VL 4-bit)
into the Hugging Face cache.
"""

from __future__ import annotations

import os
from pathlib import Path

from . import imaging
from .project import Project

DEFAULT_MODEL = "mlx-community/Qwen2.5-VL-7B-Instruct-4bit"
CROP_MAX_PX = 1792

_TRANSCRIBE_PROMPT = """\
Transcribe ALL text in this image of one region of a printed page, top to \
bottom, exactly as printed. Rules:
- Join words split by end-of-line hyphenation back into whole words.
- Separate paragraphs with a blank line. Do NOT hard-wrap lines yourself.
- If the first paragraph starts mid-sentence (continued from a previous \
column), prefix it with ⋯
- If the last paragraph is cut off mid-sentence, suffix it with ⋯
- Preserve the original spelling, punctuation and capitalisation. Never \
summarise, never add commentary.
Output the transcription only."""

_PROOF_PROMPT = """\
Below is an OCR transcription of the printed text in this image. It may \
contain recognition errors (confused characters, wrong digits, mangled \
words, bad hyphenation). Correct it against the image:
- Fix misread characters and words; keep the original spelling and \
punctuation as printed.
- Join words split by end-of-line hyphenation.
- IMPORTANT: insert a blank line between paragraphs. A new paragraph is \
marked in the image by an indented first line. Look at the image to find \
every paragraph break.
- If the first paragraph starts mid-sentence, prefix ⋯; if the last ends \
mid-sentence, suffix ⋯
Output the corrected transcription only.

OCR transcription:
{ocr}"""

_model_cache: tuple | None = None


def _load_model():
    global _model_cache
    if _model_cache is None:
        try:
            from mlx_vlm import load
        except ImportError:
            raise SystemExit(
                "rlcv: mlx-vlm is not installed — run `just setup-mlx` "
                "(or `uv sync --extra mlx`)"
            )
        model_id = os.environ.get("RLCV_MLX_MODEL", DEFAULT_MODEL)
        print(f"  loading {model_id} …")
        _model_cache = (*load(model_id), model_id)
    return _model_cache


def _generate(prompt: str, image_path: Path, min_words: int = 0) -> str:
    """Run the VLM; retry when generation dies after a token or two (greedy
    decoding occasionally hits an immediate EOS — observed on first calls
    after model load) using the expected output size as a plausibility check."""
    from mlx_vlm import generate
    from mlx_vlm.prompt_utils import apply_chat_template

    model, processor, _ = _load_model()
    formatted = apply_chat_template(processor, model.config, prompt, num_images=1)
    best = ""
    for attempt in range(3):
        result = generate(
            model,
            processor,
            formatted,
            [str(image_path)],
            max_tokens=3000,
            temperature=0.0 if attempt == 0 else 0.2,
            verbose=False,
        )
        # str, (str, stats) and GenerationResult all exist across versions
        if hasattr(result, "text"):
            text = result.text
        elif isinstance(result, tuple):
            text = str(result[0])
        else:
            text = str(result)
        text = text.strip()
        if len(text.split()) > len(best.split()):
            best = text
        if len(best.split()) >= min_words:
            break
    return best


def _crop_region(proj: Project, page_id: str, region: dict) -> Path:
    page = proj.page(page_id)
    crop = proj.root / "crops" / f"{page_id}-{region['id']}.jpg"
    rect = (region["x"], region["y"], region["w"], region["h"])
    orientation = page["orientation"]
    rot = int(region.get("rot") or (2 if region.get("flip") else 0))
    if rot:
        rect = imaging.rot_rect(rect, rot)
        orientation = imaging.add_turns(orientation, rot)
    imaging.write_crop_jpeg(
        proj.source_path(page_id),
        crop,
        orientation,
        rect,
        max_px=CROP_MAX_PX,
    )
    return crop


def ocr_page(proj: Project, page_id: str) -> dict:
    page = proj.page(page_id)
    out = {"engine": "mlx", "regions": []}
    for region in page.get("regions", []):
        entry = {"id": region["id"], "type": region["type"], "lines": []}
        if region["type"] != "skip":
            crop = _crop_region(proj, page_id, region)
            entry["vlm_text"] = _generate(_TRANSCRIBE_PROMPT, crop, min_words=4)
        out["regions"].append(entry)
    return out


def proof_page(proj: Project, page_id: str, ocr: dict) -> int:
    """Add vlm_text corrections to an existing vision OCR dict, in place."""
    page = proj.page(page_id)
    regions_by_id = {r["id"]: r for r in page.get("regions", [])}
    changed = 0
    for entry in ocr["regions"]:
        if entry["type"] == "skip" or entry["id"] not in regions_by_id:
            continue
        raw = "\n".join(l["text"] for l in entry.get("lines", []))
        if not raw.strip():
            continue
        crop = _crop_region(proj, page_id, regions_by_id[entry["id"]])
        # the correction should be roughly as long as the OCR it corrects
        expect = max(4, int(0.6 * len(raw.split())))
        text = _generate(_PROOF_PROMPT.format(ocr=raw), crop, min_words=expect)
        if len(text.split()) >= expect:
            entry["vlm_text"] = text
            changed += 1
        else:  # keep the vision lines rather than a truncated "fix"
            entry.pop("vlm_text", None)
    return changed
