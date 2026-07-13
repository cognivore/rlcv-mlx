# rlcv — reading-list computer vision

Photograph pages on your iPhone, AirDrop them over, mark where the text is,
and get a **single-column, wide-margin PDF** typeset for reading on an iPad.

Built for multi-column material (LRB, newspapers, journal articles) where
naive OCR pipelines scramble the reading order. The machine proposes column
boxes; you fix them in a keyboard-first browser UI; Apple Vision reads each
region at full resolution; paragraphs are rebuilt (dehyphenated, stitched
across columns, pages and photos); typst sets the result on a 135×180 mm
(iPad-ratio) page.

## Quick start

```sh
just setup                                   # once: venv + pyobjc Vision bindings
just import ~/Downloads/scans lrb-money     # AirDropped HEICs (a folder or files)
just annotate lrb-money                     # fix boxes in the browser, Ctrl-C when done
just pdf lrb-money                          # OCR + typeset
open projects/lrb-money/out/lrb-money.pdf
```

`import` copies the photos, guesses each page's rotation (EXIF is ignored —
face-down phone shots lie), and auto-proposes regions. When a Claude API key
is available (see below), **Claude reads the page photo and does the layout**:
one region per column in reading order, ads/photos/footers/neighbouring-page
slivers marked `skip`, everything labeled. Its boxes are snapped to Apple
Vision's pixel-accurate line boxes, over-wide boxes are split geometrically,
and wide ad-banner lines are filtered at assembly — so promo boxes stay out
of the PDF. Without a key it falls back to geometric clustering, and
`annotate` is where you fix what either detector got wrong.

### The Claude layout analyst

The API key resolves from `ANTHROPIC_API_KEY`, else from
`rageveil show geosurge.ai/api.anthropic.com/onehr-cellvm/pool` (first key of
the pool; override the entry with `RLCV_RAGEVEIL_ENTRY`). Model:
`claude-opus-4-8` (`RLCV_CLAUDE_MODEL` to override). `RLCV_NO_CLAUDE=1`
forces the offline geometric detector. Each page costs one vision request
(~15-25 s); the `d` key in the UI re-runs it per page.

## The annotation UI

Boxes are the OCR plan: each box is one region, the numbering is the reading
order, and the type controls typesetting.

| type | meaning | output |
|---|---|---|
| `body` | a column of running text | flowing paragraphs |
| `heading` | display type | `#`/`##` headings |
| `meta` | bibliography block, footnote | indented italic block |
| `skip` | ads, images, neighbouring pages | dropped |

Keys: `drag` draw (inside: move, edges: resize) · `n/p` pages · `t` cycle
type · `1-4` set type · `[`/`]` reorder · `x` delete · `u` rotate region +90°
(far page of a folded-open spread) · `r` rotate page · `d` re-detect ·
`esc` deselect. Every change saves immediately.

Draw boxes a touch loose — tight edges clip glyphs. It's fine if a box leaks
a little into a neighbouring column: leaked fragments are filtered out during
assembly (curved pages make rectangles imperfect, and that's handled).

## Pipeline

```
import   photos -> projects/<name>/source/ + previews + proposed regions
annotate browser UI on :7333, edits page JSONs live
ocr      Apple Vision per region (ROI at full res) -> pages/*.ocr.json -> draft.md
proof    optional: local MLX VLM re-reads each region crop and fixes OCR errors
build    draft.md + meta.json -> typst -> out/<name>.pdf
```

`draft.md` is deliberately human-editable (headings, `>` meta blocks, blank-line
paragraphs). Fix anything by hand and re-run `just build` — OCR won't overwrite
your edits unless you re-run `just ocr`.

## The MLX engine (`rlcv-mlx`'s namesake)

```sh
just setup-mlx          # once; first use downloads Qwen2.5-VL-7B-4bit (~4.5 GB)
just proof lrb-money    # VLM re-reads each region crop, corrects the vision OCR
just build lrb-money
```

`proof` keeps Apple Vision's layout/reading-order work but lets a local
vision-language model fix character-level damage ("$too bill" → "$100 bill",
"in 200g" → "in 2009", missing drop-caps). `just ocr <name> --engine mlx`
skips Vision entirely and transcribes with the VLM alone. Override the model
with `RLCV_MLX_MODEL=mlx-community/...`.

## Layout

```
projects/<name>/
  meta.json            title/author/source/date/languages (drives the title page)
  source/page-NNN.heic untouched photo copies
  pages/page-NNN.json  orientation + annotated regions
  pages/page-NNN.jpg   oriented preview for the UI
  pages/page-NNN.ocr.json
  crops/               region crops fed to the VLM
  draft.md             assembled text — edit freely
  out/<name>.pdf
```

Projects live in `projects/` (gitignored) or `$RLCV_PROJECTS_DIR`.

## Requirements

macOS (Vision framework, ImageIO). Nix + direnv provide `uv`, `typst`, `just`;
`uv` manages Python and the pyobjc/mlx wheels. See `COOKBOOK.md` for shooting
technique and worked recipes.
