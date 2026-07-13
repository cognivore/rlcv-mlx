# rlcv cookbook

Worked recipes and hard-won lessons. Commands assume `direnv`/`nix develop`
is active in the repo root.

## Shooting technique (matters more than anything downstream)

- **One page per photo, camera square over it, page flat.** Everything else
  is recoverable, but text hidden in a fold or cut off at the frame edge is
  gone for good.
- Fill the frame with the page. A whole 5712×4284 iPhone shot of one LRB
  page gives Vision ~300 dpi — plenty. Two pages per shot halves that.
- Curl and tilt are fine (the assembler filters neighbouring-column bleed
  and Vision tracks curved lines), but avoid shadows across small print.
- EXIF rotation is ignored on purpose: photos taken pointing straight down
  carry random orientation, so rlcv votes on the text direction instead.
  If a page still comes up sideways in the UI, tap `r`.

## The standard session

```sh
just import "~/Documents/WYRM/LRB/20260421 - 48 - 9" lrb-squillions
just annotate lrb-squillions
#   page 1: delete the ad boxes, confirm title/byline/bibliography boxes,
#           check the column numbering reads 1,2,3,4 left to right
#   fill in title/author/source/date in the sidebar
just pdf lrb-squillions
open projects/lrb-squillions/out/lrb-squillions.pdf
```

## Recipe: import straight from AirDrop

AirDropped photos land in `~/Downloads` as `IMG_NNNN.HEIC`. Move each
batch into its own folder first (import takes every image in the folder,
lexically sorted = shot order):

```sh
mkdir -p ~/Documents/WYRM/LRB/next-piece
mv ~/Downloads/IMG_07*.HEIC ~/Documents/WYRM/LRB/next-piece/
just import ~/Documents/WYRM/LRB/next-piece lrb-next-piece
```

## Recipe: fix OCR misreads with the local VLM

Apple Vision is fast and layout-accurate but fumbles characters on photos
("in 200g" for "in 2009", "$too bill", "go per cent"). The MLX proof pass
re-reads every region crop with Qwen2.5-VL and patches the text while
keeping Vision's layout work:

```sh
just setup-mlx           # once
just proof lrb-squillions
just build lrb-squillions
```

Proof output is length-checked per region; when the VLM under-delivers,
the Vision text is kept, so a bad VLM day can't lose you a column.

## Recipe: hand-fix the draft

`draft.md` is the source of truth for `build`. It's plain markdown-ish:

```
# Squillions            <- article title (h1)
## John Lanchester      <- byline (h2)
> Everybody Loves...    <- bibliography/footnote blocks (italic in the PDF)

Paragraphs separated by blank lines.
```

Edit it, re-run `just build`. Only `just ocr`/`just proof` regenerate it.

## Recipe: a page that's actually two half-pages

A photo of an open spread (both pages visible, only the bottom half in
frame) still works: box all eight visible column-halves left to right —
reading order is the box order, and paragraphs stitch across photos. The
column tops that were out of frame are simply missing, so prefer a re-shoot
when you can.

If the *far* page of a folded-back spread is rotated in the photo, select
its boxes and press `u` until the badge shows the right ⟳ angle — OCR then
reads that region in its own rotated frame.

## Recipe: different magazine, different language

```sh
# per project, in meta.json:
"languages": ["lv", "en-GB"]      # tesseract-style lists, Vision language IDs
```

## Recipe: ads keep ending up in the PDF

They shouldn't: with a Claude key available, `detect` has Claude read the
page and mark ads/photos/footers as `skip`, skip boxes act as a negative
mask during OCR, and assembly drops lines much wider than the column (ad
banners). If something still slips through on an unusual layout:

- press `d` on the page in the annotate UI (a fresh Claude pass), or draw a
  `skip` box over the offender yourself — skip regions mask ALL other boxes;
- worst case, delete the line from `draft.md` and `just build`.

`RLCV_NO_CLAUDE=1 just detect <name>` compares against the offline
geometric detector when you suspect Claude mis-read a page.

## Debugging

- `just status <name>` — what's annotated, OCR'd, built.
- `pages/page-NNN.ocr.json` — raw per-region lines with confidences; the
  assembler's view of the world.
- Overlay check: the annotate UI *is* the debugger — box colours/numbers
  are exactly what OCR will read and in what order.
- `RLCV_MLX_MODEL=mlx-community/Qwen2.5-VL-32B-Instruct-4bit just proof …`
  for the bigger gun on a bad scan (128 GB machines laugh at 32B).
