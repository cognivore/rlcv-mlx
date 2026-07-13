# rlcv — page photos -> annotated columns -> single-column iPad PDF
# Typical session:
#   just import "~/Downloads" lrb-money     # or a folder of AirDropped HEICs
#   just annotate lrb-money                 # draw/fix column boxes in the browser
#   just pdf lrb-money                      # OCR + typeset -> projects/lrb-money/out/lrb-money.pdf

set quiet

default:
    just --list

# One-time: create the venv and install rlcv (pyobjc Vision bindings)
setup:
    uv sync

# Install with the MLX VLM engine too (downloads nothing yet; model pulls on first use)
setup-mlx:
    uv sync --extra mlx

# Import photos (HEIC/JPEG/PNG files, or a directory of them) into a new project
import src name:
    uv run rlcv import {{quote(src)}} --project {{quote(name)}}

# Open the annotation UI (auto-opens browser; Ctrl-C when done)
annotate name port="7333":
    uv run rlcv serve {{quote(name)}} --port {{port}} --open

# Re-run automatic column detection (all pages, or one with --page)
detect name *args:
    uv run rlcv detect {{quote(name)}} {{args}}

# OCR annotated regions -> draft.md (engine: vision | mlx)
ocr name *args:
    uv run rlcv ocr {{quote(name)}} {{args}}

# Typeset draft.md -> out/<name>.pdf
build name:
    uv run rlcv build {{quote(name)}}

# OCR + typeset in one go
pdf name *args:
    uv run rlcv ocr {{quote(name)}} {{args}}
    uv run rlcv build {{quote(name)}}

# Proofread draft.md against the page crops with a local MLX VLM (needs setup-mlx)
proof name *args:
    uv run rlcv proof {{quote(name)}} {{args}}

# Project status (pages, regions, OCR/draft/PDF freshness)
status name:
    uv run rlcv status {{quote(name)}}

# List projects
projects:
    ls -1 projects 2>/dev/null || echo "(no projects yet)"
