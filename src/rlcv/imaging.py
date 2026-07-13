"""Image plumbing on top of ImageIO/CoreImage (no PIL, no EXIF surprises).

Photos of flat pages routinely carry a wrong EXIF orientation (the phone
points straight down, gravity gives no hint), so we ignore EXIF entirely:
pixels are always loaded untransformed and the page orientation is decided
by Vision text-detection voting (see vision_ocr.guess_orientation) and
stored per page. All coordinates elsewhere in rlcv are normalized [0,1]
with a TOP-LEFT origin in the *oriented* image space.
"""

from __future__ import annotations

from pathlib import Path

import Quartz
from Foundation import NSURL

# EXIF/CGImagePropertyOrientation values we use: 1 = as-is, 6 = rotate 90° CW
# to make upright, 3 = 180°, 8 = 90° CCW.
ORIENTATIONS = (1, 6, 3, 8)
TURNS = {1: 0, 6: 1, 3: 2, 8: 3}  # orientation -> quarter-turns CW
FROM_TURNS = {v: k for k, v in TURNS.items()}


def add_turns(orientation: int, turns: int) -> int:
    return FROM_TURNS[(TURNS[orientation] + turns) % 4]


def rot_rect(
    rect: tuple[float, float, float, float], turns: int
) -> tuple[float, float, float, float]:
    """A normalized top-left rect as seen after rotating the image `turns`
    quarter-turns CW (for regions of a page that lies rotated within the
    photo — the far page of a folded-open magazine, etc.)."""
    x, y, w, h = rect
    for _ in range(turns % 4):
        x, y, w, h = 1.0 - y - h, x, h, w
    return (x, y, w, h)


def flip_rect(rect: tuple[float, float, float, float]) -> tuple[float, float, float, float]:
    return rot_rect(rect, 2)

SOURCE_EXTS = {".heic", ".heif", ".jpg", ".jpeg", ".png", ".tiff", ".tif"}


def _file_url(path: Path | str) -> NSURL:
    return NSURL.fileURLWithPath_(str(path))


def load_cgimage(path: Path | str, max_px: int | None = None):
    """Load raw pixels (EXIF transform deliberately NOT applied)."""
    src = Quartz.CGImageSourceCreateWithURL(_file_url(path), None)
    if src is None:
        raise FileNotFoundError(f"cannot read image: {path}")
    if max_px is None:
        img = Quartz.CGImageSourceCreateImageAtIndex(src, 0, None)
    else:
        img = Quartz.CGImageSourceCreateThumbnailAtIndex(
            src,
            0,
            {
                Quartz.kCGImageSourceCreateThumbnailFromImageAlways: True,
                Quartz.kCGImageSourceThumbnailMaxPixelSize: max_px,
                Quartz.kCGImageSourceCreateThumbnailWithTransform: False,
                Quartz.kCGImageSourceShouldCacheImmediately: True,
            },
        )
    if img is None:
        raise ValueError(f"cannot decode image: {path}")
    return img


def image_size(path: Path | str, orientation: int = 1) -> tuple[int, int]:
    """(width, height) of the image after applying `orientation`."""
    src = Quartz.CGImageSourceCreateWithURL(_file_url(path), None)
    props = Quartz.CGImageSourceCopyPropertiesAtIndex(src, 0, None)
    w = int(props[Quartz.kCGImagePropertyPixelWidth])
    h = int(props[Quartz.kCGImagePropertyPixelHeight])
    return (h, w) if orientation in (6, 8) else (w, h)


def write_oriented_jpeg(
    src_path: Path | str,
    dst_path: Path | str,
    orientation: int,
    max_px: int | None = None,
    quality: float = 0.82,
) -> tuple[int, int]:
    """Bake `orientation` into pixels and write a JPEG; returns (w, h)."""
    cg = load_cgimage(src_path, max_px=max_px)
    ci = Quartz.CIImage.imageWithCGImage_(cg)
    if orientation != 1:
        ci = ci.imageByApplyingOrientation_(orientation)
    # imageByApplyingOrientation_ can leave a non-zero extent origin; CIContext
    # writes the extent, so just record its size.
    extent = ci.extent()
    ctx = Quartz.CIContext.context()
    cs = Quartz.CGColorSpaceCreateWithName(Quartz.kCGColorSpaceSRGB)
    ok, err = ctx.writeJPEGRepresentationOfImage_toURL_colorSpace_options_error_(
        ci,
        _file_url(dst_path),
        cs,
        {Quartz.kCGImageDestinationLossyCompressionQuality: quality},
        None,
    )
    if not ok:
        raise RuntimeError(f"JPEG write failed for {dst_path}: {err}")
    return int(extent.size.width), int(extent.size.height)


def write_crop_jpeg(
    src_path: Path | str,
    dst_path: Path | str,
    orientation: int,
    rect: tuple[float, float, float, float],
    max_px: int | None = None,
    quality: float = 0.9,
) -> tuple[int, int]:
    """Crop `rect` (normalized, top-left origin, oriented space) to a JPEG.

    Used to hand region crops to the MLX VLM engine.
    """
    x, y, w, h = rect
    cg = load_cgimage(src_path)
    ci = Quartz.CIImage.imageWithCGImage_(cg)
    if orientation != 1:
        ci = ci.imageByApplyingOrientation_(orientation)
    extent = ci.extent()
    ew, eh = extent.size.width, extent.size.height
    # top-left normalized -> CoreImage bottom-left pixels
    crop = Quartz.CGRectMake(
        extent.origin.x + x * ew,
        extent.origin.y + (1.0 - y - h) * eh,
        w * ew,
        h * eh,
    )
    ci = ci.imageByCroppingToRect_(crop)
    if max_px is not None:
        scale = min(1.0, max_px / max(crop.size.width, crop.size.height))
        if scale < 1.0:
            ci = ci.imageByApplyingTransform_(
                Quartz.CGAffineTransformMakeScale(scale, scale)
            )
    ctx = Quartz.CIContext.context()
    cs = Quartz.CGColorSpaceCreateWithName(Quartz.kCGColorSpaceSRGB)
    ok, err = ctx.writeJPEGRepresentationOfImage_toURL_colorSpace_options_error_(
        ci,
        _file_url(dst_path),
        cs,
        {Quartz.kCGImageDestinationLossyCompressionQuality: quality},
        None,
    )
    if not ok:
        raise RuntimeError(f"JPEG write failed for {dst_path}: {err}")
    final = ci.extent()
    return int(final.size.width), int(final.size.height)
