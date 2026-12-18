"""Burning subtitle lines into frames: the font list, the text renderer, the blend.

One renderer serves two customers — the node, which blends the result into the
frame tensor, and the panel's preview, which shows the very same picture over
the video — so what the preview shows is what gets written.

A line is drawn in white with a black outline at `size` percent of the frame
height, wrapped to 90% of the frame width, and placed with its centre at
(`x`, `y`) as fractions of the frame, pushed back inside the frame if it would
stick out.
"""

import os
import sys
import threading
import unicodedata

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from . import cuts

AUTO_FONT = "auto"

_FONT_EXTENSIONS = (".ttf", ".otf", ".ttc", ".otc")
_MAX_FACES = 16  # faces read out of one collection file

# What "auto" tries, in order: fonts with Japanese glyphs first, since a Latin
# font renders Japanese as boxes and the reverse works fine.
_AUTO_FAMILIES = (
    "Yu Gothic",
    "Meiryo",
    "BIZ UDGothic",
    "MS Gothic",
    "Hiragino Sans",
    "Hiragino Kaku Gothic ProN",
    "Noto Sans CJK JP",
    "Noto Sans JP",
    "IPAGothic",
    "Malgun Gothic",
    "Microsoft YaHei",
    "Arial",
    "Segoe UI",
    "Helvetica",
    "DejaVu Sans",
    "Liberation Sans",
)

_WRAP_WIDTH = 0.9  # of the frame width
_OUTLINE = 0.08  # of the font size
_LINE_GAP = 0.15  # of the font size

_fonts = None
_fonts_guard = threading.Lock()


def _font_directories():
    here = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fonts")
    dirs = [here]
    try:
        import folder_paths

        dirs.append(os.path.join(folder_paths.models_dir, "fonts"))
    except Exception:
        pass
    if sys.platform == "win32":
        dirs.append(os.path.join(os.environ.get("WINDIR", r"C:\Windows"), "Fonts"))
        local = os.environ.get("LOCALAPPDATA")
        if local:
            dirs.append(os.path.join(local, "Microsoft", "Windows", "Fonts"))
    elif sys.platform == "darwin":
        dirs += [
            "/System/Library/Fonts",
            "/Library/Fonts",
            os.path.expanduser("~/Library/Fonts"),
        ]
    else:
        dirs += [
            "/usr/share/fonts",
            "/usr/local/share/fonts",
            os.path.expanduser("~/.fonts"),
            os.path.expanduser("~/.local/share/fonts"),
        ]
    return dirs


def _scan_fonts():
    """`{label: (path, face index)}` for every scalable font face that can be opened."""
    found = {}
    for directory in _font_directories():
        for root, _dirs, files in os.walk(directory):
            for name in sorted(files):
                if not name.lower().endswith(_FONT_EXTENSIONS):
                    continue
                path = os.path.join(root, name)
                collection = name.lower().endswith((".ttc", ".otc"))
                for face in range(_MAX_FACES if collection else 1):
                    try:
                        family, style = ImageFont.truetype(
                            path, 12, index=face
                        ).getname()
                    except Exception:
                        break
                    if not family:
                        continue
                    label = f"{family} {style}".strip() if style else family
                    if label in found:
                        # Same name from another file: tell them apart by file.
                        label = f"{label} ({name})"
                    found.setdefault(label, (path, face))
    return found


def fonts():
    """The font faces on this machine, scanned once."""
    global _fonts
    with _fonts_guard:
        if _fonts is None:
            _fonts = _scan_fonts()
        return _fonts


def font_names():
    """The `font` combo's options: `auto`, then every face by name."""
    return [AUTO_FONT, *sorted(fonts(), key=str.casefold)]


def _auto_font():
    table = fonts()
    for family in _AUTO_FAMILIES:
        for style in ("Regular", "Medium", "W4", "W3", ""):
            label = f"{family} {style}".strip()
            if label in table:
                return table[label]
        for label in sorted(table):
            if label.startswith(family):
                return table[label]
    return next(iter(table.values()), None)


def load_font(name, pixels):
    """A PIL font for the combo value `name` at `pixels` tall."""
    pixels = max(4, int(round(pixels)))
    if name and name != AUTO_FONT:
        entry = fonts().get(name)
        if entry is None:
            raise ValueError(
                f"The font '{name}' is not installed on this machine; pick "
                "another one (or 'auto') on the node"
            )
    else:
        entry = _auto_font()
    if entry is None:
        return ImageFont.load_default(pixels)
    return ImageFont.truetype(entry[0], pixels, index=entry[1])


def _pieces(text):
    """The units a line may be broken between: words, or single wide characters."""
    pieces = []
    current = ""
    for char in text:
        wide = unicodedata.east_asian_width(char) in "WF"
        if char.isspace():
            if current:
                pieces.append(current)
            current = ""
            pieces.append(" ")
        elif wide:
            if current:
                pieces.append(current)
            current = ""
            if char in cuts._CLOSERS and pieces and pieces[-1] != " ":
                pieces[-1] += char  # closing punctuation stays with what it closes
            else:
                pieces.append(char)
        else:
            current += char
    if current:
        pieces.append(current)
    return pieces


def wrap(text, font, limit):
    """`text` as lines no wider than `limit` pixels (a single over-long piece is left whole)."""
    lines = []
    for paragraph in text.splitlines() or [""]:
        line = ""
        for piece in _pieces(paragraph):
            candidate = line + piece
            if line.strip() and font.getlength(candidate.strip()) > limit:
                lines.append(line.strip())
                line = "" if piece == " " else piece
            else:
                line = candidate
        lines.append(line.strip())
    return [line for line in lines if line] or [""]


def render(text, font_name, size, width, height):
    """The subtitle `text` as an RGBA uint8 array, cropped to the text; None when there is nothing to draw.

    `size` is the font size in percent of `height`; lines are wrapped to the
    frame `width`.
    """
    text = (text or "").strip()
    if not text:
        return None
    pixels = max(4, int(round(height * float(size) / 100.0)))
    font = load_font(font_name, pixels)
    outline = max(1, int(round(pixels * _OUTLINE)))
    lines = wrap(text, font, width * _WRAP_WIDTH - 2 * outline)
    body = "\n".join(lines)
    spacing = int(round(pixels * _LINE_GAP))
    probe = ImageDraw.Draw(Image.new("RGBA", (1, 1)))
    box = probe.multiline_textbbox(
        (0, 0), body, font=font, spacing=spacing, align="center", stroke_width=outline
    )
    w = max(1, int(box[2] - box[0]))
    h = max(1, int(box[3] - box[1]))
    image = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    ImageDraw.Draw(image).multiline_text(
        (-box[0], -box[1]),
        body,
        font=font,
        fill=(255, 255, 255, 255),
        spacing=spacing,
        align="center",
        stroke_width=outline,
        stroke_fill=(0, 0, 0, 255),
    )
    return np.asarray(image, dtype=np.uint8)


def place(overlay_w, overlay_h, width, height, x, y):
    """Top-left corner of an overlay centred on (`x`, `y`) of the frame, kept inside it."""
    left = int(round(float(x) * width - overlay_w / 2.0))
    top = int(round(float(y) * height - overlay_h / 2.0))
    left = max(0, min(left, width - overlay_w))
    top = max(0, min(top, height - overlay_h))
    return left, top


def burn(images, cue_list, fps, font_name, size, x, y, progress=None):
    """Blend the cues into `images` ([N, H, W, 3] float 0..1) in place.

    Each cue is rendered once and blended into every frame it covers, as one
    tensor operation over that block of frames.
    """
    count, height, width = int(images.shape[0]), int(images.shape[1]), int(images.shape[2])
    for done, cue in enumerate(cue_list, 1):
        first = max(0, int(round(cue["start"] * fps)))
        last = min(count, int(round(cue["end"] * fps)))
        if last > first:
            overlay = render(cue["text"], font_name, size, width, height)
            if overlay is not None:
                # An overlay larger than the frame is cut down to it.
                overlay = overlay[:height, :width]
                oh, ow = overlay.shape[:2]
                left, top = place(ow, oh, width, height, x, y)
                rgba = torch.from_numpy(overlay.astype(np.float32) / 255.0)
                colour = rgba[..., :3].to(images.device)
                alpha = rgba[..., 3:].to(images.device)
                block = images[first:last, top : top + oh, left : left + ow, :]
                block.mul_(1.0 - alpha).add_(colour * alpha)
        if progress is not None:
            progress(done)
    return images
