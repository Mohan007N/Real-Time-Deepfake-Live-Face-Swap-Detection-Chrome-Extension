"""
AI FaceShield — Icon Generator
================================
Generates all required PNG icons for the Chrome extension
using only the Python standard library + Pillow.

Run once before loading the extension:
    python generate_icons.py

Output:
    chrome_extension/icons/icon16.png
    chrome_extension/icons/icon32.png
    chrome_extension/icons/icon48.png
    chrome_extension/icons/icon128.png
"""

import math
from pathlib import Path
from PIL import Image, ImageDraw, ImageFilter

SIZES     = [16, 32, 48, 128]
ICONS_DIR = Path(__file__).parent / "chrome_extension" / "icons"


def draw_shield_icon(size: int) -> Image.Image:
    """
    Draw the AI FaceShield shield + eye logo at a given pixel size.
    Uses SSAA (4x super-sampling) for smooth edges.
    """
    scale   = 4
    S       = size * scale
    img     = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    draw    = ImageDraw.Draw(img)

    cx, cy  = S // 2, S // 2
    margin  = int(S * 0.06)

    # ── Shield polygon ──────────────────────────────────────────────────────
    # Classic shield: top-left, top-right, bottom-right taper, bottom point
    left   = margin
    right  = S - margin
    top    = margin
    mid_y  = int(S * 0.55)
    bot    = S - int(S * 0.06)

    shield_pts = [
        (cx, top),              # top centre
        (right, int(S * 0.25)), # top-right
        (right, mid_y),         # right-middle
        (cx, bot),              # bottom point
        (left, mid_y),          # left-middle
        (left, int(S * 0.25)),  # top-left
    ]

    # Gradient fill by drawing horizontal bands
    for y in range(top, bot + 1):
        t   = (y - top) / max(bot - top, 1)
        r   = int(2  + (0  - 2)  * t)
        g   = int(62 + (119 - 62) * t)
        b   = int(138 + (182 - 138) * t)
        draw.line([(left, y), (right, y)], fill=(r, g, b, 255))

    # Clip to shield shape using a mask
    mask = Image.new("L", (S, S), 0)
    mask_draw = ImageDraw.Draw(mask)
    mask_draw.polygon(shield_pts, fill=255)
    img.putalpha(mask)

    # Shield border
    border_draw = ImageDraw.Draw(img)
    border_draw.polygon(shield_pts, outline=(0, 180, 216, 220), width=max(2, S // 60))

    # ── Eye (iris) ──────────────────────────────────────────────────────────
    eye_cx  = cx
    eye_cy  = int(S * 0.44)
    eye_r   = int(S * 0.20)

    # Outer glow
    for glow in range(3, 0, -1):
        alpha = 60 * glow
        border_draw.ellipse(
            [eye_cx - eye_r - glow * 2, eye_cy - eye_r - glow * 2,
             eye_cx + eye_r + glow * 2, eye_cy + eye_r + glow * 2],
            fill=(0, 180, 216, alpha)
        )

    # Iris
    border_draw.ellipse(
        [eye_cx - eye_r, eye_cy - eye_r, eye_cx + eye_r, eye_cy + eye_r],
        fill=(0, 180, 216, 255)
    )

    # Pupil
    pupil_r = int(eye_r * 0.50)
    border_draw.ellipse(
        [eye_cx - pupil_r, eye_cy - pupil_r, eye_cx + pupil_r, eye_cy + pupil_r],
        fill=(0, 8, 20, 255)
    )

    # Highlight
    hl_r  = int(eye_r * 0.18)
    hl_ox = int(eye_r * 0.25)
    hl_oy = int(eye_r * 0.25)
    border_draw.ellipse(
        [eye_cx - hl_ox - hl_r, eye_cy - hl_oy - hl_r,
         eye_cx - hl_ox + hl_r, eye_cy - hl_oy + hl_r],
        fill=(255, 255, 255, 210)
    )

    # ── Downscale with LANCZOS ────────────────────────────────────────────────
    final = img.resize((size, size), Image.LANCZOS)
    return final


def main():
    ICONS_DIR.mkdir(parents=True, exist_ok=True)

    for size in SIZES:
        icon = draw_shield_icon(size)
        out  = ICONS_DIR / f"icon{size}.png"
        icon.save(out, "PNG", optimize=True)
        print(f"  ✅ Generated: {out}")

    print(f"\n✅ All {len(SIZES)} icons saved to: {ICONS_DIR}")


if __name__ == "__main__":
    print("🎨 AI FaceShield — Generating icons ...")
    main()
