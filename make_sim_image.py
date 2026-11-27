"""
make_sim_image.py
-----------------
Simulates what an OV2640 (stock lens, ~32 mm standoff) would see of the
vertical GC9 strip, in PORTRAIT orientation (480 wide x 640 tall = the
camera's VGA frame turned 90 degrees, so the 640 px axis runs along the
strip). Writes a PNG plus a ground-truth JSON.

Geometry (all from the printed strip spec):
    field of view  30 mm along the strip  ->  640/30 = 21.33 px/mm
    code           13.0 mm wide x 2.0 mm tall, 12 cells -> 1.083 mm/cell
    code pitch     8.5 mm (top edge to top edge, sector increases downward)
    label          2.2 mm monospace sector number, 2 mm right of the code

Degradations: slight tilt, defocus blur, uneven lighting + vignette,
stray-light black level, sensor noise. Reading point = image centre row.
"""

import json
import math
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import barcode_gc9 as bc

# ---- scene parameters -------------------------------------------------
W, H = 480, 640
PPM = 640 / 30.0                    # pixels per mm
CELL = 13.0 / 12 * PPM              # one code cell, px
CODE_H = 2.0 * PPM
PITCH = 8.5 * PPM
X_LEFT = 1.8 * PPM                  # code left edge inside the frame
LABEL_DX = (13.0 + 2.0) * PPM
FONT_PX = 2.2 * PPM

K = 150                             # lower-numbered code bracketing the reading point
FRAC = 0.37                         # reading point = this fraction of the way from K to K+1
READ_ROW = H / 2.0                  # fixed pixel row of the reading point

ROT_DEG = 1.0                       # strip tilt (PIL convention: counter-clockwise)
BLUR_SIGMA_PX = 0.9                 # mild defocus, in final-image pixels
NOISE_SIGMA = 3.0                   # gray levels
INK_REFLECT = 0.06                  # laser black is not perfectly black
WHITE_LEVEL = 205.0                 # paper brightness above the black offset
BLACK_OFFSET = 12.0                 # stray light

S = 4                               # supersampling factor
M = 80                              # margin so rotation never exposes the canvas edge
SEED = 7


def render():
    cw, ch = (W + 2 * M) * S, (H + 2 * M) * S
    img = Image.new("L", (cw, ch), 255)
    d = ImageDraw.Draw(img)
    font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
                              int(round(FONT_PX * S)))

    def rect(x0, y0, x1, y1):
        d.rectangle([(x0 + M) * S, (y0 + M) * S, (x1 + M) * S - 1, (y1 + M) * S - 1], fill=0)

    y_k = READ_ROW - FRAC * PITCH   # top edge of code K (before tilt)
    codes = []
    for j in range(-4, 6):
        sector = K + j
        if not (0 <= sector < bc.N_SECTORS):
            continue
        y0 = y_k + j * PITCH
        if y0 + CODE_H < -M or y0 > H + M:
            continue
        bits = bc.encode_gc9(sector)
        rect(X_LEFT, y0, X_LEFT + bc.MARKER_WIDTH_CELLS * CELL, y0 + CODE_H)
        for i, b in enumerate(bits):
            if b:
                xc = X_LEFT + (bc.MARKER_WIDTH_CELLS + i) * CELL
                rect(xc, y0, xc + CELL, y0 + CODE_H)
        d.text(((X_LEFT + LABEL_DX + M) * S, (y0 + CODE_H / 2 + M) * S),
               f"{sector:03d}", fill=0, font=font, anchor="lm")
        codes.append({"sector": sector, "top_edge_row_before_tilt": round(y0, 2),
                      "bits_msb_first": bits})

    img = img.rotate(ROT_DEG, resample=Image.BICUBIC, center=(cw / 2, ch / 2), fillcolor=255)
    img = img.crop((M * S, M * S, (M + W) * S, (M + H) * S))
    img = img.filter(ImageFilter.GaussianBlur(BLUR_SIGMA_PX * S))
    img = img.resize((W, H), Image.BOX)

    ideal = np.asarray(img, dtype=np.float64) / 255.0
    refl = INK_REFLECT + (1.0 - INK_REFLECT) * ideal

    yy, xx = np.mgrid[0:H, 0:W]
    r2 = ((xx - W / 2) / (W / 2)) ** 2 + ((yy - H / 2) / (H / 2)) ** 2
    light = (0.94 + 0.06 * xx / W) * (1.0 - 0.04 * r2)   # LED side + vignette

    rng = np.random.default_rng(SEED)
    out = BLACK_OFFSET + WHITE_LEVEL * light * refl + rng.normal(0, NOISE_SIGMA, (H, W))
    return np.clip(np.rint(out), 0, 255).astype(np.uint8), codes


def main():
    here = Path(__file__).resolve().parent
    arr, codes = render()
    Image.fromarray(arr, "L").save(here / "sim_strip_portrait.png")

    truth = {
        "image": "sim_strip_portrait.png",
        "size_px": [W, H],
        "orientation": "portrait: camera VGA frame turned 90 deg; strip runs along the 640 px axis",
        "px_per_mm": round(PPM, 4),
        "cell_px": round(CELL, 3),
        "code_width_px": round(13.0 * PPM, 2),
        "code_height_px": round(CODE_H, 2),
        "code_pitch_px": round(PITCH, 2),
        "reading_point_row": READ_ROW,
        "true_sector_below_reading_point_side": K,
        "true_fraction_K_to_K_plus_1": FRAC,
        "true_ha_minutes": K * bc.SECTOR_MINUTES + FRAC * bc.SECTOR_MINUTES,
        "tilt_deg_ccw": ROT_DEG,
        "tilt_note": "rows shift by x*sin(tilt) across the image; a decoder should "
                     "measure marker rows at the marker column and cope with the tilt",
        "blur_sigma_px": BLUR_SIGMA_PX,
        "noise_sigma_gray": NOISE_SIGMA,
        "white_level_centre_approx": BLACK_OFFSET + WHITE_LEVEL,
        "ink_level_approx": round(BLACK_OFFSET + WHITE_LEVEL * INK_REFLECT, 1),
        "visible_codes": codes,
    }
    (here / "sim_strip_truth.json").write_text(json.dumps(truth, indent=2))
    print("wrote sim_strip_portrait.png and sim_strip_truth.json")
    print(f"true HA = {truth['true_ha_minutes']:.3f} min "
          f"(sector {K} + {FRAC:.2f} of the way to {K + 1})")


if __name__ == "__main__":
    main()
