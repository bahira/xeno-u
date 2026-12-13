# Builds docs/readme-demo.gif from the real --quick log lines (no invented number).
# Run: python docs/make_demo_gif.py
from PIL import Image, ImageDraw, ImageFont
import os

W, H = 900, 430
BG = (11, 16, 23)
FG = (232, 238, 244)
DIM = (143, 163, 179)
CYAN = (61, 219, 217)
AMBER = (245, 182, 66)
GREEN = (87, 217, 119)

LINES = [
    ("$ gcc -O3 -march=native -fopenmp xeno_omega_complete.c -lm -o omega", DIM),
    ("$ ./omega --quick", DIM),
    ("[FOULEK]  Split=65.78% Joint=65.19% | Top7=74.59% | Wave=26.77%", FG),
    ("           Base243=3.32% (all exact=1)", FG),
    ("[ALGEBRA] Kulisch err=0.0e+00 | Freivalds honest:1 cheat:0", FG),
    ("[PARITY]  Att_open=56/9768 (err=2.384e-07)", CYAN),
    ("           FFN_open=128/9530 (err=4.694e-07)", CYAN),
    ("[STATUS]  ALL_PASS_BIT_EXACT", GREEN),
]


def font(size):
    for p in (r"C:\Windows\Fonts\consola.ttf", r"C:\Windows\Fonts\cour.ttf"):
        if os.path.exists(p):
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


def frame(n_lines, end_card=False):
    img = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(img)
    f = font(19)
    d.rectangle([0, 0, W, 4], fill=CYAN)
    d.text((28, 24), "xeno-u  ·  exact pruning, lossless codecs, proof ledger", font=font(20), fill=FG)
    y = 76
    for text, color in LINES[:n_lines]:
        d.text((28, y), text, font=f, fill=color)
        y += 34
    if end_card:
        d.text((28, 372), "every number: docs/VERIFIED.md  ·  i7-7660U, no GPU", font=font(16), fill=DIM)
    return img


frames = [frame(n) for n in range(1, len(LINES) + 1)]
frames += [frame(len(LINES), end_card=True)] * 6

out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "readme-demo.gif")
frames[0].save(out, save_all=True, append_images=frames[1:], duration=550, loop=0, optimize=True)
print("wrote", out, os.path.getsize(out), "bytes,", len(frames), "frames")
