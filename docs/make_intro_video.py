# Motion-design intro for xeno-u, rendered frame by frame with PIL and encoded with ffmpeg.
# Only measured numbers from the repo appear (see docs/VERIFIED.md); no invented figure.
# Run: python docs/make_intro_video.py
import math
import os
import random
import subprocess

from PIL import Image, ImageDraw, ImageFont

W, H, FPS, DUR = 1920, 1080, 30, 12.0
NF = int(FPS * DUR)
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "readme-intro.mp4")
FFMPEG = r"C:\Users\Yuri\ffmpeg\ffmpeg-8.1.2-essentials_build\bin\ffmpeg.exe"

BG1, BG2 = (11, 16, 23), (17, 26, 36)
CYAN, AMBER, GREEN = (61, 219, 217), (245, 182, 66), (87, 217, 119)
FG, DIM, FAINT = (232, 238, 244), (143, 163, 179), (98, 114, 127)


def font(size):
    for p in (r"C:\Windows\Fonts\consola.ttf", r"C:\Windows\Fonts\cour.ttf"):
        if os.path.exists(p):
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


def clamp01(x):
    return 0.0 if x < 0 else (1.0 if x > 1 else x)


def ease_out(p):
    p = clamp01(p)
    return 1 - (1 - p) ** 3


def ease_io(p):
    p = clamp01(p)
    return p * p * (3 - 2 * p)


def lerp(a, b, p):
    return a + (b - a) * p


def mix(c1, c2, p):
    p = clamp01(p)
    return tuple(int(lerp(a, b, p)) for a, b in zip(c1, c2))


def seg(t, t0, t1):
    """progress inside [t0, t1]"""
    return clamp01((t - t0) / (t1 - t0))


# pre-computed layout
rnd = random.Random(5)
COLS, ROWS, CELL, GAP = 27, 13, 52, 12
gx0 = (W - (COLS * (CELL + GAP) - GAP)) // 2
gy0 = 190
CELLS = []
for r in range(ROWS):
    for c in range(COLS):
        CELLS.append((gx0 + c * (CELL + GAP), gy0 + r * (CELL + GAP), rnd.random(), rnd.random() < 0.04))

TITLE = "xeno-u"
SUBTITLE = "exact pruning  ·  lossless codecs  ·  proof ledger"
PANELS = [
    ("EXACT PRUNING", "0.79% / 1.59%", "rows opened (Attn / FFN)", CYAN, [0.79, 1.59]),
    ("LOSSLESS CODECS", "76.74%", "of BF16, bit-exact", AMBER, [76.74]),
    ("PROOF LEDGER", "err = 0.0", "Kulisch · Freivalds 1000/1000", GREEN, [0.0]),
]
FINAL1 = "Nothing is claimed without a run."
FINAL2 = "github.com/bahira/xeno-u"

F_TITLE = font(190)
F_SUB = font(34)
F_PANEL_T = font(34)
F_PANEL_N = font(72)
F_PANEL_S = font(26)
F_FINAL = font(64)
F_URL = font(40)
F_MONO = font(30)

proc = subprocess.Popen(
    [FFMPEG, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
     "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
     "-c:v", "libx264", "-preset", "medium", "-crf", "18", "-pix_fmt", "yuv420p", OUT],
    stdin=subprocess.PIPE,
)


def background(d, t):
    for y in range(0, H, 4):
        p = y / H
        d.rectangle([0, y, W, y + 4], fill=mix(BG1, BG2, p))
    drift = (t * 12) % 64
    for x in range(-64, W + 64, 64):
        d.line([(x + drift, 0), (x + drift, H)], fill=(22, 32, 43))
    for y in range(0, H, 64):
        d.line([(0, y), (W, y)], fill=(22, 32, 43))


def scene_cells(d, t):
    p = seg(t, 0.2, 3.0)
    for (x, y, thr, keep) in CELLS:
        a = clamp01((p * 2.6 - thr * 1.6) / 0.45)
        if a <= 0:
            continue
        if keep:
            col = mix(BG1, CYAN, a)
        else:
            fade = clamp01((p - 0.75) / 0.25)
            col = mix(mix(BG2, FAINT, a * 0.55), BG1, fade * 0.75)
        d.rounded_rectangle([x, y, x + CELL, y + CELL], radius=6, fill=col)
    a = ease_out(seg(t, 1.4, 2.4))
    if a > 0:
        txt = "OMEGA · 17.18 GB searched exactly with a 34 MB index"
        d.text((W // 2, 1040), txt, font=F_MONO, fill=mix(BG1, DIM, a), anchor="mm")


def scene_title(d, t):
    p = seg(t, 3.2, 4.6)
    if p <= 0:
        return
    x0 = W // 2 - 330
    x = x0
    for i, ch in enumerate(TITLE):
        pp = ease_out(clamp01((p - i * 0.07) / 0.45))
        if pp > 0:
            d.text((x, 470 + (1 - pp) * 90), ch, font=F_TITLE,
                   fill=mix(BG1, FG, pp), anchor="lm")
        x += F_TITLE.getlength(ch)
    u = ease_io(seg(t, 4.0, 4.9))
    if u > 0:
        d.rectangle([x0, 590, x0 + 660 * u, 594], fill=CYAN)
    a = ease_out(seg(t, 4.4, 5.2))
    if a > 0:
        d.text((W // 2, 660), SUBTITLE, font=F_SUB, fill=mix(BG1, DIM, a), anchor="mm")


def scene_panels(d, t):
    pw, ph = 540, 320
    for i, (title, num, sub, col, vals) in enumerate(PANELS):
        p = ease_out(seg(t, 6.5 + i * 0.22, 7.5 + i * 0.22))
        if p <= 0:
            continue
        x = 90 + i * (pw + 60)
        y = 340 + (1 - p) * 260
        d.rounded_rectangle([x, y, x + pw, y + ph], radius=14,
                            fill=mix(BG1, (15, 22, 32), p), outline=mix(BG1, (34, 48, 61), p))
        d.rectangle([x, y, x + pw, y + 5], fill=mix(BG1, col, p))
        d.text((x + 34, y + 44), title, font=F_PANEL_T, fill=mix(BG1, col, p))
        cp = ease_out(seg(t, 7.2 + i * 0.25, 8.6 + i * 0.25))
        if len(vals) == 2:
            shown = f"{vals[0] * cp:.2f}% / {vals[1] * cp:.2f}%"
        elif vals[0] == 0.0:
            shown = num if cp > 0.3 else "-"
        else:
            shown = f"{vals[0] * cp:.2f}%"
        d.text((x + 34, y + 130), shown, font=F_PANEL_N, fill=mix(BG1, FG, cp))
        d.text((x + 34, y + 240), sub, font=F_PANEL_S, fill=mix(BG1, FAINT, p))


def scene_final(d, t):
    p = seg(t, 9.7, 10.8)
    if p <= 0:
        return
    words = FINAL1.split(" ")
    x = W // 2 - F_FINAL.getlength(FINAL1) // 2
    for i, wd in enumerate(words):
        a = ease_out(clamp01((p - i * 0.06) / 0.4))
        if a > 0:
            d.text((x, 470), wd, font=F_FINAL, fill=mix(BG1, FG, a), anchor="lm")
        x += F_FINAL.getlength(wd + " ")
    a = ease_out(seg(t, 10.5, 11.2))
    if a > 0:
        u = F_URL.getlength(FINAL2)
        d.rectangle([W // 2 - 160 * a, 540, W // 2 + 160 * a, 543], fill=CYAN)
        d.text((W // 2, 590), FINAL2, font=F_URL, fill=mix(BG1, CYAN, a), anchor="mm")


for f in range(NF):
    t = f / FPS
    img = Image.new("RGB", (W, H), BG1)
    d = ImageDraw.Draw(img)
    background(d, t)
    if 0.0 <= t < 3.8:
        scene_cells(d, t)
    if 3.2 <= t < 6.9:
        scene_title(d, t)
    if 6.5 <= t < 9.9:
        scene_panels(d, t)
    if t >= 9.7:
        scene_final(d, t)
    # global fade in and out
    g = min(ease_out(seg(t, 0.0, 0.5)), ease_out(seg(t, DUR - 0.6, DUR)) if t > DUR - 0.6 else 1.0)
    if g < 1.0:
        img = Image.blend(Image.new("RGB", (W, H), (0, 0, 0)), img, g)
    proc.stdin.write(img.tobytes())
    if f % 60 == 0:
        print(f"frame {f}/{NF}", flush=True)

proc.stdin.close()
proc.wait()
print("wrote", OUT, os.path.getsize(OUT), "bytes")
