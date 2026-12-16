#!/usr/bin/env python3
"""Draws the pixel-art README header, still and animated.

A hammer, held by no one, pulls itself out of the anvil and strikes it once.
A wave of heat runs through the "forge" wordmark; the hammer spins along
with it and slides into the ground behind the last letter.

    python3 assets/brand/make_header.py   # needs Pillow and NumPy

Writes header-{dark,light}.png, the still the README shows: the anvil and
the word at rest. Next to them, the animations:
header-{dark,light}.gif, and header-status-{dark,light}.gif, the same
with a status line under the word, COMPILING while the hammer works and
DONE once it is gone. Every art pixel is CELL x CELL image pixels; the README
shows the image at half its width, so one art pixel is CELL/2 CSS pixels
and stays sharp at 1x and 2x.
"""

import math
import os
import random

import numpy as np
from PIL import Image

CELL = 10
W, H = 84, 52
FRAME_MS = 40

# Glyphs: '#' face. Rows 0-3 ascender, 4-11 x-height, 12-15 descender.
GLYPHS = {
    "f": [
        "..####",
        ".#####",
        ".##...",
        ".##...",
        "######",
        "######",
        ".##...",
        ".##...",
        ".##...",
        ".##...",
        ".##...",
        ".##...",
    ],
    "o": [
        "", "", "", "",
        ".#####.",
        "#######",
        "##...##",
        "##...##",
        "##...##",
        "##...##",
        "#######",
        ".#####.",
    ],
    "r": [
        "", "", "", "",
        "##.###",
        "######",
        "###..#",
        "##....",
        "##....",
        "##....",
        "##....",
        "##....",
    ],
    "g": [
        "", "", "", "",
        ".######",
        "#######",
        "##...##",
        "##...##",
        "##...##",
        "##...##",
        "#######",
        ".######",
        ".....##",
        ".....##",
        "######.",
        "#####..",
    ],
    "e": [
        "", "", "", "",
        ".#####.",
        "#######",
        "##...##",
        "#######",
        "#######",
        "##.....",
        "#######",
        ".######",
    ],
}

# The anvil of assets/forge_logo.svg, sampled at 1/40.
ANVIL_TOP = [(336, 208), (800, 208), (848, 256), (848, 320), (288, 320), (288, 256)]
ANVIL_BODY = [
    (80, 384), (848, 384), (848, 512), (688, 512), (640, 592), (688, 640),
    (736, 640), (784, 688), (784, 768), (224, 768), (224, 688), (272, 640),
    (336, 640), (384, 592), (352, 544), (320, 544), (80, 432),
]

# Heat ramp, cold to white-hot.
HEAT = ["#7f1d1d", "#b91c1c", "#dc2626", "#ea580c", "#f97316", "#fb923c", "#fbbf24", "#fde68a", "#fffbeb"]
SPARK = ["#fffbeb", "#fde68a", "#fbbf24", "#f97316", "#ea580c", "#b91c1c"]

THEMES = {
    "dark": {
        "face": "#d0d7de",
        "shine": "#f6f8fa",
        "shadow": "#3d444d",
        "anvil": "#161b22",
        "outline": "#8b949e",
        "metal": "#c2410c",
        "metal_hi": "#ea580c",
        "head": "#8b949e",
        "head_hi": "#c9d1d9",
        "handle": "#9a6b3f",
        "handle_dk": "#6b4423",
        "smear": "#3d444d",
    },
    "light": {
        "face": "#424a53",
        "shine": "#6e7781",
        "shadow": "#afb8c1",
        "anvil": "#24292f",
        "outline": "#24292f",
        "metal": "#c2410c",
        "metal_hi": "#ea580c",
        "head": "#57606a",
        "head_hi": "#8c959f",
        "handle": "#9a6b3f",
        "handle_dk": "#6b4423",
        "smear": "#d8dee4",
    },
}


def inside(poly, x, y):
    c = False
    for i in range(len(poly)):
        (x1, y1), (x2, y2) = poly[i], poly[i - 1]
        if (y1 > y) != (y2 > y) and x < (x2 - x1) * (y - y1) / (y2 - y1) + x1:
            c = not c
    return c


def raster(poly, ox, oy, scale=40):
    return {(cx + ox, cy + oy) for cy in range(30) for cx in range(30)
            if inside(poly, (cx + 0.5) * scale, (cy + 0.5) * scale)}


def outline(cells):
    return {(x + dx, y + dy) for x, y in cells for dx in (-1, 0, 1) for dy in (-1, 0, 1)
            if (x + dx, y + dy) not in cells}


# Layout -------------------------------------------------------------------
AX, AY = 8, 27  # svg (0,0) maps to cell (AX, AY)
top = raster(ANVIL_TOP, AX, AY - 1)  # one row up: a clear row between the outlines
body = raster(ANVIL_BODY, AX, AY)
anvil_edge = outline(top) | outline(body)
TOP_Y = min(y for _, y in top)
STRIKE_X = sum(x for x, y in top if y == TOP_Y) / sum(1 for _, y in top if y == TOP_Y)

WX, WY = 37, 34  # wordmark origin (top of the ascender row)
BASE = WY + 12  # first row under the x-height: the ground
letters = []  # face cells
x = WX
for ch in "forge":
    g = GLYPHS[ch]
    letters += [(x + c, WY + r) for r, row in enumerate(g) for c, v in enumerate(row) if v == "#"]
    last = (x, max(len(r) for r in g))
    x += last[1] + 2
letter_set = set(letters)
E_X = last[0] + (last[1] - 1) / 2  # middle of the "e"


# The hammer ---------------------------------------------------------------
# Local coordinates: s runs along the handle from its end (0) to the far
# face of the head (13.2); t runs across it. A pose turns the hammer by `th`
# around the point s = ps of its handle, placed at (x, y): ps = 1 is a hand
# at the grip, ps = 4 the fingers it spins between. th = 0 points the head
# left, 90 up, 180 right, 270 down.
GRIP, FINGERS = 1.0, 4.0


def axis(th):
    a = math.radians(th)
    return -math.cos(a), -math.sin(a)


def hammer_cells(x, y, th, ps):
    ux, uy = axis(th)
    nx, ny = -uy, ux
    out = {}
    for cy in range(int(y) - 15, int(y) + 16):
        for cx in range(int(x) - 15, int(x) + 16):
            counts = {}
            for oy in (1 / 6, 0.5, 5 / 6):
                for ox in (1 / 6, 0.5, 5 / 6):
                    dx, dy = cx + ox - x, cy + oy - y
                    s = ps + dx * ux + dy * uy
                    t = dx * nx + dy * ny
                    if 10 <= s <= 13.2 and -2.5 <= t <= 3.5:
                        k = "head_hi" if s > 12.2 else "head"
                    elif 0 <= s <= 10 and -0.9 <= t <= 0.9:
                        k = "handle_dk" if t > 0 else "handle"
                    else:
                        continue
                    counts[k] = counts.get(k, 0) + 1
            if sum(counts.values()) >= 3:
                out[(cx, cy)] = max(counts, key=counts.get)
    return out


def at(p, ps):
    """The same pose `p`, described by the point ps of the handle."""
    x, y, th, ps0, layer, clip = p
    ux, uy = axis(th)
    return x + (ps - ps0) * ux, y + (ps - ps0) * uy, th, ps, layer, clip


EASE = {
    "lin": lambda u: u,
    "smooth": lambda u: u * u * (3 - 2 * u),
    "out": lambda u: 1 - (1 - u) ** 3,
    "in": lambda u: u * u,
}

# Choreography, as key poses (frame, x, y, th, ps, layer, clip, ease): the
# ease shapes the way into that key. Rows at or below `clip` are hidden;
# layer "anvil" draws the hammer behind the anvil, "letters" behind the
# wordmark, "front" over everything.
SX, TY = STRIKE_X, TOP_Y
REST = (SX + 10.6, TY - 2.5)  # grip that rests the head on the anvil
EMERGE = 6
STRIKE = 27
KEYS = [
    # Pulled out of the anvil, handle first.
    (EMERGE, SX, TY + 2, 270, GRIP, "anvil", TY, "lin"),
    (16, SX, TY - 17, 270, GRIP, "anvil", TY, "out"),
    # Swung up over the shoulder, held back while it gathers...
    (22, REST[0] + 1.5, REST[1] - 8, 100, GRIP, "front", None, "smooth"),
    (23, REST[0] + 1.7, REST[1] - 8.2, 104, GRIP, "front", None, "lin"),
    (24, REST[0] + 1.3, REST[1] - 8.4, 108, GRIP, "front", None, "lin"),
    # ...and one blow.
    (25, REST[0] + 0.8, REST[1] - 4, 60, GRIP, "front", None, "lin"),
    (26, REST[0] + 0.3, REST[1] - 1.2, 22, GRIP, "front", None, "lin"),
    (STRIKE, REST[0], REST[1], 0, GRIP, "front", None, "lin"),
    (STRIKE + 3, REST[0], REST[1], 0, GRIP, "front", None, "lin"),
]

# Then it spins off the anvil and along the word, slowing down as it lines
# up with the way in, and slides head first into the ground behind the "e".
RIDE = STRIKE + 3
DIVE = RIDE + 36
GONE = DIVE + 14
DIVE_DIR = (math.cos(math.radians(50)), math.sin(math.radians(50)))
DIVE_TH = math.degrees(math.atan2(-DIVE_DIR[1], -DIVE_DIR[0])) % 360
REACH = 13.2 - FINGERS  # fingers to the face of the head
_entry = (E_X + 1 - REACH * DIVE_DIR[0], BASE - REACH * DIVE_DIR[1])  # fingers when the head meets the ground
DIVE_FROM = (_entry[0] - 20 * DIVE_DIR[0], _entry[1] - 20 * DIVE_DIR[1])
DIVE_LEN = (BASE + 4 * DIVE_DIR[1] + 0.5 - DIVE_FROM[1]) / DIVE_DIR[1]  # until the handle is under
SPIN = DIVE_TH + 7 * 360  # seven and a half turns on the way


def bezier(a, c, b, u):
    return tuple((1 - u) ** 2 * a[i] + 2 * u * (1 - u) * c[i] + u * u * b[i] for i in (0, 1))


def spin(k):
    """Angle k frames into the ride: full speed, then slowing to a stop over
    the last quarter as the head lines up with the way in."""
    n = DIVE - RIDE
    k1 = 0.75 * n
    w = SPIN / (k1 + (n - k1) / 2)
    if k <= k1:
        return w * k
    v = (k - k1) / (n - k1)
    return w * k1 + w * (n - k1) * (v - v * v / 2)


def pose(f):
    if f < EMERGE or f >= GONE:
        return None
    if f >= DIVE:
        u = (f - DIVE) / (GONE - 1 - DIVE)
        d = DIVE_LEN * (0.25 * u + 0.75 * u * u)
        return (DIVE_FROM[0] + d * DIVE_DIR[0], DIVE_FROM[1] + d * DIVE_DIR[1], SPIN, FINGERS,
                "letters", BASE)
    if f > RIDE:
        u = (f - RIDE) / (DIVE - RIDE)
        start = at((REST[0], REST[1], 0, GRIP, None, None), FINGERS)
        x, y = bezier(start, (SX + 14, TY - 24), DIVE_FROM, 1 - (1 - u) ** 3)
        return x, y, spin(f - RIDE), FINGERS, "front", None
    for (f0, *a), (f1, *b) in zip(KEYS, KEYS[1:]):
        if f0 <= f <= f1:
            pa = at(tuple(a[:6]), b[3])
            u = EASE[b[6]]((f - f0) / (f1 - f0))
            x = pa[0] + (b[0] - pa[0]) * u
            y = pa[1] + (b[1] - pa[1]) * u
            th = pa[2] + (b[2] - pa[2]) * u
            layer, clip = (a[4], a[5]) if f == f0 else (b[4], b[5])
            return x, y, th, b[3], layer, clip
    return None


# Frame times. The spin and the dive run at 20 ms a frame, the rest at 40;
# T is the time in 40 ms steps, which sparks and heat run on.
DUR = []
T = []
_t = 0.0
FRAMES = 0
while True:
    d = 400 if FRAMES == 0 else 120 if FRAMES == STRIKE else 20 if RIDE < FRAMES < GONE else FRAME_MS
    T.append(_t)
    DUR.append(d)
    _t += d / FRAME_MS
    FRAMES += 1
    if FRAMES > GONE and _t - T[STRIKE] > 66:  # until the word has cooled
        break

POSES = [pose(f) for f in range(FRAMES)]


def smear(f):
    """Poses between the last frame and this one when the hammer moves fast,
    drawn as a blur."""
    a, b = POSES[f - 1] if f else None, POSES[f]
    if not a or not b or a[4] != b[4]:
        return []
    a = at(a, b[3])
    dth, dist = abs(b[2] - a[2]), math.hypot(b[0] - a[0], b[1] - a[1])
    if dth < 20 and dist < 2.5:
        return []
    n = max(2, math.ceil(dth / 10), math.ceil(dist / 1.5))
    return [(a[0] + (b[0] - a[0]) * i / n, a[1] + (b[1] - a[1]) * i / n,
             a[2] + (b[2] - a[2]) * i / n, b[3], b[4], b[5]) for i in range(1, n)]


# Sparks -------------------------------------------------------------------
rng = random.Random(7)
particles = []


def burst(f0, x, y, n, speed=(0.6, 2.0), spread=(15, 165), life=(5, 12), jitter=2):
    for _ in range(n):
        a = math.radians(rng.uniform(*spread))
        v = rng.uniform(*speed)
        particles.append({"f0": f0, "x": x + rng.uniform(-jitter, jitter), "y": y - 0.5,
                          "vx": math.cos(a) * v, "vy": -math.sin(a) * v,
                          "life": rng.randint(*life)})


burst(EMERGE + 2, SX, TY, 10, speed=(0.4, 1.2), life=(3, 8))
burst(STRIKE, SX, TY, 70, speed=(0.9, 3.4), spread=(5, 175), life=(8, 22), jitter=3)
burst(STRIKE + 1, SX, TY, 25, speed=(0.3, 1.0), life=(10, 18), jitter=4)
for f in range(DIVE, GONE):
    if POSES[f] and POSES[f][1] + REACH * DIVE_DIR[1] >= BASE:  # the head reaches the ground
        burst(f, E_X + 1, BASE, 14, speed=(0.4, 1.3), spread=(20, 160), life=(4, 9))
        break


def spark_cells(f):
    out = []
    for s in particles:
        age = T[f] - T[s["f0"]]
        if not 0 <= age <= s["life"]:
            continue
        x = s["x"] + s["vx"] * age
        y = s["y"] + s["vy"] * age + 0.06 * age * age
        k = min(len(SPARK) - 1, int(age / s["life"] * len(SPARK)))
        out.append((int(round(x)), int(round(y)), SPARK[k]))
        if age < 5:
            t = age - 0.6
            out.append((int(round(s["x"] + s["vx"] * t)), int(round(s["y"] + s["vy"] * t + 0.06 * t * t)),
                        SPARK[min(len(SPARK) - 1, k + 2)]))
    return out


def shock_cells(f):
    """The blow: rays on the first frames, then a ring that runs out and fades."""
    out = []
    age = f - STRIKE
    cx, cy = SX, TY - 0.5
    if 0 <= age <= 1:
        for deg in (165, 140, 115, 90, 65, 40, 15):
            a = math.radians(deg)
            for r in range(4 + 2 * age, 9 + 2 * age):
                out.append((int(round(cx + math.cos(a) * r * 1.4)), int(round(cy - math.sin(a) * r)), "#fffbeb"))
    ring = T[f] - T[STRIKE + 1] + 1 if f > STRIKE else 0
    if 1 <= ring <= 7:
        r = 3 + 3.2 * ring
        color = SPARK[min(len(SPARK) - 1, int(ring) - 1)]
        for i in range(int(math.pi * r * 1.6) + 6):
            a = math.pi * i / (int(math.pi * r * 1.6) + 5)
            out.append((int(round(cx + math.cos(a) * r * 1.5)), int(round(cy - math.sin(a) * r)), color))
    return out


# Heat ---------------------------------------------------------------------
noise = {p: rng.uniform(-0.08, 0.08) for p in letters}
WAVE = 1.8  # cells per 40 ms


def wave_t(x, f):
    return T[f] - T[STRIKE] - 1 - (x - WX) / WAVE


def heat(x, f):
    """A pulse that leaves the anvil with the blow and cools as it passes."""
    t = wave_t(x, f)
    if t < 0:
        return 0.0
    if t < 2:
        return t / 2
    return max(0.0, math.exp(-(t - 2) / 12) - 0.04)


def metal_heat(f):
    if f >= STRIKE:
        return 0.3 + 0.7 * math.exp(-(T[f] - T[STRIKE]) / 14)
    return 0.3 + 0.45 * math.exp(-(((f - EMERGE - 2) / 3.5) ** 2))


embers = []
erng = random.Random(11)
for f in range(FRAMES):
    embers.append({"f0": f, "x": erng.choice(letters)[0], "drift": erng.uniform(-0.12, 0.12),
                   "life": erng.randint(7, 14)})
col_top = {}
for x, y in letters:
    col_top[x] = min(col_top.get(x, y), y)


def hex2rgb(h):
    return tuple(int(h[i:i + 2], 16) for i in (1, 3, 5))


def heat_color(h):
    return HEAT[min(len(HEAT) - 1, int(h * (len(HEAT) - 0.01)))]


SHAKE = {STRIKE: (1, 2), STRIKE + 1: (-1, -2), STRIKE + 2: (1, 1), STRIKE + 3: (0, -1)}


def frame(theme, f, hammer=True):
    pal = THEMES[theme]
    grid = {}
    flash = f == STRIKE

    def put(p, color):
        if 0 <= p[0] < W and 0 <= p[1] < H:
            grid[p] = color

    def draw_hammer(layer):
        if not hammer:
            return
        for pz in smear(f):
            if pz[4] == layer:
                for p in hammer_cells(*pz[:4]):
                    if pz[5] is None or p[1] < pz[5]:
                        put(p, pal["smear"])
        pz = POSES[f]
        if pz and pz[4] == layer:
            for p, k in hammer_cells(*pz[:4]).items():
                if pz[5] is None or p[1] < pz[5]:
                    put(p, "#fffbeb" if flash and k.startswith("head") else pal[k])

    rumble = (0, 1, 0, -1, 0, 1)[f] if f < EMERGE else 0

    draw_hammer("anvil")
    for x, y in anvil_edge:
        put((x + rumble, y), pal["outline"])
    for x, y in body:
        put((x + rumble, y), pal["anvil"])
    mh = metal_heat(f)
    for x, y in top:
        if flash:
            c = "#fffbeb"
        elif mh > 0.4:
            c = heat_color(min(1, mh + (0.12 if y == TOP_Y else 0)))
        else:
            c = pal["metal_hi"] if y == TOP_Y else pal["metal"]
        put((x + rumble, y), c)

    draw_hammer("letters")
    # The wave lifts each column of the word by a row as it passes.
    lift = {x: 1 if 0 <= wave_t(x, f) < 2 else 0 for x in col_top}
    for x, y in letters:
        put((x + 1, y + 1 - lift[x]), pal["shadow"])
    for x, y in letters:
        h = heat(x, f)
        if h > 0.06:
            c = heat_color(min(1, max(0, h + noise[(x, y)])))
        elif (x, y - 1) not in letter_set:
            c = pal["shine"]
        else:
            c = pal["face"]
        put((x, y - lift[x]), c)

    for e in embers:
        age = T[f] - T[e["f0"]]
        if not 0 <= age <= e["life"] or heat(e["x"], e["f0"]) < 0.4:
            continue
        k = min(len(SPARK) - 1, 2 + int(age / e["life"] * 4))
        put((int(round(e["x"] + e["drift"] * age)), int(round(col_top[e["x"]] - 1 - age * 0.6))), SPARK[k])

    draw_hammer("front")
    for x, y, c in shock_cells(f):
        if y < TY:
            put((x, y), c)
    for x, y, c in spark_cells(f):
        put((x, y), c)

    shake = SHAKE.get(f)
    if shake:
        dx, dy = shake
        grid = {(x + dx, y + dy): c for (x, y), c in grid.items()
                if 0 <= x + dx < W and 0 <= y + dy < H}
    return grid


# Status line -------------------------------------------------------------
# A small line under the word, drawn at half the art's pixel size (FINE
# image pixels a pixel) so it reads as text rather than as part of the art.
FINE = CELL // 2
FONT = {
    "C": [".###.", "#...#", "#....", "#....", "#....", "#...#", ".###."],
    "O": [".###.", "#...#", "#...#", "#...#", "#...#", "#...#", ".###."],
    "M": ["#...#", "##.##", "#.#.#", "#.#.#", "#...#", "#...#", "#...#"],
    "P": ["####.", "#...#", "#...#", "####.", "#....", "#....", "#...."],
    "I": ["###", ".#.", ".#.", ".#.", ".#.", ".#.", "###"],
    "L": ["#....", "#....", "#....", "#....", "#....", "#....", "#####"],
    "N": ["#...#", "##..#", "#.#.#", "#..##", "#...#", "#...#", "#...#"],
    "G": [".###.", "#...#", "#....", "#.###", "#...#", "#...#", ".###."],
    "D": ["####.", "#...#", "#...#", "#...#", "#...#", "#...#", "####."],
    "E": ["#####", "#....", "#....", "####.", "#....", "#....", "#####"],
    ".": [".", ".", ".", ".", ".", ".", "#"],
}
STATUS_COLORS = {
    "dark": {"busy": "#8b949e", "busy_dim": "#484f58", "done": "#3fb950", "flash": "#e6ffec", "done_dim": "#1f6f32"},
    "light": {"busy": "#57606a", "busy_dim": "#afb8c1", "done": "#1a7f37", "flash": "#4ac26b", "done_dim": "#aceebb"},
}
STATUS_X, STATUS_Y = 2 * WX, 2 * (BASE + 6)  # fine pixels, under the word
STATUS_ROWS = 5  # art rows the status line adds under the picture
srng = random.Random(5)
ORDER = {}  # a fixed random rank per fine pixel, for dissolving


def rank(p):
    if p not in ORDER:
        ORDER[p] = srng.random()
    return ORDER[p]


def text_pixels(text, x0, y0):
    out = []
    for ch in text:
        g = FONT[ch]
        out += [(x0 + c, y0 + r) for r, row in enumerate(g) for c, v in enumerate(row) if v == "#"]
        x0 += len(g[0]) + 1
    return out


def dissolve(pixels, u, color, dim):
    """Pixels go out one by one, in a fixed random order, dimming as they go."""
    c = color if u < 0.35 else dim
    return [(x, y, c) for x, y in pixels if rank((x, y)) >= u]


FADE = DIVE + 3  # COMPILING breaks up while the hammer goes under
REVEAL = 6  # frames for DONE to sweep in
OUT = 8  # frames for DONE to go before the loop starts again


def status(theme, f):
    """COMPILING, typed in as the hammer comes out, with dots that keep
    going while it works; DONE once it has gone into the ground."""
    pal = STATUS_COLORS[theme]
    if EMERGE <= f < GONE:
        word = "COMPILING"[: f - EMERGE + 1]
        if len(word) == 9:
            word += "." * (int(T[min(f, FADE)] / 5) % 4)
        px = text_pixels(word, STATUS_X, STATUS_Y)
        if f >= FADE:
            return dissolve(px, (f - FADE + 1) / (GONE - FADE), pal["busy"], pal["busy_dim"])
        return [(x, y, pal["busy"]) for x, y in px]
    if f >= GONE:
        px = text_pixels("DONE", STATUS_X, STATUS_Y)
        if f >= FRAMES - OUT:
            return dissolve(px, (f - (FRAMES - OUT) + 1) / (OUT + 1), pal["done"], pal["done_dim"])
        k = f - GONE
        if k < REVEAL:  # a bright edge sweeps in from the left
            width = max(x for x, _ in px) - STATUS_X + 1
            edge = STATUS_X + (k + 1) / REVEAL * (width + 4)
            return [(x, y, pal["flash"] if x > edge - 3 else pal["done"]) for x, y in px if x <= edge]
        return [(x, y, pal["done"]) for x, y in px]
    return []


def render(theme, with_status=False):
    frames = [frame(theme, f) for f in range(FRAMES)]
    texts = [status(theme, f) if with_status else [] for f in range(FRAMES)]
    colors = sorted({c for g in frames for c in g.values()} | {c for t in texts for *_, c in t})
    index = {c: i + 1 for i, c in enumerate(colors)}  # 0 is transparent
    palette = [0, 0, 0] + [v for c in colors for v in hex2rgb(c)]
    rows = H + (STATUS_ROWS if with_status else 0)
    images = []
    for f, (g, text) in enumerate(zip(frames, texts)):
        a = np.zeros((rows, W), dtype=np.uint8)
        for (x, y), c in g.items():
            a[y, x] = index[c]
        a = a.repeat(CELL, 0).repeat(CELL, 1)
        dx, dy = SHAKE.get(f, (0, 0))
        for x, y, c in text:
            x, y = (x + 2 * dx) * FINE, (y + 2 * dy) * FINE
            a[y:y + FINE, x:x + FINE] = index[c]
        im = Image.fromarray(a, mode="P")
        im.putpalette(palette)
        images.append(im)
    return images, DUR


# Still --------------------------------------------------------------------
# The README shows one picture: the anvil and the word at rest, before the
# hammer comes out. The animation's empty rows above and below are cropped
# away.
STILL_FRAME = 0
STILL_MARGIN = 2  # clear art rows above and below


def still(theme):
    dx, dy = SHAKE.get(STILL_FRAME, (0, 0))
    grid = {(x - dx, y - dy): c for (x, y), c in frame(theme, STILL_FRAME, hammer=False).items()}
    y0 = max(0, min(y for _, y in grid) - STILL_MARGIN)
    y1 = min(H, max(y for _, y in grid) + 1 + STILL_MARGIN)
    colors = sorted(set(grid.values()))
    index = {c: i + 1 for i, c in enumerate(colors)}  # 0 is transparent
    a = np.zeros((y1 - y0, W), dtype=np.uint8)
    for (x, y), c in grid.items():
        if 0 <= x < W and y0 <= y < y1:
            a[y - y0, x] = index[c]
    im = Image.fromarray(a.repeat(CELL, 0).repeat(CELL, 1), mode="P")
    im.putpalette([0, 0, 0] + [v for c in colors for v in hex2rgb(c)])
    return im


if __name__ == "__main__":
    here = os.path.dirname(os.path.abspath(__file__))
    for theme in THEMES:
        path = os.path.join(here, f"header-{theme}.png")
        still(theme).save(path, transparency=0, optimize=True)
        print(path, os.path.getsize(path))
    for with_status, name in ((False, "header"), (True, "header-status")):
        for theme in THEMES:
            images, durations = render(theme, with_status)
            path = os.path.join(here, f"{name}-{theme}.gif")
            images[0].save(path, save_all=True, append_images=images[1:], duration=durations,
                           loop=0, transparency=0, disposal=2)
            print(path, os.path.getsize(path))
