#!/usr/bin/env python3
"""Purple Orchid - cinematic procedural 3D animation with falling petals.

Developed by Suhail Khan.

    python orchid.py            # 18 s video -> orchid.mp4
    python orchid.py --preview  # still frames
"""
import math
import multiprocessing as mp
import os
import subprocess
import sys

import cv2
import numpy as np

W, H, FPS, DURATION = 1440, 2560, 30, 18.0
FRAMES = int(FPS * DURATION)
K = W / 1080                  # scales pixel-sized effects with resolution
DETAIL = 1.5                  # mesh density
SS = 2.0                      # supersampling factor for smooth edges
RW, RH = int(W * SS), int(H * SS)
GOLDEN = math.pi * (3 - math.sqrt(5))


def ease(a, b, x):
    t = np.clip((x - a) / (b - a), 0.0, 1.0)
    return t * t * t * (t * (6 * t - 15) + 10)


def unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-8)


def mix(a, b, t):
    return a + (b - a) * t[..., None]


def rgb(r, g, b):
    return np.array([r, g, b], np.float32) / 255.0


def basis_from_axis(axis):
    """Rotation whose local +Y points along `axis`."""
    y = unit(np.array(axis, np.float32))
    x = unit(np.cross(y, np.array([0, 0, 1], np.float32)))
    return np.stack([x, y, np.cross(x, y)], axis=1)


def bezier(p, t):
    p = np.array(p, np.float32)
    t = np.asarray(t, np.float32)[..., None]
    s = 1 - t
    return s**3 * p[0] + 3 * s * s * t * p[1] + 3 * s * t * t * p[2] + t**3 * p[3]


def grid(nu, nv):
    nu, nv = int(nu * DETAIL) | 1, int(nv * DETAIL) | 1
    return np.meshgrid(np.linspace(0, 1, nu, dtype=np.float32),
                       np.linspace(-1, 1, nv, dtype=np.float32), indexing="ij")


class Mesh:
    """A parametric surface plus the time window in which it is drawn."""

    def __init__(self, shape, color, start, wire=(255, 190, 110), gloss=0.12, petal=False):
        self.shape = shape          # callable(bloom) -> (nu, nv, 3)
        self.color = np.clip(color, 0, 1).astype(np.float32)
        self.wire_t = (start, start + 1.8)
        self.fill_t = (start + 1.0, start + 3.4)
        self.wire = wire            # BGR
        self.gloss = gloss
        self.petal = petal
        self.static = None if petal else shape(1.0).astype(np.float32)

    def points(self, bloom):
        return self.static if self.static is not None else self.shape(bloom).astype(np.float32)


GREEN_WIRE = (130, 220, 110)


def tube(ctrl, r0, r1, start, nu=60, nv=15):
    U, V = grid(nu, nv)
    pts = bezier(ctrl, U[:, 0])
    tan = unit(np.gradient(pts, axis=0))
    a = unit(np.cross(tan, np.array([0, 0, 1], np.float32)))
    b = np.cross(tan, a)
    th = (V + 1) * math.pi
    rad = (r0 + (r1 - r0) * U)[..., None]
    p = pts[:, None, :] + rad * (np.cos(th)[..., None] * a[:, None, :] + np.sin(th)[..., None] * b[:, None, :])
    c = mix(np.broadcast_to(rgb(18, 58, 38), p.shape), rgb(52, 108, 62), U)
    return Mesh(lambda _: p, c, start, wire=GREEN_WIRE, gloss=0.18)


# --------------------------------------------------------------------- orchid
FALL_START = 11.6


def outline(kind, U):
    if kind == "sepal":      # long, pointed oval
        return np.sin(math.pi * U ** 0.85).clip(0) ** 0.75 * (1 - 0.12 * U)
    if kind == "petal":      # broad rounded moth-wing
        return np.sin(math.pi * U ** 1.25).clip(0) ** 0.52
    waist = 1 - 0.55 * np.exp(-((U - 0.52) / 0.13) ** 2)          # lip lobes
    return np.sin(math.pi * U ** 0.8).clip(0) ** 0.6 * waist


def tepal(kind, center, rot, angle, length, width, depth, start, seed):
    """One flat orchid segment pointing at `angle` in the flower's face plane."""
    U, V = grid(40, 33)
    w = width * outline(kind, U) + 0.012 * (1 - U)
    d = np.array([math.cos(angle), math.sin(angle), 0], np.float32)
    s = np.array([-math.sin(angle), math.cos(angle), 0], np.float32)
    n = np.array([0, 0, 1], np.float32)

    def shape(bloom):
        closed = 1 - bloom
        z = (depth + 0.22 * w * np.abs(V) ** 2 + closed * 0.75 * length * U ** 1.4
             - 0.10 * length * U ** 3 * bloom + 0.012 * np.sin(7 * V + seed) * U ** 2)
        if kind == "lip":
            z = z + 0.30 * length * np.sin(math.pi * U) * 0.5 + 0.10 * np.abs(V) ** 2 * (1 - U)
        reach = length * U * (1 - 0.25 * closed)
        p = (reach[..., None] * d + (V * w * (1 - 0.35 * closed))[..., None] * s + z[..., None] * n)
        return center + p @ rot.T

    rng = np.random.RandomState(seed)
    if kind == "lip":
        c = mix(np.broadcast_to(rgb(92, 0, 94), U.shape + (3,)), rgb(190, 10, 150), ease(0.25, 1.0, U))
        throat = np.exp(-((U - 0.18) / 0.17) ** 2 - (V / 0.55) ** 2)
        c = mix(c, rgb(255, 184, 28), throat)
        dots = (np.sin(U * 55) * np.sin(V * 21) > 0.62) * np.exp(-((U - 0.34) / 0.15) ** 2)
        c = mix(c, rgb(70, 0, 40), dots)
    else:
        c = mix(np.broadcast_to(rgb(66, 4, 112), U.shape + (3,)), rgb(150, 28, 202), ease(0.05, 0.65, U))
        edge = np.maximum(ease(0.75, 1.0, np.abs(V)), ease(0.85, 1.0, U))
        c = mix(c, rgb(205, 118, 240), 0.75 * edge)
        fan = np.abs(np.sin(V * (10 + 2 * rng.rand()) * (1 - 0.35 * U))) ** 6
        c = mix(c, rgb(52, 0, 88), 0.55 * fan * np.sin(math.pi * U).clip(0))
        c = mix(c, rgb(245, 220, 255), np.exp(-(U / 0.14) ** 2))
    return Mesh(shape, c, start, wire=(255, 120, 220), gloss=0.22, petal=True)


def blob(center, rot, offset, radii, color, start):
    U, V = grid(14, 17)
    a, b = U * math.pi, (V + 1) * math.pi
    p = np.stack([radii[0] * np.sin(a) * np.cos(b), radii[1] * np.cos(a),
                  radii[2] * np.sin(a) * np.sin(b)], -1) + np.array(offset, np.float32)
    p = center + p @ rot.T
    c = np.broadcast_to(color, p.shape)
    return Mesh(lambda _: p, c, start, wire=(255, 170, 235), gloss=0.35)


def flower(scene, center, face, size, start, seed, falls):
    yaw, pitch, roll = face
    cy, sy, cp, sp = math.cos(yaw), math.sin(yaw), math.cos(pitch), math.sin(pitch)
    cr, sr = math.cos(roll), math.sin(roll)
    rot = (np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]]) @ np.array([[1, 0, 0], [0, cp, -sp], [0, sp, cp]])
           @ np.array([[cr, -sr, 0], [sr, cr, 0], [0, 0, 1]])).astype(np.float32)
    center = np.array(center, np.float32)
    rng = np.random.RandomState(seed)
    parts = [("sepal", 90, 0.50, 0.170, -0.040), ("sepal", 218, 0.47, 0.155, -0.050),
             ("sepal", 322, 0.47, 0.155, -0.055), ("petal", 8, 0.50, 0.290, 0.000),
             ("petal", 172, 0.50, 0.290, -0.005), ("lip", 270, 0.32, 0.150, 0.050)]
    for k, (kind, deg, ln, wd, depth) in enumerate(parts):
        m = tepal(kind, center, rot, math.radians(deg), ln * size, wd * size, depth * size,
                  start + 0.12 * k, seed + k)
        if k in falls:                       # when and how this segment drops
            m.fall = (FALL_START + falls[k] + 0.25 * rng.rand(), rng.uniform(-1, 1, 3), rng.rand() * 6.28)
        scene.append(m)
    scene.append(blob(center, rot, (0, 0.025 * size, 0.075 * size),
                      (0.045 * size, 0.085 * size, 0.05 * size), rgb(250, 232, 255), start + 1.0))
    scene.append(blob(center, rot, (0, 0.095 * size, 0.11 * size),
                      (0.026 * size,) * 3, rgb(255, 205, 70), start + 1.2))
    for side in (-1, 1):                     # the lip's curling tendrils
        pts = [(0, -0.28, 0.12), (0.05 * side, -0.36, 0.17), (0.14 * side, -0.37, 0.16), (0.13 * side, -0.29, 0.13)]
        ctrl = [center + rot @ (np.array(p, np.float32) * size) for p in pts]
        t = tube(ctrl, 0.008 * size, 0.003 * size, start + 1.2, nu=18, nv=7)
        t.color = np.broadcast_to(rgb(225, 120, 215), t.static.shape).astype(np.float32)
        scene.append(t)


def basal_leaf(base, side, length, width, lift, start):
    U, V = grid(44, 17)
    w = width * np.sin(math.pi * U ** 0.8).clip(0) ** 0.6
    x = base[0] + side * length * U
    y = base[1] + length * (lift * U - 0.55 * U ** 2) + 0.35 * np.abs(V) ** 2 * w
    z = base[2] + V * w + 0.1 * U
    p = np.stack([x, y, z], -1).astype(np.float32)
    c = mix(np.broadcast_to(rgb(16, 66, 40), p.shape), rgb(46, 112, 60), np.exp(-(V / 0.12) ** 2))
    return Mesh(lambda _: p, c, start, wire=GREEN_WIRE, gloss=0.35)


def build_scene():
    scene = []
    stem = [(-0.45, -2.35, -0.15), (-0.75, -0.2, -0.2), (-0.35, 1.75, -0.2), (0.80, 1.20, -0.1)]
    scene.append(tube(stem, 0.034, 0.014, 0.0, nu=90, nv=11))
    for side, ln, wd, lift, y in [(-1, 1.05, 0.23, 0.55, -2.30), (1, 1.20, 0.25, 0.50, -2.33),
                                  (1, 0.75, 0.18, 0.95, -2.30)]:
        scene.append(basal_leaf((-0.45, y, -0.1), side, ln, wd, lift, 0.4))

    # (stem position, offset, face yaw/pitch/roll, size, which segments fall and when)
    blooms = [
        (0.36, (0.30, -0.02, 0.28), (0.20, 0.05, -0.12), 0.98, {3: 0.9, 1: 2.4}),
        (0.50, (-0.20, 0.00, 0.30), (-0.38, 0.00, 0.16), 0.90, {4: 0.4, 2: 2.0, 0: 3.3}),
        (0.64, (0.24, -0.20, 0.34), (0.12, 0.12, -0.20), 0.95, {3: 0.0, 5: 2.8, 4: 1.7}),
        (0.78, (-0.02, 0.14, 0.26), (-0.16, -0.05, 0.10), 0.78, {4: 1.2, 0: 2.2}),
        (0.89, (0.10, -0.22, 0.24), (0.30, 0.10, -0.28), 0.66, {3: 0.6, 2: 3.0}),
    ]
    for i, (t, off, face, size, falls) in enumerate(blooms):
        node = bezier(stem, t)
        center = node + np.array(off, np.float32)
        scene.append(tube([node, node + (center - node) * 0.4 + np.array([0, 0.08, -0.05]),
                           center + np.array([0, 0.02, -0.20]), center + np.array([0, 0, -0.04])],
                          0.018, 0.012, 0.9 + 0.35 * i, nu=18, nv=7))
        flower(scene, center, face, size, 2.0 + 0.55 * i, 20 + 10 * i, falls)

    for j, (dx, dy, r) in enumerate([(0.10, -0.06, 0.075), (0.22, -0.19, 0.052)]):
        tip = bezier(stem, 1.0)
        end = tip + np.array([dx, dy, 0], np.float32)
        scene.append(tube([tip, tip + np.array([dx * 0.6, 0, 0]), end, end], 0.012, 0.008, 3.2, nu=14, nv=7))
        scene.append(blob(end, np.eye(3, dtype=np.float32), (0, -r * 0.7, 0), (r, r * 1.25, r),
                          rgb(118, 40, 150), 4.0 + 0.3 * j))
    return scene


# ------------------------------------------------------------------ rendering
def backdrop():
    y, x = np.mgrid[0:H, 0:W].astype(np.float32)
    x, y = (x - W / 2) / (W / 2), (y - H * 0.44) / (H / 2)
    bg = np.array([14, 3, 8], np.float32) + np.exp(-(x**2 * 1.2 + y**2 * 2.6))[..., None] * np.array([52, 12, 36], np.float32)
    beam = np.exp(-((x + 0.55 * y + 0.35) / 0.22) ** 2) + 0.6 * np.exp(-((x + 0.55 * y - 0.25) / 0.12) ** 2)
    bg += (beam * np.clip(0.6 - 0.5 * y, 0, 1))[..., None] * np.array([34, 18, 30], np.float32)
    bg += np.random.RandomState(3).uniform(-1, 1, (H, W, 1))      # dither
    return np.clip(bg, 0, 255).astype(np.uint8)


def camera(t):
    az = -0.50 + 0.72 * ease(0.0, 11.5, t) + 0.12 * ease(11.0, DURATION, t)
    el = -0.02 + 0.08 * ease(2.0, 10.0, t)
    ca, sa, ce, se = math.cos(az), math.sin(az), math.cos(el), math.sin(el)
    ry = np.array([[ca, 0, sa], [0, 1, 0], [-sa, 0, ca]], np.float32)
    rx = np.array([[1, 0, 0], [0, ce, -se], [0, se, ce]], np.float32)
    rise, pull = ease(0.2, 6.0, t), ease(10.8, 14.0, t)
    target = np.array([0.02, -1.05 + 1.35 * rise - 0.55 * pull, 0.05], np.float32)
    dist = 6.9 - 1.15 * ease(5.0, 10.5, t) + 1.35 * pull
    return rx @ ry, target, dist


def project(p, cam):
    rot, target, dist = cam
    q = (p - target) @ rot.T
    z = np.maximum(dist - q[..., 2], 0.3)
    f = 2250.0 * K * SS
    return np.stack([RW / 2 + q[..., 0] / z * f, RH * 0.47 - q[..., 1] / z * f], -1), z


def shade(p, color, rot, gloss):
    n = unit(np.cross(p[1:, 1:] - p[:-1, :-1], p[:-1, 1:] - p[1:, :-1])) @ rot.T
    n = np.where(n[..., 2:] < 0, -n, n)
    key = unit(np.array([-0.55, 0.65, 0.55], np.float32))
    back = unit(np.array([0.85, 0.30, 0.15], np.float32))
    diff = np.clip((n @ key + 0.35) / 1.35, 0, 1)[..., None]
    rim = ((1 - n[..., 2]) ** 2 * np.clip(n @ back + 0.5, 0, 1))[..., None]
    spec = np.clip(n @ unit(key + np.array([0, 0, 1], np.float32)), 0, 1)[..., None] ** 30
    base = 0.25 * (color[:-1, :-1] + color[1:, :-1] + color[1:, 1:] + color[:-1, 1:])
    out = base * (0.46 + 0.78 * diff) + rim * rgb(220, 90, 255) * 0.30 + spec * gloss * rgb(255, 225, 255)
    return np.clip(out, 0, 1)


def quads(a):
    return np.stack([a[:-1, :-1], a[1:, :-1], a[1:, 1:], a[:-1, 1:]], axis=2)


def fall_transform(p, fall, t):
    """Detach a segment: gravity, sideways sway and tumbling around its centre."""
    t0, r, phase = fall
    dt = t - t0
    if dt <= 0:
        return p
    c = p.reshape(-1, 3).mean(axis=0)
    axis = unit(r + np.array([0.6, 0.2, 0.3]))
    ang = (1.3 + 0.8 * abs(r[1])) * dt * min(1.0, dt)
    x, y, z = axis
    k = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    rm = (np.eye(3) + math.sin(ang) * k + (1 - math.cos(ang)) * (k @ k)).astype(np.float32)
    drop = 0.55 * dt * dt / (1 + 0.45 * dt)            # eases toward terminal speed
    sway = min(1.0, dt) * np.array([0.28 * math.sin(1.7 * dt + phase) + 0.07 * r[0] * dt, 0,
                                    0.22 * math.sin(1.3 * dt + phase * 2) + 0.16 * dt * abs(r[2])])
    return (p - c) @ rm.T + c + sway.astype(np.float32) - np.array([0, drop, 0], np.float32)


SCENE = BG = VIGNETTE = None


def init():
    global SCENE, BG, VIGNETTE
    cv2.setNumThreads(1)
    SCENE, BG = build_scene(), backdrop()
    y, x = np.mgrid[0:H, 0:W].astype(np.float32)
    VIGNETTE = np.clip(1.08 - 0.30 * (((x - W / 2) / W * 1.6) ** 2 + ((y - H / 2) / H * 1.5) ** 2) * 1.6, 0, 1)[..., None]


def bokeh(t):
    layer = np.zeros((H // 4, W // 4, 3), np.uint8)
    rng = np.random.RandomState(5)
    for _ in range(34):
        x, y, r, ph, sp = rng.rand(5)
        px = int((x * W + 30 * K * math.sin(0.4 * t + ph * 6)) / 4)
        py = int(((y * H - (12 + 28 * sp) * K * t) % H) / 4)
        a = 0.25 + 0.35 * (0.5 + 0.5 * math.sin(1.3 * t + ph * 9))
        cv2.circle(layer, (px, py), int((2 + 9 * r * r) * K), (int(190 * a), int(90 * a), int(170 * a)), -1, cv2.LINE_AA)
    return cv2.resize(cv2.GaussianBlur(layer, (0, 0), 1.6 * K), (W, H))


def loose_petals(img, t):
    """Out-of-focus petals drifting past the lens during the finale."""
    if t < FALL_START + 0.5:
        return img
    rng = np.random.RandomState(9)
    for blur, count, size in ((3, 26, 22), (13, 7, 90)):
        layer = np.zeros((H, W, 3), np.uint8)
        alpha = np.zeros((H, W), np.uint8)
        for _ in range(count):
            x, delay, sp, ph, s = rng.rand(5)
            dt = t - FALL_START - 0.5 - delay * 4.5
            if dt <= 0:
                continue
            r = size * K * (0.6 + 0.8 * s)
            px = x * W + 90 * K * math.sin(1.4 * dt + ph * 6)
            py = -r + dt * (230 + 210 * sp) * K * (size / 22) ** 0.35
            if py > H + r:
                continue
            a = np.linspace(0, 2 * math.pi, 40)
            ex = r * np.cos(a)
            ey = r * 0.62 * np.sin(a) * (0.25 + 0.75 * abs(math.cos(2.1 * dt + ph * 5))) * (1 + 0.25 * np.cos(a))
            th = ph * 6 + 1.1 * dt
            pts = np.stack([px + ex * math.cos(th) - ey * math.sin(th),
                            py + ex * math.sin(th) + ey * math.cos(th)], 1)
            shade_k = 0.65 + 0.35 * s
            cv2.fillPoly(layer, [pts.astype(np.int32)], (int(190 * shade_k), int(35 * shade_k), int(135 * shade_k)), cv2.LINE_AA)
            cv2.fillPoly(alpha, [pts.astype(np.int32)], 225, cv2.LINE_AA)
        layer = cv2.GaussianBlur(layer, (0, 0), blur * K)
        alpha = cv2.GaussianBlur(alpha, (0, 0), blur * K).astype(np.float32)[..., None] / 255
        # layer is already weighted by coverage after blurring
        img = np.clip(img * (1 - alpha) + layer, 0, 255).astype(np.uint8)
    return img


def render(frame):
    if SCENE is None:
        init()
    t = frame / FPS
    cam = camera(t)
    polys, depths, cols, wires = [], [], [], []
    wire_fade = 1 - ease(7.2, 9.0, t)

    for m in SCENE:
        if t < m.wire_t[0]:
            continue
        p = m.points(float(ease(m.wire_t[0] + 1.5, m.wire_t[0] + 6.0, t)))
        if getattr(m, "fall", None):
            p = fall_transform(p, m.fall, t)
        xy, z = project(p, cam)
        nu, nv = p.shape[:2]
        wp, fp = float(ease(*m.wire_t, t)), float(ease(*m.fill_t, t))

        if fp > 0.002:
            front = fp * 1.12 - ((np.arange(nu - 1) + 0.5) / (nu - 1))[:, None] + 0 * np.arange(nv - 1)
            mask = front > 0
            if mask.any():
                c = shade(p, m.color, cam[0], m.gloss)
                if fp < 0.999:
                    c = np.clip(c + (np.exp(-(front / 0.06) ** 2) * (1 - fp))[..., None] * rgb(255, 130, 240) * 1.4, 0, 1)
                q = quads(xy)[mask]
                d = q - q.mean(axis=1, keepdims=True)
                q = q + 0.8 * d / np.maximum(np.linalg.norm(d, axis=2, keepdims=True), 1e-3)
                polys.append(np.rint(q * 8).astype(np.int32))
                depths.append(quads(z)[mask].mean(axis=1))
                cols.append((c[mask][:, ::-1] * 255).astype(np.uint8))

        vis = wire_fade * (1 - 0.9 * fp)
        if wp > 0.01 and vis > 0.03:
            end = max(2, int(wp * nu))
            lines = [xy[:end, j] for j in range(0, nv, int(6 * DETAIL))] + [xy[i] for i in range(0, end, int(7 * DETAIL))]
            wires.append(([np.rint(line * 8).astype(np.int32) for line in lines], tuple(int(c * vis) for c in m.wire)))

    big = cv2.resize(cv2.add(BG, bokeh(t)), (RW, RH))
    if polys:
        polys, depths, cols = np.concatenate(polys), np.concatenate(depths), np.concatenate(cols)
        order = np.argsort(-depths, kind="stable")
        for pts, col in zip(polys[order], cols[order].tolist()):
            cv2.fillConvexPoly(big, pts, col, cv2.LINE_8, 3)
    img = cv2.resize(big, (W, H), interpolation=cv2.INTER_AREA)

    if wires:
        layer = np.zeros((RH, RW, 3), np.uint8)
        for lines, col in wires:
            cv2.polylines(layer, lines, False, col, 2, cv2.LINE_AA, 3)
        layer = cv2.resize(layer, (W, H), interpolation=cv2.INTER_AREA)
        img = cv2.add(cv2.add(img, layer), cv2.GaussianBlur(layer, (0, 0), 6 * K))

    img = loose_petals(img, t)
    glow = cv2.subtract(img, (120, 120, 120, 0))
    img = cv2.addWeighted(img, 1.0, cv2.GaussianBlur(glow, (0, 0), 24 * K), 0.55, 0)
    img = img * VIGNETTE
    img = np.clip(img, 0, 255).astype(np.uint8)

    return cv2.convertScaleAbs(img, alpha=float(ease(0, 0.7, t) * (1 - 0.85 * ease(DURATION - 0.8, DURATION, t))))


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    if "--preview" in sys.argv:
        for sec in (3.5, 10.8, 13.4, 15.5):
            cv2.imwrite(os.path.join(here, f"preview_{sec}.png"), render(int(sec * FPS)))
        return
    out = os.path.join(here, "orchid.mp4")
    ff = subprocess.Popen(
        ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
         "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-preset", "slow", "-crf", "17",
         "-pix_fmt", "yuv420p", "-movflags", "+faststart", out], stdin=subprocess.PIPE)
    with mp.Pool(os.cpu_count(), initializer=init) as pool:
        for i, img in enumerate(pool.imap(render, range(FRAMES), chunksize=2)):
            ff.stdin.write(img.tobytes())
            if (i + 1) % 30 == 0:
                print(f"{i + 1}/{FRAMES}", flush=True)
    ff.stdin.close()
    if ff.wait():
        sys.exit("ffmpeg failed")
    print("saved", out)


if __name__ == "__main__":
    main()
