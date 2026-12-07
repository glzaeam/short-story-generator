"""3D renderer: camera, floor, props, stickman, effects, captions -> MP4.

Everything is a pure function of the frame index, so frames can be rendered
in parallel and always stay locked to the audio timeline.
"""
import json
import math
import os
import subprocess
import sys
import time
import multiprocessing as mp
import numpy as np
import cv2
from PIL import Image, ImageDraw, ImageFont

import rig
from director import SHOTS

PAL = {  # top, bottom(horizon), floor, accent  (RGB)
    "dusk": ((40, 30, 85), (235, 125, 95), (50, 30, 60), (255, 205, 120)),
    "night": ((5, 8, 28), (30, 45, 85), (14, 18, 38), (130, 170, 255)),
    "day": ((60, 140, 230), (190, 225, 250), (70, 110, 90), (255, 255, 255)),
    "sad": ((28, 38, 58), (95, 110, 135), (40, 50, 65), (160, 190, 230)),
    "magic": ((25, 10, 62), (125, 55, 165), (35, 18, 70), (255, 160, 255)),
    "fire": ((30, 5, 5), (195, 65, 22), (45, 14, 10), (255, 200, 80)),
    "space": ((2, 2, 14), (32, 16, 62), (10, 8, 30), (200, 220, 255)),
}
PAL = {k: tuple(np.array(c, np.float32) for c in v) for k, v in PAL.items()}
EFFECT = {"dusk": "motes", "night": "stars", "day": "motes", "sad": "rain",
          "magic": "fireflies", "fire": "sparks", "space": "stars"}
PROPS = {"day": ["tree"], "dusk": ["house", "lamp", "tree"], "night": ["tree", "tree", "lamp"],
         "sad": ["house", "house", "lamp"], "magic": ["crystal", "tree", "crystal"],
         "fire": ["rock", "tree"], "space": ["crystal", "rock"]}
BONES = [("pelvis", "neck"), ("shL", "shR"), ("shL", "elbowL"), ("elbowL", "handL"),
         ("shR", "elbowR"), ("elbowR", "handR"), ("hipL", "hipR"), ("hipL", "kneeL"),
         ("kneeL", "footL"), ("hipR", "kneeR"), ("kneeR", "footR"), ("neck", "head")]
ease = rig.ease


def lerp(a, b, t):
    return a + (b - a) * t


def find_font():
    for p in ["/usr/share/fonts/truetype/google-fonts/Poppins-Bold.ttf",
              "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
              "C:/Windows/Fonts/arialbd.ttf", "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
              "/Library/Fonts/Arial Bold.ttf"]:
        if os.path.exists(p):
            return p
    return None


# ------------------------------------------------------------------ timeline
class Ctx:
    def __init__(self, plan, fps, W, H, speech):
        self.plan, self.fps, self.W, self.H = plan, fps, W, H
        self.sc = W / 1080.0
        self.n = int(math.ceil(plan["duration"] * fps))
        self.beats = plan["beats"]
        self.starts = np.array([b["start"] for b in self.beats])
        sp = np.zeros(self.n)
        m = min(len(speech), self.n)
        sp[:m] = speech[:m]
        self.speech = sp
        self.ev = plan["events"]
        self._timeline()
        self._chunks()
        self.font_path = find_font()
        self.cap_cache, self.title_img = {}, None
        rng = np.random.default_rng(3)
        self.stars = rng.random((90, 3))
        self.parts = rng.random((120, 4))
        yy, xx = np.mgrid[0:H, 0:W]
        d = np.sqrt(((xx - W / 2) / (W / 2)) ** 2 + ((yy - H / 2) / (H / 2)) ** 2)
        v = np.clip(1.15 - 0.45 * d ** 2, 0.45, 1.0)
        self.vig = np.repeat((v * 255).astype(np.uint8)[:, :, None], 3, axis=2)
        # world props
        self.prop_x = np.arange(-80, 80) * 3.4 + rng.random(160) * 1.8
        self.prop_z = -(4.5 + rng.random(160) * 8.0)
        self.prop_s = 0.8 + rng.random(160) * 0.9

    def beat_at(self, t):
        return max(0, int(np.searchsorted(self.starts, t, side="right")) - 1)

    def _timeline(self):
        n, fps = self.n, self.fps
        self.pose = np.zeros((n, len(rig.KEYS)))
        self.cam = np.zeros((n, 5))
        self.bi = np.zeros(n, int)
        self.w = np.zeros(n)         # blend weight to current beat
        self.flash = np.zeros(n)
        self.shake = np.zeros((n, 2))
        for i in range(n):
            t = i / fps
            b = self.beat_at(t); self.bi[i] = b
            cur = self.beats[b]
            lt = t - cur["start"]
            sp = self.speech[i]
            pc = rig.ACTIONS[cur["action"]](lt, sp)
            w = ease(lt / 0.3) if b > 0 else 1.0
            if b > 0:
                pv = self.beats[b - 1]
                pp = rig.ACTIONS[pv["action"]](t - pv["start"], sp)
                pc = lerp(pp, pc, w)
            self.pose[i] = pc
            # camera
            cp = np.array(SHOTS[cur["shot"]], float)
            if b > 0:
                cp = lerp(np.array(SHOTS[self.beats[b - 1]["shot"]], float), cp, ease(lt / 0.6))
            prog = lt / max(0.5, cur["end"] - cur["start"])
            dist, el, az, ty, fov = cp
            dist *= 1 - 0.07 * min(1, prog)
            az += 5 * math.sin(t * 0.5)
            if cur["punch"]:
                fov -= 6 * math.exp(-lt * 6)
            self.cam[i] = (az, el, dist, ty + 0.3 * pc[rig.IDX["root_y"]], fov)
            # flash / shake
            f = 0.0
            if cur.get("flash_in"):
                f = 0.5 * math.exp(-lt * 14)
            amp = 0.05 * math.exp(-lt * 4) if cur["shake"] else 0.0
            for te, kind in self.ev:
                dt = t - te
                if dt < 0 or dt > 2.5:
                    continue
                if kind == "lightning":
                    f = max(f, 0.9 * math.exp(-dt * 10), 0.6 * math.exp(-max(0, dt - 0.15) * 12) * (dt > 0.15))
                elif kind == "impact":
                    amp += 0.12 * math.exp(-dt * 5)
                elif kind == "punch":
                    amp += 0.05 * math.exp(-dt * 12)
                elif kind == "thud":
                    amp += 0.04 * math.exp(-dt * 10)
            self.flash[i] = min(1, f)
            self.shake[i] = (amp * math.sin(t * 71), amp * math.sin(t * 53 + 1))
        self.scroll = np.cumsum(self.pose[:, rig.IDX["speed"]]) / fps

    def _chunks(self):
        words = self.plan["words"]
        ch, cur = [], []
        for i, (w, s, e) in enumerate(words):
            cur.append(i)
            if (len(cur) >= 4 or w.endswith((".", ",", "!", "?", ";", ":"))
                    or sum(len(words[j][0]) for j in cur) > 22):
                ch.append(cur); cur = []
        if cur:
            ch.append(cur)
        self.chunks = []
        for k, idx in enumerate(ch):
            s = words[idx[0]][1]
            last_e = words[idx[-1]][2]
            nxt = words[ch[k + 1][0]][1] if k + 1 < len(ch) else self.plan["duration"]
            e = nxt if nxt - last_e < 0.5 else last_e + 0.3
            self.chunks.append((s, e, idx))
        self.chunk_starts = np.array([c[0] for c in self.chunks])


CTX = None


def init_worker(plan, fps, W, H, speech):
    global CTX
    cv2.setNumThreads(1)
    CTX = Ctx(plan, fps, W, H, speech)


# ------------------------------------------------------------------ camera
class Cam:
    def __init__(self, az, el, dist, ty, fov, shake, W, H):
        az, el = math.radians(az), math.radians(el)
        tgt = np.array([shake[0], ty + shake[1], 0.0])
        self.pos = tgt + dist * np.array([math.sin(az) * math.cos(el), math.sin(el), math.cos(az) * math.cos(el)])
        f = tgt - self.pos; f /= np.linalg.norm(f)
        r = np.cross(f, [0, 1, 0]); r /= np.linalg.norm(r)
        u = np.cross(r, f)
        self.f, self.r, self.u = f, r, u
        self.M = np.stack([r, u, f])
        self.focal = (H / 2) / math.tan(math.radians(fov) / 2)
        self.W, self.H = W, H
        self.hy = H / 2 - self.focal * math.tan(math.asin(-f[1]))

    def cam_space(self, P):
        return (np.atleast_2d(P) - self.pos) @ self.M.T

    def to_screen(self, C):
        z = np.maximum(C[:, 2], 1e-3)
        return np.stack([self.W / 2 + self.focal * C[:, 0] / z, self.H / 2 - self.focal * C[:, 1] / z], 1), C[:, 2]

    def proj(self, P):
        return self.to_screen(self.cam_space(P))

    def seg(self, p0, p1, near=0.15):
        c = self.cam_space(np.array([p0, p1]))
        if c[0, 2] < near and c[1, 2] < near:
            return None
        if c[0, 2] < near:
            c[0] = c[0] + (c[1] - c[0]) * ((near - c[0, 2]) / (c[1, 2] - c[0, 2]))
        if c[1, 2] < near:
            c[1] = c[1] + (c[0] - c[1]) * ((near - c[1, 2]) / (c[0, 2] - c[1, 2]))
        s, z = self.to_screen(c)
        return s, z


def col(c):
    return tuple(int(max(0, min(255, v))) for v in c)


# ------------------------------------------------------------------ drawing
def background(C, cam, i, pal):
    H, W = C.H, C.W
    top, bot, flo, acc = pal
    ys = np.arange(H, dtype=np.float32)
    hy = float(np.clip(cam.hy, 1, H - 1))
    st = np.clip(ys / hy, 0, 1)[:, None] ** 1.4
    sky = top + (bot - top) * st
    ft = np.clip((ys - hy) / (H - hy + 1), 0, 1)[:, None]
    floor = bot * 0.55 + (flo - bot * 0.55) * np.minimum(1, ft * 2.2)
    colr = np.where((ys < hy)[:, None], sky, floor).astype(np.uint8)
    return np.ascontiguousarray(np.broadcast_to(colr[:, None, :], (H, W, 3))), hy


def draw_sky(C, fr, cam, t, wts, pal, hy):
    H, W = C.H, C.W
    sw = sum(w for k, w in wts.items() if EFFECT[k] == "stars")
    if sw > 0.05:
        for sx, sy, ph in C.stars:
            y = sy * hy * 0.95
            b = (0.6 + 0.4 * math.sin(t * 2 + ph * 20)) * sw
            c = col(pal[0] + (np.array([255, 255, 255]) - pal[0]) * b)
            cv2.circle(fr, (int(sx * W - cam.az_px), int(y)), 1 if sx < 0.7 else 2, c, -1)
    mw = wts.get("night", 0) + wts.get("space", 0) * 0.5
    if mw > 0.15:
        cx, cy, r = int(W * 0.78 - cam.az_px * 0.3), int(max(H * 0.14, hy * 0.25)), int(W * 0.065)
        cv2.circle(fr, (cx, cy), int(r * 1.8), col(pal[0] + (pal[1] - pal[0]) * 0.5 * mw), -1, cv2.LINE_AA)
        cv2.circle(fr, (cx, cy), r, col(pal[0] + (np.array([235, 238, 255]) - pal[0]) * mw), -1, cv2.LINE_AA)


def draw_props(C, fr, cam, scroll, wts, pal):
    top, bot, flo, acc = pal
    dom = max(wts, key=wts.get)
    kinds = PROPS[dom]
    base = bot * 0.25 + top * 0.2
    xs = C.prop_x - (scroll % (160 * 3.4))
    order = np.argsort(C.prop_z)  # far first
    for k in order:
        x = xs[k]
        if x < -26 or x > 26:
            x = x  # still allow wrap below
        if abs(x) > 24:
            continue
        z, s = C.prop_z[k], C.prop_s[k]
        kind = kinds[int(k * 7 + 3) % len(kinds)]
        c = cam.cam_space(np.array([x, 0, z]))[0]
        if c[2] < 1.0:
            continue
        fog = min(0.75, c[2] / 45.0)
        pc = col(base * (1 - fog) + bot * fog)
        rv = np.array([cam.r[0], 0, cam.r[2]]); rv /= np.linalg.norm(rv) + 1e-9

        def P(dx, y):
            return cam.proj(np.array([x, y, z]) + rv * dx)[0][0]
        if kind == "tree":
            cv2.line(fr, tuple(P(0, 0).astype(int)), tuple(P(0, 1.5 * s).astype(int)),
                     pc, max(2, int(0.2 * s * cam.focal / c[2])))
            for L in range(3):
                y0, rad = (1.1 + 0.8 * L) * s, (1.0 - 0.22 * L) * s
                poly = np.array([P(-rad, y0), P(rad, y0), P(0, y0 + 1.3 * s)], np.int32)
                cv2.fillConvexPoly(fr, poly, pc, cv2.LINE_AA)
        elif kind == "house":
            w, h = 1.3 * s, 1.7 * s
            poly = np.array([P(-w, 0), P(w, 0), P(w, h), P(-w, h)], np.int32)
            cv2.fillConvexPoly(fr, poly, pc)
            cv2.fillConvexPoly(fr, np.array([P(-w * 1.2, h), P(w * 1.2, h), P(0, h + 1.0 * s)], np.int32), pc)
            lit = col(acc * 0.55 * (1 - fog) + np.array(pc) * 0.2)
            for wx in (-0.55, 0.45):
                cv2.fillConvexPoly(fr, np.array([P(wx * s, 0.8 * s), P((wx + 0.4) * s, 0.8 * s),
                                                 P((wx + 0.4) * s, 1.3 * s), P(wx * s, 1.3 * s)], np.int32), lit)
        elif kind == "lamp":
            a, b = P(0, 0), P(0, 3.0 * s)
            cv2.line(fr, tuple(a.astype(int)), tuple(b.astype(int)), pc, max(2, int(0.08 * cam.focal / c[2])))
            r = max(3, int(0.45 * s * cam.focal / c[2]))
            cv2.circle(fr, tuple(b.astype(int)), r * 2, col(bot * 0.5 + acc * 0.18), -1, cv2.LINE_AA)
            cv2.circle(fr, tuple(b.astype(int)), r, col(acc * (1 - fog * 0.6)), -1, cv2.LINE_AA)
        elif kind == "crystal":
            poly = np.array([P(0, 0), P(0.45 * s, 0.7 * s), P(0, 2.2 * s), P(-0.45 * s, 0.7 * s)], np.int32)
            cv2.fillConvexPoly(fr, poly, col(acc * 0.45 * (1 - fog) + bot * fog * 0.6), cv2.LINE_AA)
            cv2.polylines(fr, [poly], True, col(acc * 0.9 * (1 - fog)), 1, cv2.LINE_AA)
        else:  # rock
            poly = np.array([P(-0.9 * s, 0), P(-0.5 * s, 0.7 * s), P(0.4 * s, 0.9 * s), P(0.95 * s, 0)], np.int32)
            cv2.fillConvexPoly(fr, poly, pc, cv2.LINE_AA)


def draw_grid(C, fr, cam, scroll, pal, hy):
    top, bot, flo, acc = pal
    step = 1.6
    off = scroll % step
    zs = [-40, -22, -12, -6, -2, 3, 12]
    for k in range(-24, 25):
        x = k * step - off
        for a, b in zip(zs[:-1], zs[1:]):
            r = cam.seg((x, 0, a), (x, 0, b))
            if r is None:
                continue
            s, z = r
            f = math.exp(-max(0.0, float(z.mean())) / 14.0) * 0.55
            cv2.line(fr, tuple(s[0].astype(int)), tuple(s[1].astype(int)), col(flo + (acc - flo) * f), 1, cv2.LINE_AA)
    for j in range(-8, 3):
        z = j * step
        xs = [-40, -20, -8, 0, 8, 20, 40]
        for a, b in zip(xs[:-1], xs[1:]):
            r = cam.seg((a, 0, z), (b, 0, z))
            if r is None:
                continue
            s, zz = r
            f = math.exp(-max(0.0, float(zz.mean())) / 14.0) * 0.55
            cv2.line(fr, tuple(s[0].astype(int)), tuple(s[1].astype(int)), col(flo + (acc - flo) * f), 1, cv2.LINE_AA)


def draw_particles(C, fr, t, wts, pal, scroll):
    H, W = C.H, C.W
    top, bot, flo, acc = pal
    for mood, w in wts.items():
        if w < 0.05:
            continue
        kind = EFFECT[mood]
        p = C.parts
        if kind == "rain":
            c = col(bot * (1 - 0.5 * w) + np.array([200, 215, 240]) * 0.5 * w)
            for x, y0, sp, ln in p[:110]:
                yy = (y0 * H + t * (1100 + 700 * sp) * C.sc) % H
                xx = (x * W + yy * 0.12) % W
                cv2.line(fr, (int(xx), int(yy)), (int(xx - 5 * C.sc), int(yy - (25 + 25 * ln) * C.sc)), c, 1, cv2.LINE_AA)
        elif kind == "fireflies":
            for x, y, sp, ph in p[:45]:
                xx = (x * W + 60 * math.sin(t * (0.4 + sp) + ph * 9) * C.sc) % W
                yy = (0.35 + y * 0.55) * H + 40 * math.sin(t * (0.7 + sp) + ph * 5) * C.sc
                b = (0.5 + 0.5 * math.sin(t * 2.2 + ph * 20)) * w
                cv2.circle(fr, (int(xx), int(yy)), int(9 * C.sc), col(bot * (1 - 0.35 * b) + acc * 0.35 * b), -1, cv2.LINE_AA)
                cv2.circle(fr, (int(xx), int(yy)), max(1, int(3 * C.sc)), col(acc * b + bot * (1 - b)), -1, cv2.LINE_AA)
        elif kind == "sparks":
            for x, y, sp, ph in p[:60]:
                yy = H - ((y * H + t * (140 + 220 * sp) * C.sc) % H)
                xx = (x * W + 30 * math.sin(t * 2 + ph * 9) * C.sc) % W
                b = (yy / H) * w
                cv2.circle(fr, (int(xx), int(yy)), max(1, int((2 + 3 * sp) * C.sc)), col(bot * (1 - b) + acc * b), -1, cv2.LINE_AA)
        elif kind == "motes":
            for x, y, sp, ph in p[:40]:
                xx = (x * W - t * 20 * sp * C.sc + scroll * 30 * C.sc) % W
                yy = (y * H + 25 * math.sin(t * 0.8 + ph * 9) * C.sc) % H
                cv2.circle(fr, (int(xx), int(yy)), max(1, int(2 * C.sc)), col(bot * (1 - 0.35 * w) + acc * 0.35 * w), -1, cv2.LINE_AA)


def draw_character(C, fr, cam, i, t, pal):
    H, W = C.H, C.W
    pose = C.pose[i]
    J = rig.skeleton(pose)
    top, bot, flo, acc = pal
    body = (246, 246, 252)
    keys = [k for k in J if not k.startswith("_")]
    pts = cam.cam_space(np.array([J[k] for k in keys]))
    scr, z = cam.to_screen(pts)
    S = {k: (scr[n], z[n]) for n, k in enumerate(keys)}
    # shadow
    ang = np.linspace(0, 2 * math.pi, 24, endpoint=False)
    ring = np.array([[J["pelvis"][0] + 0.55 * math.cos(a), 0.0, 0.55 * math.sin(a)] for a in ang])
    sp, _ = cam.proj(ring)
    cv2.fillConvexPoly(fr, sp.astype(np.int32), col(flo * 0.45), cv2.LINE_AA)
    # glow layer on ROI
    allp = scr
    hr0 = rig.HEAD_R * cam.focal / max(cam.cam_space(J['head'])[0][2], 0.2)
    pad = max(90 * C.sc, hr0 * 3.2)
    x0, y0 = np.maximum(allp.min(0) - pad, 0).astype(int)
    x1, y1 = np.minimum(allp.max(0) + pad, [W, H]).astype(int)
    thick = lambda zz: max(2.0, 0.062 * cam.focal / max(zz, 0.2))
    bones = sorted(BONES, key=lambda b: -(S[b[0]][1] + S[b[1]][1]))
    if x1 - x0 > 8 and y1 - y0 > 8:
        gw, gh = (x1 - x0) // 4 + 1, (y1 - y0) // 4 + 1
        g = np.zeros((gh, gw, 3), np.uint8)
        for a, b in bones:
            pa, pb = (S[a][0] - [x0, y0]) / 4, (S[b][0] - [x0, y0]) / 4
            cv2.line(g, tuple(pa.astype(int)), tuple(pb.astype(int)), col(acc * 0.8), max(2, int(thick(S[a][1]) * 1.8 / 4)))
        hp = (S["head"][0] - [x0, y0]) / 4
        cv2.circle(g, tuple(hp.astype(int)), max(2, int(rig.HEAD_R * cam.focal / S["head"][1] / 4 * 1.4)), col(acc * 0.8), -1)
        g = cv2.GaussianBlur(g, (0, 0), 3)
        g = cv2.resize(g, (x1 - x0, y1 - y0), interpolation=cv2.INTER_LINEAR)
        fr[y0:y1, x0:x1] = cv2.add(fr[y0:y1, x0:x1], (g * 0.7).astype(np.uint8))
    # bones
    head_drawn = False
    for a, b in bones:
        if a == "neck" and b == "head":
            continue
        pa, pb = S[a][0], S[b][0]
        tk = int(round(thick((S[a][1] + S[b][1]) / 2)))
        cv2.line(fr, tuple(pa.astype(int)), tuple(pb.astype(int)), col(acc * 0.5), tk + max(2, int(3 * C.sc)), cv2.LINE_AA)
    for a, b in bones:
        if a == "neck" and b == "head":
            continue
        pa, pb = S[a][0], S[b][0]
        tk = int(round(thick((S[a][1] + S[b][1]) / 2)))
        cv2.line(fr, tuple(pa.astype(int)), tuple(pb.astype(int)), body, tk, cv2.LINE_AA)
        for p_, zz in ((pa, S[a][1]), (pb, S[b][1])):
            cv2.circle(fr, tuple(p_.astype(int)), max(1, int(thick(zz) / 2)), body, -1, cv2.LINE_AA)
    # head
    hc, hz = S["head"]
    hr = max(4, int(rig.HEAD_R * cam.focal / hz))
    cv2.circle(fr, tuple(hc.astype(int)), hr + max(2, int(3 * C.sc)), col(acc * 0.5), -1, cv2.LINE_AA)
    cv2.circle(fr, tuple(hc.astype(int)), hr, body, -1, cv2.LINE_AA)
    draw_face(C, fr, cam, J, hc, hr, t, i)


def draw_face(C, fr, cam, J, hc, hr, t, i):
    HR = J["_headR"]
    fwd, right, up = HR @ [0, 0, 1], HR @ [1, 0, 0], HR @ [0, 1, 0]
    to_cam = cam.pos - J["head"]; to_cam /= np.linalg.norm(to_cam)
    vis = float(fwd @ to_cam)
    if vis < 0.08:
        return
    face = C.beats[C.bi[i]]["face"]
    ink = (22, 22, 45)
    R = rig.HEAD_R

    def at(sx, sy, sz=0.85):
        d = fwd * sz + right * sx + up * sy
        d /= np.linalg.norm(d)
        return cam.proj(J["head"] + d * R)[0][0]
    blink = (t % 3.3) < 0.12
    er = max(2, int(hr * (0.17 if face != "scared" else 0.26)))
    for sgn in (-1, 1):
        p = at(sgn * 0.42, 0.18)
        if blink or face == "happy":
            if face == "happy" and not blink:
                cv2.ellipse(fr, tuple(p.astype(int)), (er, er), 0, 200, 340, ink, max(2, int(3 * C.sc)), cv2.LINE_AA)
            else:
                cv2.line(fr, (int(p[0] - er), int(p[1])), (int(p[0] + er), int(p[1])), ink, max(2, int(3 * C.sc)), cv2.LINE_AA)
        else:
            cv2.circle(fr, tuple(p.astype(int)), er, ink, -1, cv2.LINE_AA)
        if face in ("angry", "sad", "scared"):
            q = at(sgn * 0.42, 0.55)
            tilt = {"angry": 0.35, "sad": -0.3, "scared": -0.2}[face] * sgn
            q2 = at(sgn * 0.42 + tilt * 0.4, 0.55 + tilt * 0.4 * -1 * (1 if face == "angry" else -1) * 0.5)
            cv2.line(fr, tuple(q.astype(int)), tuple(q2.astype(int)), ink, max(2, int(3 * C.sc)), cv2.LINE_AA)
    m = at(0, -0.38, 0.9)
    mw = max(3, int(hr * 0.38 * max(0.4, abs(float(right @ cam.r)))))
    sp = C.speech[i]
    open_ = {"happy": 0.35, "scared": 0.6}.get(face, 0) if face != "neutral" else 0
    open_ = max(open_, min(1.0, sp * 1.4) * 0.6)
    mc = tuple(m.astype(int))
    if open_ > 0.12:
        cv2.ellipse(fr, mc, (mw, max(2, int(mw * open_ * 1.3))), 0, 0, 360, ink, -1, cv2.LINE_AA)
    elif face == "sad":
        cv2.ellipse(fr, (mc[0], mc[1] + mw // 2), (mw, mw // 2), 0, 200, 340, ink, max(2, int(3 * C.sc)), cv2.LINE_AA)
    elif face in ("happy", "neutral"):
        cv2.ellipse(fr, (mc[0], mc[1] - mw // 3), (mw, mw // 2), 0, 20, 160, ink, max(2, int(3 * C.sc)), cv2.LINE_AA)
    else:
        cv2.line(fr, (mc[0] - mw // 2, mc[1]), (mc[0] + mw // 2, mc[1]), ink, max(2, int(3 * C.sc)), cv2.LINE_AA)


# ------------------------------------------------------------------ text
def text_layer(C, words, active, size_scale=1.0, upper=True):
    """Render caption words to RGBA. active = index of highlighted word."""
    fp = C.font_path
    size = int(0.074 * C.W * size_scale)
    font = ImageFont.truetype(fp, size) if fp else ImageFont.load_default()
    ws = [w.upper() if upper else w for w in words]
    space = font.getlength(" ")
    widths = [font.getlength(w) for w in ws]
    maxw = C.W * 0.88
    lines, cur, cw = [], [], 0
    for k, w in enumerate(widths):
        if cur and cw + space + w > maxw:
            lines.append(cur); cur, cw = [], 0
        cur.append(k); cw += w + (space if len(cur) > 1 else 0)
    lines.append(cur)
    lh = int(size * 1.35)
    pad = int(size * 0.3)
    cvw, cvh = int(C.W * 0.94), lh * len(lines) + pad * 2
    img = Image.new("RGBA", (cvw, cvh), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    for li, line in enumerate(lines):
        tw = sum(widths[k] for k in line) + space * (len(line) - 1)
        x = (cvw - tw) / 2
        for k in line:
            c = (255, 214, 10, 255) if k == active else (255, 255, 255, 255)
            d.text((x, pad + li * lh), ws[k], font=font, fill=c, stroke_width=max(2, int(size * 0.1)),
                   stroke_fill=(0, 0, 0, 255))
            x += widths[k] + space
    return np.array(img)


def blit(fr, rgba, cx, cy, alpha=1.0):
    h, w = rgba.shape[:2]
    x0, y0 = int(cx - w / 2), int(cy - h / 2)
    X0, Y0, X1, Y1 = max(0, x0), max(0, y0), min(fr.shape[1], x0 + w), min(fr.shape[0], y0 + h)
    if X1 <= X0 or Y1 <= Y0:
        return
    sub = rgba[Y0 - y0:Y1 - y0, X0 - x0:X1 - x0]
    a = (sub[..., 3:4].astype(np.float32) / 255.0) * alpha
    roi = fr[Y0:Y1, X0:X1].astype(np.float32)
    fr[Y0:Y1, X0:X1] = (roi * (1 - a) + sub[..., :3] * a).astype(np.uint8)


def draw_captions(C, fr, t):
    k = int(np.searchsorted(C.chunk_starts, t, side="right")) - 1
    if k < 0:
        return
    s, e, idx = C.chunks[k]
    if t > e:
        return
    words = C.plan["words"]
    act = 0
    for n, wi in enumerate(idx):
        if words[wi][1] <= t:
            act = n
    key = (k, act)
    if key not in C.cap_cache:
        if len(C.cap_cache) > 400:
            C.cap_cache.clear()
        C.cap_cache[key] = text_layer(C, [words[j][0] for j in idx], act)
    img = C.cap_cache[key]
    u = (t - s) / 0.12
    if u < 1:
        sc = 0.8 + 0.2 * ease(u) + 0.08 * math.sin(min(1, u) * math.pi)
        img = cv2.resize(img, None, fx=sc, fy=sc, interpolation=cv2.INTER_AREA)
    blit(fr, img, C.W / 2, C.H * 0.68)


def draw_title(C, fr, t):
    title = C.plan.get("title", "")
    if not title or t > 3.8:
        return
    if C.title_img is None:
        C.title_img = text_layer(C, title.split(), -1, 0.9)
    a = min(1.0, t / 0.4) * (1.0 if t < 3.0 else max(0.0, (3.8 - t) / 0.8))
    blit(fr, C.title_img, C.W / 2, C.H * 0.16, a)


# ------------------------------------------------------------------ frame
def render_frame(i):
    C = CTX
    t = i / C.fps
    b = C.bi[i]
    cur = C.beats[b]
    lt = t - cur["start"]
    w = ease(lt / 0.8) if b > 0 else 1.0
    wts = {cur["mood"]: w}
    if b > 0:
        pm = C.beats[b - 1]["mood"]
        wts[pm] = wts.get(pm, 0) + (1 - w) if pm != cur["mood"] else 1.0
    pal = tuple(sum(PAL[m][k] * ww for m, ww in wts.items()) for k in range(4))
    az, el, dist, ty, fov = C.cam[i]
    cam = Cam(az, el, dist, ty, fov, C.shake[i], C.W, C.H)
    cam.az_px = az * 6 * C.sc
    fr, hy = background(C, cam, i, pal)
    draw_sky(C, fr, cam, t, wts, pal, hy)
    draw_particles(C, fr, t, {k: v for k, v in wts.items() if EFFECT[k] in ("fireflies", "motes")}, pal, C.scroll[i])
    draw_props(C, fr, cam, C.scroll[i], wts, pal)
    draw_grid(C, fr, cam, C.scroll[i], pal, hy)
    draw_character(C, fr, cam, i, t, pal)
    draw_particles(C, fr, t, {k: v for k, v in wts.items() if EFFECT[k] in ("rain", "sparks")}, pal, C.scroll[i])
    fl = C.flash[i]
    if fl > 0.02:
        fr = cv2.addWeighted(fr, 1 - fl, np.full_like(fr, 255), fl, 0)
    fr = cv2.multiply(fr, C.vig, scale=1 / 255.0)
    draw_captions(C, fr, t)
    draw_title(C, fr, t)
    cv2.rectangle(fr, (0, 0), (int(C.W * t / C.plan["duration"]), max(3, int(6 * C.sc))), col(pal[3]), -1)
    return fr.tobytes()


# ------------------------------------------------------------------ output
def render_video(plan, speech, mixed_wav, out_path, W, H, fps, workers=1, preview=False, limit_frames=None):
    C = Ctx(plan, fps, W, H, speech)
    n = C.n if not limit_frames else min(limit_frames, C.n)
    preset, crf = ("ultrafast", "30") if preview else ("medium", "18")
    cmd = ["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
           "-r", str(fps), "-i", "-", "-i", str(mixed_wav), "-c:v", "libx264", "-preset", preset,
           "-crf", crf, "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "192k",
           "-movflags", "+faststart", "-shortest", str(out_path)]
    ff = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    t0 = time.time()
    args = (plan, fps, W, H, speech)
    if workers > 1:
        pool = mp.Pool(workers, initializer=init_worker, initargs=args)
        it = pool.imap(render_frame, range(n), chunksize=6)
    else:
        init_worker(*args)
        it = map(render_frame, range(n))
        pool = None
    try:
        for i, buf in enumerate(it):
            ff.stdin.write(buf)
            if i % max(1, n // 20) == 0:
                el = time.time() - t0
                print(f"  frame {i}/{n}  {el:.0f}s elapsed, ~{el / (i + 1) * (n - i):.0f}s left", flush=True)
    finally:
        ff.stdin.close(); ff.wait()
        if pool:
            pool.terminate()
    print(f"[render] wrote {out_path} in {time.time() - t0:.0f}s")


def verify_video(path, expect_dur, W, H):
    r = subprocess.run(["ffprobe", "-v", "error", "-show_streams", "-show_format", "-of", "json", str(path)],
                       capture_output=True)
    info = json.loads(r.stdout)
    v = next(s for s in info["streams"] if s["codec_type"] == "video")
    a = [s for s in info["streams"] if s["codec_type"] == "audio"]
    dur = float(info["format"]["duration"])
    checks = {
        "size": (int(v["width"]), int(v["height"])) == (W, H),
        "aspect_9x16": abs(int(v["width"]) / int(v["height"]) - 9 / 16) < 0.01,
        "has_audio": bool(a),
        "duration_matches_audio": abs(dur - expect_dur) < 0.6,
        "h264": v["codec_name"] == "h264",
    }
    print(f"[verify] {path}  {v['width']}x{v['height']}  {dur:.1f}s  " + "  ".join(
        f"{k}={'OK' if ok else 'FAIL'}" for k, ok in checks.items()))
    return all(checks.values())
