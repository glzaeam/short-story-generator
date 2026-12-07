"""3D stickman rig: pose vector -> 3D joints, plus action animations.

Local body frame: x = side, y = up, z = forward. Angles are radians.
Arm "L" is the local -x arm, "R" is the local +x arm.
"""
import math
import numpy as np

KEYS = ["root_x", "root_y", "yaw", "pitch", "lean", "twist",
        "head_pitch", "head_yaw", "head_roll",
        "Lsp", "Lsr", "Lel", "Rsp", "Rsr", "Rel",
        "Lhp", "Lkn", "Rhp", "Rkn", "speed"]
IDX = {k: i for i, k in enumerate(KEYS)}

# body sizes (meters)
TORSO, NECK, HEAD_R = 0.55, 0.20, 0.14
SHOULDER_W, HIP_W = 0.20, 0.10
UPPER_ARM, FOREARM, THIGH, SHIN = 0.30, 0.30, 0.45, 0.45


def P(**kw):
    v = np.zeros(len(KEYS))
    v[IDX["Lsr"]] = v[IDX["Rsr"]] = 0.12
    v[IDX["Lel"]] = v[IDX["Rel"]] = 0.15
    for k, val in kw.items():
        v[IDX[k]] = val
    return v


def rot_x(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def rot_y(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def rot_z(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def limb_dir(pitch, roll, side):
    d = np.array([side * math.sin(roll) * 1.0,
                  -math.cos(roll) * math.cos(pitch),
                  math.cos(roll) * math.sin(pitch)])
    return d / (np.linalg.norm(d) + 1e-9)


def skeleton(p):
    """Pose vector -> dict of world joints (3D numpy) and head basis."""
    g = lambda k: p[IDX[k]]
    pelvis = np.array([0.0, 0.9, 0.0])
    spine = rot_x(g("lean")) @ np.array([0, 1.0, 0])
    neck = pelvis + spine * TORSO
    twist = rot_y(g("twist")) @ rot_x(g("lean"))
    sh_r = neck + twist @ np.array([SHOULDER_W, -0.04, 0])
    sh_l = neck + twist @ np.array([-SHOULDER_W, -0.04, 0])
    J = {"pelvis": pelvis, "neck": neck, "shL": sh_l, "shR": sh_r}

    for name, sh, side in (("L", sh_l, -1), ("R", sh_r, 1)):
        sp, sr, el = g(name + "sp"), g(name + "sr"), g(name + "el")
        elbow = sh + twist @ (limb_dir(sp, sr, side) * UPPER_ARM)
        hand = elbow + twist @ (limb_dir(sp + el, sr, side) * FOREARM)
        J["elbow" + name], J["hand" + name] = elbow, hand

    for name, side in (("L", -1), ("R", 1)):
        hip = pelvis + np.array([side * HIP_W, 0, 0])
        hp, kn = g(name + "hp"), g(name + "kn")
        knee = hip + limb_dir(hp, 0.03, side) * THIGH
        foot = knee + limb_dir(hp - kn, 0.03, side) * SHIN
        J["hip" + name], J["knee" + name], J["foot" + name] = hip, knee, foot

    head_R = twist @ rot_x(g("head_pitch")) @ rot_y(g("head_yaw")) @ rot_z(g("head_roll"))
    J["head"] = neck + twist @ np.array([0, NECK + HEAD_R * 0.6, 0])
    J["_headR"] = head_R

    # whole-body rotation (pitch for falling, yaw for facing) about pelvis
    R = rot_y(g("yaw")) @ rot_x(g("pitch"))
    out = {}
    for k, v in J.items():
        if k == "_headR":
            out[k] = R @ v
        else:
            out[k] = R @ (v - pelvis) + pelvis
    # ground: lowest joint (feet/hands/head) touches y=0
    low = min(out[k][1] for k in ("footL", "footR", "handL", "handR", "kneeL", "kneeR"))
    low = min(low, out["head"][1] - HEAD_R, out["pelvis"][1] - 0.05)
    shift = np.array([g("root_x"), -low + max(0.0, g("root_y")), 0.0])
    for k in out:
        if k != "_headR":
            out[k] = out[k] + shift
    return out


# ---------------------------------------------------------------- actions
def near_arm(yaw):
    return "L" if math.sin(yaw) > 0 else "R"


def _set_arm(v, side, sp, sr, el):
    v[IDX[side + "sp"]], v[IDX[side + "sr"]], v[IDX[side + "el"]] = sp, sr, el


def ease(u):
    u = min(max(u, 0.0), 1.0)
    return u * u * (3 - 2 * u)


def a_idle(t, a):
    s = math.sin(t * 1.8)
    return P(yaw=0.35, lean=0.01 * s, Lsp=0.03 * s, Rsp=-0.03 * s, head_yaw=0.2 * math.sin(t * 0.6))


def a_talk(t, a):
    a = 0.25 + 0.75 * a
    v = P(yaw=0.4, lean=0.05 + 0.03 * math.sin(t * 2.2), head_yaw=-0.25 + 0.2 * math.sin(t * 1.1),
          head_pitch=0.05 * math.sin(t * 3))
    _set_arm(v, "R", 0.5 + 0.5 * a * math.sin(t * 3.1), 0.3 + 0.3 * a * math.sin(t * 2.3), 1.1 + 0.3 * a * math.sin(t * 4.1))
    _set_arm(v, "L", 0.3 + 0.4 * a * math.sin(t * 2.7 + 1.5), 0.25, 0.9 + 0.3 * a * math.sin(t * 3.6 + 2))
    return v


def _legs(v, ph, hip, knee_base, knee_amp):
    v[IDX["Lhp"]], v[IDX["Rhp"]] = hip * math.sin(ph), -hip * math.sin(ph)
    v[IDX["Lkn"]] = knee_base + knee_amp * max(0, math.cos(ph))
    v[IDX["Rkn"]] = knee_base + knee_amp * max(0, -math.cos(ph))


def a_walk(t, a):
    ph = 2 * math.pi * 1.0 * t
    v = P(yaw=1.35, lean=0.08, speed=1.6, head_yaw=-0.5, Lel=0.35, Rel=0.35)
    _legs(v, ph, 0.5, 0.1, 0.7)
    v[IDX["Lsp"]], v[IDX["Rsp"]] = -0.5 * math.sin(ph), 0.5 * math.sin(ph)
    return v


def a_run(t, a):
    ph = 2 * math.pi * 1.6 * t
    v = P(yaw=1.3, lean=0.3, speed=4.6, head_yaw=-0.3, Lel=1.4, Rel=1.4, root_y=0.07 * abs(math.sin(ph)))
    _legs(v, ph, 0.9, 0.3, 1.2)
    v[IDX["Lsp"]], v[IDX["Rsp"]] = -0.9 * math.sin(ph), 0.9 * math.sin(ph)
    return v


def a_jump(t, a):
    T = 1.0
    u = t / T
    v = P(yaw=0.5, head_yaw=-0.3)
    if u < 0.25:
        k = ease(u / 0.25)
        v[IDX["Lhp"]] = v[IDX["Rhp"]] = 0.8 * k
        v[IDX["Lkn"]] = v[IDX["Rkn"]] = 1.4 * k
        v[IDX["lean"]] = 0.35 * k
        _set_arm(v, "L", -0.8 * k, 0.2, 0.2); _set_arm(v, "R", -0.8 * k, 0.2, 0.2)
    elif u < 0.8:
        w = (u - 0.25) / 0.55
        v[IDX["root_y"]] = 0.9 * 4 * w * (1 - w)
        _set_arm(v, "L", 2.6, 0.5, 0.2); _set_arm(v, "R", 2.6, 0.5, 0.2)
        v[IDX["Lkn"]] = v[IDX["Rkn"]] = 0.5
    else:
        k = 1 - ease((u - 0.8) / 0.2)
        v[IDX["Lhp"]] = v[IDX["Rhp"]] = 0.6 * k
        v[IDX["Lkn"]] = v[IDX["Rkn"]] = 1.0 * k
        v[IDX["lean"]] = 0.25 * k
    return v


def a_fall(t, a):
    u = ease(t / 0.7)
    v = P(yaw=0.7, pitch=-1.45 * u, lean=-0.1 * u, head_yaw=0.3)
    flail = math.sin(t * 18) * (1 - u) * 0.6
    _set_arm(v, "L", 1.2 * (1 - u) + flail, 1.2, 0.4); _set_arm(v, "R", 1.0 * (1 - u) - flail, 1.2, 0.4)
    v[IDX["Lkn"]] = v[IDX["Rkn"]] = 0.4 * u
    return v


def a_laugh(t, a):
    s = math.sin(t * 13)
    v = P(yaw=0.45, lean=0.12 + 0.08 * s, head_pitch=-0.35, head_yaw=-0.2)
    _set_arm(v, "L", 0.7, 0.3, 1.6); _set_arm(v, "R", 0.7, 0.3, 1.6)
    v[IDX["root_y"]] = 0.02 * abs(s)
    return v


def a_cry(t, a):
    v = P(yaw=0.4, lean=0.35, head_pitch=0.55, root_x=0.012 * math.sin(t * 15))
    _set_arm(v, "L", 1.9, 0.25, 2.1); _set_arm(v, "R", 1.9, 0.25, 2.1)
    v[IDX["Lkn"]] = v[IDX["Rkn"]] = 0.12
    return v


def a_scared(t, a):
    v = P(yaw=0.45, lean=-0.22, head_yaw=0.7 * math.sin(t * 2.0), root_x=0.02 * math.sin(t * 40))
    _set_arm(v, "L", 1.2, 0.5, 1.5); _set_arm(v, "R", 1.2, 0.5, 1.5)
    v[IDX["Lkn"]] = v[IDX["Rkn"]] = 0.45
    v[IDX["Lhp"]] = v[IDX["Rhp"]] = 0.2
    return v


def a_fight(t, a):
    ph = 2 * math.pi * 1.5 * t
    v = P(yaw=1.1, lean=0.15, head_yaw=-0.5)
    near = near_arm(1.1)
    _set_arm(v, near, 0.4 + 1.2 * max(0, math.sin(ph)), 0.2, 1.8 - 1.6 * max(0, math.sin(ph)))
    _set_arm(v, "R" if near == "L" else "L", 1.0, 0.3, 1.9)
    v[IDX["Lkn"]] = v[IDX["Rkn"]] = 0.45
    v[IDX["Lhp"]], v[IDX["Rhp"]] = 0.35, -0.3
    return v


def a_dance(t, a):
    s = math.sin(t * 6)
    v = P(yaw=0.5 * math.sin(t * 3), root_x=0.08 * s, lean=0.05)
    _set_arm(v, "L", 0.0, 1.5 + 0.8 * s, 0.4); _set_arm(v, "R", 0.0, 1.5 - 0.8 * s, 0.4)
    v[IDX["Lkn"]] = 0.3 + 0.4 * abs(s); v[IDX["Rkn"]] = 0.3 + 0.4 * abs(math.sin(t * 6 + 1.5))
    v[IDX["root_y"]] = 0.03 * abs(s)
    return v


def a_sit(t, a):
    v = P(yaw=0.5, lean=0.06, head_yaw=-0.3)
    v[IDX["Lhp"]] = v[IDX["Rhp"]] = 1.5
    v[IDX["Lkn"]] = v[IDX["Rkn"]] = 1.5
    _set_arm(v, "L", 0.9, 0.2, 0.9); _set_arm(v, "R", 0.9, 0.2, 0.9)
    return v


def a_wave(t, a):
    v = P(yaw=0.4, head_yaw=-0.3, lean=0.03)
    near = near_arm(0.4)
    _set_arm(v, near, 0.0, 2.7, 0.5 + 0.55 * math.sin(t * 15))
    return v


def a_point(t, a):
    v = P(yaw=0.9, lean=0.1, head_yaw=-0.6)
    near = near_arm(0.9)
    _set_arm(v, near, 1.5 * ease(t / 0.4), 0.15, 0.1)
    return v


def a_think(t, a):
    v = P(yaw=0.5, head_pitch=0.2, head_roll=0.12 * math.sin(t * 1.2), head_yaw=-0.3)
    near = near_arm(0.5)
    _set_arm(v, near, 1.9, 0.1, 2.2)
    _set_arm(v, "R" if near == "L" else "L", 0.9, 0.2, 1.7)
    return v


ACTIONS = {"idle": a_idle, "talk": a_talk, "walk": a_walk, "run": a_run, "jump": a_jump,
           "fall": a_fall, "laugh": a_laugh, "cry": a_cry, "scared": a_scared,
           "fight": a_fight, "dance": a_dance, "sit": a_sit, "wave": a_wave,
           "point": a_point, "think": a_think}
