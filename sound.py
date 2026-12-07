"""Procedural sound design: mood pads, rain, whooshes, impacts, steps.
Mixed under the narration with simple ducking. Narration file is never modified."""
import wave
import numpy as np

SR = 44100
CHORDS = {  # Hz
    "dusk": [220.0, 261.6, 329.6], "day": [261.6, 329.6, 392.0], "night": [110.0, 130.8, 164.8],
    "sad": [196.0, 233.1, 293.7], "magic": [246.9, 311.1, 370.0], "fire": [98.0, 116.5, 146.8],
    "space": [130.8, 196.0, 261.6],
}


def lowpass(x, n):
    k = np.ones(n) / n
    return np.convolve(x, k, mode="same")


def noise(rng, dur):
    return rng.standard_normal(int(dur * SR)).astype(np.float32)


def env_decay(n, rate):
    return np.exp(-np.arange(n) / SR * rate).astype(np.float32)


def sfx(kind, rng):
    if kind == "whoosh":
        n = int(0.45 * SR)
        x = lowpass(noise(rng, 0.45), 40) * np.hanning(n) * 5
        return x * 0.25
    if kind == "impact":
        n = int(0.9 * SR); t = np.arange(n) / SR
        return (np.sin(2 * np.pi * (70 - 35 * t) * t) * env_decay(n, 5) * 0.9
                + lowpass(noise(rng, 0.9), 12) * env_decay(n, 9) * 1.5)
    if kind == "thud":
        n = int(0.35 * SR); t = np.arange(n) / SR
        return np.sin(2 * np.pi * 85 * t) * env_decay(n, 14) * 0.6
    if kind == "punch":
        n = int(0.25 * SR)
        return lowpass(noise(rng, 0.25), 8) * env_decay(n, 20) * 2.2
    if kind == "step":
        n = int(0.12 * SR); t = np.arange(n) / SR
        return np.sin(2 * np.pi * 110 * t) * env_decay(n, 40) * 0.22
    if kind == "lightning":
        n = int(1.8 * SR)
        crack = noise(rng, 0.08) * env_decay(int(0.08 * SR), 40)
        x = np.zeros(n, np.float32); x[:len(crack)] += crack * 0.8
        x += lowpass(noise(rng, 1.8), 60) * env_decay(n, 2.5) * 3.0
        return x * 0.5
    return np.zeros(10, np.float32)


def add(buf, x, t, gain=1.0):
    i = int(t * SR)
    if i >= len(buf):
        return
    j = min(len(buf), i + len(x))
    buf[i:j] += x[:j - i] * gain


def pad(mood, dur):
    n = int(dur * SR); t = np.arange(n) / SR
    x = np.zeros(n, np.float32)
    for k, f in enumerate(CHORDS.get(mood, CHORDS["dusk"])):
        lfo = 0.6 + 0.4 * np.sin(2 * np.pi * (0.1 + 0.03 * k) * t + k)
        x += (np.sin(2 * np.pi * f * t) + 0.3 * np.sin(2 * np.pi * 2 * f * t)) * lfo
    return x / 3.0 * 0.22


def build_bed(plan, total):
    rng = np.random.default_rng(7)
    n = int(total * SR)
    bed = np.zeros(n, np.float32)
    for i, b in enumerate(plan["beats"]):
        s, e = b["start"], min(b["end"] + 0.6, total)
        seg = pad(b["mood"], e - s)
        fade = int(min(0.6, (e - s) / 2) * SR)
        seg[:fade] *= np.linspace(0, 1, fade); seg[-fade:] *= np.linspace(1, 0, fade)
        add(bed, seg, s)
        if b["mood"] in ("sad",) or (b["mood"] == "night" and b["action"] == "scared"):
            r = lowpass(noise(rng, e - s), 6) * 1.2 * 0.18
            r[:fade] *= np.linspace(0, 1, fade); r[-fade:] *= np.linspace(1, 0, fade)
            add(bed, r, s)
        if b["mood"] == "magic":
            t = s + 0.3
            while t < e - 0.3:
                f = rng.choice([1318.5, 1568.0, 1760.0, 2093.0])
                m = int(0.5 * SR); tt = np.arange(m) / SR
                add(bed, np.sin(2 * np.pi * f * tt) * env_decay(m, 7) * 0.05, t)
                t += rng.uniform(0.4, 1.2)
    return bed


def mix(plan, narration, total, out_wav):
    """narration: float32 mono at SR. Returns the mixed array and writes wav."""
    rng = np.random.default_rng(11)
    n = int(total * SR)
    nar = np.zeros(n, np.float32)
    nar[:min(n, len(narration))] = narration[:n]
    peak = np.abs(nar).max()
    if peak > 0:
        nar *= 0.9 / peak
    bed = build_bed(plan, total)
    # duck bed while narration is loud
    win = int(0.25 * SR)
    env = lowpass(np.abs(nar), win)
    env = env / (env.max() + 1e-9)
    bed *= (1.0 - 0.65 * np.clip(env * 3, 0, 1))
    fx = np.zeros(n, np.float32)
    gains = {"whoosh": 0.5, "impact": 0.7, "thud": 0.6, "punch": 0.6, "step": 0.5, "lightning": 0.5}
    for t, kind in plan["events"]:
        add(fx, sfx(kind, rng), t, gains.get(kind, 0.5))
    mixed = nar + bed * 0.9 + fx * 0.6
    pk = np.abs(mixed).max()
    if pk > 0.97:
        mixed *= 0.97 / pk
    with wave.open(str(out_wav), "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(SR)
        w.writeframes((mixed * 32767).astype(np.int16).tobytes())
    return mixed
