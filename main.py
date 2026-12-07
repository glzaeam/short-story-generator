#!/usr/bin/env python3
"""AI story shorts: idea -> narration script -> (you record audio) -> 3D stickman 9:16 video.

  python main.py ideas [--genre horror] [-n 5]
  python main.py new "a premise" [--seconds 90]        # writes script.txt (paragraphs only)
  python main.py new --script my_story.txt --title "My Title"
  python main.py render <episode> --audio narration.mp3 [--preview] [--workers 4]
  python main.py render <episode> --no-audio --preview  # rough timing, no recording yet
"""
import argparse
import json
import math
import os
import re
import shutil
import sys
import time
from pathlib import Path

import numpy as np

import audio as A
import story as S
import director as D
import sound as SND
import render as R

ROOT = Path(os.environ.get("STORY_SHORTS_HOME", Path.home() / "story_shorts_workspace"))
TAIL = 0.6


def slugify(s):
    return re.sub(r"[^a-z0-9]+", "-", s.lower()).strip("-")[:48] or "episode"


def ep_dir(name):
    p = Path(name)
    return p if p.exists() and p.is_dir() else ROOT / "episodes" / name


def cmd_ideas(a):
    for i, idea in enumerate(S.suggest_ideas(a.n, a.genre), 1):
        print(f"{i}. {idea}")


def cmd_new(a):
    if a.script:
        text = S.clean_script(Path(a.script).read_text(encoding="utf-8"))
        title = a.title or "Untitled Story"
    else:
        premise = a.premise or S.suggest_ideas(1)[0]
        print(f"[new] premise: {premise}")
        title, text = S.write_story(premise, a.seconds)
    d = ROOT / "episodes" / slugify(title)
    d.mkdir(parents=True, exist_ok=True)
    (d / "script.txt").write_text(text + "\n", encoding="utf-8")
    (d / "meta.json").write_text(json.dumps({"title": title}, indent=2))
    n = len(A.tokenize(text))
    print(f"[new] {d}\n[new] {n} words, about {n / S.WORDS_PER_SEC:.0f}s when read aloud\n")
    print(f"TITLE: {title}\n\n{text}\n")
    print(f"Record this script, then:\n  python main.py render {d.name} --audio your_audio.mp3 --preview")


def speech_curve(x16, n, fps):
    e = A.rms_envelope(x16, 16000, 160)
    e = e / (np.percentile(e, 95) + 1e-9)
    e = np.convolve(np.clip(e, 0, 1), np.ones(5) / 5, mode="same")
    idx = np.minimum((np.arange(n) / fps * 100).astype(int), len(e) - 1)
    return e[idx]


def cmd_render(a):
    d = ep_dir(a.episode)
    script = (d / "script.txt").read_text(encoding="utf-8").strip()
    title = json.loads((d / "meta.json").read_text()).get("title", "") if (d / "meta.json").exists() else ""
    (d / "renders").mkdir(exist_ok=True)
    fps = a.fps or (15 if a.preview else 30)
    W, H = (540, 960) if a.preview else (1080, 1920)

    if a.no_audio:
        n_words = len(A.tokenize(script))
        dur = n_words / S.WORDS_PER_SEC + 1.0
        x16 = (np.random.default_rng(1).standard_normal(int(dur * 16000)) * 0.1).astype(np.float32)
        x44 = np.zeros(int(dur * SND.SR), np.float32)
        audio_path = None
    else:
        src = Path(a.audio)
        audio_path = d / f"source_audio{src.suffix}"
        if not audio_path.exists() or audio_path.stat().st_size != src.stat().st_size:
            shutil.copy2(src, audio_path)          # your original is never touched
        x16 = A.load_audio(audio_path, 16000)
        x44 = A.load_audio(audio_path, SND.SR)
    audio_dur = len(x16) / 16000
    if not 55 <= audio_dur <= 185 and not a.no_audio:
        print(f"[warn] narration is {audio_dur:.0f}s. Shorts target is 60-180s.")
    total = audio_dur + TAIL
    print(f"[render] narration {audio_dur:.1f}s -> video {total:.1f}s, {W}x{H} @ {fps}fps")

    plan_file = d / "plan.json"
    plan = None
    if plan_file.exists() and not a.replan and not a.no_audio:
        plan = json.loads(plan_file.read_text())
        if abs(plan["duration"] - total) > 0.05:
            plan = None
    if plan is None:
        if a.no_audio:
            words = A.estimate_words(script, x16, 16000)
        else:
            words = A.get_word_timings(script, audio_path, x16, 16000, use_whisper=not a.no_whisper)
        plan = D.build_plan(script, words, total, title)
        if not a.no_audio:
            plan_file.write_text(json.dumps(plan, indent=1))
            print(f"[plan] saved {plan_file} (edit beats, then re-render)")
    plan["duration"] = round(total, 3)

    speech = speech_curve(x16, int(math.ceil(total * fps)), fps)
    if a.no_audio:
        speech = np.zeros(len(speech))
        for w, s, e in plan["words"]:
            speech[int(s * fps):int(e * fps) + 1] = 0.7

    mix_wav = d / "mix.wav"
    SND.mix(plan, x44, total, mix_wav)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    out = d / "renders" / (f"preview_{stamp}.mp4" if a.preview else f"final_{stamp}.mp4")
    workers = a.workers or max(1, (os.cpu_count() or 2) - 1)
    R.render_video(plan, speech, mix_wav, out, W, H, fps, workers, a.preview, a.frames)
    if not a.frames:
        R.verify_video(out, total, W, H)
    print(f"[done] {out}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("ideas"); p.add_argument("-n", type=int, default=5); p.add_argument("--genre"); p.set_defaults(f=cmd_ideas)
    p = sub.add_parser("new"); p.add_argument("premise", nargs="?"); p.add_argument("--seconds", type=int, default=90)
    p.add_argument("--script"); p.add_argument("--title"); p.set_defaults(f=cmd_new)
    p = sub.add_parser("render"); p.add_argument("episode"); p.add_argument("--audio")
    p.add_argument("--no-audio", action="store_true"); p.add_argument("--preview", action="store_true")
    p.add_argument("--replan", action="store_true"); p.add_argument("--no-whisper", action="store_true")
    p.add_argument("--workers", type=int); p.add_argument("--fps", type=int)
    p.add_argument("--frames", type=int, help="render only the first N frames (testing)")
    p.set_defaults(f=cmd_render)
    a = ap.parse_args()
    if a.cmd == "render" and not a.audio and not a.no_audio:
        ap.error("render needs --audio FILE (or --no-audio for a rough preview)")
    a.f(a)


if __name__ == "__main__":
    main()
