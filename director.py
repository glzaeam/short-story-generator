"""Director: turns narration text + word timings into a production plan.

The plan holds acting, camera, mood and sound events on ONE frame timeline.
It is saved as plan.json, so you can edit any beat and re-render.
"""
import re
from story import split_sentences
from audio import tokenize

ACTION_WORDS = [  # priority order
    ("fall", r"fell|fall|falls|falling|collaps|tripp|crash|slipped|dropped"),
    ("fight", r"fought|fight|punch|battle|attack|struck|hit |swung|clash"),
    ("run", r"ran\b|run\b|running|chase|chasing|rushed|sprint|fled|escap|raced|hurried"),
    ("scared", r"scream|afraid|terrif|fear|trembl|horror|ghost|monster|shiver|frighten|whisper|pounding|panic|dread"),
    ("jump", r"jump|leap|leaped|hopped|bounced|burst"),
    ("laugh", r"laugh|giggl|cheer|celebrat|joy|won\b|victory|success|grinned|smiled|happy"),
    ("cry", r"cried|crying|tears|sob|wept|lonely|sorrow|heartbr|sad\b|alone"),
    ("dance", r"danc|spun|spinning|music|party|twirl"),
    ("wave", r"hello|greeted|waved|goodbye|farewell|welcome"),
    ("point", r"pointed|saw\b|noticed|discover|appeared|stopped|found\b|there was|looked up"),
    ("think", r"wonder|thought|think|decid|realiz|remember|idea|mystery|imagin|dream|curious"),
    ("walk", r"walk|wander|stroll|journey|travel|follow|approach|stepped|climb|headed|went\b|down into|pushed"),
    ("sit", r"\bsat\b|sitting|rested|waited|tired|slept|quiet little"),
]
MOODS = {
    "night": r"night|dark|midnight|shadow|moon|cave|cold|silent|gray|grey|dim|footsteps",
    "sad": r"sad|cried|tears|lonely|alone|rain|lost|sorrow|never smiled|storm",
    "magic": r"magic|glow|glowing|spirit|float|floating|wonder|butterfly|stars|lantern|lights",
    "fire": r"fire|burn|flame|battle|war\b|angry|explod|spark|dragon|rage",
    "space": r"space|planet|astronaut|galaxy|rocket|orbit",
    "day": r"sun|morning|happy|laugh|joy|smile|bright|friend|cheer|beautiful",
}
FACE = {"laugh": "happy", "dance": "happy", "jump": "happy", "cry": "sad", "scared": "scared",
        "fight": "angry", "fall": "scared", "wave": "happy"}

SHOTS = {  # dist, elev(deg), az(deg), target_y, fov(deg)
    "wide": (6.8, 9, 0, 0.95, 40),
    "medium": (3.9, 6, 18, 1.1, 40),
    "medium_r": (3.9, 6, -18, 1.1, 40),
    "close": (2.3, 3, 12, 1.5, 38),
    "low": (3.4, -9, -14, 1.0, 42),
    "high": (4.6, 24, 10, 0.9, 42),
    "track": (4.4, 5, -8, 1.0, 40),
    "end": (8.5, 14, 0, 1.1, 40),
}


def _split_units(sent_words, times, max_len=5.0):
    """Split a long sentence at a comma near its middle."""
    if not sent_words:
        return []
    dur = times[-1][2] - times[0][1]
    if dur <= max_len or len(sent_words) < 8:
        return [(0, len(sent_words))]
    mid = len(sent_words) // 2
    cands = [i for i, w in enumerate(sent_words[:-2]) if w.endswith((",", ";", ":"))]
    cut = min(cands, key=lambda i: abs(i - mid)) + 1 if cands else mid
    return [(0, cut), (cut, len(sent_words))]


def _first(patterns, text):
    for name, pat in patterns:
        if re.search(pat, text):
            return name
    return None


def build_plan(script, word_times, duration, title=""):
    words = [w for w, _, _ in word_times]
    sentences = split_sentences(script)
    units, wi = [], 0
    for s in sentences:
        n = len(tokenize(s))
        sw = words[wi:wi + n]
        st = word_times[wi:wi + n]
        for a, b in _split_units(sw, st):
            units.append((wi + a, wi + b, s))
        wi += n

    beats, prev_mood, talk_i = [], "dusk", 0
    for k, (a, b, sent) in enumerate(units):
        text = " ".join(words[a:b]).lower()
        start = 0.0 if k == 0 else word_times[a][1] - 0.15
        action = _first(ACTION_WORDS, text) or "talk"
        scores = {m: len(re.findall(p, text)) for m, p in MOODS.items()}
        best = max(scores, key=scores.get)
        mood = best if scores[best] > 0 else prev_mood
        excl = "!" in " ".join(words[a:b])
        if action == "scared" and mood in ("dusk", "day"):
            mood = "night"
        if k == 0:
            shot = "wide"
        elif action in ("run", "walk"):
            shot = "track"
        elif action in ("jump", "fall", "fight", "dance"):
            shot = "wide" if k % 2 else "low"
        elif action in ("cry", "scared", "think", "laugh"):
            shot = "close"
        else:
            shot = ["medium", "close", "medium_r", "low", "high"][talk_i % 5]
            talk_i += 1
        beats.append(dict(start=round(start, 3), action=action, mood=mood, shot=shot,
                          face=FACE.get(action, "neutral"), shake=bool(excl or action in ("fall", "fight")),
                          punch=bool(excl), text=" ".join(words[a:b])))
        prev_mood = mood
    if beats:
        beats[-1]["shot"] = "end"
        beats[-1]["action"] = "wave" if beats[-1]["action"] == "talk" else beats[-1]["action"]
    for i, b in enumerate(beats):
        b["end"] = beats[i + 1]["start"] if i + 1 < len(beats) else round(duration, 3)
        b["flash_in"] = i > 0 and b["mood"] != beats[i - 1]["mood"]
        b["lightning"] = b["mood"] == "night" and (b["action"] == "scared" or "!" in b["text"]
                                                    or bool(re.search(r"suddenly|thunder|lightning", b["text"].lower())))
    return dict(title=title, duration=round(duration, 3), words=[[w, round(s, 3), round(e, 3)] for w, s, e in word_times],
                beats=beats, events=build_events(beats))


def build_events(beats):
    ev = []
    for i, b in enumerate(beats):
        s, e = b["start"], b["end"]
        if i > 0:
            ev.append([s, "whoosh"])
        if b["action"] == "fall":
            ev.append([s + 0.7, "impact"])
        if b["action"] == "jump":
            ev.append([s + 0.8, "thud"])
        if b["action"] == "fight":
            t = s + 0.17
            while t < e:
                ev.append([t, "punch"]); t += 0.667
        if b["action"] in ("walk", "run"):
            step = 0.5 if b["action"] == "walk" else 0.3125
            t = s + 0.25
            while t < e:
                ev.append([t, "step"]); t += step
        if b["lightning"]:
            ev.append([s + 0.3, "lightning"])
            if e - s > 3:
                ev.append([s + 2.1, "lightning"])
    return sorted(ev, key=lambda x: x[0])
