"""Audio loading, analysis and word timing.

Word timing: faster-whisper if installed (best), otherwise an energy-based
aligner that snaps sentence ends to real pauses in your recording.
"""
import re
import subprocess
import difflib
import numpy as np


def run(cmd):
    r = subprocess.run(cmd, capture_output=True)
    if r.returncode != 0:
        raise RuntimeError(r.stderr.decode(errors="ignore")[-600:])
    return r.stdout


def load_audio(path, sr):
    raw = run(["ffmpeg", "-v", "error", "-i", str(path), "-ac", "1", "-ar", str(sr), "-f", "f32le", "-"])
    return np.frombuffer(raw, dtype=np.float32).copy()


def rms_envelope(x, sr, hop):
    n = len(x) // hop
    if n == 0:
        return np.zeros(1)
    return np.sqrt((x[:n * hop].reshape(n, hop) ** 2).mean(axis=1))


def speech_regions(x, sr, hop_s=0.02, min_sil=0.28):
    """Return (speech_start, speech_end, silences[(a,b)]) in seconds."""
    hop = int(sr * hop_s)
    e = rms_envelope(x, sr, hop)
    if e.max() <= 0:
        return 0.0, len(x) / sr, []
    thr = max(min(np.percentile(e, 20) * 2.0, e.max() * 0.5), e.max() * 0.04)
    voiced = e > thr
    idx = np.where(voiced)[0]
    if len(idx) == 0:
        return 0.0, len(x) / sr, []
    s, t = idx[0] * hop_s, (idx[-1] + 1) * hop_s
    sil, start = [], None
    for i in range(idx[0], idx[-1] + 1):
        if not voiced[i] and start is None:
            start = i
        if voiced[i] and start is not None:
            if (i - start) * hop_s >= min_sil:
                sil.append((start * hop_s, i * hop_s))
            start = None
    return s, t, sil


def _norm(w):
    return re.sub(r"[^a-z0-9']", "", w.lower())


def tokenize(text):
    return re.findall(r"\S+", text)


def estimate_words(text, x, sr):
    """Energy-based timing. Returns [(word, start, end)]."""
    words = tokenize(text)
    s0, s1, sil = speech_regions(x, sr)
    # weight per word: characters + pause after punctuation
    w = []
    for word in words:
        wt = len(_norm(word)) + 2.0
        if word.endswith((".", "!", "?")):
            wt += 5.0
        elif word.endswith((",", ";", ":")):
            wt += 2.0
        w.append(wt)
    w = np.array(w)
    cum = np.concatenate([[0], np.cumsum(w)])
    pred = s0 + cum / cum[-1] * (s1 - s0)  # predicted boundary times
    # snap sentence boundaries to nearest real silence
    anchors_p, anchors_t = [s0, s1], [s0, s1]
    used = set()
    gaps = {}  # word index -> (silence start, silence end) after that word
    for i, word in enumerate(words[:-1]):
        if word.endswith((".", "!", "?")):
            tb = pred[i + 1]
            best, bd = None, 1.0
            for k, (a, b) in enumerate(sil):
                if k in used:
                    continue
                d = abs((a + b) / 2 - tb)
                if d < bd:
                    best, bd = k, d
            if best is not None:
                used.add(best)
                anchors_p.append(tb)
                anchors_t.append((sil[best][0] + sil[best][1]) / 2)
                gaps[i] = sil[best]
    order = np.argsort(anchors_p)
    ap, at = np.array(anchors_p)[order], np.array(anchors_t)[order]
    at = np.maximum.accumulate(at)
    times = np.interp(pred, ap, at)
    out = []
    for i, word in enumerate(words):
        a, b = times[i], times[i + 1]
        if (i - 1) in gaps:
            a = gaps[i - 1][1]          # speech resumes when the silence ends
        if i in gaps:
            b = gaps[i][0]              # word ends when the silence starts
        elif word.endswith((".", "!", "?", ",")):
            b = a + (b - a) * 0.8       # leave the pause
        out.append((word, float(a), float(max(b, a + 0.05))))
    return out


def whisper_words(path, language="en"):
    from faster_whisper import WhisperModel
    m = WhisperModel("base", compute_type="int8")
    segs, _ = m.transcribe(str(path), word_timestamps=True, language=language)
    return [(w.word.strip(), w.start, w.end) for s in segs for w in s.words]


def align_to_script(script_words, asr):
    """Map script words onto ASR word times; interpolate the gaps."""
    a = [_norm(w) for w in script_words]
    b = [_norm(w[0]) for w in asr]
    t0 = [None] * len(a)
    t1 = [None] * len(a)
    for blk in difflib.SequenceMatcher(None, a, b, autojunk=False).get_matching_blocks():
        for k in range(blk.size):
            t0[blk.a + k], t1[blk.a + k] = asr[blk.b + k][1], asr[blk.b + k][2]
    n = len(a)
    known = [i for i in range(n) if t0[i] is not None]
    if not known:
        return None
    ks = np.array(known)
    s_all = np.interp(np.arange(n), ks, [t0[i] for i in known])
    e_all = np.interp(np.arange(n), ks, [t1[i] for i in known])
    return [(script_words[i], float(s_all[i]), float(max(e_all[i], s_all[i] + 0.05))) for i in range(n)]


def get_word_timings(script, audio_path, x, sr, use_whisper=True):
    words = tokenize(script)
    if use_whisper:
        try:
            asr = whisper_words(audio_path)
            res = align_to_script(words, asr)
            if res:
                print("[audio] word timing: faster-whisper")
                return res
        except Exception as e:
            print(f"[audio] whisper unavailable ({type(e).__name__}); using energy aligner")
    print("[audio] word timing: energy aligner")
    return estimate_words(script, x, sr)
