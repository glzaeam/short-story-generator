"""Story ideas and narration scripts (plain paragraphs only).

Uses the Anthropic API when ANTHROPIC_API_KEY is set, otherwise falls back
to built-in ideas and two sample stories so the pipeline always runs.
"""
import json
import os
import random
import re

MODEL = os.environ.get("STORY_MODEL", "claude-sonnet-5-5")
WORDS_PER_SEC = 2.6  # typical narration pace

IDEAS = [
    "A lighthouse keeper finds a door in the sea cliff that was not there yesterday",
    "A shy robot learns to dance to win back its owner's smile",
    "A night guard hears footsteps in an empty museum every midnight",
    "A boy follows a glowing butterfly deep into a forest and meets a lonely giant",
    "Two rival bakers get stuck in a snowstorm and must share one tiny oven",
    "A traveler finds a map that redraws itself every time he lies",
    "The last streetlight in town starts blinking a message only one girl can read",
    "A tired knight discovers the dragon he came to fight is afraid of thunder",
    "An astronaut receives a voicemail from herself, dated tomorrow",
    "A village wakes up to find all its shadows have walked away",
]

BUILTIN = {
    "lighthouse": (
        "The Door in the Cliff",
        "Old Tomas had kept the lighthouse for thirty years, and he knew every rock on that coast. "
        "So when he walked down to the cliff one gray morning, he stopped. There was a door in the stone. "
        "A small wooden door, glowing softly. It was not there yesterday!\n\n"
        "He wondered if he was dreaming. He touched the handle, and it was warm. "
        "Behind him the waves went quiet, as if the whole sea was waiting. "
        "Slowly, he pushed the door open and stepped inside.\n\n"
        "A long stairway led down into the dark. Tomas walked, and walked, and the air grew cold. "
        "Then he heard it. A whisper. Someone was calling his name. He ran, his heart pounding, "
        "until the stairs ended at a huge cave full of floating lights.\n\n"
        "In the middle stood a tiny ship, built from old lanterns. Beside it sat a lonely sea spirit, crying. "
        "She had been lost for a hundred years. Every night she had followed his light, "
        "but she could never find the way home.\n\n"
        "Tomas smiled. He lifted his lantern high and pointed toward the sea. "
        "The spirit laughed with joy, and her ship rose into the air. "
        "Then she was gone, leaving only a trail of stars.\n\n"
        "When Tomas climbed back out, the door had vanished. But every night after that, "
        "his lighthouse shone a little brighter. And far out on the dark water, "
        "a small light always waved back at him."),
    "robot": (
        "The Dancing Robot",
        "Beep was a small robot who lived in a quiet little house. Every morning he watched Mia, "
        "his owner, sit alone by the window. She never smiled anymore. "
        "Beep wanted to help, but he only knew how to carry boxes.\n\n"
        "One night he heard music from the street. People were dancing under the lamps. "
        "Beep decided to try. He lifted one metal foot, and fell flat on the floor! "
        "He tried again. And again. Sparks flew from his arms, but he never stopped.\n\n"
        "Days passed. Beep practiced in secret, spinning, jumping, and wobbling. "
        "He was terrible. Then, slowly, he got better. "
        "He realized the dance did not need to be perfect. It only needed to be his.\n\n"
        "On Friday evening he rolled into the living room and pressed play. "
        "Mia looked up, shocked. Beep spun, jumped, and slid across the floor, "
        "then crashed into the sofa. Mia burst out laughing. She laughed until she cried happy tears.\n\n"
        "She stood up and danced with him, and the little house filled with music. "
        "Beep learned something that night. You do not need to be perfect to make someone happy. "
        "You only need to try."),
}


def suggest_ideas(n=5, genre=None):
    """Return n story premises."""
    key = os.environ.get("ANTHROPIC_API_KEY")
    if key:
        try:
            import anthropic
            c = anthropic.Anthropic()
            g = f" in the genre: {genre}" if genre else ""
            msg = c.messages.create(
                model=MODEL, max_tokens=800,
                messages=[{"role": "user", "content":
                           f"Give {n} different one-sentence premises for 90-second animated "
                           f"stickman short stories{g}. Strong hook, simple visuals, emotional ending. "
                           f"Return only a JSON list of strings."}])
            text = msg.content[0].text
            return json.loads(re.search(r"\[.*\]", text, re.S).group(0))[:n]
        except Exception as e:  # fall back quietly
            print(f"[story] API failed ({e}); using built-in ideas")
    return random.sample(IDEAS, min(n, len(IDEAS)))


def write_story(premise, seconds=90):
    """Return (title, narration_text). Narration is plain paragraphs only."""
    seconds = max(60, min(180, seconds))
    words = int(seconds * WORDS_PER_SEC)
    if os.environ.get("ANTHROPIC_API_KEY"):
        try:
            import anthropic
            c = anthropic.Anthropic()
            prompt = (
                f"Write a narration script for a {seconds}-second vertical short video.\n"
                f"Premise: {premise}\n\n"
                f"Rules: about {words} words. Plain paragraphs only. No scene notes, no headings, "
                f"no brackets, no stage directions, no emojis. Open with a hook in the first sentence. "
                f"Use simple spoken English, short sentences, concrete actions (walked, ran, fell, "
                f"laughed) and clear emotions, because the animation is driven by the words. "
                f"End with a memorable closing line.\n"
                f"Reply as: first line = the title, then a blank line, then the narration.")
            msg = c.messages.create(model=MODEL, max_tokens=2500,
                                    messages=[{"role": "user", "content": prompt}])
            text = msg.content[0].text.strip()
            title, _, body = text.partition("\n")
            return title.strip(" #*\"'"), clean_script(body)
        except Exception as e:
            print(f"[story] API failed ({e}); using built-in story")
    low = premise.lower()
    for k, (title, body) in BUILTIN.items():
        if k in low or (k == "robot" and "dance" in low):
            return title, body
    return random.choice(list(BUILTIN.values()))


def clean_script(text):
    text = re.sub(r"\[[^\]]*\]|\([^)]*\)", "", text)       # drop cues
    text = re.sub(r"[*_#>`]", "", text)
    paras = [re.sub(r"\s+", " ", p).strip() for p in re.split(r"\n\s*\n", text.strip())]
    return "\n\n".join(p for p in paras if p)


def split_sentences(text):
    flat = re.sub(r"\s+", " ", text.strip())
    parts = re.findall(r"[^.!?]+[.!?]+[\"')\]]*|[^.!?]+$", flat)
    return [p.strip() for p in parts if p.strip()]
