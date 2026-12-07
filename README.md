# Story Shorts (3D stickman, 9:16)

Idea -> narration script (paragraphs only) -> you record audio -> 3D animated short (1-3 min, 1080x1920).

## Setup
    pip install -r requirements.txt      # needs ffmpeg + ffprobe on PATH
    export ANTHROPIC_API_KEY=...         # optional, for AI ideas and scripts

## Steps
    python main.py ideas -n 5 --genre mystery
    python main.py new "a boy follows a glowing butterfly"     # or: new --script my.txt --title "My Title"
    # record the script, save as narration.mp3 / .wav
    python main.py render <episode-name> --audio narration.mp3 --preview     # 540x960 check
    python main.py render <episode-name> --audio narration.mp3 --workers 4   # final 1080x1920

No recording yet? `render <episode> --no-audio --preview` uses estimated timing.

## Where files go
Everything lives outside the code folder: `~/story_shorts_workspace/episodes/<name>/`
(change with STORY_SHORTS_HOME). Your audio is copied to `source_audio.*` and never edited.
Each render gets a new timestamped file in `renders/`, so old exports are kept.

## Edit the plan
`plan.json` holds one beat per sentence: action, mood, shot, face, shake. Change any value
(actions: talk walk run jump fall laugh cry scared fight dance sit wave point think;
moods: dusk night day sad magic fire space; shots: wide medium medium_r close low high track end)
and run render again. Use --replan to rebuild it from the script.

## Files
story.py (ideas/scripts) | audio.py (timing) | director.py (words -> acting/camera/sound plan)
rig.py (3D skeleton + animations) | render.py (camera, effects, captions, MP4) | sound.py (mix)
