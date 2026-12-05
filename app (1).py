"""
Prompt -> video app.
Run:  pip install -r requirements.txt
      echo "ANTHROPIC_API_KEY=your_key" > .env
      uvicorn app:app --reload        (ffmpeg install undali)
"""
import base64
import json
import math
import os
import re
import struct
import subprocess
import threading
import uuid
import wave
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from anthropic import Anthropic
from dotenv import load_dotenv
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, Response

load_dotenv()
MODEL = "claude-sonnet-5-5"
CLIP_SECONDS = 8         # nee video API oka clip ki max seconds
MAX_SECONDS = 120        # cost control
USE_FAKE_CLIPS = True    # True = ffmpeg tho free test clips, False = real video API
DATA = Path("jobs")
DATA.mkdir(exist_ok=True)
JOBS: dict = {}
app = FastAPI()


def run(cmd):
    subprocess.run(cmd, check=True, capture_output=True)


# 1. Plan: Claude user prompt (+ image) chadivi duration, music mood, scenes istundi
MOOD_WORDS = {  # calm first: edi default
    "calm": ["calm", "sunset", "beach", "nature", "relax", "peace", "ocean", "sleep"],
    "happy": ["happy", "fun", "party", "birthday", "celebrat", "joy", "festival", "dance"],
    "sad": ["sad", "lonely", "rain", "goodbye", "memory", "miss"],
    "epic": ["epic", "hero", "battle", "adventure", "mountain", "cinematic", "war", "space"],
    "tense": ["scary", "horror", "thriller", "dark", "mystery", "chase"],
}


def simple_plan(prompt):  # API key/credits lekunda free planner
    low = prompt.lower()
    m = re.search(r"(\d+(?:\.\d+)?)\s*(minutes?|mins?|seconds?|secs?|s)\b", low)
    secs = float(m.group(1)) * (60 if m.group(2).startswith("m") else 1) if m else 15
    secs = max(2, min(int(secs), MAX_SECONDS))
    mood = max(MOOD_WORDS, key=lambda k: sum(w in low for w in MOOD_WORDS[k]))
    n = math.ceil(secs / CLIP_SECONDS)
    return {"seconds": secs, "mood": mood,
            "scenes": [{"prompt": f"{prompt} (part {i + 1} of {n})"} for i in range(n)]}


def plan(prompt, img, img_type):
    if os.getenv("ANTHROPIC_API_KEY"):
        try:
            return claude_plan(prompt, img, img_type)
        except Exception:
            pass  # key/credits problem aite free planner vaadu
    return simple_plan(prompt)


def claude_plan(prompt, img, img_type):
    system = (
        "You plan short videos. Follow the user's request exactly, including any duration "
        "they state (default 15 seconds). Return ONLY JSON: "
        '{"seconds": int, "mood": "happy|calm|sad|epic|tense" (best background-music fit), '
        f'"scenes": [{{"prompt": str}}]}}. Use ceil(seconds/{CLIP_SECONDS}) scenes. '
        "Repeat one fixed style/character description in every scene prompt."
        + (" A reference image is attached: base every scene on it." if img else "")
    )
    content = [{"type": "text", "text": prompt}]
    if img:
        b64 = base64.b64encode(img).decode()
        content.insert(0, {"type": "image", "source": {"type": "base64", "media_type": img_type, "data": b64}})
    msg = Anthropic().messages.create(
        model=MODEL, max_tokens=1500, system=system, messages=[{"role": "user", "content": content}]
    )
    data = json.loads(re.search(r"\{.*\}", msg.content[0].text, re.S).group())
    data["seconds"] = max(2, min(int(data["seconds"]), MAX_SECONDS))
    return data


# 2. Clip generate (parallel ga run avtundi = fast)
def make_clip(i, scene, secs, img_path, out):
    if not USE_FAKE_CLIPS:
        # Ikkada real video API (Veo/Runway/Kling): scene["prompt"], secs, img_path
        # (reference image, None kuda avvachu) pampi mp4 ni `out` ki save chey.
        # Clips codec match kakapothe stitch lo "-c:v copy" ni libx264 ki marchu.
        raise NotImplementedError("Video API call implement cheyyi")
    frames = int(secs * 24)
    if img_path:  # reference image meeda slow zoom (real image-to-video ki stand-in)
        src = ["-i", str(img_path), "-vf",
               "scale=1920:1080:force_original_aspect_ratio=increase,crop=1920:1080,"
               "zoompan=z='min(zoom+0.0007,1.2)':x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':"
               f"d={frames}:s=1280x720:fps=24,format=yuv420p", "-frames:v", str(frames)]
    else:
        color = ["0x1f4e5f", "0x5f3a1f", "0x2f5f1f", "0x5f1f4e"][i % 4]
        src = ["-f", "lavfi", "-i", f"color=c={color}:s=1280x720:d={secs}:r=24", "-pix_fmt", "yuv420p"]
    run(["ffmpeg", "-y", *src, "-c:v", "libx264", "-preset", "ultrafast", str(out)])


# 3. Auto music: mood batti tempo + chords tho synth (API avasaram ledu)
MOODS = {  # bpm, root midi note, chord offsets, triad
    "happy": (120, 60, [0, 5, 7, 5], (0, 4, 7)),
    "calm": (72, 57, [0, 7, 9, 5], (0, 4, 7)),
    "sad": (66, 57, [0, 8, 3, 10], (0, 3, 7)),
    "epic": (100, 50, [0, 8, 3, 10], (0, 3, 7)),
    "tense": (110, 52, [0, 1, 0, 6], (0, 3, 6)),
}


def make_music(mood, secs, out):
    bpm, root, prog, triad = MOODS.get(mood, MOODS["calm"])
    sr = 44100
    L = int(sr * 30 / bpm)  # oka eighth note
    hz = lambda m: 440 * 2 ** ((m - 69) / 12)
    t = np.arange(L) / sr
    env = np.exp(-4 * t * bpm / 30)
    total = int(secs * sr)
    a = np.zeros(total + L * 8)
    for n, pos in enumerate(range(0, total, L)):
        base = root + prog[(n // 8) % len(prog)]
        a[pos:pos + L] += 0.35 * np.sin(2 * np.pi * hz(base + triad[n % 3] + 12) * t) * env
        if n % 8 == 0:
            tb = np.arange(L * 8) / sr
            fade = np.minimum(1, 20 * np.minimum(tb, tb[-1] - tb))
            a[pos:pos + L * 8] += 0.3 * np.sin(2 * np.pi * hz(base - 12) * tb) * fade
    a = a[:total]
    a = a / max(np.abs(a).max(), 1e-9) * 0.8
    with wave.open(str(out), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes((a * 32767).astype(np.int16).tobytes())


# 4. Job: plan -> clips (parallel) -> music -> stitch (copy = fast)
def run_job(jid, prompt, img, img_type):
    job, d = JOBS[jid], DATA / jid
    d.mkdir()
    try:
        img_path = None
        if img:
            img_path = d / ("ref." + img_type.split("/")[-1])
            img_path.write_bytes(img)
        job["step"] = "Planning your video..."
        p = plan(prompt, img, img_type)
        secs, scenes = p["seconds"], p["scenes"]
        per = secs / len(scenes)
        job["step"] = f"Generating {len(scenes)} clips at once..."
        with ThreadPoolExecutor(8) as ex:
            list(ex.map(lambda x: make_clip(x[0], x[1], per, img_path, d / f"c{x[0]}.mp4"), enumerate(scenes)))
        job["step"] = f"Adding {p['mood']} music..."
        make_music(p["mood"], secs, d / "m.wav")
        (d / "list.txt").write_text("".join(f"file 'c{i}.mp4'\n" for i in range(len(scenes))))
        run(["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", str(d / "list.txt"), "-i", str(d / "m.wav"),
             "-c:v", "copy", "-c:a", "aac", "-af", f"afade=t=out:st={max(0, secs - 2)}:d=2",
             "-t", str(secs), str(d / "final.mp4")])
        job.update(status="done", step="Your video is ready")
    except Exception as e:
        job.update(status="error", step=f"Failed: {e}")


@app.post("/create")
async def create(prompt: str = Form(...), image: UploadFile | None = File(None)):
    jid = uuid.uuid4().hex[:8]
    JOBS[jid] = {"status": "running", "step": "Starting..."}
    img = await image.read() if image and image.filename else None
    args = (jid, prompt, img, image.content_type if img else None)
    threading.Thread(target=run_job, args=args, daemon=True).start()
    return {"id": jid}


@app.get("/status/{jid}")
def status(jid: str):
    return JOBS.get(jid, {"status": "error", "step": "Unknown job"})


@app.get("/video/{jid}")
def video(jid: str):
    if JOBS.get(jid, {}).get("status") != "done":
        raise HTTPException(404)
    return FileResponse(DATA / jid / "final.mp4", media_type="video/mp4")


PAGE = """<!doctype html><html lang="en"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Prompt to video</title>
<link rel="manifest" href="/manifest.json"><meta name="theme-color" content="#0f6e8c">
<link rel="apple-touch-icon" href="/icon-192.png">
<style>
:root{--bg:#eef2f5;--ink:#14202b;--accent:#0f6e8c}
@media(prefers-color-scheme:dark){:root{--bg:#10181f;--ink:#e6edf2;--accent:#4fb6d6}}
body{background:var(--bg);color:var(--ink);font:16px/1.5 system-ui,sans-serif;max-width:560px;margin:0 auto;padding:20px}
textarea,input,button{width:100%;box-sizing:border-box;font:inherit;color:inherit;margin-top:12px;padding:12px;border:1px solid #8a99a6;border-radius:10px;background:transparent}
button{background:var(--accent);color:#fff;border:0;font-weight:600}button:disabled{opacity:.6}
button:focus-visible,textarea:focus-visible{outline:3px solid var(--accent);outline-offset:2px}
video{width:100%;margin-top:14px;border-radius:10px}
</style>
<h1>Describe your video</h1>
<textarea id="p" rows="4" placeholder="A 30 second calm sunset beach vlog, soft and slow"></textarea>
<input type="file" id="f" accept="image/*" aria-label="Reference image (optional)">
<button id="b" onclick="go()">Create video</button>
<p id="s" role="status"></p><video id="v" controls hidden></video>
<script>
async function go(){
  b.disabled=true;v.hidden=true;s.textContent="Starting...";
  const fd=new FormData();fd.append("prompt",p.value);if(f.files[0])fd.append("image",f.files[0]);
  const {id}=await (await fetch("/create",{method:"POST",body:fd})).json();
  const t=setInterval(async()=>{
    const j=await (await fetch("/status/"+id)).json();s.textContent=j.step;
    if(j.status!="running"){clearInterval(t);b.disabled=false;if(j.status=="done"){v.src="/video/"+id;v.hidden=false}}
  },1500);
}
if("serviceWorker" in navigator)navigator.serviceWorker.register("/sw.js");
</script></html>"""


@app.get("/", response_class=HTMLResponse)
def home():
    return PAGE


# --- PWA: phone lo "Install app" kosam ---
def icon_png(size):
    y, x = np.mgrid[0:size, 0:size] / size
    img = np.zeros((size, size, 3), np.uint8)
    img[:] = (15, 110, 140)
    img[(x > 0.38) & (abs(y - 0.5) < (0.72 - x) * 0.65)] = 255  # play triangle

    def chunk(tag, data):
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data))

    raw = b"".join(b"\x00" + img[r].tobytes() for r in range(size))
    return (b"\x89PNG\r\n\x1a\n"
            + chunk(b"IHDR", struct.pack(">IIBBBBB", size, size, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(raw))
            + chunk(b"IEND", b""))


@app.get("/icon-{size}.png")
def icon(size: int):
    if size not in (192, 512):
        raise HTTPException(404)
    return Response(icon_png(size), media_type="image/png")


@app.get("/manifest.json")
def manifest():
    return {
        "name": "Prompt to video", "short_name": "Prompt Video", "start_url": "/",
        "display": "standalone", "background_color": "#eef2f5", "theme_color": "#0f6e8c",
        "icons": [{"src": f"/icon-{s}.png", "sizes": f"{s}x{s}", "type": "image/png",
                   "purpose": "any maskable"} for s in (192, 512)],
    }


@app.get("/sw.js")
def sw():
    return Response("self.addEventListener('fetch',()=>{});", media_type="text/javascript")
