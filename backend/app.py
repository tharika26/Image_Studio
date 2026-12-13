"""Image Studio: six image tools on CPU-friendly pretrained models."""
import base64, gc, io, os, shutil, threading, time, traceback, urllib.request, uuid
from math import ceil
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import torch
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageDraw, ImageFilter, ImageOps

ROOT = Path(__file__).resolve().parent.parent
CDIR = ROOT / "models" / "colorize"
CDIR.mkdir(parents=True, exist_ok=True)
DEV = "cuda" if torch.cuda.is_available() else "cpu"
DT = torch.float16 if DEV == "cuda" else torch.float32
torch.set_num_threads(max(1, os.cpu_count() or 1))

# steps = [default, min, max]
MODES = {
    "text2img": dict(label="Text to image", input="none", prompt="required", fields=["prompt", "steps"], steps=[2, 1, 4], eta="20-60 s",
                     blurb="Describe a picture and SD-Turbo paints it from scratch."),
    "sketch": dict(label="Sketch to image", input="sketch", prompt="required", fields=["prompt", "brush", "strength", "steps"], steps=[4, 2, 8], strength=0.85, eta="30-90 s",
                   blurb="Draw (or upload) a rough sketch, describe it, and the model paints it. Lower strength keeps more of your lines."),
    "inpaint": dict(label="Inpainting", input="image+mask", prompt="optional", fields=["prompt", "brush", "steps"], steps=[15, 8, 30], eta="2-5 min",
                    blurb="Upload an image, paint over the part to replace, and describe what should appear there (empty = fill with background)."),
    "outpaint": dict(label="Outpainting", input="image", prompt="optional", fields=["prompt", "sides", "steps"], steps=[15, 8, 30], eta="2-5 min",
                     blurb="Pick the sides to extend by 50%. The model imagines what lies beyond the frame."),
    "style": dict(label="Style transfer", input="image", prompt="optional", fields=["prompt", "style", "strength", "steps"], steps=[4, 2, 8], strength=0.6, eta="30-90 s",
                  blurb="Repaint your photo in another style. Higher strength = stronger style, less of the original."),
    "colorize": dict(label="Colorization", input="image", prompt="none", fields=[], steps=[1, 1, 1], eta="a few seconds",
                     blurb="Add color to a black-and-white photo."),
}
STYLES = {
    "Oil painting": "oil painting, thick visible brush strokes, rich colors",
    "Anime": "anime style, clean line art, soft cel shading",
    "Watercolor": "watercolor painting, soft washes, paper texture",
    "Pencil sketch": "detailed graphite pencil sketch, cross hatching",
    "Cyberpunk": "cyberpunk neon lighting, futuristic, high contrast",
    "Van Gogh": "in the style of Vincent van Gogh, swirling brush strokes",
    "Pixel art": "pixel art, 16-bit retro game style",
    "Low poly": "low poly 3d render, faceted geometric shapes",
}
NEG = "blurry, distorted, deformed, text, watermark"


# ---------- model loading (one model family in memory at a time) ----------
_slot = {"key": None, "obj": None}


def _swap(key, build, job, msg):
    if _slot["key"] == key:
        return _slot["obj"]
    _slot.update(key=None, obj=None)
    gc.collect()
    job.update(message=msg, progress=0.03)
    _slot.update(key=key, obj=build())
    return _slot["obj"]


def _pretrained(cls, repo):
    try:  # fp16 files are half the download; weights are upcast on CPU
        return cls.from_pretrained(repo, torch_dtype=DT, variant="fp16")
    except Exception:
        return cls.from_pretrained(repo, torch_dtype=DT)


def turbo(job):
    def build():
        from diffusers import AutoPipelineForImage2Image, AutoPipelineForText2Image
        t2i = _pretrained(AutoPipelineForText2Image, "stabilityai/sd-turbo").to(DEV)
        return t2i, AutoPipelineForImage2Image.from_pipe(t2i)
    return _swap("turbo", build, job, "Loading SD-Turbo (first run downloads ~2.5 GB)...")


def inpainter(job):
    def build():
        from diffusers import AutoPipelineForInpainting, DPMSolverMultistepScheduler
        pipe = _pretrained(AutoPipelineForInpainting, "stable-diffusion-v1-5/stable-diffusion-inpainting").to(DEV)
        pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config)
        return pipe
    return _swap("inpaint", build, job, "Loading inpainting model (first run downloads ~2-4 GB)...")


COLOR_FILES = {
    "colorization_deploy_v2.prototxt": (["https://raw.githubusercontent.com/richzhang/colorization/caffe/colorization/models/colorization_deploy_v2.prototxt"], 1000),
    "pts_in_hull.npy": (["https://raw.githubusercontent.com/richzhang/colorization/caffe/colorization/resources/pts_in_hull.npy"], 1000),
    "colorization_release_v2.caffemodel": ([
        "https://people.eecs.berkeley.edu/~rich.zhang/projects/2016_colorization/files/demo_v2/colorization_release_v2.caffemodel",
        "https://www.dropbox.com/s/dx0qvhhp5hbcx7z/colorization_release_v2.caffemodel?dl=1"], 10_000_000),
}


def _fetch(name):
    urls, min_size = COLOR_FILES[name]
    dest, err = CDIR / name, None
    if dest.exists() and dest.stat().st_size > min_size:
        return str(dest)
    for u in urls:
        try:
            req = urllib.request.Request(u, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=60) as r, open(dest, "wb") as f:
                shutil.copyfileobj(r, f)
            if dest.stat().st_size > min_size:
                return str(dest)
        except Exception as e:
            err = e
    dest.unlink(missing_ok=True)
    raise RuntimeError(f"Could not download {name}. Download it manually into {CDIR}. ({err})")


def colorizer(job):
    def build():
        net = cv2.dnn.readNetFromCaffe(_fetch("colorization_deploy_v2.prototxt"), _fetch("colorization_release_v2.caffemodel"))
        pts = np.load(_fetch("pts_in_hull.npy")).transpose().reshape(2, 313, 1, 1).astype("float32")
        net.getLayer(net.getLayerId("class8_ab")).blobs = [pts]
        net.getLayer(net.getLayerId("conv8_313_rh")).blobs = [np.full([1, 313], 2.606, dtype="float32")]
        return net
    return _swap("color", build, job, "Loading colorization model (first run downloads ~130 MB)...")


# ---------- helpers ----------
def snap(v):
    return max(8, int(round(v / 8)) * 8)


def fit(img, side=512):
    s = side / max(img.size)
    return img.resize((snap(img.width * s), snap(img.height * s)), Image.LANCZOS)


def i2i_steps(steps, strength):
    if int(steps * strength) < 1:
        steps = ceil(1 / strength) + 1
    return steps, max(1, min(steps, int(steps * strength)))


def cb(job, total):
    def f(pipe, i, t, kw):
        job.update(progress=min(0.95, 0.1 + 0.85 * (i + 1) / total), message=f"Step {i + 1}/{total}")
        return kw
    return f


def rng():
    g = torch.Generator("cpu")
    g.seed()
    return g


# ---------- the six tools ----------
def do_text2img(job, p):
    t2i, _ = turbo(job)
    return t2i(prompt=p["prompt"], num_inference_steps=p["steps"], guidance_scale=0.0, width=512, height=512,
               generator=rng(), callback_on_step_end=cb(job, p["steps"])).images[0]


def do_sketch(job, p):
    _, i2i = turbo(job)
    img = p["image"]
    if np.asarray(img.convert("L")).mean() < 100:  # white-on-black sketch -> flip
        img = ImageOps.invert(img)
    steps, total = i2i_steps(p["steps"], p["strength"])
    return i2i(prompt=p["prompt"] + ", detailed, high quality", image=fit(img), strength=p["strength"], num_inference_steps=steps,
               guidance_scale=0.0, generator=rng(), callback_on_step_end=cb(job, total)).images[0]


def do_style(job, p):
    _, i2i = turbo(job)
    steps, total = i2i_steps(p["steps"], p["strength"])
    prompt = f"{p['prompt'] or 'the same scene'}, {STYLES.get(p['style'], '')}"
    return i2i(prompt=prompt, image=fit(p["image"]), strength=p["strength"], num_inference_steps=steps,
               guidance_scale=0.0, generator=rng(), callback_on_step_end=cb(job, total)).images[0]


def do_inpaint(job, p):
    pipe = inpainter(job)
    img = fit(p["image"])
    mask = p["mask"].convert("L").resize(img.size, Image.NEAREST).point(lambda v: 255 if v > 127 else 0)
    if mask.getbbox() is None:
        raise ValueError("Paint over the area you want to replace first.")
    mask = mask.filter(ImageFilter.MaxFilter(9))
    out = pipe(prompt=p["prompt"] or "empty background, seamless, natural", negative_prompt=NEG, image=img, mask_image=mask,
               height=img.height, width=img.width, num_inference_steps=p["steps"], guidance_scale=7.5,
               generator=rng(), callback_on_step_end=cb(job, p["steps"])).images[0]
    return Image.composite(out, img, mask.filter(ImageFilter.GaussianBlur(4)))


def do_outpaint(job, p):
    sides = p["sides"]
    if not sides:
        raise ValueError("Pick at least one side to extend.")
    pipe = inpainter(job)
    src = p["image"]
    w, h = src.size
    l, r = (w // 2 if "left" in sides else 0), (w // 2 if "right" in sides else 0)
    t, b = (h // 2 if "top" in sides else 0), (h // 2 if "bottom" in sides else 0)
    s = 512 / max(w + l + r, h + t + b)
    pad = lambda v: int(round(v * s / 8)) * 8
    iw, ih, pl, pr, pt, pb = snap(w * s), snap(h * s), pad(l), pad(r), pad(t), pad(b)
    inner = np.asarray(src.resize((iw, ih), Image.LANCZOS))
    canvas = Image.fromarray(cv2.copyMakeBorder(inner, pt, pb, pl, pr, cv2.BORDER_REPLICATE))
    mask = Image.new("L", canvas.size, 255)
    ov = 16  # overlap into the original so the seam blends
    ImageDraw.Draw(mask).rectangle([pl + (ov if pl else 0), pt + (ov if pt else 0),
                                    pl + iw - (ov if pr else 0) - 1, pt + ih - (ov if pb else 0) - 1], fill=0)
    out = pipe(prompt=p["prompt"] or "a seamless continuation of the scene, natural, highly detailed", negative_prompt=NEG,
               image=canvas, mask_image=mask, height=canvas.height, width=canvas.width, num_inference_steps=p["steps"],
               guidance_scale=7.5, generator=rng(), callback_on_step_end=cb(job, p["steps"])).images[0]
    return Image.composite(out, canvas, mask.filter(ImageFilter.GaussianBlur(3)))


def do_colorize(job, p):
    net = colorizer(job)
    job.update(message="Colorizing...", progress=0.5)
    rgb = np.asarray(p["image"]).astype("float32") / 255.0
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    L = cv2.split(lab)[0]
    net.setInput(cv2.dnn.blobFromImage(cv2.split(cv2.resize(lab, (224, 224)))[0] - 50))
    ab = cv2.resize(net.forward()[0].transpose((1, 2, 0)), (rgb.shape[1], rgb.shape[0]))
    out = np.clip(cv2.cvtColor(np.concatenate((L[:, :, None], ab), axis=2), cv2.COLOR_LAB2RGB), 0, 1)
    return Image.fromarray((out * 255).astype("uint8"))


FN = {"text2img": do_text2img, "sketch": do_sketch, "style": do_style, "inpaint": do_inpaint,
      "outpaint": do_outpaint, "colorize": do_colorize}

# ---------- jobs + API ----------
jobs: dict = {}
LOCK = threading.Lock()  # one generation at a time


def run(job, fn, p):
    with LOCK:
        t0 = time.time()
        job.update(status="running", message="Starting...", progress=0.02)
        try:
            buf = io.BytesIO()
            fn(job, p).save(buf, "PNG")
            job.update(status="done", progress=1, seconds=round(time.time() - t0, 1),
                       image="data:image/png;base64," + base64.b64encode(buf.getvalue()).decode())
        except Exception as e:
            traceback.print_exc()
            job.update(status="error", message=str(e))


app = FastAPI(title="Image Studio")


@app.get("/api/modes")
def modes():
    return {"modes": MODES, "styles": list(STYLES)}


async def _img(f: Optional[UploadFile]):
    if f is None:
        return None
    return ImageOps.exif_transpose(Image.open(io.BytesIO(await f.read()))).convert("RGB")


@app.post("/api/generate")
async def generate(mode: str = Form(...), prompt: str = Form(""), steps: int = Form(0), strength: float = Form(0.6),
                   style: str = Form(""), sides: str = Form(""),
                   image: Optional[UploadFile] = File(None), mask: Optional[UploadFile] = File(None)):
    m = MODES.get(mode)
    if not m:
        raise HTTPException(400, "Unknown mode")
    d, lo, hi = m["steps"]
    p = dict(prompt=prompt.strip(), steps=min(hi, max(lo, steps or d)), strength=min(1.0, max(0.3, strength)),
             style=style, sides=set(sides.split(",")) - {""}, image=await _img(image), mask=await _img(mask))
    if m["input"] != "none" and p["image"] is None:
        raise HTTPException(400, "Image required")
    if m["prompt"] == "required" and not p["prompt"]:
        raise HTTPException(400, "Prompt required")
    for k in [k for k, j in jobs.items() if j["status"] in ("done", "error")][:-20]:
        jobs.pop(k)  # keep memory small
    jid = uuid.uuid4().hex
    jobs[jid] = job = dict(status="queued", progress=0, message="Waiting in queue...")
    threading.Thread(target=run, args=(job, FN[mode], p), daemon=True).start()
    return {"job_id": jid}


@app.get("/api/job/{jid}")
def job_status(jid: str):
    if jid not in jobs:
        raise HTTPException(404, "Unknown job")
    return jobs[jid]


app.mount("/", StaticFiles(directory=ROOT / "frontend", html=True), name="static")
