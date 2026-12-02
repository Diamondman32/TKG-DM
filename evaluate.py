import re
from pathlib import Path
import numpy as np, pandas as pd, torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms
from transformers import AutoModelForImageSegmentation, CLIPModel, CLIPProcessor
from skimage.color import rgb2lab
from ultralytics import YOLO
from config import PROMPTS, OUT_DIR

OUT_DIR = Path("outputs/trials_compare/fixed")

dev = "cuda"
FG_DILATE = 15                                    # px; excludes edge fringe from "background"
PRESENT_THRESH = 0.25                             # YOLO confidence cutoff for "present"
MIN_PRESENT = 0.80                                # min presence rate for a shift to be a candidate
REF_LAB = rgb2lab(np.array([[[0, 177, 64]]]) / 255.0).reshape(3)   # chroma green reference
PAT = re.compile(r"(?P<cls>\w+?)_(?P<pi>\d+)_s(?P<sigma>[\d.]+)_k(?P<shift>[\d.]+)_seed(?P<seed>\d+)")

birefnet = AutoModelForImageSegmentation.from_pretrained("ZhengPeng7/BiRefNet", trust_remote_code=True).to(dev).float().eval()
prep = transforms.Compose([transforms.Resize((1024, 1024)), transforms.ToTensor(),
                           transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
yolo = YOLO("yolo11m.pt")
clip_id = "openai/clip-vit-large-patch14"
clip, clip_proc = CLIPModel.from_pretrained(clip_id).to(dev).float().eval(), CLIPProcessor.from_pretrained(clip_id)

rows = []
for p in sorted(Path(OUT_DIR).glob("*.png")):
    m = PAT.fullmatch(p.stem)
    if m is None:
        print("skipping, name doesn't match:", p.name)
        continue
    cls, pi = m["cls"], int(m["pi"])
    img = Image.open(p).convert("RGB")

    # presence: store max confidence for the target class, so the threshold can be chosen later
    r = yolo(img, verbose=False)[0]
    conf = max([float(c) for c, k in zip(r.boxes.conf, r.boxes.cls) if r.names[int(k)] == cls], default=0.0)

    # foreground mask (BiRefNet), dilated before taking the background
    with torch.no_grad():
        fg = birefnet(prep(img).unsqueeze(0).to(dev))[-1].sigmoid()
    fg = F.interpolate(fg, size=img.size[::-1], mode="bilinear") > 0.5
    fg_frac = fg.float().mean().item()
    fg = F.max_pool2d(fg.float(), 2 * FG_DILATE + 1, 1, FG_DILATE) > 0
    bg = ~fg[0, 0].cpu().numpy()

    lab = rgb2lab(np.asarray(img) / 255.0)[bg]
    ok = len(lab) > 1000
    bg_std = lab.std(0).mean() if ok else np.nan                 # background uniformity (Lab)
    color_err = np.linalg.norm(lab.mean(0) - REF_LAB) if ok else np.nan   # delta-E to chroma green

    # CLIP-S: cosine similarity between image and the base prompt
    inp = clip_proc(text=[PROMPTS[cls][pi]], images=img, return_tensors="pt", padding=True).to(dev)
    with torch.no_grad():
        out = clip(**inp)
    clip_s = F.cosine_similarity(out.image_embeds, out.text_embeds).item()

    rows.append(dict(cls=cls, prompt_idx=pi, sigma=float(m["sigma"]), shift=float(m["shift"]),
                     seed=int(m["seed"]), yolo_conf=conf, fg_frac=fg_frac,
                     bg_std=bg_std, color_err=color_err, clip_s=clip_s))

assert rows, f"No images processed from {Path(OUT_DIR).resolve()}"

df = pd.DataFrame(rows)
df["present"] = df.yolo_conf >= PRESENT_THRESH
df.to_csv("results.csv", index=False)

# ---- per-metric sigma x shift tables ----
metrics = {
    "present":   f"Presence rate (YOLO conf >= {PRESENT_THRESH})",
    "yolo_conf": "Mean YOLO confidence",
    "fg_frac":   "Mean foreground fraction",
    "bg_std":    "Background std in Lab (lower is better)",
    "color_err": "Delta-E to chroma green (lower is better)",
    "clip_s":    "CLIP-S (image-text cosine similarity)",
}

for col, title in metrics.items():
    print(f"\n{title}")
    print(df.pivot_table(index="sigma", columns="shift", values=col))

# ---- best shift per sigma, then fit shift*(sigma) ----
g = (df.groupby(["sigma", "shift"])
       .agg(present=("present", "mean"), color_err=("color_err", "mean"),
            bg_std=("bg_std", "mean"), clip_s=("clip_s", "mean"), n=("seed", "size"))
       .reset_index())

# candidates: object survives often enough and the background color was measurable
cand = g[(g.present >= MIN_PRESENT) & g.color_err.notna()]
print(f"\nBest shift per sigma (min color_err subject to presence >= {MIN_PRESENT:.2f}):")

if cand.empty:
    print(f"No (sigma, shift) cell reaches presence >= {MIN_PRESENT:.2f}; lower MIN_PRESENT.")
else:
    best = cand.loc[cand.groupby("sigma").color_err.idxmin()]
    best.to_csv("best_shift_per_sigma.csv", index=False)
    print(best[["sigma", "shift", "present", "color_err", "bg_std", "clip_s", "n"]]
          .round(3).to_string(index=False))

    dropped = sorted(set(g.sigma) - set(best.sigma))
    if dropped:
        print(f"\nNo valid shift for sigma = {dropped} (presence below {MIN_PRESENT:.2f} everywhere).")

    if len(best) >= 3:
        slope, intercept = np.polyfit(best.sigma, best["shift"], 1)
        pred = slope * best.sigma + intercept
        ss_tot = ((best["shift"] - best["shift"].mean()) ** 2).sum()
        r2 = 1 - ((best["shift"] - pred) ** 2).sum() / ss_tot if ss_tot > 0 else float("nan")
        print(f"\nFit: shift* = {slope:.3f} * sigma + {intercept:.3f}   (R^2 = {r2:.2f})")
    else:
        print("\nFewer than 3 sigmas with a valid shift, so no fit was computed.")