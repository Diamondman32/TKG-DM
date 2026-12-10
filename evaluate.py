import pathlib
import re
from pathlib import Path
import numpy as np, pandas as pd, torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms
from transformers import AutoModelForImageSegmentation, CLIPModel, CLIPProcessor
from skimage.color import rgb2lab
from ultralytics import YOLO

from config import *

def evaluate(output_dir, dev):
    output_name = pathlib.Path(output_dir).name
    file_pattern = re.compile(r"(?P<cls>\w+?)_(?P<prompt_id>\d+)_s(?P<sigma>[\d.]+)_k(?P<shift>[\d.]+)_seed(?P<seed>\d+)")
    ref_lab = rgb2lab(np.array([[REF_LAB_COLOR]]) / 255.0).reshape(3)

    birefnet = AutoModelForImageSegmentation.from_pretrained("ZhengPeng7/BiRefNet", trust_remote_code=True).to(dev).float().eval()
    preprocessing = transforms.Compose([transforms.Resize((1024, 1024)), transforms.ToTensor(),
                            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
    yolo = YOLO("yolo11m.pt")
    clip_id = "openai/clip-vit-large-patch14"
    clip, clip_proc = CLIPModel.from_pretrained(clip_id).to(dev).float().eval(), CLIPProcessor.from_pretrained(clip_id)

    rows = []
    for path in sorted(Path(output_dir).glob("*.png")):
        pattern = file_pattern.fullmatch(path.stem)
        if pattern is None:
            continue
        cls, prompt_id = pattern["cls"], int(pattern["prompt_id"])
        img = Image.open(path).convert("RGB")

        if cls in {'backpack', 'bottle'}: # YOLO struggles to detect these so we are avoiding them
            continue

        # YOLO detection ---------------------
        results = yolo(img, verbose=False)[0]
        confidence = max([float(c) for c, k in zip(results.boxes.conf, results.boxes.cls) if results.names[int(k)] == cls], default=0.0)
        class_id = next(k for k, v in results.names.items() if v == cls)
        num_detected = int(((results.boxes.conf >= YOLO_THRESH) & (results.boxes.cls == class_id)).sum())

        # BiRefNet  --------------------------
        with torch.no_grad():
            obj = birefnet(preprocessing(img).unsqueeze(0).to(dev))[-1].sigmoid()

        obj = F.interpolate(obj, size=img.size[::-1], mode="bilinear") > 0.5
        orig_obj = obj[0, 0].cpu().numpy()
        obj_fraction = obj.float().mean().item()
        obj = F.max_pool2d(obj.float(), 2 * FG_PADDING + 1, 1, FG_PADDING) > 0
        bg = ~obj[0, 0].cpu().numpy()
        lab = rgb2lab(np.asarray(img) / 255.0)[bg]
        orig_lab = rgb2lab(np.asarray(img) / 255.0)

        ok = len(lab) > 1000
        if ok:
            bg_std = lab.std(0).mean() if ok else np.nan
            color_error = np.linalg.norm(lab.mean(0) - ref_lab) if ok else np.nan
        else:
            bg_std = np.nan
            color_error = np.nan

        if orig_obj.any():
            obj_green = (np.linalg.norm(orig_lab[orig_obj] - ref_lab, axis=1) < 30).mean()
        else:
            obj_green = np.nan

        # CLIP-S -------------------------------
        input = clip_proc(text=[PROMPTS[cls][prompt_id]], images=img, return_tensors="pt", padding=True).to(dev)
        with torch.no_grad():
            out = clip(**input)
        clip_s = F.cosine_similarity(out.image_embeds, out.text_embeds).item()

        rows.append(dict(cls=cls, prompt_idx=prompt_id, sigma=float(pattern["sigma"]), shift=float(pattern["shift"]),
                        seed=int(pattern["seed"]), yolo_confidence=confidence, fg_fraction=obj_fraction,
                        bg_std=bg_std, color_error=color_error, color_bleed=obj_green, clip_s=clip_s, num_detected=num_detected))

    assert rows, f"No images processed from {Path(output_dir).resolve()}"

    df = pd.DataFrame(rows)
    df["present"] = df.yolo_confidence >= YOLO_THRESH
    df["success"] = df.present & (df.color_error < DE_MAX) & (df.color_bleed < BLEED_MAX) & (df.bg_std < MAX_STD) & (df.num_detected == 1)
    df.to_csv(f"results_{output_name}.csv", index=False)

    metrics = {
        "success": "Success rate of combined YOLO, green background, and no bleed",
        "present": f"Presence rate (YOLO conf >= {YOLO_THRESH})",
        "yolo_confidence": "Mean YOLO confidence",
        "fg_fraction": "Mean foreground fraction",
        "bg_std": "Background std in Lab",
        "color_error": "Background to chroma green",
        "color_bleed": "Fraction of pixels in object that are green",
        "clip_s": "CLIP-S",
    }

    for col, title in metrics.items():
        print(f"\n{title}")
        print(df.pivot_table(index="sigma", columns="shift", values=col))

    g = (df.groupby(["sigma", "shift"])
        .agg(success=("success", "mean"), present=("present", "mean"), 
             color_error=("color_error", "mean"), bg_std=("bg_std", "mean"),
             color_bleed=("color_bleed", "mean"), clip_s=("clip_s", "mean"),
             n=("seed", "size"))
        .reset_index())

    if g["shift"].nunique() >= 4:
        # Best shift per sigma
        best = g.loc[g.groupby("sigma").success.idxmax(), ["sigma", "shift", "success", "n"]]
        best = best.rename(columns={"shift": "best_shift"}).reset_index(drop=True)
        print("\nBest shift per sigma:")
        print(best.round(3).to_string(index=False))
        best.to_csv(f"best_shift_per_sigma_{output_name}.csv", index=False)

        # Fit to quadratic
        for sigma, group in g.groupby("sigma"):
            a, b, c = np.polyfit(group["shift"], group.success, 2)
            if a < 0:
                opt = float(np.clip(-b / (2 * a), group["shift"].min(), group["shift"].max()))
                print(f"sigma {sigma}: shift = {opt:.3f}")
            else:
                print(f"sigma {sigma}: no peak")