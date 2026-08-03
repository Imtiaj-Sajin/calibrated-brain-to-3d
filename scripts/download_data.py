"""Selective download of the EEG-3D (Neuro-3D, CVPR'25) dataset from HuggingFace.

Disk is tight (~13 GB free), so we skip video_new.zip (2.75 GB) and model3d.zip
(2.44 GB) and pull only what the pilot experiments need:
  * EEG for a subset of subjects (0.71 GB each)
  * point clouds (shape + colour ground truth)
  * precomputed CLIP features of the stimulus videos
  * labels / descriptions
"""
import os
import sys
from huggingface_hub import hf_hub_download

REPO = "guozq21/neuro-3D"
OUT = r"g:\codes\Ass\ML_1\project\data\raw"

SUBJECTS = sys.argv[1].split(",") if len(sys.argv) > 1 else ["01", "02", "03"]

FILES = [
    "description.json",
    "color_label.xlsx",
    "clip_feature.pth",
    "point_cloud_simple.zip",
    "point_cloud.zip",
] + [f"EEGdata/sub{s}.zip" for s in SUBJECTS]

os.makedirs(OUT, exist_ok=True)
for f in FILES:
    print(f"==> {f}", flush=True)
    p = hf_hub_download(
        repo_id=REPO, filename=f, repo_type="dataset",
        local_dir=OUT,
    )
    print(f"    saved {p} ({os.path.getsize(p) / 1e6:.1f} MB)", flush=True)
print("DONE", flush=True)
