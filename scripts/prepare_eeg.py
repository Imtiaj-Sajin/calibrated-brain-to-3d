"""Extract EEG-3D subject archives and organise into the official train/test
tensors, following neuro-3D/eeg_data_process/EEG_organization.py.

Stored as float32 (the release ships float64) to halve disk usage, and the
source zip is removed afterwards -- disk is the binding constraint here.

  train : (72 cls, 8 obj, 2 reps, 64 ch, T)
  test  : (72 cls, 2 obj, 4 reps, 64 ch, T)
"""
import os
import sys
import glob
import zipfile
import numpy as np

ROOT = r"g:\codes\Ass\ML_1\project\data\raw\EEGdata"
VARIANTS = ["1s_250Hz", "6s_100Hz"]


def organise(sub):
    d = os.path.join(ROOT, sub)
    labels = np.load(os.path.join(d, "name_label.npy"))
    for v in VARIANTS:
        out_tr = os.path.join(d, f"{sub}_train_data_{v}.npy")
        out_te = os.path.join(d, f"{sub}_test_data_{v}.npy")
        if os.path.exists(out_tr) and os.path.exists(out_te):
            print(f"  {v}: already organised"); continue
        src = os.path.join(d, f"process_data_{v}.npy")
        arr = np.load(src)
        by_name = {}
        for i in range(arr.shape[0]):
            by_name.setdefault(labels[i], []).append(arr[i])
        tr, te = [], []
        for key in sorted(by_name):
            block = np.stack(by_name[key]).astype(np.float32)
            (te if key[-2:] in ("08", "09") else tr).append(block)
        T = arr.shape[-1]
        np.save(out_tr, np.stack(tr).reshape(72, 8, 2, 64, T))
        np.save(out_te, np.stack(te).reshape(72, 2, 4, 64, T))
        print(f"  {v}: train (72,8,2,64,{T})  test (72,2,4,64,{T})")
        os.remove(src)          # reclaim the float64 original


def main():
    subs = sys.argv[1].split(",") if len(sys.argv) > 1 else None
    for z in sorted(glob.glob(os.path.join(ROOT, "sub*.zip"))):
        sub = os.path.basename(z)[:-4]
        if subs and sub[3:] not in subs:
            continue
        print(f"== {sub}")
        if not os.path.exists(os.path.join(ROOT, sub, "name_label.npy")):
            zipfile.ZipFile(z).extractall(ROOT)
        organise(sub)
        os.remove(z)
        print(f"  removed {os.path.basename(z)}")


if __name__ == "__main__":
    main()
