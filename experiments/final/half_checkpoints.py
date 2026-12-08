"""Check that storing the final checkpoints in float16 or bfloat16 leaves their predictions
unchanged, then write the float16 copies next to the originals (best_fp16.pt).

Run on the VM from the repo root: CUDA_VISIBLE_DEVICES=1 .venv/bin/python runs/final/half_checkpoints.py
"""
import sys
import types
from pathlib import Path

import numpy as np
import polars as pl
import torch

sys.path.insert(0, "scripts")
import train  # noqa: E402


def cast(state, dtype):
    return {k: (v.to(dtype) if v.is_floating_point() else v) for k, v in state.items()}


device = torch.device("cuda")
for path in sorted(Path("runs/final").glob("rj_*_seed*/*/best.pt")):
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    pred = pl.read_csv(path.parent / "predictions.csv").filter(pl.col("split") == "test")
    tiles = pl.concat([pred.sort("prob", descending=True).head(64), pred.sample(64, seed=0)])
    loader = train.make_eval_loader(tiles, types.SimpleNamespace(img_size=ckpt["img_size"], batch_size=16, workers=4))
    model = train.build_model(ckpt["model"]).to(device)
    probs = {}
    for name, dtype in (("fp32", None), ("fp16", torch.float16), ("bf16", torch.bfloat16)):
        model.load_state_dict(ckpt["state_dict"] if dtype is None else cast(ckpt["state_dict"], dtype))
        probs[name] = train.predict(model, loader, device, name)
    ref = tiles["prob"].to_numpy()
    print(f"{path.parent.parent.name}: max |fp32 - predictions.csv| {np.abs(probs['fp32'] - ref).max():.2e}, "
          f"max |fp16 - fp32| {np.abs(probs['fp16'] - probs['fp32']).max():.2e}, "
          f"max |bf16 - fp32| {np.abs(probs['bf16'] - probs['fp32']).max():.2e}", flush=True)
    torch.save(dict(ckpt, state_dict=cast(ckpt["state_dict"], torch.float16)), path.parent / "best_fp16.pt")
