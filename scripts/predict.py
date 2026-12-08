#!/usr/bin/env python3
"""Score tiles with trained checkpoints: P(tennis court) for each 256 m tile.

Usage, from the repository root:
  MODELS="experiments/final/rj_sp-state_seed*/best_fp16.pt"
  .env/bin/python scripts/predict.py --checkpoint $MODELS --city sp --around -23.5791,-46.6873 --radius 400
  .env/bin/python scripts/predict.py --checkpoint $MODELS --city sp            # every tile on disk
  .env/bin/python scripts/predict.py --checkpoint $MODELS --tiles a.jpg b.jpg  # any 25 cm images

With --around, the tiles that touch the circle are used, and the ones not on disk are
downloaded from the same map service as the training imagery. Several checkpoints are an
ensemble: their probabilities are averaged.

Output, in --out: predictions.csv (the columns of train.py's) and sheet.jpg, the tiles from
the highest to the lowest P(court).
"""
import argparse
import json
import math
import sys
import types
from datetime import datetime
from pathlib import Path

import numpy as np
import polars as pl
import torch

import download_ortofotos as dl
import train

REPO = train.REPO


def tiles_around(key, lat, lon, radius):
    """Grid tiles of the city (its plano_tiles.csv) that touch the circle of radius metres."""
    e, n = dl.latlon_to_utm(lat, lon)
    near = []
    for e0, n0 in dl.load_plan(dl.CITIES[key], key):
        dx = max(e0 - e, 0, e - (e0 + dl.TILE_M))
        dy = max(n0 - n, 0, n - (n0 + dl.TILE_M))
        if math.hypot(dx, dy) <= radius:
            near.append((e0, n0))
    return sorted(near)


def fetch_missing(key, tiles):
    """Downloads the tiles that are not on disk, one at a time, with their world files."""
    city = dl.CITIES[key]
    missing = [t for t in tiles if not (city["out"] / dl.tile_relpath(*t)).exists()]
    print(f"{len(tiles)} tiles, {len(tiles) - len(missing)} on disk, {len(missing)} to download")
    for i, (e, n) in enumerate(missing, 1):
        path = city["out"] / dl.tile_relpath(e, n)
        ctype, data = dl.http_get(dl.tile_url(city, e, n), timeout=120)
        if not ctype.startswith("image/jpeg"):
            raise OSError(f"the map service did not return an image for tile {e},{n} ({ctype})")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.with_suffix(".jgw").write_text(dl.world_file_text(e, n))
        path.write_bytes(data)
        print(f"  downloaded {i}/{len(missing)}: {path.relative_to(REPO)}", flush=True)


def city_paths(key, args):
    """Repository-relative paths of the tiles to score."""
    city = dl.CITIES[key]
    folder = city["out"].relative_to(REPO).as_posix()
    if args.around:
        lat, lon = (float(v) for v in args.around.split(","))
        tiles = tiles_around(key, lat, lon, args.radius)
        if not tiles:
            raise SystemExit(f"no tile of {city['nome']} within {args.radius} m of {args.around}")
        fetch_missing(key, tiles)
    else:
        planned = dl.load_plan(city, key)
        tiles = [t for t in planned if (city["out"] / dl.tile_relpath(*t)).exists()]
        print(f"{len(tiles)} of the {len(planned)} tiles of {city['nome']} are on disk")
        if not tiles:
            raise SystemExit(f"download them first: scripts/download_ortofotos.py download --cidade {key}")
    return [f"{folder}/{dl.tile_relpath(e, n)}" for e, n in tiles]


def osm_labels(key, paths):
    """1 for the tiles that hold the center of an OSM sport=tennis feature (the training rule),
    or None when the city has no courts file."""
    courts = train.CITIES[key]["courts"]
    if not courts.exists():
        return [None] * len(paths)
    cells = set()
    for el in json.loads(courts.read_text(encoding="utf-8"))["elements"]:
        if el.get("tags", {}).get("sport") != "tennis":
            continue
        c = el if "lat" in el else el["center"]
        e, n = dl.latlon_to_utm(c["lat"], c["lon"])
        cells.add((int(e // dl.TILE_M) * dl.TILE_M, int(n // dl.TILE_M) * dl.TILE_M))
    return [int(tuple(int(v) for v in Path(p).stem.split("_")) in cells) for p in paths]


def pick_threshold(checkpoints, ckpts):
    """One checkpoint: its own threshold. An ensemble whose runs kept their predictions.csv:
    the best-F1 threshold of the averaged validation probabilities. Otherwise the median."""
    if len(ckpts) == 1:
        return ckpts[0]["threshold"], "the checkpoint's"
    files = [Path(c).parent / "predictions.csv" for c in checkpoints]
    if all(f.exists() for f in files):
        val = [pl.read_csv(f).filter(pl.col("split") == "val").sort("path") for f in files]
        if val[0].height and all(v["path"].equals(val[0]["path"]) for v in val):
            mean = np.mean([v["prob"].to_numpy() for v in val], axis=0)
            return train.evaluate(val[0]["label"], mean)["threshold"], "best F1 of the ensemble on validation"
    return float(np.median([c["threshold"] for c in ckpts])), "median of the checkpoints'"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", nargs="+", required=True, help="best.pt files; several are averaged")
    ap.add_argument("--city", choices=sorted(dl.CITIES), default="sp")
    ap.add_argument("--around", help="lat,lon: score the tiles around this point")
    ap.add_argument("--radius", type=float, default=300, help="metres around --around")
    ap.add_argument("--tiles", nargs="+", type=Path, help="image files to score, instead of a city")
    ap.add_argument("--out", type=Path, help="output folder (default: runs/predict/<time>)")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--device", default="auto", help="auto, mps, cuda or cpu")
    # argparse takes "-23.57,-46.68" for an option, so join it to --around before parsing
    argv = sys.argv[1:]
    for i in range(len(argv) - 2, -1, -1):
        if argv[i] == "--around":
            argv[i:i + 2] = [f"--around={argv[i + 1]}"]
    args = ap.parse_args(argv)

    if args.tiles:
        paths = [str(p.resolve()) for p in args.tiles]
        labels, city = [None] * len(paths), "files"
    else:
        paths = city_paths(args.city, args)
        labels, city = osm_labels(args.city, paths), args.city

    device = train.pick_device(args.device)
    ckpts = [torch.load(c, map_location="cpu", weights_only=True) for c in args.checkpoint]
    threshold, source = pick_threshold(args.checkpoint, ckpts)
    # create_dataset needs a label column; it plays no part in the scores
    frame = pl.DataFrame({"path": paths, "label": [0] * len(paths)})
    probs = []
    for file, ckpt in zip(args.checkpoint, ckpts):
        model = train.build_model(ckpt["model"], pretrained=False)
        model.load_state_dict(ckpt["state_dict"])  # fp16 weights are cast back to float32
        loader_args = types.SimpleNamespace(model=ckpt["model"], img_size=ckpt["img_size"],
                                            batch_size=args.batch_size, workers=args.workers)
        if args.tiles:  # absolute paths: make_dataset would prefix the repository folder
            loader = train.create_dataloader(
                train.create_dataset(frame, transform=train.TileTransform(ckpt["img_size"], augment=False,
                                                                    unit=train.unit_input(ckpt["model"]))),
                batch_size=args.batch_size, num_workers=args.workers)
        else:
            loader = train.make_eval_loader(frame, loader_args)
        print(f"scoring with {file} ({ckpt['model']}, {ckpt['img_size']} px) on {device}")
        probs.append(train.predict(model.to(device), loader, device, "scoring"))
    prob = np.mean(probs, axis=0)

    out = args.out or REPO / "runs" / "predict" / f"{datetime.now():%Y%m%d-%H%M%S}"
    out.mkdir(parents=True, exist_ok=True)
    scored = pl.DataFrame({"path": paths, "city": city, "split": "test",
                           "label_osm": pl.Series(labels, dtype=pl.Int8),
                           "label": pl.Series(labels, dtype=pl.Int8), "prob": prob})
    scored.write_csv(out / "predictions.csv")
    ranked = scored.sort("prob", descending=True)
    train.contact_sheet(ranked, out / "sheet.jpg", cols=4, size=320, limit=48)

    print(f"\nthreshold {threshold:.3f} ({source})")
    print("   n  P(court)  court?  OSM court  tile")
    for i, row in enumerate(ranked.head(15).iter_rows(named=True), 1):
        osm = "-" if row["label_osm"] is None else ("yes" if row["label_osm"] else "no")
        print(f"{i:>4}  {row['prob']:8.3f}  {'yes' if row['prob'] >= threshold else 'no':>6}  {osm:>9}  {row['path']}")
    n_yes = int((prob >= threshold).sum())
    print(f"\n{n_yes} of {len(paths)} tiles above the threshold | {out / 'predictions.csv'} | {out / 'sheet.jpg'}")


if __name__ == "__main__":
    main()
