#!/usr/bin/env python3
"""Train the tile classifier: does a tile contain a tennis court or not?

Each tile is 256 m wide (1024 px at 0.25 m/px) and gets label 1 when the center of some
OSM tennis court falls inside it (preprocessing_data.get_image_labels). Training deals
with two problems of these labels.

1. Class imbalance. Only ~1 % of the tiles are positive, so a model that always answers 0
   is 99 % accurate. Accuracy is therefore not used: evaluation reports precision, recall,
   F1 and AP (area under the precision-recall curve), and the best checkpoint is the one
   with the highest validation AP. Three ways to balance the classes (--balance):
     sampler    WeightedRandomSampler: about --pos-frac of every batch is positive (default).
     weight     uniform sampling and weight n_neg/n_pos on the positives in the loss. This is
                pos_weight, in its form for the 2-output models of models.py.
     subsample  every positive plus --neg-per-pos negatives per positive, drawn again at
                every epoch.

2. OSM is incomplete. A tile labelled 0 may contain a court that nobody mapped.
     - After --warmup-epochs epochs, a negative for which the model gives P(court) above
       --ignore-neg-above is left out of that batch's loss: it is probably a court that is
       missing from OSM. The log shows how many negatives were ignored in each epoch.
     - At the end, the negatives with the highest P(court) and the positives with the lowest
       P(court) go to review.csv and to two contact sheets. Fill the reviewed_label column
       with 1 or 0 by looking at the image, then train again with --review <review.csv>: the
       reviewed label replaces the OSM label, both in training and in evaluation.
     - Until the labels are reviewed, the precision measured against OSM is a lower bound:
       some of the "false positives" are real courts.

The train/validation/test split is spatial, by blocks of --block-m metres, so that
neighbouring tiles (the same club, the same condominium) do not end up on different
sides, and stratified, so that each side also gets its share of the courts (--split).
With --test-city, a whole city becomes the test set, and with --val-cities, whole cities
become the validation set. Tiles of other cities closer than --buffer-m to the test city
(or to a validation city) are left out, because neighbouring municipalities share the
tiles along their border.

Usage, from the repository root:
  .env/bin/python scripts/train.py --model resnet18
  .env/bin/python scripts/train.py --test-city rj                      # train on SP, test on Rio
  .env/bin/python scripts/train.py --cities rj vinhedo valinhos rio_preto campinas \\
      --val-cities sorocaba jundiai --test-city sp                     # São Paulo is never seen
  .env/bin/python scripts/train.py --review runs/<run>/review.csv      # retrain with reviewed labels
  .env/bin/python scripts/train.py --limit-tiles 200 --epochs 1        # quick smoke test
"""
import argparse
import csv
import json
import math
import os
import platform
import random
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import polars as pl
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw
from torch.utils.data import RandomSampler, Sampler, WeightedRandomSampler
from tqdm import tqdm

import download_ortofotos
import models as model_zoo
from preprocessing_data import create_dataloader, create_dataset, load_labels

REPO = Path(__file__).resolve().parent.parent
DATA = REPO / "data"
CITIES = {
    "sp": {"courts": DATA / "sp_tennis_courts.json",
           "index": DATA / "ortofotos_2023_2024" / "indice_tiles.csv"},
    "rj": {"courts": DATA / "rio_tennis_courts.json",
           "index": DATA / "rio_ortofotos_2024" / "indice_tiles.csv"},
}
# The other cities of the SP state orthophoto: the same imagery as the city of São Paulo
CITIES.update({key: {"courts": DATA / f"{key}_tennis_courts.json",
                     "index": download_ortofotos.CITIES[key]["out"] / "indice_tiles.csv"}
               for key in download_ortofotos.SP_STATE})
TILE_M = download_ortofotos.TILE_M  # every city is on the same grid of 256 m tiles (EPSG:31983)
MODELS = ([f"resnet{s}" for s in ("18", "34", "50", "101", "152")]
          + [f"vgg{s}{bn}" for s in ("11", "13", "16", "19") for bn in ("", "_bn")]
          + ["mobilenet_v2", "mobilenet_v3_small", "mobilenet_v3_large", "convnext_tiny", "satlas_swinb_aerial"])
SPLITS = ("train", "val", "test")
IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
MPS_SELF_TEST = ("import torch; lin = torch.nn.Linear(8, 2).to('mps'); "
                 "lin(torch.randn(4, 8, device='mps')).sum().backward(); torch.mps.synchronize()")


# --------------------------------------------------------------------------
# tiles, labels and split
# --------------------------------------------------------------------------
def load_tiles(cities, review_files):
    """One tile per row: path (relative to the repository), city, e_min, n_min, lon, lat,
    label_osm (the label from OSM) and label (the OSM one, or the reviewed one if any)."""
    frames = []
    repo_prefix = REPO.as_posix() + "/"
    for city in cities:
        cfg = CITIES[city]
        df = load_labels(cfg["courts"], cfg["index"])
        # load_labels gives absolute paths. The repository-relative path is the key of
        # split.csv, predictions.csv and review.csv, so those files work on any machine.
        frames.append(df.select(
            pl.col("path").str.strip_prefix(repo_prefix),
            pl.lit(city).alias("city"),
            "e_min", "n_min",
            ((pl.col("lon_min") + pl.col("lon_max")) / 2).alias("lon"),
            ((pl.col("lat_min") + pl.col("lat_max")) / 2).alias("lat"),
            pl.col("label").cast(pl.Int8).alias("label_osm"),
        ))
    tiles = pl.concat(frames).with_columns(pl.col("label_osm").alias("label"))

    for f in review_files:
        reviewed = (pl.read_csv(f, infer_schema_length=0)
                    .with_columns(pl.col("reviewed_label").str.strip_chars())
                    .filter(pl.col("reviewed_label").is_in(["0", "1"]))
                    .unique(subset="path", keep="last")
                    .select("path", pl.col("reviewed_label").cast(pl.Int8)))
        tiles = (tiles.join(reviewed, on="path", how="left")
                 .with_columns(pl.coalesce("reviewed_label", "label").alias("label"))
                 .drop("reviewed_label"))
        print(f"review {f}: {reviewed.height} labels applied")
    return tiles.sort("path")


def assign_splits(tiles, block_m, test_city, seed, method="stratified", val_cities=(), buffer_m=2048):
    """Train / val / test split, in the split column ("excluded" for the tiles left out).

    test: with test_city, that whole city. Every other tile closer than buffer_m to it is
    excluded, so that no court, club or condominium of the test set is seen in training or
    validation (neighbouring municipalities share the tiles along their border).
    val: with val_cities, those whole cities, and the training tiles closer than buffer_m to
    them are excluded as well. Without val_cities, val (and test, without test_city) are
    spatial blocks of the other cities, drawn by block_split.

    Neighbouring cities can bring the same tile twice. Only one copy is kept: the one of the
    first city in the order test city, val cities, other cities."""
    val_cities = list(val_cities)
    order = ([test_city] if test_city else []) + val_cities + sorted(set(tiles["city"]) - {test_city, *val_cities})
    n = tiles.height
    tiles = (tiles.with_columns(pl.col("city").replace_strict({c: i for i, c in enumerate(order)}).alias("_rank"))
             .sort("_rank", "path").unique(subset=["e_min", "n_min"], keep="first", maintain_order=True)
             .drop("_rank"))
    if tiles.height < n:
        print(f"{n - tiles.height} tiles were in two neighbouring cities; one copy of each was kept")

    is_test = pl.col("city") == test_city if test_city else pl.lit(False)
    tiles = tiles.with_columns(
        pl.when(is_test).then(pl.lit("test"))
        .when(pl.col("city").is_in(val_cities)).then(pl.lit("val"))
        .otherwise(pl.lit(None, dtype=pl.String)).alias("split"))
    if test_city and buffer_m:
        tiles = exclude_near(tiles, "test", buffer_m)
    if val_cities:
        tiles = tiles.with_columns(pl.col("split").fill_null("train"))
        if buffer_m:
            tiles = exclude_near(tiles, "val", buffer_m, protect=["test"])
    else:
        tiles = block_split(tiles, block_m, test_city, seed, method)
    return tiles.sort("path")


def exclude_near(tiles, ref, dist_m, protect=()):
    """Marks as "excluded" the tiles closer than dist_m to some tile of split ref (the gap
    between the tile edges, along each axis), except those of split ref or of a split in
    protect."""
    k = math.ceil(dist_m / TILE_M)  # tiles k cells apart are (k - 1) * TILE_M < dist_m apart
    cells = tiles.filter(pl.col("split") == ref).select(
        (pl.col("e_min") // TILE_M).alias("_i"), (pl.col("n_min") // TILE_M).alias("_j"))
    shifts = pl.DataFrame({"_d": list(range(-k, k + 1))})
    for axis in ("_i", "_j"):  # grow the set of cells by k cells along each axis
        cells = cells.join(shifts, how="cross").with_columns(pl.col(axis) + pl.col("_d")).drop("_d").unique()
    keep = pl.col("split").is_in([ref, *protect]).fill_null(False)
    return (tiles.with_columns((pl.col("e_min") // TILE_M).alias("_i"), (pl.col("n_min") // TILE_M).alias("_j"))
            .join(cells.with_columns(pl.lit(True).alias("_near")), on=["_i", "_j"], how="left")
            .with_columns(pl.when(pl.col("_near").fill_null(False) & ~keep).then(pl.lit("excluded"))
                          .otherwise(pl.col("split")).alias("split"))
            .drop("_i", "_j", "_near"))


def block_split(tiles, block_m, test_city, seed, method):
    """Spatial split of the tiles that have no split yet: every block_m x block_m block goes
    entirely to one side, so neighbouring tiles (the same club, the same condominium) never end
    up on different sides. A block on the border of two cities goes with the city that has
    most of its tiles.

    method="stratified" (default): in each city, blocks are taken in random order and each one
    goes to the side that is furthest below its share: its share of courts for blocks with
    courts, its share of tiles for the others. Courts cluster in a few blocks, so a plain draw
    of blocks can leave a side with almost no courts (8 of Rio's 211 in val with --test-city sp
    and seed 0). The OSM label is used, not the reviewed one, so reviews do not move the split.
    method="random": each block is drawn independently (the split of the first runs)."""
    shares = {"train": 0.85, "val": 0.15} if test_city else {"train": 0.70, "val": 0.15, "test": 0.15}
    todo = tiles.filter(pl.col("split").is_null()).with_columns(
        (pl.col("e_min") // block_m).alias("bx"), (pl.col("n_min") // block_m).alias("by"))
    blocks = (todo.group_by("bx", "by")
              .agg(pl.col("city").mode().sort().first(), pl.len().alias("n_tiles"),
                   pl.col("label_osm").sum().alias("n_pos"))
              .sort("city", "bx", "by"))
    sides = []
    for city in blocks["city"].unique().sort():
        rows = blocks.filter(pl.col("city") == city).rows(named=True)
        if method == "random":
            for r in rows:
                u = random.Random(f"{seed}:{city}:{r['bx']}:{r['by']}").random()
                if test_city:
                    side = "val" if u < 0.15 else "train"
                else:
                    side = "train" if u < 0.70 else ("val" if u < 0.85 else "test")
                sides.append((r["bx"], r["by"], side))
            continue
        random.Random(f"{seed}:{city}").shuffle(rows)
        rows.sort(key=lambda r: r["n_pos"] == 0)  # blocks with courts first; the sort keeps the shuffled order
        total = {"n_pos": sum(r["n_pos"] for r in rows), "n_tiles": sum(r["n_tiles"] for r in rows)}
        got = {s: {"n_pos": 0, "n_tiles": 0} for s in shares}
        for r in rows:
            key = "n_pos" if r["n_pos"] else "n_tiles"
            side = max(shares, key=lambda s: shares[s] * total[key] - got[s][key])
            got[side]["n_pos"] += r["n_pos"]
            got[side]["n_tiles"] += r["n_tiles"]
            sides.append((r["bx"], r["by"], side))
    sides = pl.DataFrame(sides, schema={"bx": todo["bx"].dtype, "by": todo["by"].dtype, "_side": pl.String},
                         orient="row")
    todo = (todo.join(sides, on=["bx", "by"], how="left")
            .with_columns(pl.col("_side").alias("split")).drop("bx", "by", "_side"))
    return pl.concat([tiles.filter(pl.col("split").is_not_null()), todo])


def limit_tiles(tiles, n, seed):
    """For quick tests: at most n tiles per split, at most 1/5 of them positive."""
    parts = []
    for s in SPLITS:
        d = tiles.filter(pl.col("split") == s)
        pos, neg = d.filter(pl.col("label") == 1), d.filter(pl.col("label") == 0)
        k = min(pos.height, n // 5)
        parts += [pos.sample(k, seed=seed), neg.sample(min(neg.height, n - k), seed=seed)]
    return pl.concat(parts)


# --------------------------------------------------------------------------
# dataset and sampling
# --------------------------------------------------------------------------
class TileTransform:
    """Transform given to SatImgset: resizing, augmentation (training only) and ImageNet
    normalization (unit=True: none, RGB stays in [0, 1], as the SatlasPretrain models expect).
    It is a module-level class, not a lambda, because DataLoader workers on macOS start with
    spawn and receive the dataset, transform included, through pickle."""

    def __init__(self, img_size, augment, unit=False):
        self.img_size, self.augment, self.unit = img_size, augment, unit

    def __call__(self, x):
        if x.shape[-1] != self.img_size:
            x = F.interpolate(x[None], size=(self.img_size, self.img_size), mode="bilinear",
                              align_corners=False, antialias=True)[0]
        if self.augment:
            # Seen from above, a court rotated by 90 degrees or mirrored is still a court
            x = torch.rot90(x, int(torch.randint(4, ())), dims=(1, 2))
            if torch.rand(()) < 0.5:
                x = x.flip(2)
            # Brightness and contrast change between flight blocks and between the two cities
            brightness, contrast = 1 + (torch.rand(2) - 0.5) * 0.3
            mean = x.mean()
            x = ((x - mean) * contrast + mean * brightness).clamp(0, 1)
        return x if self.unit else (x - IMAGENET_MEAN) / IMAGENET_STD


def unit_input(model_name):
    """Models that take RGB in [0, 1] instead of ImageNet-normalized input."""
    return model_name.startswith("satlas")


def make_dataset(df, img_size, augment, unit=False):
    """create_dataset over the absolute paths of the tiles in df."""
    df = df.with_columns(pl.concat_str([pl.lit(REPO.as_posix()), pl.col("path")], separator="/").alias("path"))
    return create_dataset(df, transform=TileTransform(img_size, augment, unit))


class NegativeSubsampler(Sampler):
    """Every positive plus neg_per_pos negatives per positive, drawn again at every epoch."""

    def __init__(self, labels, neg_per_pos, seed):
        labels = torch.as_tensor(labels)
        self.pos = torch.nonzero(labels == 1).flatten()
        self.neg = torch.nonzero(labels == 0).flatten()
        self.n_neg = min(len(self.neg), int(neg_per_pos * len(self.pos)))
        self.generator = torch.Generator().manual_seed(seed)

    def __len__(self):
        return len(self.pos) + self.n_neg

    def __iter__(self):
        neg = self.neg[torch.randperm(len(self.neg), generator=self.generator)[:self.n_neg]]
        idx = torch.cat([self.pos, neg])
        return iter(idx[torch.randperm(len(idx), generator=self.generator)].tolist())


def _worker_init(_):
    torch.set_num_threads(1)  # each worker decodes one tile at a time; avoids thread contention


def make_train_loader(df, args):
    labels = df["label"].to_numpy()
    n_pos = int(labels.sum())
    n_neg = len(labels) - n_pos
    ds = make_dataset(df, args.img_size, augment=True, unit=unit_input(args.model))
    g = torch.Generator().manual_seed(args.seed)
    if args.balance == "sampler":
        w = np.where(labels == 1, args.pos_frac / n_pos, (1 - args.pos_frac) / n_neg)
        sampler = WeightedRandomSampler(torch.as_tensor(w), args.samples_per_epoch,
                                        replacement=True, generator=g)
    elif args.balance == "subsample":
        sampler = NegativeSubsampler(labels, args.neg_per_pos, args.seed)
    else:
        sampler = RandomSampler(ds, num_samples=min(args.samples_per_epoch, len(ds)), generator=g)
    return create_dataloader(ds, batch_size=args.batch_size, sampler=sampler, drop_last=True,
                             num_workers=args.workers, persistent_workers=args.workers > 0,
                             worker_init_fn=_worker_init,
                             generator=torch.Generator().manual_seed(args.seed + 1))


def make_eval_loader(df, args):
    return create_dataloader(make_dataset(df, args.img_size, augment=False, unit=unit_input(args.model)),
                             batch_size=args.batch_size * 2, num_workers=args.workers,
                             worker_init_fn=_worker_init)


# --------------------------------------------------------------------------
# model, device, loss and metrics
# --------------------------------------------------------------------------
def build_model(name, pretrained=True):
    if name.startswith("resnet"):
        return model_zoo.resnet(name[len("resnet"):], pretrained=pretrained)
    if name.startswith("vgg"):
        size, _, bn = name[len("vgg"):].partition("_")
        return model_zoo.vgg(size, batch_norm=bn == "bn", pretrained=pretrained)
    if name == "convnext_tiny":
        return model_zoo.convnext_tiny(pretrained=pretrained)
    if name == "satlas_swinb_aerial":
        return model_zoo.satlas_swinb_aerial(pretrained=pretrained)
    return model_zoo.mobilenet(name[len("mobilenet_"):], pretrained=pretrained)


def use_certifi():
    """The python.org Python on macOS ships without root certificates, so downloading the
    torchvision pretrained weights fails with CERTIFICATE_VERIFY_FAILED. certifi fixes it."""
    try:
        import certifi
    except ImportError:
        return
    os.environ.setdefault("SSL_CERT_FILE", certifi.where())


def mps_works():
    """Some torch/macOS combinations (torch 2.15 on macOS 14, for one) kill the process with
    an uncaught Objective-C exception on the first matrix multiplication on MPS. Python
    cannot catch that, so the check runs in a child process."""
    if not torch.backends.mps.is_available():
        return False
    try:
        result = subprocess.run([sys.executable, "-c", MPS_SELF_TEST], capture_output=True, timeout=300)
    except subprocess.TimeoutExpired:
        return False
    return result.returncode == 0


def pick_device(name):
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if mps_works():
        return torch.device("mps")
    if torch.backends.mps.is_available():
        print(f"warning: matrix multiplication crashes on MPS with torch {torch.__version__} "
              f"on macOS {platform.mac_ver()[0]}; training on the CPU, which is much slower")
    return torch.device("cpu")


def batch_loss(logits, y, pos_weight, ignore_above):
    """Per-sample cross-entropy. Positives weigh pos_weight. If ignore_above is not None,
    negatives with P(court) > ignore_above are left out (probably courts missing from OSM)."""
    loss = F.cross_entropy(logits, y, reduction="none")
    weight = torch.ones_like(loss)
    weight[y == 1] = pos_weight
    ignored = 0
    if ignore_above is not None:
        suspect = (y == 0) & (logits.detach().softmax(1)[:, 1] > ignore_above)
        weight[suspect] = 0
        ignored = int(suspect.sum())
    return (loss * weight).sum() / weight.sum().clamp_min(1e-8), ignored


@torch.no_grad()
def predict(model, loader, device, desc):
    """P(court) for every tile, in loader order."""
    model.eval()
    probs = [model(x.to(device)).softmax(1)[:, 1].cpu() for x, _ in tqdm(loader, desc=desc, leave=False)]
    return torch.cat(probs).numpy().astype(np.float64)


def evaluate(y, p, threshold=None):
    """AP, plus precision, recall and F1 at the given threshold or, without one, at the
    threshold that maximizes F1."""
    y = np.asarray(y, dtype=np.int64)
    p = np.asarray(p, dtype=np.float64)
    n_pos = int(y.sum())
    order = np.argsort(-p, kind="stable")
    hits = y[order]
    tp = np.cumsum(hits)
    fp = np.cumsum(1 - hits)
    ap = float((tp / (tp + fp))[hits == 1].sum() / n_pos) if n_pos else float("nan")
    if threshold is None:
        f1_at_cut = 2 * tp / np.maximum(2 * tp + fp + (n_pos - tp), 1)
        threshold = float(p[order][int(np.argmax(f1_at_cut))])
    pred = p >= threshold
    TP = int((pred & (y == 1)).sum())
    FP = int((pred & (y == 0)).sum())
    FN = n_pos - TP
    precision = TP / (TP + FP) if TP + FP else 0.0
    recall = TP / n_pos if n_pos else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"ap": ap, "threshold": threshold, "precision": precision, "recall": recall, "f1": f1,
            "tp": TP, "fp": FP, "fn": FN, "tn": len(y) - TP - FP - FN,
            "positives": n_pos, "tiles": len(y)}


# --------------------------------------------------------------------------
# label review
# --------------------------------------------------------------------------
def contact_sheet(df, dest, cols=8, size=256, limit=48):
    """Grid with the first tiles of df; the number under each one is the n column of the CSV."""
    df = df.head(limit)
    if df.height == 0:
        return
    sheet = Image.new("RGB", (cols * size, math.ceil(df.height / cols) * (size + 16)), "white")
    draw = ImageDraw.Draw(sheet)
    for i, (path, prob) in enumerate(df.select("path", "prob").iter_rows()):
        with Image.open(REPO / path) as im:
            im.draft("RGB", (size, size))
            tile = im.convert("RGB").resize((size, size))
        x, y = (i % cols) * size, (i // cols) * (size + 16)
        sheet.paste(tile, (x, y))
        draw.text((x + 4, y + size + 2), f"{i + 1}   p={prob:.2f}", fill="black")
    sheet.save(dest, quality=88)


def write_review(run_dir, scored, top):
    """review.csv and contact sheets with the tiles whose labels most deserve a look."""
    neg = (scored.filter(pl.col("label") == 0).sort("prob", descending=True).head(top)
           .with_columns(pl.lit("suspect_negative").alias("kind")))
    pos = (scored.filter(pl.col("label") == 1).sort("prob").head(top)
           .with_columns(pl.lit("missed_positive").alias("kind")))
    pl.concat([d.with_row_index("n", offset=1) for d in (neg, pos)]).select(
        "kind", "n", "path", "city", "split", pl.col("prob").round(4), "lon", "lat",
        "label_osm", "label", pl.lit(None, dtype=pl.String).alias("reviewed_label"),
    ).write_csv(run_dir / "review.csv")
    contact_sheet(neg, run_dir / "review_suspect_negatives.jpg")
    contact_sheet(pos, run_dir / "review_missed_positives.jpg")


# --------------------------------------------------------------------------
# training
# --------------------------------------------------------------------------
def main(args):
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    use_certifi()
    device = pick_device(args.device)
    val_cities = list(dict.fromkeys(args.val_cities))
    cities = list(dict.fromkeys(args.cities + val_cities + ([args.test_city] if args.test_city else [])))
    if val_cities and not args.test_city:
        raise SystemExit("--val-cities needs a --test-city")
    if args.test_city in val_cities:
        raise SystemExit("the --test-city cannot also be in --val-cities")
    if len(set(cities) - set(val_cities) - {args.test_city}) == 0:
        raise SystemExit("--cities needs a city that is neither the --test-city nor in --val-cities, to train on")

    split_seed = args.seed if args.split_seed is None else args.split_seed
    tiles = assign_splits(load_tiles(cities, args.review), args.block_m, args.test_city, split_seed, args.split,
                          val_cities, args.buffer_m)
    counts = {(c, s): (n, p) for c, s, n, p in
              tiles.group_by("city", "split").agg(pl.len(), pl.col("label").sum()).iter_rows()}
    for c in cities:  # tiles (with a court) of each city on each side
        print(f"{c:>17}: " + " | ".join(f"{s} {counts[c, s][0]} ({counts[c, s][1]})"
                                         for s in (*SPLITS, "excluded") if (c, s) in counts))
    if args.limit_tiles:
        tiles = limit_tiles(tiles, args.limit_tiles, args.seed)
    sets = {s: tiles.filter(pl.col("split") == s) for s in SPLITS}
    for s, d in sets.items():
        n_pos = int(d["label"].sum())
        print(f"{s:>5}: {d.height:6d} tiles, {n_pos:4d} with a court ({100 * n_pos / max(d.height, 1):.1f} %)")
    y_val = sets["val"]["label"].to_numpy()
    print(f"baseline: always answering 0 is {100 * (1 - y_val.mean()):.1f} % accurate on validation, "
          f"with recall 0 | device: {device}")

    run_dir = Path(args.out) / f"{datetime.now():%Y%m%d-%H%M%S}_{args.model}"
    run_dir.mkdir(parents=True)
    (run_dir / "config.json").write_text(json.dumps({**vars(args), "device": str(device)}, indent=2))
    tiles.write_csv(run_dir / "split.csv")

    y_train = sets["train"]["label"].to_numpy()
    n_pos, n_neg = int(y_train.sum()), int(len(y_train) - y_train.sum())
    pos_weight = (args.pos_weight or n_neg / n_pos) if args.balance == "weight" else 1.0
    train_loader = make_train_loader(sets["train"], args)
    val_loader = make_eval_loader(sets["val"], args)

    model = build_model(args.model).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    best, stale, writer = -1.0, 0, None
    with open(run_dir / "history.csv", "w", newline="") as history:
        for epoch in range(1, args.epochs + 1):
            t0 = time.time()
            model.train()
            ignore_above = args.ignore_neg_above if epoch > args.warmup_epochs else None
            total, seen, ignored, negatives = 0.0, 0, 0, 0
            for x, y in tqdm(train_loader, desc=f"epoch {epoch}/{args.epochs}", leave=False):
                negatives += int((y == 0).sum())
                x, y = x.to(device), y.to(device)
                loss, n_ignored = batch_loss(model(x), y, pos_weight, ignore_above)
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                total += loss.item() * len(y)
                seen += len(y)
                ignored += n_ignored
            scheduler.step()

            m = evaluate(y_val, predict(model, val_loader, device, "validation"))
            row = {"epoch": epoch, "loss": total / seen, "neg_ignored": ignored, "neg_seen": negatives,
                   **{f"val_{k}": v for k, v in m.items()}, "seconds": round(time.time() - t0, 1)}
            if writer is None:
                writer = csv.DictWriter(history, fieldnames=list(row))
                writer.writeheader()
            writer.writerow(row)
            history.flush()
            print(f"epoch {epoch:2d} | loss {row['loss']:.4f} | val AP {m['ap']:.3f} | "
                  f"P {m['precision']:.2f} R {m['recall']:.2f} F1 {m['f1']:.2f} "
                  f"(threshold {m['threshold']:.2f}) | ignored negatives {ignored}/{negatives} | "
                  f"{row['seconds']:.0f} s")

            score = 0.0 if math.isnan(m["ap"]) else m["ap"]
            if score > best:
                best, stale = score, 0
                torch.save({"model": args.model, "img_size": args.img_size, "epoch": epoch,
                            "state_dict": model.state_dict(), "val": m}, run_dir / "best.pt")
            else:
                stale += 1
                if stale >= args.patience:
                    print(f"validation AP has not improved for {args.patience} epochs; stopping")
                    break

    # Final evaluation with the best checkpoint: threshold picked on validation, applied to test
    ckpt = torch.load(run_dir / "best.pt", map_location=device)
    model.load_state_dict(ckpt["state_dict"])
    p_val = predict(model, val_loader, device, "validation")
    m_val = evaluate(y_val, p_val)
    y_test = sets["test"]["label"].to_numpy()
    p_test = predict(model, make_eval_loader(sets["test"], args), device, "test")
    m_test = evaluate(y_test, p_test, m_val["threshold"])
    ckpt["threshold"] = m_val["threshold"]
    torch.save(ckpt, run_dir / "best.pt")
    (run_dir / "metrics.json").write_text(
        json.dumps({"best_epoch": ckpt["epoch"], "val": m_val, "test": m_test}, indent=2))

    print(f"\nbest epoch: {ckpt['epoch']} | threshold picked on validation: {m_val['threshold']:.3f}")
    print(f"test: AP {m_test['ap']:.3f} | precision {m_test['precision']:.3f} | "
          f"recall {m_test['recall']:.3f} | F1 {m_test['f1']:.3f} "
          f"(TP {m_test['tp']}, FP {m_test['fp']}, FN {m_test['fn']})")
    print("precision is measured against OSM, so it is a lower bound: "
          "check the false positives in review_suspect_negatives.jpg")

    scored = [sets["val"].with_columns(pl.Series("prob", p_val)),
              sets["test"].with_columns(pl.Series("prob", p_test))]
    if args.review_train:
        p_train = predict(model, make_eval_loader(sets["train"], args), device, "train")
        scored.append(sets["train"].with_columns(pl.Series("prob", p_train)))
    scored = pl.concat(scored)
    # One row per tile with its P(court), for PR curves and bootstrap intervals in the notebook
    scored.select("path", "city", "split", "label_osm", "label", "prob").write_csv(run_dir / "predictions.csv")
    write_review(run_dir, scored, args.review_top)
    print(f"results in {run_dir}")


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="resnet18", choices=MODELS)
    ap.add_argument("--cities", nargs="+", default=["sp", "rj"], choices=list(CITIES))
    ap.add_argument("--test-city", choices=list(CITIES), help="use a whole city as the test set")
    ap.add_argument("--val-cities", nargs="+", default=[], choices=list(CITIES),
                    help="use these whole cities as the validation set, instead of blocks of the training cities")
    ap.add_argument("--buffer-m", type=int, default=2048,
                    help="tiles closer than this to the test city, and training tiles closer than this to the "
                         "--val-cities, are left out (0 turns it off)")
    ap.add_argument("--block-m", type=int, default=2048, help="side of the spatial split blocks, in metres")
    ap.add_argument("--split", choices=["stratified", "random"], default="stratified",
                    help="stratified: each side gets its share of courts too; random: the split of the first runs")
    ap.add_argument("--img-size", type=int, default=512, help="model input size in pixels (tiles are 1024 px)")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--patience", type=int, default=4, help="epochs without AP improvement before stopping")
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--balance", choices=["sampler", "weight", "subsample"], default="sampler")
    ap.add_argument("--pos-frac", type=float, default=0.25, help="sampler: fraction of positives in each batch")
    ap.add_argument("--samples-per-epoch", type=int, default=4000, help="sampler and weight: tiles drawn per epoch")
    ap.add_argument("--neg-per-pos", type=float, default=10, help="subsample: negatives per positive in each epoch")
    ap.add_argument("--pos-weight", type=float, help="weight: loss weight of the positives (default: n_neg/n_pos)")
    ap.add_argument("--ignore-neg-above", type=float, default=0.9,
                    help="P(court) above which a negative is left out of the loss; 1 turns it off")
    ap.add_argument("--warmup-epochs", type=int, default=2, help="epochs before negatives start being ignored")
    ap.add_argument("--review", nargs="*", default=[], help="review.csv files with the reviewed_label column filled in")
    ap.add_argument("--review-top", type=int, default=100, help="how many tiles of each kind go to the review")
    ap.add_argument("--review-train", action="store_true", help="also look for suspects in the training set (slower)")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--device", default="auto", help="auto, mps, cuda or cpu")
    ap.add_argument("--seed", type=int, default=0, help="seed of the training (and of the split, unless --split-seed)")
    ap.add_argument("--split-seed", type=int,
                    help="seed of the spatial split (default: --seed); fix it to compare training seeds on the same test set")
    ap.add_argument("--limit-tiles", type=int, default=0, help="use at most N tiles per split (quick test)")
    ap.add_argument("--out", default=str(REPO / "runs"), help="folder where each run creates its subfolder")
    return ap.parse_args()


if __name__ == "__main__":
    main(parse_args())
