#!/usr/bin/env python3
"""The review as ground truth: how good is each model on São Paulo, measured against the courts a
person marked instead of OpenStreetMap.

A reviewed tile is positive when a court was marked with its center in the tile (marks of the
same court in two tiles merged, review_courts.clean_marks; a court just outside the city limit
still counts here, as it is a court in the tile). OSM misses many courts, so precision against
OSM is a lower bound; against the review it is not.

The reviewed tiles are a stratified random sample of the city, not the whole city: the census
(every tile with an OSM court and the 1,000 highest ranked) and random tiles of three bands of
lower rank. Each reviewed tile stands for N_h / n_h tiles of its stratum, so every metric is
computed with those weights and estimates the value on all 24,071 tiles. The intervals are a
stratified bootstrap of the reviewed tiles of the bands (the census is known exactly).

Usage, from the repository root (each model is name=predictions files; several files are an
ensemble, their probabilities averaged):
  .env/bin/python scripts/review_labels.py evaluate \\
      "final=experiments/final/rj_sp-state_seed*/predictions.csv" \\
      "rio_only=experiments/final/rj_only_seed*/predictions.csv"
"""
import argparse
import glob
import json

import numpy as np
import polars as pl

import review_courts as rc
import train


def review_truth(d):
    """One row per reviewed tile of the plan: path, stratum, weight N_h / n_h and label (0/1)."""
    plan, _ = rc.load_plan(d)
    notes, _ = rc.clean_marks({p: r for p, r in rc.load_annotations(d).items() if r["status"] == "ok"},
                              city_limit=False)
    rows = plan.filter(pl.col("path").is_in(list(notes))).select("path", "stratum").with_columns(
        pl.col("path").replace_strict({p: int(len(r["courts"]) > 0) for p, r in notes.items()},
                                      return_dtype=pl.Int8).alias("label"))
    sizes = plan.group_by("stratum").agg(pl.len().alias("big_n"))
    reviewed = rows.group_by("stratum").agg(pl.len().alias("small_n"))
    return (rows.join(sizes, on="stratum").join(reviewed, on="stratum")
            .with_columns((pl.col("big_n") / pl.col("small_n")).alias("weight")).drop("big_n", "small_n"))


def weighted_ap(y, p, w):
    """Average precision with each tile counting w times."""
    order = np.argsort(-p, kind="stable")
    y, w = y[order], w[order]
    tp, fp = np.cumsum(w * y), np.cumsum(w * (1 - y))
    total = tp[-1]
    return float(np.sum((w * y / total) * (tp / (tp + fp)))) if total > 0 else float("nan")


def at_threshold(y, p, w, t):
    hit = p >= t
    tp, pred, pos = (w * y * hit).sum(), (w * hit).sum(), (w * y).sum()
    return float(tp / pred) if pred else float("nan"), float(tp / pos)


def load_model(spec):
    """name=glob: the mean P(court) of the matching predictions files, per São Paulo tile, and the
    best-F1 threshold of that mean on the validation tiles they share."""
    name, pattern = spec.split("=", 1)
    files = sorted(glob.glob(pattern))
    if not files:
        raise SystemExit(f"{name}: no file matches {pattern}")
    frames = [pl.read_csv(f).select("path", "city", "split", "label_osm", "prob") for f in files]
    allp = pl.concat(frames)
    test = (allp.filter((pl.col("city") == "sp") & (pl.col("split") == "test"))
            .group_by("path").agg(pl.col("prob").mean(), pl.col("label_osm").first()))
    val = allp.filter(pl.col("split") == "val").group_by("path").agg(pl.col("prob").mean(), pl.col("label_osm").first())
    threshold = train.evaluate(val["label_osm"].to_numpy(), val["prob"].to_numpy())["threshold"] if val.height else None
    return name, files, test, threshold


def cmd_evaluate(args):
    truth = review_truth(rc.REPO / "review" if args.dir is None else args.dir)
    strata = truth["stratum"].to_numpy()
    bands = [np.flatnonzero(strata == s) for s in sorted(set(strata)) if s != "census"]
    census = np.flatnonzero(strata == "census")
    rng = np.random.default_rng(0)
    draws = [np.concatenate([census] + [rng.choice(b, len(b)) for b in bands]) for _ in range(args.boot)]
    print(f"{truth.height} reviewed tiles, {int(truth['label'].sum())} with a court; "
          f"estimated tiles with a court in the city: {float((truth['weight'] * truth['label']).sum()):.0f}")

    results, first = [], None
    for spec in args.models:
        name, files, test, threshold = load_model(spec)
        n_city = test.height
        ranked = test.sort("prob", descending=True).with_row_index("model_rank", offset=1)
        d = truth.join(ranked, on="path", how="inner")
        if d.height < truth.height:
            print(f"{name}: {truth.height - d.height} reviewed tiles have no prediction; they are left out")
        y, p, w = d["label"].to_numpy(), d["prob"].to_numpy(), d["weight"].to_numpy()
        ap = weighted_ap(y, p, w)
        boot = np.array([weighted_ap(y[i], p[i], w[i]) for i in draws]) if len(d) == truth.height else None
        row = {"model": name, "runs": len(files), "tiles_scored": n_city,
               "ap_review": round(ap, 3),
               "ap_review_95": None if boot is None else [round(float(v), 3) for v in np.percentile(boot, [2.5, 97.5])],
               "ap_osm": round(train.evaluate(test["label_osm"].to_numpy(), test["prob"].to_numpy())["ap"], 3)}
        if threshold is not None:
            prec, rec = at_threshold(y, p, w, threshold)
            osm = train.evaluate(test["label_osm"].to_numpy(), test["prob"].to_numpy(), threshold)
            row.update({"threshold": round(threshold, 3), "precision_review": round(prec, 3), "recall_review": round(rec, 3),
                        "precision_osm": round(osm["precision"], 3), "recall_osm": round(osm["recall"], 3)})
        rank = d["model_rank"].to_numpy()
        for k in args.top:
            row[f"court_tiles_in_top_{k}"] = round(float((w * y * (rank <= k)).sum() / (w * y).sum()), 3)
        if boot is not None:
            if first is None:
                first = (name, boot)
            elif d.height == truth.height:
                diff = boot - first[1]
                row[f"ap_minus_{first[0]}_95"] = [round(float(v), 3) for v in np.percentile(diff, [2.5, 97.5])]
        results.append(row)
        print(json.dumps(row))
    table = pl.DataFrame([{k: (str(v) if isinstance(v, list) else v) for k, v in r.items()} for r in results])
    with pl.Config(tbl_rows=20, tbl_cols=-1, tbl_width_chars=250, tbl_hide_dataframe_shape=True):
        print(table)
    if args.out:
        table.write_csv(args.out)
        print(f"written: {args.out}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("evaluate", help="design-weighted metrics of models against the review")
    e.add_argument("models", nargs="+", help='name=glob of predictions.csv files, e.g. "final=experiments/final/rj_sp-state_seed*/predictions.csv"')
    e.add_argument("--dir", help="folder of the review (default: review/)")
    e.add_argument("--boot", type=int, default=1000)
    e.add_argument("--top", type=int, nargs="+", default=[1000, 3000])
    e.add_argument("--out", help="also write the table to this CSV")
    args = ap.parse_args()
    {"evaluate": cmd_evaluate}[args.cmd](args)


if __name__ == "__main__":
    main()
