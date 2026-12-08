#!/usr/bin/env python3
"""Draw the figures of the README and of the report from the saved experiments.

Reads only files that are in the repository (experiments/ and review/), so the figures can be
redrawn without the orthophotos or a GPU:

  model_comparison   validation and test AP of four models at two input sizes, 3 seeds each
  training_curves    validation AP and training loss per epoch of the 512 px runs
  sp_transfer        precision-recall on the whole city of São Paulo, for the models that never saw it
  review_plan        where the tiles with an OSM court fall in the ranking, and the strata of the review
  estimate           the estimate of the number of courts as the review advances (once every
                     stratum has at least two reviewed tiles)

Each figure also gets a CSV with the numbers it shows, in the same folder.

Usage, from the repository root:
  .env/bin/python scripts/make_plots.py                       # every figure, into docs/figures/
  .env/bin/python scripts/make_plots.py --only review_plan estimate
"""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import polars as pl  # noqa: E402

import review_courts  # noqa: E402

REPO = Path(__file__).resolve().parent.parent
EXPERIMENTS = REPO / "experiments"

# Colors: the categorical slots in fixed order (checked for color blindness with the dataviz
# palette validator, light mode); text and axes use the neutral inks, never a series color.
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600"]
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
MODEL_NAMES = {"resnet18": "ResNet-18", "resnet50": "ResNet-50",
               "mobilenet_v3_large": "MobileNetV3-Large", "convnext_tiny": "ConvNeXt-Tiny"}

plt.rcParams.update({
    "font.size": 9.5, "axes.titlesize": 10.5, "axes.titleweight": "bold", "axes.titlecolor": INK,
    "axes.titlelocation": "left", "axes.labelcolor": INK2, "axes.edgecolor": AXIS, "axes.linewidth": 0.8,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "axes.axisbelow": True,
    "grid.color": GRID, "grid.linewidth": 0.8, "xtick.color": INK2, "ytick.color": INK2,
    "xtick.major.size": 0, "ytick.major.size": 0, "legend.frameon": False, "legend.fontsize": 9,
    "lines.linewidth": 2, "lines.solid_capstyle": "round", "savefig.dpi": 200, "savefig.bbox": "tight",
    "savefig.facecolor": "white",
})


def titles(fig, title, subtitle):
    """Title and subtitle above the plotting area, at a fixed distance in inches whatever the
    figure's height (savefig with bbox_inches="tight" makes room for them)."""
    h = fig.get_figheight()
    fig.text(0.01, 1 + 0.50 / h, title, ha="left", va="bottom", fontsize=12, fontweight="bold", color=INK)
    fig.text(0.01, 1 + 0.26 / h, subtitle, ha="left", va="bottom", fontsize=9, color=INK2)


def write_csv(path, rows):
    if not rows:
        return
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def load_runs(folder):
    """One dict per run folder that finished (has metrics.json): its config and metrics."""
    runs = []
    for m in sorted(folder.glob("*/metrics.json")):
        cfg = json.loads((m.parent / "config.json").read_text())
        met = json.loads(m.read_text())
        runs.append({"run": m.parent.name, "dir": m.parent, "cfg": cfg, "metrics": met})
    return runs


def pr_curve(y, p):
    """Precision and recall at every cut of the ranking, and AP as train.evaluate computes it."""
    order = np.argsort(-np.asarray(p, dtype=float), kind="stable")
    hits = np.asarray(y, dtype=int)[order]
    tp, n_pos = np.cumsum(hits), int(hits.sum())
    precision = tp / np.arange(1, len(hits) + 1)
    return tp / n_pos, precision, float(precision[hits == 1].sum() / n_pos)


def label_ends(ax, ends, min_gap):
    """Direct labels at the right end of lines: ends = [(x, y, text)], spread so they never overlap."""
    ends = sorted(ends, key=lambda e: e[1])
    placed = []
    for x, y, text in ends:
        y_text = y if not placed else max(y, placed[-1] + min_gap)
        placed.append(y_text)
        ax.annotate(text, (x, y), xytext=(x, y_text), textcoords="data", xycoords="data",
                    ha="left", va="center", fontsize=8.5, color=INK,
                    annotation_clip=False)


# --------------------------------------------------------------------------
# figures
# --------------------------------------------------------------------------
def model_comparison(out):
    runs = [r for r in load_runs(EXPERIMENTS / "model_comparison")
            if r["cfg"]["test_city"] is None and not r["cfg"].get("val_cities")]
    rows, stats = [], {}
    for r in runs:
        c, m = r["cfg"], r["metrics"]
        rows.append({"model": c["model"], "img_size": c["img_size"], "seed": c["seed"], "best_epoch": m["best_epoch"],
                     "val_ap": round(m["val"]["ap"], 4), "test_ap": round(m["test"]["ap"], 4),
                     "test_precision": round(m["test"]["precision"], 4), "test_recall": round(m["test"]["recall"], 4)})
        stats.setdefault((c["model"], c["img_size"]), []).append((m["val"]["ap"], m["test"]["ap"]))
    write_csv(out / "model_comparison.csv", sorted(rows, key=lambda r: (r["model"], r["img_size"], r["seed"])))

    sizes = sorted({s for _, s in stats})
    models = sorted({m for m, _ in stats}, key=lambda m: np.mean([v for v, _ in stats.get((m, max(sizes)), [(0, 0)])]))
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 0.75 * len(models) + 1.3), sharey=True)
    for k, (ax, label) in enumerate(zip(axes, ("Validation AP (picks the checkpoint)", "Test AP (held out)"))):
        for i, model in enumerate(models):
            for j, size in enumerate(sizes):
                values = [v[k] for v in stats.get((model, size), [])]
                if not values:
                    continue
                y = i + (0.16 if j == 0 else -0.16)
                ax.plot([min(values), max(values)], [y, y], color=SERIES[j], lw=2, alpha=0.55)
                ax.plot(np.mean(values), y, "o", ms=8, color=SERIES[j], mec="white", mew=1.5,
                        label=f"{size} px" if i == 0 else None)
                if i == len(models) - 1 and k == 0:
                    ax.annotate(f"{size} px", (max(values), y), xytext=(6, 0), textcoords="offset points",
                                va="center", fontsize=8.5, color=INK)
        ax.set_title(label)
        ax.set_xlim(0.2, 0.65)
        ax.set_ylim(-0.6, len(models) - 0.4)
        ax.set_yticks(range(len(models)), [MODEL_NAMES.get(m, m) for m in models], color=INK)
        ax.grid(axis="y", visible=False)
    axes[1].legend(loc="lower right", handletextpad=0.2)
    titles(fig, "512 px input helps; ConvNeXt-Tiny leads on validation and ties MobileNetV3-Large on test",
           "Spatial split of the São Paulo + Rio tiles, OSM labels, ~1 % positive. Dot: mean of 3 seeds; "
           "line: lowest to highest seed.")
    fig.savefig(out / "model_comparison.png")
    plt.close(fig)
    return {f"{MODEL_NAMES.get(m, m)} {s} px": (round(float(np.mean([v for v, _ in vals])), 3),
                                                  round(float(np.mean([t for _, t in vals])), 3))
            for (m, s), vals in sorted(stats.items())}


def training_curves(out):
    runs = [r for r in load_runs(EXPERIMENTS / "model_comparison")
            if r["cfg"]["test_city"] is None and r["cfg"]["img_size"] == 512]
    histories, rows = {}, []
    for r in runs:
        h = pl.read_csv(r["dir"] / "history.csv")
        histories.setdefault(r["cfg"]["model"], []).append(h)
        rows += [{"model": r["cfg"]["model"], "seed": r["cfg"]["seed"], **{k: d[k] for k in ("epoch", "loss", "val_ap")}}
                 for d in h.iter_rows(named=True)]
    write_csv(out / "training_curves.csv", rows)

    models = [m for m in MODEL_NAMES if m in histories]
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.5))
    for ax, col, label in zip(axes, ("val_ap", "loss"), ("Validation AP", "Training loss")):
        ends = []
        for i, model in enumerate(models):
            hs = histories[model]
            for h in hs:
                ax.plot(h["epoch"], h[col], color=SERIES[i], lw=1, alpha=0.35)
            n_common = min(h.height for h in hs)  # mean only over the epochs every seed reached
            mean = np.mean([h[col].to_numpy()[:n_common] for h in hs], axis=0)
            ax.plot(np.arange(1, n_common + 1), mean, color=SERIES[i], lw=2, label=MODEL_NAMES[model])
            ends.append((n_common + 0.3, float(mean[-1]), MODEL_NAMES[model]))
        if col == "val_ap":
            label_ends(ax, ends, min_gap=0.022)
        ax.set_title(label)
        ax.set_xlabel("epoch")
        ax.set_xlim(0.5, 18.5)
        ax.set_xticks([1, 5, 10, 15])
    axes[1].legend(loc="upper right")
    titles(fig, "ConvNeXt-Tiny leads from the first epoch; validation AP is noisy, so the best epoch is kept",
           "512 px runs of the model comparison. Thin: each seed; thick: mean over the epochs all 3 seeds reached "
           "(a run stops after 4 epochs without a better validation AP).")
    fig.savefig(out / "training_curves.png")
    plt.close(fig)
    return rows


def sp_transfer(out):
    """Precision-recall on São Paulo, OSM labels, of models trained without São Paulo."""
    groups = [("ResNet-18, 256 px, trained on Rio", EXPERIMENTS / "rio_to_sp", "seed*"),
              ("ConvNeXt-Tiny, 512 px, trained on Rio", EXPERIMENTS / "final", "rj_only_seed*"),
              ("ConvNeXt-Tiny, 512 px, Rio + Vinhedo + Valinhos", EXPERIMENTS / "final", "rj_sp-state_seed*")]
    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    rows, ends = [], []
    for i, (name, folder, pattern) in enumerate(groups):
        files = sorted(folder.glob(f"{pattern}/predictions.csv"))
        if not files:
            continue
        preds = [pl.read_csv(f).filter((pl.col("city") == "sp") & (pl.col("split") == "test")).sort("path")
                 for f in files]
        aps = []
        for f, p in zip(files, preds):
            r, pr, ap = pr_curve(p["label"], p["prob"])
            aps.append(ap)
            ax.plot(r, pr, color=SERIES[i], lw=1, alpha=0.3)
            rows.append({"group": name, "run": f.parent.name, "tiles": p.height, "positives": int(p["label"].sum()),
                         "ap": round(ap, 4)})
        mean_prob = np.mean([p["prob"].to_numpy() for p in preds], axis=0)
        r, pr, ap = pr_curve(preds[0]["label"], mean_prob)
        ax.plot(r, pr, color=SERIES[i], lw=2,
                label=f"{name}: AP {np.mean(aps):.2f} per seed, {ap:.2f} averaged ({len(files)} seeds)")
        rows.append({"group": name, "run": "mean of the seeds' P(court)", "tiles": len(mean_prob),
                     "positives": int(preds[0]["label"].sum()), "ap": round(ap, 4)})
    write_csv(out / "sp_transfer.csv", rows)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("recall (share of the tiles with an OSM court that are found)")
    ax.set_ylabel("precision against OSM")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), fontsize=8.5)
    fig.subplots_adjust(top=0.96)  # the titles sit above the figure: no default top margin needed
    titles(fig, "São Paulo, never seen in training: 24,071 tiles, 316 with an OSM court",
           "OSM misses courts, so a real court the model finds but OSM lacks counts as an error here: "
           "precision is a lower bound.")
    fig.savefig(out / "sp_transfer.png")
    plt.close(fig)
    return rows


def review_plan(out):
    plan = pl.read_csv(REPO / "review" / "plan.csv").sort("rank")
    meta = json.loads((REPO / "review" / "plan.json").read_text())
    n, has_osm = plan.height, (plan["osm_courts"] > 0).to_numpy()
    found = np.cumsum(has_osm) / has_osm.sum()
    ranks = np.arange(1, n + 1)
    strata = meta["strata"]
    cuts = [meta["census_top"]] + [strata[f"band{k}"]["last_rank"] for k in range(1, len(strata))]
    rows = [{"rank": int(c), "osm_tiles_up_to_rank": int(has_osm[:c].sum()), "share": round(float(found[c - 1]), 4)}
            for c in [100, 300] + cuts]
    write_csv(out / "review_plan.csv", rows)

    x_min = 10
    fig, ax = plt.subplots(figsize=(9.6, 4.2))
    ax.plot(ranks, ranks / n, color=AXIS, lw=1.2, ls="--")
    ax.annotate("random order", (9000, 9000 / n), xytext=(6, -6), textcoords="offset points",
                va="top", fontsize=8.5, color=INK2)
    ax.plot(ranks, found, color=SERIES[0], lw=2)
    for c in cuts[:-1]:
        ax.axvline(c, color=AXIS, lw=0.8)
        ax.plot(c, found[c - 1], "o", ms=7, color=SERIES[0], mec="white", mew=1.5)
        # below and to the right of the dot: the curve only goes up, so that side is always free
        ax.annotate(f"{100 * found[c - 1]:.0f} % in the\ntop {c:,}", (c, found[c - 1]),
                    xytext=(6, -6), textcoords="offset points", ha="left", va="top", fontsize=8.5, color=INK)
    # The strata, above the plot: short labels, as the bands are narrow on a log axis
    census = strata["census"]
    labels = [f"census: every tile reviewed\ntop {meta['census_top']:,} + the {census['tiles'] - meta['census_top']} "
              f"OSM tiles below"]
    labels += [f"band {k}\n{strata[f'band{k}']['planned']:,} of {strata[f'band{k}']['tiles']:,}"
               for k in range(1, len(strata))]
    for a, b, text in zip([x_min] + cuts, cuts, labels):
        ax.text(np.sqrt(a * b), 1.03, text, ha="center", va="bottom", fontsize=8.5, color=INK,
                transform=ax.get_xaxis_transform())
    ax.set_xscale("log")
    ax.set_xlim(x_min, n * 1.05)
    ax.set_ylim(0, 1.02)
    runs = meta["predictions"]
    model = MODEL_NAMES[json.loads(((REPO / runs[0]).parent / "config.json").read_text())["model"]]
    ax.set_xlabel(f"rank of the tile by P(court), mean of {len(runs)} {model} models that never saw São Paulo "
                  "(log scale)")
    ax.set_ylabel("share of the 316 tiles\nwith an OSM court")
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    top_share = meta["census_top"] / n
    titles(fig, f"The top {100 * top_share:.0f} % of the ranking holds {100 * found[meta['census_top'] - 1]:.0f} % "
                "of the tiles with an OSM court",
           "Review plan: the census is reviewed in full; each band is sampled at random (reviewed of total tiles) "
           "and its sample stands for the whole band.")
    fig.subplots_adjust(top=0.84)
    fig.savefig(out / "review_plan.png")
    plt.close(fig)
    return rows


def estimate_curve(out, step=50):
    d = REPO / "review"
    plan, _ = review_courts.load_plan(d)
    notes = review_courts.load_annotations(d)
    segments = review_courts.boundary_segments()
    order = dict(zip(plan["path"].to_list(), plan["order"].to_list()))
    reviewed = sorted((order[p], p) for p, rec in notes.items() if order.get(p) is not None)
    rows = []
    for k in list(range(step, len(reviewed), step)) + [len(reviewed)]:
        subset = {p: notes[p] for _, p in reviewed[:k]}
        res = review_courts.estimate(plan, review_courts.clean_marks(subset, segments)[0])
        main = res["difference"]
        if main is None or main["ci"] is None:
            continue
        rows.append({"reviewed": k, "estimate": round(main["total"], 1), "ci_low": round(main["ci"][0], 1),
                     "ci_high": round(main["ci"][1], 1), "courts_marked": res["found"]})
    if len(rows) < 2:
        print(f"estimate: skipped, {len(reviewed)} reviewed tiles are not yet enough for an interval in every stratum")
        return None
    write_csv(out / "estimate.csv", rows)
    osm_total = int(plan["osm_courts"].sum())
    x = [r["reviewed"] for r in rows]
    fig, ax = plt.subplots(figsize=(9.6, 3.8))
    ax.fill_between(x, [r["ci_low"] for r in rows], [r["ci_high"] for r in rows], color=SERIES[0], alpha=0.15, lw=0)
    ax.plot(x, [r["estimate"] for r in rows], color=SERIES[0], lw=2)
    ax.axhline(osm_total, color=AXIS, lw=1.2, ls="--")
    ax.annotate(f"tennis courts in OpenStreetMap: {osm_total}", (x[0], osm_total), xytext=(0, 4),
                textcoords="offset points", fontsize=8.5, color=INK2)
    last = rows[-1]
    final = json.loads((d / "estimate.json").read_text()) if (d / "estimate.json").exists() else None
    boot = final and final.get("reviewed") == last["reviewed"] and final["difference"].get("bootstrap_ci")
    ci_text = (f"bootstrap 95 % interval {boot[0]:.0f}-{boot[1]:.0f}" if boot
               else f"95 % interval {last['ci_low']:.0f}-{last['ci_high']:.0f}")
    ax.plot(last["reviewed"], last["estimate"], "o", ms=8, color=SERIES[0], mec="white", mew=1.5)
    # below and to the left of the last point: above it the label would sit on the curve
    ax.annotate(f"{last['estimate']:.0f} courts\n{ci_text}", (last["reviewed"], last["estimate"]), xytext=(-10, -20),
                textcoords="offset points", ha="right", va="top", fontsize=9, color=INK, fontweight="bold")
    ax.set_xlabel("tiles reviewed, in the order of the plan")
    ax.set_ylabel("outdoor tennis courts")
    titles(fig, "Estimate of the tennis courts visible in the city of São Paulo, as the review advances",
           "Difference estimator: OSM courts + the courts OSM misses, estimated per stratum. "
           "Band: normal 95 % interval.")
    fig.savefig(out / "estimate.png")
    plt.close(fig)
    return rows


FIGURES = {"model_comparison": model_comparison, "training_curves": training_curves, "sp_transfer": sp_transfer,
           "review_plan": review_plan, "estimate": estimate_curve}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", nargs="+", choices=list(FIGURES), help="draw only these figures")
    ap.add_argument("--out", type=Path, default=REPO / "docs" / "figures")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for name in args.only or FIGURES:
        result = FIGURES[name](args.out)
        if result is not None:
            print(f"{name}: {args.out / (name + '.png')}" + (f"\n  {result}" if isinstance(result, dict) else ""))


if __name__ == "__main__":
    main()
