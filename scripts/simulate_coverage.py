#!/usr/bin/env python3
"""Does the 95 % interval of review_courts.estimate contain the true count 95 % of the time?

The true number of courts of São Paulo is unknown, so it is simulated: on the real review
plan (its strata and OSM counts), each tile gets a true count of courts, the OSM ones minus
some that are not visible (roof, demolished) plus unmapped ones that come in clusters and are
rarer in the lower bands. Each repetition draws the reviewed tiles at random again, runs the
same estimator as the real review and checks whether the interval holds the truth. The
unmapped rates are assumptions, so three scenarios are run.

Usage, from the repository root:  .env/bin/python scripts/simulate_coverage.py
"""
import argparse

import numpy as np
import polars as pl

import review_courts as rc

# share of the tiles of each stratum that hold unmapped courts
SCENARIOS = {
    "few unmapped": {"census": 0.05, "band1": 0.010, "band2": 0.002, "band3": 0.0005},
    "middle": {"census": 0.10, "band1": 0.030, "band2": 0.008, "band3": 0.002},
    "many unmapped": {"census": 0.20, "band1": 0.060, "band2": 0.020, "band3": 0.005},
}
CLUSTER_MEAN = 2.5      # courts per tile that has unmapped courts (geometric distribution)
NOT_VISIBLE = 0.10      # share of the OSM courts that the reviewer does not see


def run(plan, rates, fraction, reps, boot, seed):
    rng = np.random.default_rng(seed)
    strata = plan["stratum"].to_numpy()
    osm = plan["osm_courts"].to_numpy()
    paths = plan["path"].to_list()
    extra = (rng.random(len(paths)) < np.array([rates[s] for s in strata])) * rng.geometric(1 / CLUSTER_MEAN, len(paths))
    truth = rng.binomial(osm, 1 - NOT_VISIBLE) + extra
    total = int(truth.sum())
    members = {s: np.flatnonzero(strata == s) for s in rates}
    planned = {s: int(plan.filter(pl.col("stratum") == s)["order"].is_not_null().sum()) for s in rates}
    covered = {"bootstrap": 0, "normal": 0}
    drawable = plan.with_columns(pl.lit(1).alias("order"))  # every repetition draws its own sample
    estimates, widths = [], []
    for r in range(reps):
        notes = {}
        for s, idx in members.items():
            n = max(2, round(planned[s] * fraction))
            for i in rng.choice(idx, n, replace=False):
                notes[paths[i]] = {"path": paths[i], "status": "ok", "courts": [{"unsure": False}] * int(truth[i])}
        res = rc.estimate(drawable, notes, boot=boot, seed=r)["difference"]
        lo, hi = res["bootstrap_ci"]
        covered["bootstrap"] += lo <= total <= hi
        covered["normal"] += res["ci"][0] <= total <= res["ci"][1]
        estimates.append(res["total"])
        widths.append((hi - lo) / 2)
    return {"true_courts": total, "reviewed_share": fraction, "mean_estimate": round(float(np.mean(estimates))),
            "half_width": round(float(np.median(widths))), "bootstrap_coverage": round(covered["bootstrap"] / reps, 3),
            "normal_coverage": round(covered["normal"] / reps, 3)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--reps", type=int, default=500)
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--out", help="also write the table to this CSV")
    args = ap.parse_args()
    plan, _ = rc.load_plan(rc.REPO / "review")
    rows = []
    for name, rates in SCENARIOS.items():
        for fraction in (1.0, 0.5, 0.25):
            rows.append({"scenario": name, **run(plan, rates, fraction, args.reps, args.boot, seed=0)})
            print(rows[-1], flush=True)
    table = pl.DataFrame(rows)
    with pl.Config(tbl_rows=20, tbl_cols=-1, tbl_width_chars=140, tbl_hide_dataframe_shape=True):
        print(table)
    if args.out:
        table.write_csv(args.out)


if __name__ == "__main__":
    main()
