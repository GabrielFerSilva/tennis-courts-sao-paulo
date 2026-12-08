#!/usr/bin/env python3
"""Count the tennis courts of the city of São Paulo by reviewing a sample of its tiles.

The classifier does not count courts: it ranks the 24,071 tiles by P(court). The count comes
from a person looking at tiles, in a stratified random sample that the ranking makes cheap:

  census  every tile with an OSM tennis court, plus the --census-top tiles with the highest
          P(court). All of them are planned for review.
  bandK   the other tiles, split by their rank (--bands). A random sample of each band is
          reviewed and stands for the whole band.

In each tile the reviewer clicks the center of every tennis court whose center is inside the
tile (yellow frame) and inside the city (magenta line, drawn on border tiles), so a court on
the edge of two tiles is counted once. The planned tiles are shown in an order that
interleaves the strata, so the estimate is valid whenever the review stops; reviewing more
only narrows the interval.

Estimate of the number of courts, from the courts marked in the reviewed tiles:
  expansion   sum over strata of N_h * (mean courts per reviewed tile of stratum h).
  difference  the OSM courts, known for every tile, plus the estimated courts missing from
              OSM: X + sum over strata of N_h * mean(courts - OSM courts). It is the main
              estimate, as it is usually more precise. Both are unbiased.
The estimate command reports a stratified bootstrap 95 % interval and, for comparison, the
normal interval (stratified variance with finite population correction, shown on the review
page as a quick guide). Both are somewhat narrow, because the courts of the low bands are rare
and come in clusters: in simulations with a known number of courts (simulate_coverage.py) the
bootstrap interval held the truth 87 to 94 % of the time, the normal one 80 to 91 %. Courts under a roof cannot
be seen, so the estimate is of the courts visible in the 2023/2024 orthophoto.

Two rules are applied to the marks before counting (clean_marks): a mark outside the city limit
does not count, and marks closer than DUPLICATE_M are one court clicked in two tiles, counted in
the tile that holds its center. The answers in annotations.jsonl stay as they were given; the
marks left out are listed in marks_left_out.csv.

The annotations are for counting and for measuring the model on São Paulo, never for
training: São Paulo is the test set.

Usage, from the repository root:
  .env/bin/python scripts/review_courts.py plan --predictions runs/<run>/predictions.csv [...]
  .env/bin/python scripts/review_courts.py serve      # then open http://127.0.0.1:8765
  .env/bin/python scripts/review_courts.py estimate   # estimate, courts.geojson, reviewed_tiles.csv
All files go to review/ (--dir): plan.csv, plan.json and annotations.jsonl, where every save
is appended, so no review is ever lost.
"""
import argparse
import json
import os
import random
import threading
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import numpy as np
import polars as pl
from PIL import Image

from download_ortofotos import latlon_to_utm, utm_to_latlon

REPO = Path(__file__).resolve().parent.parent
SP_DIR = REPO / "data" / "ortofotos_2023_2024"
SP_INDEX = SP_DIR / "indice_tiles.csv"
SP_COURTS = REPO / "data" / "sp_tennis_courts.json"
SP_BOUNDARY = SP_DIR / "limite_municipio_sp_ibge_3550308.geojson"
TILE_PX, RES = 1024, 0.25
TILE_M = int(TILE_PX * RES)
MARGIN_PX = 128  # context shown around the tile: 32 m on each side
Z95 = 1.959964


# --------------------------------------------------------------------------
# tiles, OSM courts and the city limit
# --------------------------------------------------------------------------
def osm_points():
    """UTM centers of the OSM features with sport=tennis (the rule of the training labels)."""
    points = []
    for el in json.loads(SP_COURTS.read_text(encoding="utf-8"))["elements"]:
        if el.get("tags", {}).get("sport") != "tennis":
            continue
        c = el if "lat" in el else el["center"]
        points.append(latlon_to_utm(c["lat"], c["lon"]))
    return points


def load_sp_tiles():
    """Every São Paulo tile: path (as in predictions.csv), e_min, n_min and osm_courts, the
    number of OSM tennis courts whose center is in the tile."""
    tiles = pl.read_csv(SP_INDEX).select(
        pl.concat_str([pl.lit("data/ortofotos_2023_2024/"), pl.col("arquivo")]).alias("path"), "e_min", "n_min")
    counts = {}
    for e, n in osm_points():
        key = (int(e // TILE_M) * TILE_M, int(n // TILE_M) * TILE_M)
        counts[key] = counts.get(key, 0) + 1
    osm = pl.DataFrame([(e, n, k) for (e, n), k in counts.items()],
                       schema={"e_min": pl.Int64, "n_min": pl.Int64, "osm_courts": pl.Int64}, orient="row")
    return (tiles.with_columns(pl.col("e_min").cast(pl.Int64), pl.col("n_min").cast(pl.Int64))
            .join(osm, on=["e_min", "n_min"], how="left").with_columns(pl.col("osm_courts").fill_null(0)))


def boundary_segments():
    """The city limit as an array of UTM segments (e1, n1, e2, n2)."""
    gj = json.loads(SP_BOUNDARY.read_text(encoding="utf-8"))
    segments = []
    for feature in gj.get("features") or [gj]:
        g = feature.get("geometry", feature)
        polygons = g["coordinates"] if g["type"] == "MultiPolygon" else [g["coordinates"]]
        for ring in (ring for polygon in polygons for ring in polygon):
            pts = [latlon_to_utm(lat, lon) for lon, lat in ring]
            segments += [(*a, *b) for a, b in zip(pts, pts[1:])]
    return np.array(segments)


# --------------------------------------------------------------------------
# plan
# --------------------------------------------------------------------------
def parse_bands(specs, n_tiles):
    """["4000:600", "end:800"] -> [(4000, 600), (n_tiles, 800)]: the last rank of each band and
    how many of its tiles to review."""
    bands = []
    for spec in specs:
        upper, n = spec.split(":")
        bands.append((n_tiles if upper == "end" else int(upper), int(n)))
    return bands


def cmd_plan(args):
    out = Path(args.dir)
    if (out / "plan.csv").exists() and not args.force:
        raise SystemExit(f"{out / 'plan.csv'} already exists. A new plan changes the strata of the estimate; "
                         "use --force to replace it (annotations.jsonl is kept and reused where it can be).")
    runs = [pl.read_csv(f).filter((pl.col("city") == "sp") & (pl.col("split") == "test")).select("path", "prob")
            for f in args.predictions]
    prob = pl.concat(runs).group_by("path").agg(pl.col("prob").mean(), pl.len().alias("runs"))
    tiles = load_sp_tiles().join(prob, on="path", how="left")
    if tiles["prob"].null_count() or (tiles["runs"] != len(runs)).any():
        raise SystemExit("every predictions file must score every São Paulo tile: use runs trained with --test-city sp")
    n_tiles = tiles.height
    tiles = (tiles.drop("runs").sort(["prob", "path"], descending=[True, False])
             .with_row_index("rank", offset=1).with_columns(pl.col("rank").cast(pl.Int64)))

    bands = parse_bands(args.bands, n_tiles)
    uppers = [args.census_top] + [u for u, _ in bands]
    if any(b <= a for a, b in zip(uppers, uppers[1:])) or uppers[-1] != n_tiles:
        raise SystemExit(f"--bands must have increasing ranks above --census-top and end with end ({n_tiles})")
    stratum = pl.when((pl.col("rank") <= args.census_top) | (pl.col("osm_courts") > 0)).then(pl.lit("census"))
    for k, (upper, _) in enumerate(bands, 1):
        stratum = stratum.when(pl.col("rank") <= upper).then(pl.lit(f"band{k}"))
    tiles = tiles.with_columns(stratum.alias("stratum"))

    # Random sample of each band (the whole census), then one queue that interleaves the
    # strata: the k-th of n tiles of a stratum gets the key (k + u) / n, u uniform in [0, 1)
    rng = random.Random(args.seed)
    sizes = {"census": None, **{f"band{k}": n for k, (_, n) in enumerate(bands, 1)}}
    key = {}
    for name, size in sizes.items():
        paths = sorted(tiles.filter(pl.col("stratum") == name)["path"].to_list())
        rng.shuffle(paths)
        take = paths if size is None else paths[:size]
        key.update({p: (k + rng.random()) / len(take) for k, p in enumerate(take)})
    order = {p: i for i, p in enumerate(sorted(key, key=key.get), 1)}
    tiles = tiles.with_columns(pl.col("path").replace_strict(order, default=None, return_dtype=pl.Int64).alias("order"))

    out.mkdir(parents=True, exist_ok=True)
    tiles.select("order", "path", "stratum", "rank", "prob", "osm_courts", "e_min", "n_min").write_csv(out / "plan.csv")
    summary = (tiles.group_by("stratum")
               .agg(pl.len().alias("tiles"), pl.col("order").is_not_null().sum().alias("planned"),
                    pl.col("rank").min().alias("first_rank"), pl.col("rank").max().alias("last_rank"),
                    (pl.col("osm_courts") > 0).sum().alias("osm_tiles"), pl.col("osm_courts").sum().alias("osm_courts"))
               .sort("first_rank"))
    meta = {"created": datetime.now().isoformat(timespec="seconds"), "predictions": [str(f) for f in args.predictions],
            "census_top": args.census_top, "bands": args.bands, "seed": args.seed,
            "strata": {r["stratum"]: r for r in summary.rows(named=True)}}
    (out / "plan.json").write_text(json.dumps(meta, indent=2))

    print(f"plan of {len(order)} tiles to review, out of {n_tiles}, in {out}")
    with pl.Config(tbl_rows=20, tbl_hide_dataframe_shape=True):
        print(summary)
    # Where the model puts the tiles with an OSM court: a hint of how many unmapped courts each band may hold
    pos = tiles.filter(pl.col("osm_courts") > 0)["rank"]
    print("tiles with an OSM court by model rank: " + " | ".join(
        f"ranks <= {u}: {int((pos <= u).sum())} ({100 * float((pos <= u).mean()):.0f} %)" for u in uppers))


# --------------------------------------------------------------------------
# annotations and estimate
# --------------------------------------------------------------------------
def load_plan(d):
    return pl.read_csv(d / "plan.csv"), json.loads((d / "plan.json").read_text())


def load_annotations(d):
    """The last saved record of each tile."""
    notes, f = {}, d / "annotations.jsonl"
    if f.exists():
        for line in f.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                notes[rec["path"]] = rec
    return notes


DUPLICATE_M = 10  # centers of courts side by side are ~14 m or more apart (a doubles court is 10.97 m wide)


def inside_city(e, n, segments):
    """Even-odd ray casting against the city limit (UTM segments): is (e, n) inside the city?"""
    x1, y1, x2, y2 = segments.T
    crosses = (y1 > n) != (y2 > n)
    with np.errstate(divide="ignore", invalid="ignore"):
        x = x1 + (n - y1) * (x2 - x1) / (y2 - y1)
    return bool(np.count_nonzero(crosses & (x > e)) % 2)


def clean_marks(notes, segments=None, city_limit=True):
    """The marks that count, by two rules applied to the answers as they were given
    (annotations.jsonl is never changed):
      outside the city  a mark outside the city limit, on a border tile, is not counted.
      same court twice  a court on the edge of two tiles was sometimes clicked in both, so marks
                        closer than DUPLICATE_M are one court. It is counted in the tile that
                        holds the midpoint of the marks, which holds the court's center.
    city_limit=False skips the first rule (a court just outside the city is still a court in the
    tile). Returns the notes with only the marks that count, and one row per mark left out."""
    if city_limit and segments is None:
        segments = boundary_segments()
    drop, log, marks = set(), [], []
    for p, r in notes.items():
        for i, c in enumerate(r["courts"]):
            if not city_limit or inside_city(c["e"], c["n"], segments):
                marks.append((c["e"], c["n"], p, i))
            else:
                drop.add((p, i))
                log.append({"tile": p, "e": round(c["e"], 2), "n": round(c["n"], 2), "rule": "outside the city",
                            "counted_in": None})
    marks.sort()
    parent = list(range(len(marks)))

    def root(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a
    for a in range(len(marks)):
        for b in range(a + 1, len(marks)):
            if marks[b][0] - marks[a][0] >= DUPLICATE_M:
                break
            if np.hypot(marks[a][0] - marks[b][0], marks[a][1] - marks[b][1]) < DUPLICATE_M:
                parent[root(b)] = root(a)
    clusters = {}
    for a, m in enumerate(marks):
        clusters.setdefault(root(a), []).append(m)
    for members in (m for m in clusters.values() if len(m) > 1):
        e, n = np.mean([m[0] for m in members]), np.mean([m[1] for m in members])
        home = f"/{int(e // TILE_M) * TILE_M}_{int(n // TILE_M) * TILE_M}.jpg"
        keep = next((m for m in members if m[2].endswith(home)), members[0])
        for m in members:
            if m is not keep:
                drop.add((m[2], m[3]))
                log.append({"tile": m[2], "e": round(m[0], 2), "n": round(m[1], 2), "rule": "same court twice",
                            "counted_in": keep[2]})
    kept = {p: {**r, "courts": [c for i, c in enumerate(r["courts"]) if (p, i) not in drop]} for p, r in notes.items()}
    return kept, log


def courts_in(rec, with_unsure):
    return sum(1 for c in rec["courts"] if with_unsure or not c["unsure"])


def estimate(plan, notes, boot=0, seed=0):
    """Both estimators, with and without the courts marked as unsure, per stratum and in total."""
    strata = []
    for name in plan.sort("rank").unique(subset="stratum", maintain_order=True)["stratum"].to_list():
        st = plan.filter(pl.col("stratum") == name)
        reviewed = [notes[p] for p in st.filter(pl.col("order").is_not_null())["path"].to_list()
                    if p in notes and notes[p]["status"] == "ok"]
        osm = dict(zip(st["path"].to_list(), st["osm_courts"].to_list()))
        x = np.array([osm[r["path"]] for r in reviewed], dtype=float)
        strata.append({"name": name, "tiles": st.height, "osm_courts": int(st["osm_courts"].sum()),
                       "planned": int(st["order"].is_not_null().sum()),
                       "reviewed": len(reviewed),
                       "unusable": sum(1 for p in st["path"].to_list() if p in notes and notes[p]["status"] == "unusable"),
                       "y": {u: np.array([courts_in(r, u) for r in reviewed], dtype=float) for u in (False, True)},
                       "x": x})

    def total(kind, with_unsure, sample=None):
        t, var = 0.0, 0.0
        for k, s in enumerate(strata):
            y = s["y"][with_unsure] if sample is None else s["y"][with_unsure][sample[k]]
            d = y if kind == "expansion" else y - (s["x"] if sample is None else s["x"][sample[k]])
            n, big_n = len(d), s["tiles"]
            if n == 0:
                return None, None
            t += big_n * d.mean() + (s["osm_courts"] if kind == "difference" else 0)
            if n < big_n:  # a stratum reviewed in full is known exactly
                var += big_n ** 2 * (1 - n / big_n) * (d.var(ddof=1) if n > 1 else np.nan) / n
        return t, (float(np.sqrt(var)) if not np.isnan(var) else None)

    result = {"strata": [], "found": int(sum(s["y"][False].sum() for s in strata)),
              "found_unsure": int(sum(s["y"][True].sum() - s["y"][False].sum() for s in strata)),
              "reviewed": sum(s["reviewed"] for s in strata), "planned": sum(s["planned"] for s in strata)}
    for kind in ("difference", "expansion"):
        for with_unsure in (False, True):
            t, se = total(kind, with_unsure)
            name = kind + ("_with_unsure" if with_unsure else "")
            result[name] = None if t is None else {
                "total": t, "se": se, "ci": None if se is None else [t - Z95 * se, t + Z95 * se]}
    if boot and result["difference"] is not None:
        rng = np.random.default_rng(seed)
        reps = []
        for _ in range(boot):
            # a census that is fully reviewed is not resampled: it is known exactly
            sample = [np.arange(s["reviewed"]) if s["reviewed"] == s["tiles"]
                      else rng.integers(0, s["reviewed"], s["reviewed"]) for s in strata]
            reps.append(total("difference", False, sample)[0])
        result["difference"]["bootstrap_ci"] = [float(v) for v in np.percentile(reps, [2.5, 97.5])]
    warnings = []
    for s in strata:
        y = s["y"][False]
        mean = float(y.mean()) if len(y) else None
        result["strata"].append({k: s[k] for k in ("name", "tiles", "osm_courts", "planned", "reviewed", "unusable")}
                                | {"tiles_with_courts": int((y > 0).sum()), "courts": int(y.sum()),
                                   "courts_per_tile": mean, "estimated_courts":
                                   None if mean is None else s["tiles"] * float((y - s["x"]).mean()) + s["osm_courts"]})
        if s["name"] != "census" and s["reviewed"] and (y > 0).sum() < 3:
            warnings.append(f"{s['name']}: only {int((y > 0).sum())} reviewed tiles with courts so far, "
                            "so its part of the interval is rough; reviewing more of it helps most")
    result["warnings"] = warnings
    return result


def cmd_estimate(args):
    d = Path(args.dir)
    plan, meta = load_plan(d)
    raw = load_annotations(d)
    notes, left_out = clean_marks(raw)
    res = estimate(plan, notes, boot=args.boot, seed=0)
    as_marked = estimate(plan, raw)
    rules = {}
    for row in left_out:
        rules[row["rule"]] = rules.get(row["rule"], 0) + 1
    res["marks_left_out"] = rules
    res["every_mark_as_given"] = {"found": as_marked["found"],
                                  "total": None if as_marked["difference"] is None else as_marked["difference"]["total"]}
    (d / "estimate.json").write_text(json.dumps(res, indent=2))
    if left_out:
        pl.DataFrame(left_out).write_csv(d / "marks_left_out.csv")

    rows = pl.DataFrame([{k: v for k, v in s.items()} for s in res["strata"]])
    with pl.Config(tbl_rows=20, tbl_cols=-1, tbl_width_chars=220, tbl_hide_dataframe_shape=True, float_precision=2):
        print(rows)
    print(f"\nreviewed {res['reviewed']} of {res['planned']} planned tiles | courts marked: {as_marked['found']} "
          f"(+{as_marked['found_unsure']} unsure)")
    if left_out:
        print("left out by the rules: " + ", ".join(f"{k} {v}" for k, v in rules.items())
              + f" (marks_left_out.csv) | counted: {res['found']} (+{res['found_unsure']} unsure)")
        if res["every_mark_as_given"]["total"] is not None:
            print(f"with every mark as given, the estimate would be {res['every_mark_as_given']['total']:.0f}")
    main = res["difference"]
    if main is None:
        print("no estimate until every stratum has reviewed tiles")
    else:
        boot = (f"95 % bootstrap interval {main['bootstrap_ci'][0]:.0f}-{main['bootstrap_ci'][1]:.0f}"
                if "bootstrap_ci" in main else "no bootstrap (--boot 0)")
        print(f"\nESTIMATE: {main['total']:.0f} tennis courts visible in the city of São Paulo, {boot}")
    for name in ("difference", "difference_with_unsure", "expansion", "expansion_with_unsure"):
        r = res[name]
        if r is not None:
            ci = "" if r["ci"] is None else f", normal 95 % CI {r['ci'][0]:.0f}-{r['ci'][1]:.0f}"
            se = "n/a" if r["se"] is None else f"{r['se']:.1f}"
            print(f"{name:>23}: {r['total']:.0f} courts (SE {se}{ci})")
    for w in res["warnings"]:
        print("warning:", w)

    # One row per reviewed tile (to measure the model on São Paulo) and the courts as points (for a map)
    by_path = {r["path"]: r for r in plan.iter_rows(named=True)}
    reviewed = [{**{k: by_path[p][k] for k in ("path", "stratum", "rank", "prob", "osm_courts")},
                 "status": n["status"], "courts": courts_in(n, False), "unsure": courts_in(n, True) - courts_in(n, False)}
                for p, n in notes.items() if p in by_path]
    if reviewed:
        pl.DataFrame(reviewed).sort("rank").write_csv(d / "reviewed_tiles.csv")
    features = []
    for p, n in notes.items():
        for c in n["courts"]:
            lat, lon = utm_to_latlon(c["e"], c["n"])
            features.append({"type": "Feature", "geometry": {"type": "Point", "coordinates": [round(lon, 7), round(lat, 7)]},
                             "properties": {"tile": p, "unsure": c["unsure"], "stratum": by_path.get(p, {}).get("stratum")}})
    (d / "courts.geojson").write_text(json.dumps({"type": "FeatureCollection", "features": features}))
    print(f"written: {d / 'estimate.json'}, {d / 'reviewed_tiles.csv'}, {d / 'courts.geojson'} ({len(features)} courts)")


# --------------------------------------------------------------------------
# review server
# --------------------------------------------------------------------------
class Review:
    def __init__(self, d):
        self.dir = d
        self.plan, self.meta = load_plan(d)
        self.queue = self.plan.filter(pl.col("order").is_not_null()).sort("order").rows(named=True)
        self.notes = load_annotations(d)
        self.osm = np.array(osm_points(), dtype=float).reshape(-1, 2)
        self.boundary = boundary_segments()
        self.lock = threading.Lock()

    def next_unreviewed(self, after=0):
        for row in self.queue[after:]:
            if row["path"] not in self.notes:
                return row["order"]
        return None

    def state(self):
        with self.lock:
            return {"next": self.next_unreviewed(), "total": len(self.queue), "estimate": estimate(self.plan, clean_marks(self.notes, self.boundary)[0])}

    def _frame(self, row):
        """UTM of the image's top left corner, and the conversion from UTM to image pixels."""
        left = row["e_min"] - MARGIN_PX * RES
        top = row["n_min"] + TILE_M + MARGIN_PX * RES
        return left, top, lambda e, n: ((e - left) / RES, (top - n) / RES)

    def row(self, order):
        if not 1 <= int(order) <= len(self.queue):
            raise IndexError(f"tile {order} is not in the plan (1 to {len(self.queue)})")
        return self.queue[int(order) - 1]

    def tile(self, order):
        row = self.row(order)
        size = TILE_PX + 2 * MARGIN_PX
        left, top, to_px = self._frame(row)
        right, bottom = left + size * RES, top - size * RES
        b = self.boundary
        near = ((np.maximum(b[:, 0], b[:, 2]) >= left) & (np.minimum(b[:, 0], b[:, 2]) <= right)
                & (np.maximum(b[:, 1], b[:, 3]) >= bottom) & (np.minimum(b[:, 1], b[:, 3]) <= top))
        e0, n0 = row["e_min"], row["n_min"]
        crosses = ((np.maximum(b[:, 0], b[:, 2]) >= e0) & (np.minimum(b[:, 0], b[:, 2]) <= e0 + TILE_M)
                   & (np.maximum(b[:, 1], b[:, 3]) >= n0) & (np.minimum(b[:, 1], b[:, 3]) <= n0 + TILE_M))
        o = self.osm
        osm = o[(o[:, 0] >= left) & (o[:, 0] <= right) & (o[:, 1] >= bottom) & (o[:, 1] <= top)]
        note = self.notes.get(row["path"])
        return {"order": order, "total": len(self.queue), "path": row["path"], "stratum": row["stratum"],
                "size": size, "margin": MARGIN_PX, "tile_px": TILE_PX, "border": bool(crosses.any()),
                "boundary": [[*to_px(s[0], s[1]), *to_px(s[2], s[3])] for s in b[near]],
                "osm": [list(to_px(e, n)) for e, n in osm],
                "status": note["status"] if note else None,
                "courts": [[c["x"] + MARGIN_PX, c["y"] + MARGIN_PX, c["unsure"]] for c in note["courts"]] if note else [],
                "prefetch": self.next_unreviewed(order)}

    def image(self, order):
        """The tile with MARGIN_PX of its neighbours around it, as a JPEG."""
        row = self.row(order)
        size = TILE_PX + 2 * MARGIN_PX
        canvas = Image.new("RGB", (size, size), (70, 70, 70))
        for de in (-1, 0, 1):
            for dn in (-1, 0, 1):
                e, n = row["e_min"] + de * TILE_M, row["n_min"] + dn * TILE_M
                path = SP_DIR / "tiles" / str(n) / f"{e}_{n}.jpg"
                if path.exists():
                    with Image.open(path) as im:
                        canvas.paste(im.convert("RGB"), (MARGIN_PX + de * TILE_PX, MARGIN_PX - dn * TILE_PX))
        buf = BytesIO()
        canvas.save(buf, "JPEG", quality=90)
        return buf.getvalue()

    def save(self, body):
        row = self.row(body["order"])
        status = body.get("status", "ok")
        if status not in ("ok", "unusable"):
            raise ValueError(f"unknown status {status!r}")
        courts = []
        for c in body.get("courts", []) if status == "ok" else []:
            x, y = float(c["x"]) - MARGIN_PX, float(c["y"]) - MARGIN_PX
            if 0 <= x < TILE_PX and 0 <= y < TILE_PX:  # only centers inside the tile count
                courts.append({"x": round(x, 1), "y": round(y, 1), "e": round(row["e_min"] + x * RES, 2),
                               "n": round(row["n_min"] + TILE_M - y * RES, 2), "unsure": bool(c.get("unsure"))})
        rec = {"path": row["path"], "order": row["order"], "stratum": row["stratum"], "status": status,
               "courts": courts, "saved": datetime.now().isoformat(timespec="seconds")}
        with self.lock:
            with open(self.dir / "annotations.jsonl", "a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")
                f.flush()
                os.fsync(f.fileno())
            self.notes[row["path"]] = rec
        return self.state()


class Handler(BaseHTTPRequestHandler):
    def _send(self, code, body, ctype):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, obj, code=200):
        self._send(code, json.dumps(obj).encode(), "application/json")

    def do_GET(self):
        app, url = self.server.app, urlparse(self.path)
        q = parse_qs(url.query)
        try:
            if url.path == "/":
                self._send(200, PAGE.encode(), "text/html; charset=utf-8")
            elif url.path == "/api/state":
                self._json(app.state())
            elif url.path == "/api/tile":
                self._json(app.tile(int(q["order"][0])))
            elif url.path == "/img":
                self._send(200, app.image(int(q["order"][0])), "image/jpeg")
            else:
                self._json({"error": "not found"}, 404)
        except (KeyError, ValueError, IndexError) as exc:
            self._json({"error": str(exc)}, 400)

    def do_POST(self):
        try:
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
            if urlparse(self.path).path != "/api/save":
                return self._json({"error": "not found"}, 404)
            self._json(self.server.app.save(body))
        except (KeyError, ValueError, IndexError) as exc:
            self._json({"error": str(exc)}, 400)

    def log_message(self, *_):
        pass  # keep the terminal quiet


def cmd_serve(args):
    app = Review(Path(args.dir))
    server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    server.app = app
    done = sum(1 for r in app.queue if r["path"] in app.notes)
    print(f"{done} of {len(app.queue)} planned tiles reviewed. Open http://127.0.0.1:{args.port} "
          "(Ctrl+C to stop; every save is already on disk)", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


PAGE = r"""<!doctype html>
<html><head><meta charset="utf-8"><title>Tennis courts of São Paulo: review</title>
<style>
  body { margin: 0; display: flex; height: 100vh; background: #1e1e1e; color: #ddd;
         font: 14px -apple-system, system-ui, sans-serif; }
  #view { flex: 1; overflow: auto; }
  #stage { position: relative; display: inline-block; }
  #stage img { display: block; height: calc(100vh - 4px); }
  #stage.zoom img { height: auto; }
  #stage svg { position: absolute; left: 0; top: 0; width: 100%; height: 100%; cursor: crosshair; }
  #panel { width: 360px; padding: 10px 14px; background: #282828; overflow: auto; }
  h2 { font-size: 17px; margin: 4px 0 8px; } h3 { font-size: 14px; margin: 14px 0 4px; color: #aaa; }
  .big { font-size: 30px; font-weight: 600; margin: 6px 0; }
  .warn { background: #5a2d6e; padding: 6px; border-radius: 4px; margin: 6px 0; }
  .status { color: #9c9; } .muted { color: #999; font-size: 12px; }
  button { margin: 3px 2px; padding: 6px 8px; background: #3a3a3a; color: #eee; border: 1px solid #555;
           border-radius: 4px; cursor: pointer; } button:hover { background: #4a4a4a; }
  table { border-collapse: collapse; font-size: 12px; width: 100%; }
  td, th { padding: 2px 4px; text-align: right; } td:first-child, th:first-child { text-align: left; }
  #flash { position: fixed; top: 10px; left: 10px; background: #a33; color: #fff; padding: 8px 12px;
           border-radius: 4px; display: none; }
  .help li { margin-bottom: 4px; }
  kbd { background: #444; border-radius: 3px; padding: 0 4px; }
</style></head>
<body>
<div id="view"><div id="stage"><img id="img" alt=""><svg id="ov" preserveAspectRatio="none"></svg></div></div>
<div id="panel">
  <h2>Tennis courts of São Paulo</h2>
  <div id="tileinfo"></div>
  <div class="big" id="count"></div>
  <div id="warn"></div>
  <div>
    <button onclick="save('ok')">Save &amp; next <kbd>Enter</kbd></button>
    <button onclick="save('unusable')">Can't tell <kbd>U</kbd></button><br>
    <button onclick="go(cur.order - 1)">&#9664; Previous <kbd>&larr;</kbd></button>
    <button onclick="go(cur.order + 1)">Next &#9654; <kbd>&rarr;</kbd></button>
    <button onclick="toggleZoom()">Zoom <kbd>Z</kbd></button>
    <button onclick="toggleOsm()">OSM <kbd>O</kbd></button>
  </div>
  <h3>Estimate</h3><div id="est"></div>
  <h3>Progress</h3><table id="prog"></table>
  <h3>How to count</h3>
  <ul class="help">
    <li>Click the <b>center</b> of every tennis court whose center is inside the <b style="color:#ffd400">yellow frame</b>
        and, on border tiles, inside the <b style="color:#ff3cff">magenta city limit</b>. The darker margin is context only.</li>
    <li>Count every court on its own, also courts side by side. Clay, hard or grass: all count.</li>
    <li>Do not count beach tennis (sand), padel (small, with walls) or multi-sport courts without tennis lines.
        Courts under a roof cannot be seen: they are not counted.</li>
    <li><kbd>Shift</kbd>+click: a court you are unsure about. Click a mark to remove it; <kbd>Backspace</kbd> removes the last one.</li>
    <li><span style="color:#ff8c00">Orange crosses</span>: courts in OSM, which may be missing, misplaced or gone. Check the image.</li>
    <li>No court in the tile? Just press <kbd>Enter</kbd>. Clouds or a broken image: <kbd>U</kbd>.</li>
  </ul>
  <p class="muted">Every save is written to review/annotations.jsonl at once. The estimate is valid whenever you
  stop: the tiles of the different strata come interleaved.</p>
</div>
<div id="flash"></div>
<script>
let cur = null, courts = [], state = null, showOsm = true, saving = false;
const img = document.getElementById('img'), ov = document.getElementById('ov'), stage = document.getElementById('stage');
const fmt = v => Math.round(v).toLocaleString('en-US');

async function api(path, body) {
  const opts = body ? {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(body)} : {};
  const r = await fetch(path, opts);
  if (!r.ok) throw new Error((await r.json()).error || r.statusText);
  return r.json();
}

function flash(msg) {
  const f = document.getElementById('flash');
  f.textContent = msg; f.style.display = 'block';
  clearTimeout(flash.t); flash.t = setTimeout(() => f.style.display = 'none', 2500);
}

async function go(order) {
  if (!state || order < 1 || order > state.total) return;
  cur = await api('/api/tile?order=' + order);
  courts = cur.courts.map(c => [c[0], c[1], c[2]]);
  img.src = '/img?order=' + order;
  ov.setAttribute('viewBox', `0 0 ${cur.size} ${cur.size}`);
  document.getElementById('view').scrollTo(0, 0);
  draw(); info();
  if (cur.prefetch) new Image().src = '/img?order=' + cur.prefetch;
}

function draw() {
  const s = cur.size, m = cur.margin, t = cur.tile_px;
  let h = `<path d="M0 0H${s}V${s}H0Z M${m} ${m}V${m + t}H${m + t}V${m}Z" fill="rgba(0,0,0,0.45)" fill-rule="evenodd"/>`;
  h += `<rect x="${m}" y="${m}" width="${t}" height="${t}" fill="none" stroke="#ffd400" stroke-width="3"/>`;
  for (const [x1, y1, x2, y2] of cur.boundary)
    h += `<line x1="${x1}" y1="${y1}" x2="${x2}" y2="${y2}" stroke="#ff3cff" stroke-width="4"/>`;
  if (showOsm) for (const [x, y] of cur.osm)
    h += `<path d="M${x - 12} ${y}H${x + 12}M${x} ${y - 12}V${y + 12}" stroke="#ff8c00" stroke-width="4"/>`;
  courts.forEach(([x, y, u], i) => {
    const c = u ? '#b6ff00' : '#00e5ff';
    h += `<circle cx="${x}" cy="${y}" r="22" fill="none" stroke="${c}" stroke-width="5"/>` +
         `<text x="${x + 26}" y="${y - 20}" fill="${c}" font-size="30" font-weight="700">${i + 1}${u ? '?' : ''}</text>`;
  });
  ov.innerHTML = h;
}

function info() {
  const sure = courts.filter(c => !c[2]).length, unsure = courts.length - sure;
  const st = cur.status ? `<span class="status">saved (${cur.status === 'ok' ? 'reviewed' : "can't tell"})</span>` : 'not reviewed yet';
  document.getElementById('tileinfo').innerHTML =
    `Tile ${cur.order} of ${cur.total} &middot; ${cur.stratum} &middot; ${st}<div class="muted">${cur.path}</div>`;
  document.getElementById('count').textContent = `${sure} court${sure === 1 ? '' : 's'}` + (unsure ? ` + ${unsure}?` : '');
  document.getElementById('warn').innerHTML = cur.border ?
    '<div class="warn">Border tile: count only courts inside the magenta city limit.</div>' : '';
  if (!state) return;
  const e = state.estimate;
  let est = `<div>Courts marked so far: <b>${fmt(e.found)}</b>${e.found_unsure ? ` (+${e.found_unsure} unsure)` : ''},
             in ${fmt(e.reviewed)} of ${fmt(e.planned)} planned tiles</div>`;
  if (e.difference) {
    const ci = e.difference.ci ? ` <span class="muted">(roughly ${fmt(e.difference.ci[0])}&ndash;${fmt(e.difference.ci[1])};
               the estimate command gives the final interval)</span>` : '';
    est += `<div class="big">&asymp; ${fmt(e.difference.total)}</div><div>courts in the city${ci}</div>`;
    if (e.difference_with_unsure) est += `<div class="muted">counting the unsure ones too: ${fmt(e.difference_with_unsure.total)}</div>`;
  } else {
    est += '<div class="muted">The estimate appears once every stratum has reviewed tiles.</div>';
  }
  for (const w of e.warnings) est += `<div class="muted">&#9888; ${w}</div>`;
  document.getElementById('est').innerHTML = est;
  let rows = '<tr><th>stratum</th><th>tiles</th><th>reviewed</th><th>with courts</th><th>courts</th></tr>';
  for (const s of e.strata)
    rows += `<tr><td>${s.name}</td><td>${fmt(s.tiles)}</td><td>${fmt(s.reviewed + s.unusable)} / ${fmt(s.planned)}</td>` +
            `<td>${s.tiles_with_courts}</td><td>${s.courts}</td></tr>`;
  document.getElementById('prog').innerHTML = rows;
}

ov.addEventListener('click', ev => {
  if (!cur) return;
  const r = ov.getBoundingClientRect();
  const x = (ev.clientX - r.left) * cur.size / r.width, y = (ev.clientY - r.top) * cur.size / r.height;
  const hit = courts.findIndex(([cx, cy]) => Math.hypot(cx - x, cy - y) < 26);
  if (hit >= 0) courts.splice(hit, 1);
  else if (x < cur.margin || y < cur.margin || x >= cur.margin + cur.tile_px || y >= cur.margin + cur.tile_px)
    return flash('Only courts whose center is inside the yellow frame count here');
  else courts.push([x, y, ev.shiftKey]);
  draw(); info();
});

async function save(status) {
  if (saving || !cur) return;
  saving = true;
  try {
    state = await api('/api/save', {order: cur.order, status, courts: courts.map(([x, y, u]) => ({x, y, unsure: u}))});
    if (state.next) await go(state.next);
    else { cur.status = status; info(); flash('Every planned tile is reviewed. Run the estimate command for the final numbers.'); }
  } catch (err) { flash('Not saved: ' + err.message); }
  finally { saving = false; }
}

function toggleZoom() { stage.classList.toggle('zoom'); }
function toggleOsm() { showOsm = !showOsm; draw(); }

document.addEventListener('keydown', ev => {
  if (!cur || ev.metaKey || ev.ctrlKey) return;
  const k = ev.key.toLowerCase();
  if (ev.key === 'Enter' || ev.key === ' ') { ev.preventDefault(); save('ok'); }
  else if (k === 'u') save('unusable');
  else if (ev.key === 'Backspace') { ev.preventDefault(); courts.pop(); draw(); info(); }
  else if (ev.key === 'ArrowLeft') { ev.preventDefault(); go(cur.order - 1); }
  else if (ev.key === 'ArrowRight') { ev.preventDefault(); go(cur.order + 1); }
  else if (k === 'z') toggleZoom();
  else if (k === 'o') toggleOsm();
});

(async () => {
  state = await api('/api/state');
  await go(state.next || 1);
})();
</script>
</body></html>
"""


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)
    p = sub.add_parser("plan", help="choose and order the tiles to review")
    p.add_argument("--predictions", nargs="+", type=Path, required=True,
                   help="predictions.csv of runs with --test-city sp; several are averaged (an ensemble)")
    p.add_argument("--census-top", type=int, default=1000, help="the tiles of highest P(court) that are all reviewed")
    p.add_argument("--bands", nargs="+", default=["3000:600", "8000:600", "end:800"],
                   help="last rank of each band and how many of its tiles to review, e.g. 3000:600 ... end:800")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--force", action="store_true", help="replace an existing plan")
    s = sub.add_parser("serve", help="the review page")
    s.add_argument("--port", type=int, default=8765)
    e = sub.add_parser("estimate", help="number of courts, with intervals; writes reviewed_tiles.csv and courts.geojson")
    e.add_argument("--boot", type=int, default=2000, help="bootstrap replicates (0: normal interval only)")
    for q in (p, s, e):
        q.add_argument("--dir", default=str(REPO / "review"), help="folder of the plan and the annotations")
    args = ap.parse_args()
    {"plan": cmd_plan, "serve": cmd_serve, "estimate": cmd_estimate}[args.command](args)


if __name__ == "__main__":
    main()
