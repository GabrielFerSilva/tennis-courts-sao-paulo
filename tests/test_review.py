"""The count: the review plan, the two rules on the marks and the estimator, on small made-up
cases with known answers and on the real review of São Paulo."""
import argparse
import itertools
import json
from collections import Counter

import numpy as np
import polars as pl
import pytest

import review_courts as rc

REVIEW = rc.REPO / "review"


# --------------------------------------------------------------------------
# the city limit and the two rules on the marks
# --------------------------------------------------------------------------
def polygon(*corners):
    """The segments (e1, n1, e2, n2) of a closed polygon, as boundary_segments gives the city limit."""
    ring = [*corners, corners[0]]
    return np.array([(*a, *b) for a, b in zip(ring, ring[1:])], dtype=float)


def test_inside_city_on_a_concave_limit():
    l_shape = polygon((0, 0), (1000, 0), (1000, 400), (400, 400), (400, 1000), (0, 1000))
    assert rc.inside_city(200, 700, l_shape)
    assert rc.inside_city(700, 200, l_shape)
    assert not rc.inside_city(700, 700, l_shape)  # in the notch
    assert not rc.inside_city(1500, 200, l_shape)


A = "data/ortofotos_2023_2024/tiles/7000064/256000_7000064.jpg"  # tile A and its east neighbour B:
B = "data/ortofotos_2023_2024/tiles/7000064/256256_7000064.jpg"  # their common edge is e = 256256
N = 7000100
CITY = polygon((255000, 6999000), (258000, 6999000), (258000, 7001000), (255000, 7001000))


def note(path, *marks):
    return {"path": path, "status": "ok", "courts": [{"e": e, "n": n, "unsure": False} for e, n in marks]}


def test_a_court_clicked_in_two_tiles_counts_once_in_the_tile_of_its_center():
    # 5 m apart across the edge; the midpoint, 256255.5, is in A
    kept, left_out = rc.clean_marks({A: note(A, (256253, N)), B: note(B, (256258, N))}, CITY)
    assert len(kept[A]["courts"]) == 1 and kept[B]["courts"] == []
    assert left_out == [{"tile": B, "e": 256258, "n": N, "rule": "same court twice", "counted_in": A}]
    # 6 m apart; the midpoint, 256257, is in B
    kept, _ = rc.clean_marks({A: note(A, (256254, N)), B: note(B, (256260, N))}, CITY)
    assert kept[A]["courts"] == [] and len(kept[B]["courts"]) == 1


def test_courts_side_by_side_are_two_courts():
    kept, left_out = rc.clean_marks({A: note(A, (256100, N), (256115, N))}, CITY)  # 15 m apart
    assert len(kept[A]["courts"]) == 2 and left_out == []


def test_a_mark_outside_the_city_is_left_out():
    city = polygon((255000, 6999000), (256200, 6999000), (256200, 7001000), (255000, 7001000))  # crosses A
    marks = {A: note(A, (256100, N), (256230, N))}
    kept, left_out = rc.clean_marks(marks, city)
    assert kept[A]["courts"] == [{"e": 256100, "n": N, "unsure": False}]
    assert [r["rule"] for r in left_out] == ["outside the city"]
    kept, left_out = rc.clean_marks(marks, city_limit=False)  # as review_labels.py uses it
    assert len(kept[A]["courts"]) == 2 and left_out == []


def test_the_last_save_of_a_tile_wins(tmp_path):
    saves = [note("a"), note("b", (1, 1)), note("a", (2, 2))]
    (tmp_path / "annotations.jsonl").write_text("\n".join(json.dumps(s) for s in saves) + "\n\n")
    notes = rc.load_annotations(tmp_path)
    assert set(notes) == {"a", "b"} and notes["a"]["courts"] == [{"e": 2, "n": 2, "unsure": False}]


def test_parse_bands():
    assert rc.parse_bands(["3000:600", "8000:600", "end:800"], 24071) == [(3000, 600), (8000, 600), (24071, 800)]


# --------------------------------------------------------------------------
# the estimator, on a plan of 12 tiles
# --------------------------------------------------------------------------
def make_plan(strata):
    """strata: [(name, [OSM courts of each tile])] in rank order. Every tile is planned."""
    rows = []
    for name, osm in strata:
        for x in osm:
            k = len(rows) + 1
            rows.append({"order": k, "path": f"t{k}", "stratum": name, "rank": k, "prob": 1 / k, "osm_courts": x})
    return pl.DataFrame(rows)


def answers(courts):
    """{tile: courts marked} as review_courts saves the answers."""
    return {p: {"path": p, "status": "ok", "courts": [{"e": 0, "n": 0, "unsure": False}] * k} for p, k in courts.items()}


PLAN = make_plan([("census", [1, 0, 2]), ("band1", [1, 0, 0, 0, 1]), ("band2", [0, 0, 0, 0])])
CENSUS, BAND1, BAND2 = ["t1", "t2", "t3"], ["t4", "t5", "t6", "t7", "t8"], ["t9", "t10", "t11", "t12"]
SAMPLE = answers({"t1": 1, "t2": 1, "t3": 2, "t4": 1, "t5": 1, "t9": 0, "t10": 0})


def test_estimators_by_hand():
    res = rc.estimate(PLAN, SAMPLE)
    # expansion: the census, known exactly (4), plus 5 tiles x 1 court per reviewed tile in band 1
    assert res["expansion"]["total"] == pytest.approx(4 + 5 * 1 + 4 * 0)
    assert res["expansion"]["se"] == 0  # both bands gave the same answer in every reviewed tile
    # difference: the 5 OSM courts, plus the courts missing from OSM: 1 in the census and
    # 5 x mean(1 - 1, 1 - 0) in band 1
    assert res["difference"]["total"] == pytest.approx(5 + 1 + 5 * 0.5)
    # only band 1 varies: N^2 (1 - n / N) s^2 / n, with s^2 = 0.5
    assert res["difference"]["se"] == pytest.approx(np.sqrt(5 ** 2 * (1 - 2 / 5) * 0.5 / 2))
    assert [s["estimated_courts"] for s in res["strata"]] == pytest.approx([4, 4.5, 0])


def test_unsure_courts_count_only_in_the_estimates_with_unsure():
    notes = {**SAMPLE, "t1": {**SAMPLE["t1"], "courts": SAMPLE["t1"]["courts"] + [{"e": 0, "n": 0, "unsure": True}]}}
    res = rc.estimate(PLAN, notes)
    assert res["found_unsure"] == 1
    assert res["expansion_with_unsure"]["total"] - res["expansion"]["total"] == pytest.approx(1)
    assert res["difference"]["total"] == pytest.approx(rc.estimate(PLAN, SAMPLE)["difference"]["total"])


def test_unusable_tiles_are_not_counted_as_empty():
    notes = {**SAMPLE, "t6": {"path": "t6", "status": "unusable", "courts": []}}
    res = rc.estimate(PLAN, notes)
    band1 = next(s for s in res["strata"] if s["name"] == "band1")
    assert (band1["reviewed"], band1["unusable"]) == (2, 1)
    assert res["expansion"]["total"] == pytest.approx(9)


def test_no_estimate_until_every_stratum_has_reviewed_tiles():
    res = rc.estimate(PLAN, answers({"t1": 1, "t2": 1, "t3": 2, "t4": 1}))
    assert res["difference"] is None and res["expansion"] is None


def test_estimators_are_unbiased_over_every_possible_sample():
    """Over all 10 x 6 equally likely samples of 2 tiles per band, the mean of each estimate is the
    true number of courts: both estimators are unbiased."""
    truth = dict(zip(CENSUS + BAND1 + BAND2, [1, 1, 2, 2, 0, 0, 3, 1, 0, 0, 1, 0]))
    totals = {"difference": [], "expansion": []}
    for s1, s2 in itertools.product(itertools.combinations(BAND1, 2), itertools.combinations(BAND2, 2)):
        res = rc.estimate(PLAN, answers({p: truth[p] for p in CENSUS + list(s1) + list(s2)}))
        for kind, values in totals.items():
            values.append(res[kind]["total"])
    for values in totals.values():
        assert len(values) == 60 and np.mean(values) == pytest.approx(sum(truth.values()))


def test_bootstrap_interval_is_reproducible_and_holds_the_estimate():
    a = rc.estimate(PLAN, SAMPLE, boot=500, seed=1)["difference"]
    assert a["bootstrap_ci"] == rc.estimate(PLAN, SAMPLE, boot=500, seed=1)["difference"]["bootstrap_ci"]
    assert a["bootstrap_ci"][0] <= a["total"] <= a["bootstrap_ci"][1]


# --------------------------------------------------------------------------
# the real review of São Paulo
# --------------------------------------------------------------------------
def test_the_review_plan_is_rebuilt_byte_for_byte(tmp_path):
    """From the scores of the three final models and the settings saved in plan.json."""
    meta = json.loads((REVIEW / "plan.json").read_text())
    rc.cmd_plan(argparse.Namespace(dir=tmp_path, force=False, predictions=[rc.REPO / p for p in meta["predictions"]],
                                   census_top=meta["census_top"], bands=meta["bands"], seed=meta["seed"]))
    assert (tmp_path / "plan.csv").read_bytes() == (REVIEW / "plan.csv").read_bytes()


def test_the_review_gives_the_published_count():
    plan, _ = rc.load_plan(REVIEW)
    raw = rc.load_annotations(REVIEW)
    notes, left_out = rc.clean_marks(raw)
    assert Counter(r["rule"] for r in left_out) == {"same court twice": 21, "outside the city": 7}

    res = rc.estimate(plan, notes, boot=2000, seed=0)  # as review_courts.py estimate runs it
    assert res["reviewed"] == res["planned"] == 3076
    assert res["found"] == 1251
    assert round(res["difference"]["total"]) == 1420
    assert [round(v) for v in res["difference"]["bootstrap_ci"]] == [1341, 1507]
    assert round(rc.estimate(plan, raw)["difference"]["total"]) == 1460  # every mark as given

    published = json.loads((REVIEW / "estimate.json").read_text())
    assert res["difference"]["total"] == pytest.approx(published["difference"]["total"])
    assert res["difference"]["bootstrap_ci"] == pytest.approx(published["difference"]["bootstrap_ci"])
