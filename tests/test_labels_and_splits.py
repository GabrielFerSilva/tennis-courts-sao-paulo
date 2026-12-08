"""Tile labels from OpenStreetMap and the train / validation / test split: São Paulo is never
trained on, and no training tile is closer than the buffer to a test or validation tile."""
import json

import polars as pl

import download_ortofotos as dl
import review_courts as rc
import train
from preprocessing_data import get_image_labels

TILE = dl.TILE_M
FINAL_RUN = train.REPO / "experiments" / "final" / "rj_sp-state_seed0"


def write_index(path, cells):
    """A tile index like indice_tiles.csv, for the grid cells (i, j)."""
    pl.DataFrame([{"arquivo": dl.tile_relpath(i * TILE, j * TILE), "e_min": i * TILE, "n_min": j * TILE,
                   "e_max": (i + 1) * TILE, "n_max": (j + 1) * TILE} for i, j in cells]).write_csv(path)


def osm_point(i, j, de=TILE / 2, dn=TILE / 2):
    """lat, lon of the point (de, dn) metres from the lower left corner of grid cell (i, j)."""
    lat, lon = dl.utm_to_latlon(i * TILE + de, j * TILE + dn)
    return {"lat": lat, "lon": lon}


def test_a_tile_is_positive_when_it_holds_the_center_of_an_osm_tennis_court(tmp_path):
    cells = [(1300, 28900), (1301, 28900), (1300, 28901), (1301, 28901)]
    write_index(tmp_path / "index.csv", cells)
    elements = [
        {"type": "node", "id": 1, "tags": {"sport": "tennis"}, **osm_point(1300, 28900)},
        # a way has its center; this one is 1 m inside the corner of its tile
        {"type": "way", "id": 2, "tags": {"sport": "tennis"}, "center": osm_point(1301, 28901, de=1, dn=TILE - 1)},
        {"type": "way", "id": 3, "tags": {"sport": "soccer"}, "center": osm_point(1301, 28900)},
    ]
    (tmp_path / "courts.json").write_text(json.dumps({"elements": elements}))
    labels = pl.read_csv(get_image_labels(None, tmp_path / "courts.json", tmp_path / "index.csv"))
    got = {(e // TILE, n // TILE): y for e, n, y in labels.select("e_min", "n_min", "label").iter_rows()}
    assert got == {(1300, 28900): 1, (1301, 28900): 0, (1300, 28901): 0, (1301, 28901): 1}


def test_training_labels_and_review_plan_count_the_same_osm_tiles(tmp_path):
    """The positive tiles of the training labels are the tiles in which the review counts OSM courts."""
    (tmp_path / "index.csv").write_bytes(rc.SP_INDEX.read_bytes())  # get_image_labels writes next to it
    labels = pl.read_csv(get_image_labels(None, rc.SP_COURTS, tmp_path / "index.csv"))
    positives = set(labels.filter(pl.col("label") == 1)["arquivo"])
    in_review = {p.removeprefix("data/ortofotos_2023_2024/")
                 for p in rc.load_sp_tiles().filter(pl.col("osm_courts") > 0)["path"]}
    plan_meta = json.loads((rc.REPO / "review" / "plan.json").read_text())
    assert positives == in_review
    assert len(positives) == sum(s["osm_tiles"] for s in plan_meta["strata"].values())


def grid(city, cells):
    return [{"path": f"data/{city}/{dl.tile_relpath(i * TILE, j * TILE)}", "city": city,
             "e_min": i * TILE, "n_min": j * TILE, "label_osm": 0} for i, j in cells]


def test_split_buffer_and_shared_tiles():
    """A 4 x 4 test city with a training city next to it, and a validation city with another
    training city next to it. A tile k cells away is (k - 1) * 256 m away, edge to edge, so with a
    2,048 m buffer the tiles 1 to 8 cells away are excluded and the ones 9 cells away train."""
    rows = (grid("test_city", [(i, j) for i in range(0, 4) for j in range(4)])
            + grid("neighbour", [(i, j) for i in range(3, 24) for j in range(4)])  # column 3 is shared
            + grid("val_city", [(i, j) for i in range(100, 104) for j in range(4)])
            + grid("other", [(i, j) for i in range(80, 100) for j in range(4)]))
    tiles = train.assign_splits(pl.DataFrame(rows), block_m=2048, test_city="test_city", seed=0,
                                val_cities=["val_city"], buffer_m=2048)
    split = {(c, e // TILE, n // TILE): s for c, e, n, s in tiles.select("city", "e_min", "n_min", "split").iter_rows()}

    assert tiles.height == len(rows) - 4  # each shared tile is kept once
    assert all(split[("test_city", i, j)] == "test" for i in range(4) for j in range(4))
    assert all(("neighbour", 3, j) not in split for j in range(4))  # kept as a tile of the test city
    assert {split[("neighbour", i, j)] for i in range(4, 12) for j in range(4)} == {"excluded"}
    assert {split[("neighbour", i, j)] for i in range(12, 24) for j in range(4)} == {"train"}
    assert all(split[("val_city", i, j)] == "val" for i in range(100, 104) for j in range(4))
    assert {split[("other", i, j)] for i in range(92, 100) for j in range(4)} == {"excluded"}
    assert {split[("other", i, j)] for i in range(80, 92) for j in range(4)} == {"train"}


def test_split_of_the_final_models_never_trains_on_sao_paulo():
    """The split of the final models, rebuilt from the committed tile indexes, is the one in their
    predictions.csv: São Paulo is the test set and Rio Preto the validation set, whole, and every
    training city is more than the buffer away from both."""
    cfg = json.loads((FINAL_RUN / "config.json").read_text())
    assert cfg["test_city"] == "sp" and "sp" not in cfg["cities"] + cfg["val_cities"]
    frames = []
    for city in [cfg["test_city"], *cfg["val_cities"], *cfg["cities"]]:
        index = train.CITIES[city]["index"]
        folder = index.parent.relative_to(train.REPO).as_posix()
        frames.append(pl.read_csv(index).select(
            pl.concat_str([pl.lit(folder + "/"), pl.col("arquivo")]).alias("path"),
            pl.lit(city).alias("city"), "e_min", "n_min", pl.lit(0, dtype=pl.Int8).alias("label_osm")))
    tiles = train.assign_splits(pl.concat(frames), cfg["block_m"], cfg["test_city"], seed=cfg["seed"],
                                val_cities=cfg["val_cities"], buffer_m=cfg["buffer_m"])

    saved = pl.read_csv(FINAL_RUN / "predictions.csv")
    for s in ("test", "val"):
        assert set(tiles.filter(pl.col("split") == s)["path"]) == set(saved.filter(pl.col("split") == s)["path"])
    assert set(tiles.filter(pl.col("split") == "test")["city"]) == {"sp"}
    assert set(tiles.filter(pl.col("split") == "train")["city"]) == set(cfg["cities"])

    # The edge-to-edge gap between the bounding boxes of two sets of tiles is a lower bound of
    # the gap between any two of their tiles.
    def box(d):
        return d["e_min"].min(), d["n_min"].min(), d["e_min"].max() + TILE, d["n_min"].max() + TILE
    for city in cfg["cities"]:
        e0, n0, e1, n1 = box(tiles.filter((pl.col("city") == city) & (pl.col("split") == "train")))
        for held_out in tiles.filter(pl.col("split").is_in(["test", "val"])).partition_by("city"):
            f0, m0, f1, m1 = box(held_out)
            assert max(f0 - e1, e0 - f1, m0 - n1, n0 - m1) >= cfg["buffer_m"]
