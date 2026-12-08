"""Coordinates and the tile grid, on which every label, split and review mark depends."""
import polars as pl
import pytest

import download_ortofotos as dl
import predict

# SIRGAS 2000 (EPSG:4674) -> UTM 23S (EPSG:31983), computed once with PROJ 9.8.1 (pyproj 3.8.0).
# pyproj is not a dependency of the project, so the values are written here.
PROJ_REFERENCE = {
    "praca_da_se": (-23.5503, -46.6339, 333226.4089, 7394609.7683),
    "rio_candelaria": (-22.9068, -43.1729, 687394.5933, 7465634.1278),
    "rio_preto_4deg_west": (-20.8113, -49.3758, 44325.7677, 7692545.4856),
    "equator_3deg_east": (0.0, -42.0, 833978.5569, 10000000.0),
}
DEMO_POINT = (-23.5791, -46.6873)  # the default point of scripts/run_pipeline.sh, in Pinheiros


@pytest.mark.parametrize("lat, lon, east, north", PROJ_REFERENCE.values(), ids=PROJ_REFERENCE.keys())
def test_latlon_to_utm_matches_proj(lat, lon, east, north):
    e, n = dl.latlon_to_utm(lat, lon)
    assert e == pytest.approx(east, abs=1e-3)  # 1 mm
    assert n == pytest.approx(north, abs=1e-3)


@pytest.mark.parametrize("lat, lon, east, north", PROJ_REFERENCE.values(), ids=PROJ_REFERENCE.keys())
def test_utm_round_trip(lat, lon, east, north):
    assert dl.utm_to_latlon(*dl.latlon_to_utm(lat, lon)) == pytest.approx((lat, lon), abs=1e-8)  # about 1 mm


def test_tile_plan_is_rebuilt_from_the_city_limit(tmp_path):
    """The São Paulo tiles are the 256 m grid cells that touch the IBGE city limit, nearest to the
    city center first: the committed plano_tiles.csv."""
    sp = dl.CITIES["sp"]
    boundary = "limite_municipio_sp_ibge_3550308.geojson"
    (tmp_path / boundary).write_bytes((sp["out"] / boundary).read_bytes())
    tiles = dl.plan_tiles({**sp, "out": tmp_path}, "sp")
    committed = pl.read_csv(sp["out"] / "plano_tiles.csv")
    assert len(tiles) == committed.height == 24_071
    assert tiles == list(zip(committed["e_min"], committed["n_min"]))


def test_tile_index_matches_the_plan():
    sp = dl.CITIES["sp"]
    plan = pl.read_csv(sp["out"] / "plano_tiles.csv")
    index = pl.read_csv(sp["out"] / "indice_tiles.csv")
    assert set(index["arquivo"]) == set(plan["arquivo"])
    assert all(dl.tile_relpath(e, n) == f for f, e, n in index.select("arquivo", "e_min", "n_min").iter_rows())
    assert ((index["e_max"] - index["e_min"]) == dl.TILE_M).all()
    assert ((index["n_max"] - index["n_min"]) == dl.TILE_M).all()


def test_world_file_points_at_the_center_of_the_upper_left_pixel():
    values = [float(v) for v in dl.world_file_text(333056, 7394560).split()]
    assert values == [0.25, 0.0, 0.0, -0.25, 333056.125, 7394815.875]


def test_demo_point_touches_a_block_of_nine_tiles():
    tiles = predict.tiles_around("sp", *DEMO_POINT, radius=200)
    assert len(tiles) == 9
    assert len({e for e, _ in tiles}) == len({n for _, n in tiles}) == 3
