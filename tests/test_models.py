"""The architectures and the published checkpoints of the three final models."""
import types

import polars as pl
import pytest
import torch

import predict
import train

FINAL = sorted((train.REPO / "experiments" / "final").glob("rj_sp-state_seed*/best_fp16.pt"))
DEMO_POINT = (-23.5791, -46.6873)


@pytest.mark.parametrize("name", ["resnet18", "resnet50", "mobilenet_v3_large", "convnext_tiny"])
def test_architectures_have_a_two_class_head(name):
    model = train.build_model(name, pretrained=False).eval()
    with torch.no_grad():
        assert model(torch.zeros(1, 3, 64, 64)).shape == (1, 2)


def test_the_three_final_checkpoints_are_in_the_repository():
    assert [p.parent.name for p in FINAL] == [f"rj_sp-state_seed{s}" for s in range(3)]


@pytest.fixture(scope="module", params=FINAL, ids=lambda p: p.parent.name)
def final_model(request):
    ckpt = torch.load(request.param, map_location="cpu", weights_only=True)
    model = train.build_model(ckpt["model"], pretrained=False)
    model.load_state_dict(ckpt["state_dict"])  # strict: every weight must fit the architecture
    return request.param, ckpt, model.eval()


def test_final_checkpoint_gives_probabilities(final_model):
    _, ckpt, model = final_model
    assert (ckpt["model"], ckpt["img_size"]) == ("convnext_tiny", 512)
    assert 0 < ckpt["threshold"] < 1
    with torch.no_grad():
        p = model(torch.rand(1, 3, 512, 512)).softmax(1)
    assert torch.isfinite(p).all() and torch.allclose(p.sum(1), torch.ones(1))


def test_final_checkpoint_reproduces_its_saved_predictions(final_model):
    """The fp16 checkpoint, run on the CPU, gives the P(court) that the full-precision model gave on
    the GPU (its predictions.csv) for the demo tiles with the highest and the lowest score."""
    path, ckpt, model = final_model
    demo = [f"data/ortofotos_2023_2024/{predict.dl.tile_relpath(e, n)}"
            for e, n in predict.tiles_around("sp", *DEMO_POINT, radius=200)]
    saved = pl.read_csv(path.parent / "predictions.csv").filter(pl.col("path").is_in(demo)).sort("prob")
    saved = pl.concat([saved.head(1), saved.tail(1)])
    if not all((train.REPO / p).exists() for p in saved["path"]):
        pytest.skip("the demo tiles are not on disk (scripts/run_pipeline.sh downloads them)")
    args = types.SimpleNamespace(model=ckpt["model"], img_size=ckpt["img_size"], batch_size=2, workers=0)
    loader = train.make_eval_loader(saved.select("path", "label"), args)
    prob = train.predict(model, loader, torch.device("cpu"), "scoring")
    assert prob == pytest.approx(saved["prob"].to_numpy(), abs=0.005)
    assert prob[0] < ckpt["threshold"] < prob[1]
