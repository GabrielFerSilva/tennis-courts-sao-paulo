"""Metrics, loss, sampling and input transform of the tile classifier."""
import numpy as np
import pytest
import torch
import torch.nn.functional as F

import review_labels
import train

Y = [1, 0, 1, 0, 0, 1]
P = [0.9, 0.8, 0.7, 0.6, 0.5, 0.4]


def test_average_precision_and_best_f1_by_hand():
    m = train.evaluate(Y, P)
    # positives at ranks 1, 3 and 6, where precision is 1/1, 2/3 and 3/6
    assert m["ap"] == pytest.approx((1 + 2 / 3 + 3 / 6) / 3)
    # F1 is 2/3 both when cutting after rank 3 and after rank 6: the first cut is taken
    assert m["threshold"] == 0.7
    assert (m["tp"], m["fp"], m["fn"], m["tn"]) == (2, 1, 1, 2)
    assert (m["precision"], m["recall"]) == pytest.approx((2 / 3, 2 / 3))


def test_average_precision_edge_cases():
    assert train.evaluate([0, 1, 0, 1], [0.1, 0.9, 0.2, 0.8])["ap"] == 1.0
    assert np.isnan(train.evaluate([0, 0], [0.3, 0.6])["ap"])
    m = train.evaluate(Y, P, threshold=0.95)  # nothing above the threshold
    assert (m["tp"], m["precision"], m["recall"], m["f1"]) == (0, 0.0, 0.0, 0.0)


def test_weighted_ap_with_unit_weights_is_the_plain_ap():
    """review_labels weighs each reviewed tile by the tiles of its stratum that it stands for."""
    rng = np.random.default_rng(0)
    y = (rng.random(200) < 0.2).astype(int)
    p = rng.random(200)
    assert review_labels.weighted_ap(y, p, np.ones(200)) == pytest.approx(train.evaluate(y, p)["ap"])


def test_loss_ignores_confident_negatives_and_weighs_positives():
    logits = torch.tensor([[2.0, -2.0], [-3.0, 3.0], [0.0, 0.0], [-5.0, 5.0]])
    y = torch.tensor([0, 1, 1, 0])  # the last one: a negative with P(court) = 0.99995
    ce = F.cross_entropy(logits, y, reduction="none")

    loss, ignored = train.batch_loss(logits, y, pos_weight=1.0, ignore_above=None)
    assert ignored == 0 and loss.item() == pytest.approx(ce.mean().item())
    loss, ignored = train.batch_loss(logits, y, pos_weight=1.0, ignore_above=0.99)
    assert ignored == 1 and loss.item() == pytest.approx(ce[:3].mean().item())
    loss, _ = train.batch_loss(logits, y, pos_weight=3.0, ignore_above=0.99)
    assert loss.item() == pytest.approx(((ce[0] + 3 * ce[1] + 3 * ce[2]) / 7).item())


def test_negative_subsampler_takes_every_positive_and_new_negatives_each_epoch():
    sampler = train.NegativeSubsampler([1] * 3 + [0] * 100, neg_per_pos=10, seed=0)
    first, second = list(sampler), list(sampler)
    assert len(sampler) == len(first) == len(second) == 33
    for epoch in (first, second):
        assert {0, 1, 2} <= set(epoch) and len(set(epoch)) == 33
    assert set(first) != set(second)


def test_tile_transform():
    x = torch.rand(3, 64, 64)
    assert train.TileTransform(32, augment=False)(x).shape == (3, 32, 32)
    normalized = train.TileTransform(64, augment=False)(x)
    assert torch.allclose(normalized * train.IMAGENET_STD + train.IMAGENET_MEAN, x, atol=1e-6)
    assert torch.equal(train.TileTransform(64, augment=False, unit=True)(x), x)
    torch.manual_seed(0)
    augmented = train.TileTransform(64, augment=True, unit=True)(x)
    assert augmented.shape == x.shape and 0 <= augmented.min() and augmented.max() <= 1
