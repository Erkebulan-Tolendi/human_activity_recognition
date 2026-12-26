"""Checks of the properties the conclusions depend on. Run: python -m pytest -q
Data-dependent tests are skipped when the dataset has not been prepared."""
import numpy as np
import pytest
import torch

from src.data.dataset import (ClipSource, FeatureSource, load_metadata, source_group, split_indices,
                              temporal_indices, validate_metadata)
from src.features.feature_extraction import BASE_NAMES, EXTRA_NAMES, pair_descriptors
from src.features.optical_flow import compensate_camera
from src.models.cnn3d import Small3DCNN
from src.models.cnn_lstm import CNNLSTM, TemporalHead
from src.models.traditional_ml import build_models
from src.utils.config import load_config
from src.utils.metrics import compute_metrics, mcnemar

CFG = load_config()
prepared = pytest.mark.skipif(not (CFG["paths"]["processed"] / "metadata.csv").exists(), reason="dataset not prepared")


def test_source_group_parses_film_name():
    assert source_group("BIG_FISH_walk_f_nm_np1_ba_med_8.avi", "walk") == "BIG_FISH"
    assert source_group("American_History_X_fall_floor_f_cm_np1_ba_med_7.avi", "fall_floor") == "American_History_X"


@prepared
def test_split_is_official_balanced_and_leak_free():
    facts = validate_metadata(load_metadata(CFG), CFG)
    assert (facts["train"], facts["test"]) == (350, 150)


@prepared
def test_validation_never_touches_test_or_shares_films():
    df = load_metadata(CFG)
    for fold in range(CFG["validation"]["n_folds"]):
        idx = split_indices(df, fold)
        assert not set(idx["train"]) & set(idx["val"])
        assert not (set(idx["train"]) | set(idx["val"])) & set(idx["test"])
        assert not set(df.loc[idx["train"], "group"]) & set(df.loc[idx["val"], "group"])
        assert (df.loc[idx["test"], "split"] == "test").all()


def test_temporal_indices_ordered_and_in_range():
    rng = np.random.default_rng(0)
    for wanted in (8, 16, 32):
        for r in (None, rng):
            t = temporal_indices(32, wanted, r)
            assert len(t) == wanted and t.min() >= 0 and t.max() < 32 and (np.diff(t) >= 0).all()


def test_camera_compensation_removes_a_pan():
    flow = np.zeros((60, 80, 2), np.float32) + [3, -1]
    flow[20:30, 20:30] += [0, 5]
    camera, res = compensate_camera(flow)
    assert np.allclose(camera, [3, -1]) and np.allclose(res[25, 25], [0, 5]) and np.allclose(res[0, 0], 0)


def test_downward_motion_lands_in_the_down_bin():
    rng = np.random.default_rng(0)
    import cv2
    bg = cv2.GaussianBlur(rng.integers(0, 255, (120, 160), np.uint8), (5, 5), 0)
    patch = cv2.GaussianBlur(rng.integers(0, 255, (40, 40), np.uint8), (5, 5), 0)
    a, b = bg.copy(), bg.copy()
    a[40:80, 60:100], b[43:83, 60:100] = patch, patch
    hist = pair_descriptors(a, b, 1.0)[2]
    assert EXTRA_NAMES[int(np.argmax(hist))] == "direction_down"
    assert len(BASE_NAMES) == 27 and len(EXTRA_NAMES) == 24


def test_sources_are_deterministic_without_augmentation():
    cache = np.random.default_rng(0).integers(0, 255, (3, 32, 20, 30, 3), np.uint8)
    src = ClipSource(cache, [0, 1, 2], 16, 16, [0.5] * 3, [0.5] * 3, torch.device("cpu"))
    a, b = (torch.cat([x for x, _ in src.batches([2, 0, 1], 2)]) for _ in range(2))
    assert a.shape == (3, 16, 3, 16, 16) and torch.equal(a, b)
    assert torch.cat([y for _, y in src.batches([2, 0, 1], 2)]).tolist() == [2, 0, 1]
    feats = np.random.default_rng(0).random((3, 2, 32, 8), np.float32)
    f = FeatureSource(feats, [0, 1, 2], 16, torch.device("cpu"), order="shuffled")
    assert torch.equal(next(f.batches([0, 1], 2))[0], next(f.batches([0, 1], 2))[0])


def test_model_shapes_and_frozen_layers():
    clip = torch.rand(2, 4, 3, 64, 64)
    assert Small3DCNN(5)(torch.rand(2, 16, 3, 32, 32)).shape == (2, 5)
    for kind in ("lstm", "mean"):
        assert TemporalHead(8, 5, 16, 0.5, kind)(torch.rand(2, 4, 8)).shape == (2, 5)
    net = CNNLSTM(5, pretrained=False, trainable="last")
    assert net(clip).shape == (2, 5)
    trainable = {n.split(".")[1] for n, p in net.backbone.named_parameters(prefix="b") if p.requires_grad}
    assert trainable == {"layer4"}


def test_mean_pooling_is_order_blind_and_lstm_is_not():
    x, p = torch.rand(2, 16, 8), torch.randperm(16)
    mean, lstm = (TemporalHead(8, 5, 16, 0.0, k).eval() for k in ("mean", "lstm"))
    assert torch.allclose(mean(x), mean(x[:, p]), atol=1e-5)
    assert not torch.allclose(lstm(x), lstm(x[:, p]), atol=1e-5)


def test_pipelines_handle_missing_values_and_fit_only_on_training_data():
    rng = np.random.default_rng(0)
    X, y = rng.normal(size=(60, 20)), np.repeat(np.arange(5), 12)
    X[0, 0] = np.nan
    for name, (pipe, _) in build_models(0).items():
        pipe.fit(X, y)
        assert pipe.named_steps["impute"].statistics_[0] == pytest.approx(np.nanmedian(X[:, 0]))
        assert len(pipe.predict(X + 1000)) == 60, name


def test_metrics():
    classes = CFG["classes"]
    m = compute_metrics([0, 1, 2, 3, 4, 4], [0, 1, 2, 3, 4, 0], classes, "fall_floor")
    assert m["fall_recall"] == 0.5 and m["accuracy"] == pytest.approx(5 / 6)
    y = np.zeros(10, int)
    assert mcnemar(y, y, np.ones(10, int))["p_value"] < 0.01
    assert mcnemar(y, y, y)["p_value"] == 1.0


@prepared
def test_raw_video_inference_equals_the_cached_training_path():
    from src.data.preprocessing import load_clip_cache, read_all_frames
    from src.training.evaluate import deep_input
    from src.training.train_dl import clip_source
    from src.utils.config import ROOT
    df, cpu = load_metadata(CFG), torch.device("cpu")
    for model in ("cnn_lstm", "r3d18"):
        spec = {"model": model}
        cached = next(clip_source(CFG, spec, df, cpu).batches([7], 1))[0]
        raw = deep_input(read_all_frames(ROOT / df["path"][7]), CFG, spec, cpu)
        assert torch.allclose(cached, raw, atol=1e-5), model


@prepared
def test_cached_r3d18_tail_equals_the_full_network():
    from src.models.cnn3d import R3D18, R3D18Tail
    from src.training.train_dl import activation_path, clip_source
    if not activation_path(CFG).exists():
        pytest.skip("activations not cached")
    df, cpu = load_metadata(CFG), torch.device("cpu")
    net = R3D18(5).eval()
    clip = next(clip_source(CFG, {"model": "r3d18"}, df, cpu).batches([7], 1))[0]
    act = torch.from_numpy(np.load(activation_path(CFG), mmap_mode="r")[7:8, 0].astype(np.float32))
    with torch.no_grad():
        assert torch.allclose(net(clip), R3D18Tail(net).eval()(act), atol=0.02)
