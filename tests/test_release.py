"""Offline tests for inference, checkpoint integrity and CLI contracts."""

import hashlib
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from learning.reliable_correctable_flow import CorrectableScaleUNet
from softparent_cfm import cli, weights
from softparent_cfm.inference import demo_inputs, load_model, predict, prepare


@pytest.fixture
def catalog(monkeypatch):
    spec = {"path": "outputs/model.pt", "bytes": 4, "sha256": hashlib.sha256(b"abcd").hexdigest()}
    monkeypatch.setattr(weights, "CATALOG", {"model.pt": spec})


def test_atomic_install(tmp_path, catalog):
    src = tmp_path / "src"
    dst = tmp_path / "cache/model.pt"
    for invalid in [b"abc", b"abce", b"abcde"]:
        src.write_bytes(invalid)
        with pytest.raises(ValueError):
            weights.install("model.pt", dst, src)
        assert list(dst.parent.iterdir()) == []
    src.write_bytes(b"abcd")
    assert weights.install("model.pt", dst, src) == dst
    src.unlink()
    assert weights.fetch("model.pt", dst.parent) == dst
    dst.write_bytes(b"mine")
    with pytest.raises(ValueError, match="SHA-256"):
        weights.fetch("model.pt", dst.parent)
    assert dst.read_bytes() == b"mine"


def test_placement_checks_all_before_writing(tmp_path, catalog):
    (tmp_path / "model.pt").write_bytes(b"abcd")
    weights.CATALOG["missing.pt"] = dict(weights.CATALOG["model.pt"], path="outputs/second.pt")
    with pytest.raises(FileNotFoundError):
        weights.place(tmp_path, tmp_path)
    assert not (tmp_path / "outputs").exists()


def test_catalog():
    assert len([k for k in weights.CATALOG if k.endswith(".pt")]) == 26
    assert weights.SAFE in weights.CATALOG
    assert len({v["path"] for v in weights.CATALOG.values()}) == len(weights.CATALOG)
    for name, spec in weights.CATALOG.items():
        assert name == Path(name).name and len(bytes.fromhex(spec["sha256"])) == 32
        assert not Path(spec["path"]).is_absolute() and ".." not in Path(spec["path"]).parts


def test_unverified_model_rejected_before_loading(tmp_path):
    p = tmp_path / weights.PRIMARY
    p.write_bytes(b"invalid")
    with pytest.raises(ValueError, match="size"):
        load_model(p)
    with pytest.raises(ValueError, match="official"):
        load_model(tmp_path / "matched-regression_seed1127.pt")


def test_no_leakage():
    data = demo_inputs()
    w = prepare(data)
    data["fine"][~data["mask"]] = 1e9
    other = prepare(data)
    for k in ["coarse", "fine"]:
        np.testing.assert_array_equal(w[k], other[k])
    np.testing.assert_array_equal(prepare(data, exact=True)["coarse"], data["coarse"].astype("f"))
    assert not prepare(data, exact=True)["uncertain"]


@pytest.mark.parametrize(
    "invalid",
    [
        {"dx": 0},
        {"dy": np.nan},
        {"ratio": 0.25},
        {"coarse": np.zeros((16, 32))},
        {"mask": np.zeros((64, 64), bool)},
        {"mask": np.ones((64, 64), int)},
        {"fine": np.full((64, 64), np.nan)},
    ],
)
def test_invalid_input(invalid):
    with pytest.raises(ValueError):
        prepare({**demo_inputs(), **invalid})


@pytest.mark.parametrize("mode", ["fusion", "sr", "vf"])
def test_small_sampler(mode):
    data = demo_inputs()
    if mode == "sr":
        del data["mask"], data["fine"]
    if mode == "vf":
        del data["coarse"], data["ratio"]
    w = prepare(data)
    model = CorrectableScaleUNet((4, 8, 12, 16, 20)).eval()
    with torch.no_grad():
        model.out.weight.fill_(0.001)
    a, b = [predict(model, w, draws=3, steps=2, batch_size=n, seed=17) for n in (1, 2)]
    assert a["draws"].shape == (3, 64, 64)
    np.testing.assert_allclose(a["draws"], b["draws"], rtol=1e-6, atol=1e-3)
    assert (a["raw_p05"] <= a["raw_p95"]).all()
    np.testing.assert_array_equal(a["mean"][w["mask"]], w["fine"][w["mask"]])


def test_cli_no_overwrite(tmp_path, monkeypatch):
    p = tmp_path / "result.npz"
    p.write_bytes(b"existing")
    monkeypatch.setattr(sys, "argv", ["softparent", "demo", "--output", str(p)])
    with pytest.raises(SystemExit):
        cli.main()
    assert p.read_bytes() == b"existing"
