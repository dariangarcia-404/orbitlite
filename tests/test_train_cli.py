import json

import numpy as np

from orbitlite.cli import main
from orbitlite.data import generate, load
from orbitlite.train import TrainConfig, evaluate_model, load_checkpoint, save_checkpoint, train


def test_train_few_steps_and_checkpoint(tmp_path):
    ds = generate("source", 16, seed=0, workers=1)
    model, info = train(ds, TrainConfig(steps=3, batch_size=4, device="cpu", log_every=1), log=lambda *_: None)
    assert np.isfinite(info["history"][-1]["loss"])
    save_checkpoint(model, tmp_path / "m.pt", info)
    m2 = load_checkpoint(tmp_path / "m.pt")
    r1 = evaluate_model(model, ds, "cpu")
    r2 = evaluate_model(m2, ds, "cpu")
    assert r1["map50"] == r2["map50"]
    assert json.loads((tmp_path / "m.json").read_text())["config"]["steps"] == 3


def test_cli_generate_single_split(tmp_path):
    out = tmp_path / "x.npz"
    main(["generate", "--domain", "target", "--n", "5", "--seed", "1", "--out", str(out), "--workers", "1"])
    assert len(load(out)) == 5
