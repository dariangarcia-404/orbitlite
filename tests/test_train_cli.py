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


def test_train_with_synthetic_replay():
    real = generate("target", 6, seed=1, workers=1)
    synth = generate("source", 10, seed=2, workers=1)
    cfg = TrainConfig(steps=2, batch_size=4, device="cpu", log_every=1, replay_fraction=0.5)
    _, info = train(real, cfg, replay=synth, log=lambda *_: None)
    assert np.isfinite(info["history"][-1]["loss"])


def test_experiment_subsets_are_nested():
    from orbitlite.experiment import ExperimentConfig, _split

    pool = generate("target", 40, seed=3, workers=1)
    cfg = ExperimentConfig(holdout=10)
    small, val = _split(cfg, pool, 0, 0.25)
    large, val2 = _split(cfg, pool, 0, 0.5)
    assert len(val) == 10 and np.array_equal(val.images, val2.images)
    small_set = {img.tobytes() for img in small.images}
    assert small_set <= {img.tobytes() for img in large.images}
    assert not small_set & {img.tobytes() for img in val.images}


def test_lr_selection_edge_and_merge(tmp_path):
    import json

    from orbitlite.experiment import lr_at_edge, merge_runs, select_lr, summarize

    def run(arm, lr, frac, m):
        return {"arm": arm, "lr": lr, "fraction": frac, "seed": 0, "n_images": int(frac * 100), "map50": m}

    old = [run("scratch", lr, f, lr * 10) for lr in (1e-3, 2e-3, 4e-3) for f in (0.1, 1.0)]
    old += [run("synthetic_mixed", lr, f, m) for lr, m in ((1e-4, 0.5), (2e-4, 0.6), (4e-4, 0.4)) for f in (0.1, 1.0)]
    path = tmp_path / "pilot.json"
    path.write_text(json.dumps({"summary": summarize(old)}))
    assert select_lr(path) == {"scratch": 4e-3, "synthetic_mixed": 2e-4}
    assert lr_at_edge(path) == {"scratch": 4e-3}  # best scratch lr is the largest tried

    new = [run("scratch", 8e-3, f, 0.01) for f in (0.1, 1.0)] + [run("scratch", 1e-3, 1.0, 0.0)]
    merged = merge_runs(old, new)
    assert len(merged) == len(old) + 2  # the 1e-3 rerun replaces its old entry
    path.write_text(json.dumps({"summary": summarize(merged)}))
    assert select_lr(path)["scratch"] == 4e-3 and lr_at_edge(path) == {}
