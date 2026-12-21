"""Training configuration, frozen grid and validation winners (A.1)."""
import hashlib
import json

import numpy as np
import pandas as pd


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def extract(experiment_root, data, *, from_runs):
    exp = experiment_root / "experiments"
    one = exp / "reconstruction/results"
    two = exp / "routing_structure/results"
    raw = experiment_root / "runs/phase1"
    config = json.loads((one / "manifest.json").read_text())
    frozen = json.loads((one / "frozen_path.json").read_text())
    run = json.loads((two / "manifest.json").read_text())
    assert run["model"] == config["model"] and config["model"]["id"] == "Qwen/Qwen2.5-1.5B"
    assert digest(one / "manifest.json") == run["phase1_manifest_sha256"] == frozen["split_sha256"]
    assert digest(one / "frozen_path.json") == run["phase1_lock_sha256"]
    assert run["blocks"] == config["layers"] == [0, 3, 9, 15, 21, 27]
    assert run["budgets"] == [1, 4, 16]
    assert run["split_sizes"] == {"train": 28800, "discovery": 9600, "test": 9600}
    assert len(set().union(*config["splits"].values())) == sum(map(len, config["splits"].values())) == 500
    assert config["width"] == 2048 and config["topk"] == 16
    options = {key: config[key] for key in ["width", "topk", "epochs", "learning_rate", "batch"]}
    options.update(train=run["split_sizes"]["train"], validation=run["split_sizes"]["discovery"],
                   test=run["split_sizes"]["test"], revision=config["model"]["revision"])

    read = lambda p: pd.read_csv(p, float_precision="round_trip")
    quality = read(exp / "generalization/results/qwen/quality.csv")
    candidates = read(two / "candidates.csv")
    winners = read(two / "routers.csv")
    fits = pd.DataFrame(frozen["fits"]).rename(columns={"layer": "block", "index": "router"})
    paths = fits.merge(candidates, on=["block", "router", "sha256"], validate="1:1")
    assert len(paths) == 42 and len(winners) == 18
    assert (paths.relative_dual_gap <= 1e-4).all() and (paths.relative_kkt <= .01).all()
    assert np.array_equal(paths.penalty, paths["lambda"])
    assert np.array_equal(paths.degree, paths.nonzero / options["width"])
    rows = []
    for block in run["blocks"]:
        sae = {}
        for side, name in [("z", "read"), ("u", "write")]:
            key = f"{block}_{side}"
            report = json.loads((one / f"sae_{key}.json").read_text())
            assert report["sha256"] == frozen["saes"][key]
            if from_runs:
                assert report["sha256"] == digest(raw / f"sae_{key}.pt")
            assert report["layer"] == block and report["side"] == side
            assert len(report["epoch_train_standardized_mse"]) == config["epochs"]
            q = quality.loc[(quality.block == block) & (quality.method == name + "_sae")].iloc[0]
            assert q.positions == options["test"] and np.isclose(q.nmse, q.mse / q.test_variance)
            n, dim = options["train"], q.coordinates
            if from_runs:
                n, dim = np.load(raw / f"train_{key}.npy", mmap_mode="r").shape
            assert n == options["train"] and dim == q.coordinates == 1536
            sae.update({name + "_sha256": report["sha256"], name + "_nmse": q.nmse,
                        name + "_validation_ve": report["discovery_variance_explained"]})
        path = paths[paths.block == block].sort_values("router")
        np.testing.assert_allclose(path.ratio, 10. ** (-np.arange(7) / 2), atol=0, rtol=1e-14)
        assert np.array_equal(path.penalty, path.penalty.iloc[0] * path.ratio)
        for cap in run["budgets"]:
            fit = path[path.degree <= cap].sort_values(["validation_mse", "nonzero", "router"]).iloc[0]
            result = winners[(winners.block == block) & (winners.budget == cap)].iloc[0]
            assert fit.sha256 == result.sha256
            if from_runs:
                assert fit.sha256 == digest(raw / f"A_{block}_{fit.router}.npz")
            assert fit.router == result.router and result.feasible
            rows.append(dict(block=block, cap=cap, dimension=dim, **options, **sae,
                             lambda_max=path.penalty.iloc[0], **fit.drop(["block", "lambda"]).to_dict()))
    pd.DataFrame(rows).to_csv(data / "tab_A1_training.csv", index=False)


def render(data, out):
    df = pd.read_csv(data / "tab_A1_training.csv")
    row = df.iloc[0]
    n, k, d, w = f"{row.train:,}", row.topk, row.dimension, row.width
    caps = ", ".join(map(str, df.cap.unique()))
    lr = rf"\({row.learning_rate * 10000:g}\times 10^{{-4}}\)"
    dim = rf"\({d:,}\times {w:,}\)".replace(",", "{,}")
    signed = rf"\({w:,}\times {w:,}\)".replace(",", "{,}")
    dash = "---"
    lines = [
        r"\begingroup\small",
        r"\setlength{\tabcolsep}{3pt}\renewcommand{\arraystretch}{1.18}%",
        r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}llll@{}}",
        r"\toprule",
        r"Parameter & Read SAE & Write SAE & $\ell_1$ router \\",
        r"\midrule",
    ]
    for fields in [
        ("Training positions", n, n, n),
        ("Dimensions", dim, dim, signed),
        ("Sparsity or penalty", f"Top-{k}", f"Top-{k}", r"$\lambda \sum_{ij}|A_{ij}|$"),
        ("Target", r"MLP input $z$", r"MLP output $u$", r"MLP output $u$"),
        ("Loss", "Standardized MSE", "Standardized MSE", r"$\frac{1}{2n}\sum_t\|u_t-\hat u_t\|_2^2$"),
        ("Optimizer or solver", "Adam", "Adam", "FISTA"),
        ("Learning rate", lr, lr, "Initialized at 1.0"),
        ("Batch size", str(row.batch), str(row.batch), f"Full ({n})"),
        ("Stopping rule", f"{row.epochs} epochs", f"{row.epochs} epochs", r"Gap $\le 10^{-4}$, KKT $\le 10^{-2}$"),
        ("Penalty grid", dash, dash, r"$\lambda_{\max}10^{-k/2},\ k=0,\ldots,6$"),
        ("Validation selection", dash, dash, "Minimum MSE per cap"),
        ("Avg. out-degree caps", dash, dash, caps)
    ]:
        lines.append(" & ".join(fields) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular*}\endgroup%"]
    (out / "tab_A1_training.tex").write_text("\n".join(lines) + "\n")
