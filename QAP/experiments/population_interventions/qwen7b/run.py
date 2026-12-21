"""Replay cap-4 read deletions using the local scaling experiment’s frozen fits."""
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import AutoModel

import measure
import population
import scores
from common import LAYERS, MODEL, OUT, RAW, REV, WORK, digest, read, write

RESULTS = Path(__file__).resolve().parent / "results"
SAMPLES_SHA256 = "e0f3b1d9704a3d8727c6f2166169eb93cefce5c9b07ddc992c488606ba33432f"


def inputs():
    """Check activation caches, model, token ordering and completed scaling scores."""
    info = read(OUT / "inputs.json")
    assert info["model"] == MODEL and info["revision"] == REV
    assert info["test_samples_sha256"] == digest(OUT / "test_samples.json") == SAMPLES_SHA256
    matched = np.asarray(read(OUT / "test_samples.json")["matched_rows"])
    model = WORK / "hub" / ("models--" + MODEL.replace("/", "--")) / "snapshots" / REV
    for name, fingerprint in info["files"].items():
        assert digest(model / name) == fingerprint, name
    test = read(RAW / "test.json")
    for block in LAYERS:
        root = OUT / str(block)
        for name, fingerprint in read(root / "complete.json").items():
            assert digest(root / name) == fingerprint, root / name
        for side in ("z", "u"):
            name = f"test_{block}_{side}.npy"
            assert digest(RAW / name) == test[name], name
    return model, matched


def block_scores(model, b, matched, audit):
    """Measure once per expanded read and position, then score both samples."""
    expanded, small, codes = population.prepare(b, matched)
    assert (len(small), len(expanded)) == scores.TARGET[b][1:]
    z, u, sa, sw, A, bias = population.load(b)
    np.testing.assert_array_equal(A.cpu().numpy()[expanded.write, expanded.read], expanded.weight)
    edits, pointers = measure.index_edits(codes, expanded)
    V, E, F = measure.basis(sw.D.double(), A)
    if b == 3:
        pilot = measure.pilot(expanded, z, sa, sw, codes, A, bias, V, E, F)
    replay = {}
    delta = measure.replay(model.layers[b].mlp, z, u, sa, edits, replay)
    obs = measure.project(b, expanded, edits, pointers, delta, V, E, F)
    if b == 3:
        measure.confirm_pilot(pilot, edits, obs, delta, V)
        audit["pilot"] = pilot
    edges, coverage = scores.score_block(b, expanded, small, edits, obs, matched)
    scores.verify_export(edges, scores.summarize(edges), block=b)
    audit["blocks"][b] = dict(coverage=coverage, replay=replay,
                              helpful_matched=int(small.helpful.sum()),
                              helpful_expanded=int(expanded.helpful.sum()))
    print(f"Verified block {b} with {len(edits['read']):,} edits", flush=True)
    return edges


@torch.inference_mode()
def main():
    if not __debug__:
        raise RuntimeError("Run with assertions enabled.")
    torch.set_float32_matmul_precision("highest")
    model_path, matched = inputs()
    model = AutoModel.from_pretrained(model_path, local_files_only=True, dtype=torch.bfloat16,
                                      attn_implementation="sdpa").eval().requires_grad_(False).cuda()
    audit = dict(model=MODEL, revision=REV, blocks={})
    parts = {b: block_scores(model, b, matched, audit) for b in (3, 0, 9, 15, 21, 27)}
    assert sum(x["helpful_matched"] for x in audit["blocks"].values()) == 28570
    assert sum(x["helpful_expanded"] for x in audit["blocks"].values()) == 55113
    edges = pd.concat([parts[b] for b in LAYERS], ignore_index=True)
    summary = scores.summarize(edges)
    scores.verify_export(edges, summary)
    RESULTS.mkdir(exist_ok=True)
    edges.to_csv(RESULTS / "qwen7b_edges.csv.gz", index=False, compression={"method": "gzip", "mtime": 0})
    summary.to_csv(RESULTS / "qwen7b_summary.csv", index=False)
    write(RESULTS / "verification.json", audit)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
