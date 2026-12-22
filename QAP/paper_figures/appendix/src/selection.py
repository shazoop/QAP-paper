"""Audit selection records and extract Gemma's circuit, examples and interventions."""
import hashlib
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from feature_names import gemma_read_tex, read_name, write_name


def read(path):
    return pd.read_csv(path, float_precision="round_trip")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def locked(folder):
    path = folder / "case_lock.json"
    assert sha(path) == (folder / "case_lock.sha256").read_text().strip()
    return json.loads(path.read_text())


def gemma_discovery(phase, raw, lock):
    """Recover the four features' discovery panels and their exact token boundaries."""
    source = phase / "followup/results"
    meta = json.loads((phase / "results/gemma_inputs.json").read_text())
    assert meta["revision"] == meta["tokenizer_revision"] == lock["revision"]
    assert sha(raw / "positions.json") == meta["positions_sha256"]
    assert sha(raw.parent / "passages.json") == meta["passages_sha256"]
    assert sha(source / "screen.csv") == lock["search_sha256"]
    ids = lock["read_ids"] + lock["write_ids"]
    assert read(source / "screen.csv")[list("rswv")].iloc[5].tolist() == ids
    archive = pd.read_csv(source / "shortlist_examples.csv", keep_default_na=False)
    archive["source_record"] = archive.index + 1
    panel = archive[archive[list("rswv")].eq(ids).all(axis=1)]
    assert len(panel) == 32 and panel["rank"].eq(6).all()

    passages = {p["doc"]: p for p in json.loads((raw.parent / "passages.json").read_text())
                if p["split"] == "discovery"}
    positions = {}
    for doc in json.loads((raw / "positions.json").read_text()):
        if doc["split"] == "discovery":
            for pos in doc["positions"]:
                positions[doc["doc"], pos] = (len(positions), doc)
    assert len(positions) == meta["split_positions"]["discovery"] == 9600
    records = []
    for r in panel.itertuples():
        row, doc = positions[r.doc, r.pos]
        passage = passages[r.doc]
        assert doc["start"] == passage["start"] and doc["sha256"] == passage["sha256"]
        text = passage["text"]
        a, b = doc["offsets"][r.pos]
        assert text[max(0, a-85):a] == r.prefix and text[a:b] == r.token
        # Complete a split word for display, keeping only the scored token underlined.
        suffix = re.match(r"\w*", text[b:]).group()
        records.append(dict(panel=r.role, feature=r.feature, source_record=r.source_record,
                            doc=r.doc, position=r.pos, row=row, token_id=doc["ids"][r.pos],
                            activation=float(np.float32(r.strength)), prefix=r.prefix, token=r.token,
                            word_suffix=suffix, passage_start=doc["start"],
                            token_start=doc["start"] + a, token_end=doc["start"] + b))
    return pd.DataFrame(records)


def gemma_examples(experiment_root, lock, data, *, from_runs):
    if from_runs:
        candidates = gemma_discovery(experiment_root / "experiments/generalization",
                                     experiment_root / "runs/phase5/gemma", lock)
    else:
        archive = experiment_root / "paper_figures/appendix/data/gemma_discovery.csv"
        candidates = pd.read_csv(archive, keep_default_na=False, float_precision="round_trip")
    # Shorten the left context only after ranking distinct examples by activation.
    starts = {
        "R1930": ("psychically blind", "yourself in here"),
        "R1471": ("He then launched into", "read in "),
        "W1688": ("The", "a subtle difference"),
        "W676": ("the body .", "in spite of himself"),
    }
    records = []
    for role, index in zip("RSWV", lock["read_ids"] + lock["write_ids"], strict=True):
        feature = ("R" if role in "RS" else "W") + str(index)
        label = read_name(index) if role in "RS" else write_name(index)
        group = candidates[candidates.panel == role].sort_values(
            ["activation", "source_record"], ascending=[False, True])
        assert len(group) == 8 and group.feature.eq(index).all() and group.activation.gt(0).all()
        top = group.drop_duplicates(["prefix", "token"]).head(2)
        assert len(top) == 2
        for rank, r in enumerate(top.to_dict("records"), 1):
            prefix = r["prefix"]
            excerpt = prefix[prefix.rindex(starts[feature][rank - 1]):]
            r.update(block=lock["block"], feature=feature, label=label, rank=rank, excerpt=excerpt,
                     excerpt_start=r["token_start"] - len(excerpt))
            records.append(r)
    pd.DataFrame(records).to_csv(data / "tab_I2_gemma_examples.csv", index=False)


def extract(experiment_root, data, *, from_runs):
    g = experiment_root / "experiments/generalization/followup/results"
    lock = locked(g)
    assert lock["block"] == 14 and lock["router"] == 4
    raw = experiment_root / "runs/phase5/gemma"
    assert lock["revision"] == "fcf18a2a879aab110ca39f8bffbccd5d49d8eb29"
    if from_runs:
        for filename, expected in lock["files"].items():
            assert sha(raw / filename) == expected
        with np.load(raw / "A_14_4.npz") as fit:
            for edge, weight in lock["weights"].items():
                src, dst = map(int, edge.split("->"))
                hit = fit["weight"][(fit["src"] == src) & (fit["out"] == dst)]
                assert hit.tolist() == ([weight] if weight else [])
    assert lock["read_ids"] == [1930, 1471] and lock["write_ids"] == [1688, 676]
    gemma_examples(experiment_root, lock, data, from_runs=from_runs)
    assert sha(g / "prompts.json") == lock["prompts_sha256"]
    eligible = read(g / "attempts.csv")
    assert len(eligible) == 48 and eligible.eligible.all()
    assert eligible.groupby("family").context.nunique().eq(2).all()
    assert ((eligible.h_R > 0) == (eligible.context == "A")).all()
    assert ((eligible.h_S > 0) == (eligible.context == "B")).all()
    assert eligible.g_W.gt(0).all() and eligible.g_V.gt(0).equals(eligible.context.eq("A"))
    attempted = pd.DataFrame(json.loads((g / "prompts.json").read_text()))
    assert len(attempted) == 48 and attempted.family.nunique() == 24
    assert len(attempted.merge(eligible, on=["family", "context", "token"], validate="1:1")) == 48
    # I.1 uses the Phase 3 intended input edit. Preserve the original lock and
    # compare every native projection and edit norm with the first experiment.
    replay = g / "intended"
    audit = json.loads((replay / "verification.json").read_text())
    assert audit["case_lock_sha256"] == sha(g / "case_lock.json")
    assert audit["attempts_sha256"] == sha(g / "attempts.csv")
    assert audit["original_effects_sha256"] == sha(g / "effects.csv.gz")
    assert audit["prediction"] == "intended" and audit["sae_encoder_calls"] == 0
    effects = read(replay / "effects.csv.gz").rename(columns={"intended": "pred"})
    matched = ["family", "context", "token", "read", "edit_id", "write", "native", "pre_norm", "realized_norm"]
    assert effects[matched].equals(read(g / "effects.csv.gz")[matched])
    assert len(effects) == audit["exact_native_and_norm_matches"] == 6240
    paired = read(replay / "paired.csv").set_index("family")
    summary = read(replay / "summary.csv")
    assert len(summary) == 4 and len(paired) == 24
    summary["read"] = summary.context.map(dict(zip(["A", "B"], lock["read_ids"])))
    summary["weight"] = [lock["weights"][f"{r.read}->{r.write}"] for r in summary.itertuples()]
    # The table includes all four projected responses, even for a zero direct edge.
    summary["displayed"] = True
    assert summary.weight.round(5).tolist() == [.01567, .02069, .00158, 0.]
    for r in summary.itertuples():
        group = effects[(effects.context == r.context) & (effects.read == r.read)]
        target = group[(group.edit_id == r.read) & (group.write == r.write)].set_index("family")
        assert len(target) == r.eligible == r.attempted == 24 and set(target.index) == set(eligible.family)
        clean = eligible[eligible.context == r.context].set_index("family")
        amplitude = clean["h_R" if r.context == "A" else "h_S"]
        np.testing.assert_array_equal(target.intended_read_delta, -amplitude.reindex(target.index))
        assert np.isfinite(target[["pred", "native"]]).all().all()
        np.testing.assert_allclose([target.pred.median(), target.native.median()],
                                   [r.predicted, r.native], rtol=0, atol=1e-14)
        assert (target.pred * target.native > 0).sum() == r.agreement
        assert (target.native < 0).sum() == r.decreases
        if r.write == 676:
            for col in ("pred", "native"):
                np.testing.assert_allclose(target[col].reindex(paired.index), paired[col + "_" + r.context])
        rc = group[(group.write == r.write) & group.edit_id.ne(r.read)]
        wc = group[(group.edit_id == r.read) & group.write.isin(
            [x["id"] for x in lock["write_controls"][str(r.write)]])]
        for panel, key, side, index in [(rc, "edit_id", "read", r.read), (wc, "write", "write", r.write)]:
            assert set(panel[key]) == {x["id"] for x in lock[side + "_controls"][str(index)]}
            assert not panel.duplicated([key, "family"]).any()
            assert panel.groupby(key).family.nunique().eq(24).all()
        reads = rc.groupby("edit_id").native.median()
        writes = wc.groupby("write").native.median().abs()
        assert len(reads) == r.n_read == len(writes) == r.n_write == 32
        assert (reads <= r.native).sum() == r.read_as_large
        assert (writes >= abs(r.native)).sum() == r.write_as_large
    assert summary.predicted.round(3).tolist() == [-.338, -.427, -.038, -.014]
    assert summary.native.round(3).tolist() == [-.579, -.679, -.297, -.088]
    assert summary.agreement.eq(24).all() and summary.decreases.eq(24).all()
    assert summary.read_as_large.eq(0).all()
    assert summary.write_as_large.tolist() == [0, 0, 0, 1]
    summary.to_csv(data / "tab_I1_gemma_interventions.csv", index=False)
    edges = summary.loc[summary.weight.ne(0), ["read", "write", "weight"]]
    edges.to_csv(data / "fig_I1_gemma_circuit.csv", index=False)


def render(data, out):
    lines = [
        r"\begingroup\small",
        r"\setlength{\tabcolsep}{2pt}\renewcommand{\arraystretch}{1.15}%",
        r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}cllccccc@{}}",
        r"\toprule",
        r"\multirow{2.6}{*}{Passage} & Read & Measured & \multicolumn{2}{c}{Median $\Delta$} & Sign & \multicolumn{2}{c}{Matched rank} \\",
        r"\cmidrule(lr){4-5}\cmidrule(l){7-8}",
        r" & deleted & write & QAP Prediction & MLP & matches & Read & Write \\",
        r"\midrule",
    ]
    df = read(data / "tab_I1_gemma_interventions.csv")
    shown = df[df.displayed]
    assert list(zip(shown.context, shown.write)) == [("A", 1688), ("A", 676), ("B", 1688), ("B", 676)]
    for r in shown.itertuples():
        read_label = r"\textit{what}" if r.read == 1471 else read_name(r.read)
        write_label = "Manner/interrogative" if r.write == 1688 else write_name(r.write)
        cells = [r.context, read_label, write_label,
                 "$%+.3f$" % r.predicted, "$%+.3f$" % r.native, f"{r.agreement}/{r.eligible}",
                 f"{r.read_as_large}/{r.n_read}", f"{r.write_as_large}/{r.n_write}"]
        lines.append(" & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular*}\endgroup%"]
    (out / "tab_I1_gemma_interventions.tex").write_text("\n".join(lines) + "\n")


def diagram(data):
    tex = Path(__file__).with_name("gemma.tex").read_text()
    for edge in read(data / "fig_I1_gemma_circuit.csv").itertuples():
        read_label = gemma_read_tex(read_name(edge.read), diagram=True)
        tex = tex.replace(f"@read{edge.read}@", rf"\textbf{{R{edge.read}}}\\{read_label}")
        tex = tex.replace(f"@write{edge.write}@", rf"\textbf{{W{edge.write}}}\\{write_name(edge.write)}")
        tex = tex.replace(f"@{edge.read}-{edge.write}@", f"{edge.weight:+.5f}")
    assert "@" not in tex
    return tex
