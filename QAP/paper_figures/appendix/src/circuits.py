"""Build the Qwen circuit tables and format discovery examples for both models."""
import hashlib
import json

import numpy as np
import pandas as pd

from feature_names import gemma_read_tex, read_name, write_name
import pronoun

E1, E2 = "tab_E1_pronoun_examples", "tab_E2_pronoun_interventions"
F1, F2 = "tab_F1_article_examples", "tab_F2_article_interventions"
I2 = "tab_I2_gemma_examples"
DELTA = ["intended", "reencoded", "native"]
PRED = ["focal_pred", "named_pred", "full_pred"]
# Feature labels and the left boundary of each displayed discovery prefix.
PRONOUN = {
    "R826": ("Pronoun", "Eisenhower retired . Now", "for a change , and"),
    "R1208": ("Sentence start", "in defense considerations .", "he ever gets caught at ."),
    "W247": ("Sentence-initial pronoun", "he might say or do .", "an open primary ."),
    "W1580": ("Noninitial pronoun", "received there , since", "he said as gently as"),
    "W519": ("Sentence-initial “The”", "an insane fear .", "`` She isn't , mister '' ."),
}
ARTICLE = {
    "R1984": ("Indefinite article", "action in relation to", "the visible appearance of"),
    "R15": ("Article context", "prevents the occurrence of", "he did develop toward"),
    "R1421": ("in ⟨article⟩", "the final crisis in", "where it is wanted . In"),
    "W1397": ("General article", "The net result is", "and as a basis for"),
    "W1506": ("in a/an", "best meals we'd had in", "it is wanted . In"),
}


def load(path, **kwargs):
    return pd.read_csv(path, float_precision="round_trip", **kwargs)


def save(data, stem, rows):
    pd.DataFrame(rows).to_csv(data / f"{stem}.csv", index=False)


def activations(experiment, block, feature, split):
    side = "z" if feature.startswith("R") else "u"
    with np.load(experiment / f"runs/phase2/{split}_{block}_{side}.npz") as codes:
        assert codes["format"].item() == b"csr" and tuple(codes["shape"]) == (9600, 2048)
        mask = codes["indices"] == int(feature[1:])
        rows = np.repeat(np.arange(9600), np.diff(codes["indptr"]))[mask]
        values = codes["data"][mask].astype(float)
    assert np.isfinite(values).all() and (values > 0).all() and len(np.unique(rows)) == len(rows)
    return rows, values


def discovery(experiment, phase, retry, data, *, from_runs):
    """Rank stored fragments, recovering the missing retry token offsets from frozen codes."""
    positions = load(experiment / "experiments/routing_structure/results/positions.csv.gz")
    positions = positions.query("split == 'discovery'").set_index("row", verify_integrity=True)
    assert len(positions) == 9600
    if not from_runs:
        offsets = load(experiment / "paper_figures/appendix/data/article_offsets.csv").set_index(["feature", "rank"])
    a = load(phase / "blind_panels.csv.gz", keep_default_na=False)
    a["record"] = a.index + 1
    a = a.merge(load(phase / "panel_key.csv"), on="panel", validate="many_to_one")
    a = a.query("block == 3 and activation > 0").copy()
    a["id"] = a.side.map({"z": "R", "u": "W"}) + a.feature.astype(str)
    b = load(retry / "discovery_examples.csv", keep_default_na=False)
    b["record"] = b.index + 1
    b = b.query("block == 9 and r == 1984").copy()
    b["id"] = np.where(b.role.str.startswith("w"), "W", "R") + b.feature.astype(str)
    for stem, block, examples, labels in [(E1, 3, a, PRONOUN), (F1, 9, b, ARTICLE)]:
        records = []
        for feature, (label, first, second) in labels.items():
            if from_runs:
                rows, values = activations(experiment, block, feature, "discovery")
            candidates = examples[examples.id == feature].sort_values(
                ["activation", "record"], ascending=[False, True]
            ).drop_duplicates(["prefix", "token"])
            assert len(candidates) >= 2
            for rank, (r, excerpt) in enumerate(zip(candidates.itertuples(), [first, second]), 1):
                assert r.prefix.endswith(" " + excerpt)
                if from_runs:
                    hit = np.flatnonzero((positions.loc[rows, "doc"].values == r.doc)
                                         & (values.astype("float32") == np.float32(r.activation)))
                    assert len(hit) == 1
                    row = rows[hit.item()]
                else:
                    # The article screen did not log token offsets. Resolve the
                    # two displayed excerpts using the archived discovery lookup.
                    row = r.row if block == 3 else offsets.loc[(feature, rank), "row"]
                loc = positions.loc[row]
                assert loc.doc == r.doc
                if block == 3:
                    assert r.kind == "high" and r.row == row and r.position == loc.position
                records.append(dict(block=block, feature=feature, label=label, rank=rank,
                                    source_record=r.record, panel=r.panel if block == 3 else r.role,
                                    doc=r.doc, row=row, position=loc.position, token_id=loc.token_id,
                                    activation=r.activation, prefix=r.prefix, token=r.token,
                                    excerpt=excerpt))
        save(data, stem, records)


def control_rank(frame, direction, target, expected, families, absolute=False):
    """Every control direction must have the same eligible family set as the target."""
    assert np.isfinite(frame.native).all()
    wide = frame.pivot(index="family", columns=direction, values="native")
    assert set(wide.index) == set(families) and wide.notna().all().all()
    v = wide.median()
    larger = v.abs() >= abs(target) if absolute else v * expected >= target * expected
    return int(larger.sum()), len(v)


def effects(frame):
    assert frame.family.is_unique and np.isfinite(frame[DELTA]).all().all()
    return dict(eligible=len(frame), **frame[DELTA].median().to_dict(),
                sign_matches=int((frame.intended * frame.native > 0).sum()))


def pronoun_cohorts(edits, case):
    """Reproduce the Phase 3 cohort masks, including the undisplayed reference write."""
    for read, own, other in [(826, "P only", "S only"), (1208, "S only", "P only")]:
        for write in [*case["writes"], case["control_write"]]:
            rows = edits[(edits.read == read) & (edits.write == write)]
            assert len(rows) == 94 and not rows.duplicated(["family", "variant"]).any()
            assert rows.kind.eq("remove").equals(rows.context.isin([own, "Both"]))
            delete = rows[rows.kind == "remove"]
            add = rows[rows.kind == "introduce"]
            opposite = add[add.context == other]
            for cohort, kind, selected in [
                ("all eligible", "remove", delete),
                ("own exclusive", "remove", delete[delete.context == own]),
                ("both reads active", "remove", delete[delete.context == "Both"]),
                ("all eligible", "introduce", add),
                ("opposite exclusive", "introduce", opposite),
                ("opposite and write active", "introduce", opposite[opposite.clean_code > 0]),
            ]:
                yield cohort, kind, read, write, selected


def pronoun_ranks(rows, selected, read, write, controls, native):
    """Check every replay direction on the exact target positions before ranking."""
    positions = ["family", "variant"]
    wide = rows.pivot(index=positions, columns=["matched_panel", "direction_id"], values="native_delta")
    assert wide.index.equals(pd.MultiIndex.from_frame(selected[positions]).sort_values())
    assert np.isfinite(wide).all().all()
    assert set(wide.columns) == ({("target", read)} | {("read", i) for i in controls[read]}
                                 | {("write", i) for i in controls[write]})
    original = selected.set_index(positions).native.reindex(wide.index)
    np.testing.assert_allclose(wide["target", read], original, rtol=0, atol=2e-4)
    # matched.py uses signed family means, then one median per direction.
    medians = wide.groupby(level="family").mean().median()
    target = medians["target", read]
    assert target < 0 and abs(target - native) < 2e-4
    reads, writes = medians["read"], medians["write"]
    return dict(replay_median=target, read_rank=int((reads <= target).sum()), read_controls=len(reads),
                write_rank=int((writes.abs() >= abs(target)).sum()), write_controls=len(writes))


def pronoun_edits(phase, data):
    clean, case, controls = pronoun.confirmation(phase)
    # Match the original summarize.py parser for targets. The matched replays
    # were scored directly from double-precision values in matched.py.
    raw = pronoun.interventions(phase, clean, float_precision=None).rename(columns={"native_delta": "native"})
    replay = pronoun.interventions(phase, clean, matched=True)
    panels = replay.groupby(["cohort", "kind", "read", "target_write"])
    own, both, add = "own exclusive", "both reads active", "opposite and write active"
    order = [(own, 826, 247), (own, 1208, 247), (both, 826, 247), (both, 1208, 247),
             (own, 826, 1580), (own, 1208, 519), (add, 826, 519), (add, 1208, 1580),
             (both, 826, 519), (both, 1208, 1580)]
    attempted = clean.family.nunique()
    assert panels.ngroups == 8
    results = []
    for cohort, kind, read, write, selected in pronoun_cohorts(raw, case):
        key = (cohort, read, write)
        display = order.index(key) + 1 if key in order else 0
        assert np.isfinite(selected[DELTA]).all().all()
        family = selected.groupby("family", as_index=False)[DELTA].mean()
        result = dict(cohort=cohort, kind=kind, read=read, write=write, display_order=display,
                      attempted=attempted, eligible=len(family), positions=len(selected))
        if len(family):
            result.update(effects(family))
        if 1 <= display <= 8:
            panel = panels.get_group((cohort, kind, read, write))
            result.update(pronoun_ranks(panel, selected, read, write, controls, result["native"]))
        results.append(result)
    frame = pd.DataFrame(results)
    show = frame.query("display_order > 0").sort_values("display_order")
    assert show.display_order.tolist() == list(range(1, 11))
    assert show.eligible.tolist() == [22, 24, 24, 24, 22, 24, 24, 22, 24, 24]
    assert show.positions.equals(show.eligible)
    assert show.native.round(3).tolist() == [-3.313, -2.196, -3.918, -2.861, -5.039,
                                            -1.480, -.405, -.282, .410, -.023]
    assert show.read_rank.tolist()[:8] == [0, 0, 0, 0, 0, 0, 7, 3]
    assert show.write_rank.tolist()[:8] == [0, 0, 0, 0, 0, 1, 19, 12]
    assert show.read_controls.tolist()[:8] == [32, 19] * 4 and show.write_controls.eq(32).sum() == 8
    save(data, E2, frame)


def article_edits(retry, lock, data):
    attempts = load(retry / "confirmation_attempts.csv")
    assert attempts.family.nunique() == 24 and attempts.l.eq(9).all() and attempts.r.eq(1984).all()
    keep = attempts[attempts.matched]
    assert keep.h1984.gt(0).all() and keep.h15.gt(0).equals(keep.context.eq("a"))
    assert keep.h1421.gt(0).equals(keep.context.eq("b"))
    ids = keep.pivot(index="family", columns="context", values="token_id")
    same = ids.a.eq(ids.b)
    assert len(ids) == 23 and ids.notna().all().all() and same.sum() == 14
    positions = keep.set_index(["context", "family"]).n
    edits = load(retry / "confirmation_edits.csv.gz").query("l == 9 and r == 1984")
    summary = load(retry / "intervention_summary.csv").query("eligible > 0")
    assert len(summary) == 8 and lock["drift_fraction"] == .2
    results, strata = [], []
    for r in summary.itertuples():
        panel = edits[(edits.context == r.context) & (edits.ref == r.read) & (edits.target == r.write)]
        group = panel[panel.panel == "target"].copy()
        assert group.edited_read.eq(r.read).all() and group.write.eq(r.write).all()
        assert group.set_index("family").n.sort_index().equals(positions.loc[r.context].sort_index())
        assert len(group) == r.eligible == 23 and r.attempted == 24
        group["exact"] = group.family.map(same)
        group["preserved"] = group.focal_drift.abs() <= lock["drift_fraction"] * group.focal
        key = dict(context=r.context.upper(), kind="remove", read=r.read, write=r.write)
        per_unit = lock["projected_removal_per_unit"][str(r.read)][str(r.write)]
        dose = keep[keep.context == r.context].set_index("family")[f"h{r.read}"]
        np.testing.assert_allclose(group.intended, group.family.map(dose)*per_unit, atol=1e-5)
        result = dict(**key, attempted=r.attempted, **effects(group))
        np.testing.assert_allclose([result[k] for k in DELTA], [r.intended, r.reencoded, r.native])
        assert group.preserved.sum() == r.focal_preserved
        assert lock["removal_signs"][str(r.read)][str(r.write)] == r.expected_sign
        for side, col in [("read", "edited_read"), ("write", "write")]:
            controls = panel[panel.panel == side + "_control"]
            rank, total = control_rank(controls, col, r.native, r.expected_sign, group.family, side == "write")
            assert rank == getattr(r, side + "_control_as_large") and total == getattr(r, side + "_control_size")
            result[side + "_rank"], result[side + "_controls"] = rank, total
        if r.read != 1984:
            result.update(focal_preserved=group.preserved.sum(), preservation_rate=group.preserved.mean(),
                          median_relative_drift=(group.focal_drift.abs() / group.focal).median())
        results.append(result)
        for exact, sub in group.groupby("exact"):
            strata.append(dict(**key, same_token_id=exact, **effects(sub),
                               preservation_rate=sub.preserved.mean() if r.read != 1984 else None))
    assert [round(results[i]["native"], 3) for i in (2, 7)] == [-.887, -1.820]
    save(data, F2, results)
    save(data, F2 + "_token_strata", strata)
    return same


def extract(experiment_root, data, *, from_runs):
    phase = experiment_root / "experiments/case_studies/results"
    retry = phase / "study_B_retry"
    for path in [phase, retry]:
        content = (path / "case_lock.json").read_bytes()
        assert hashlib.sha256(content).hexdigest() == (path / "case_lock.sha256").read_text().strip()
    original = json.loads((phase / "case_lock.json").read_text())
    lock = json.loads((retry / "case_lock.json").read_text())
    assert original["revision"] == lock["model_revision"] == "8faed761d45a263340a0528343f099c05c9a4323"
    assert original["cases"]["A"]["block"] == 3 and lock["graph"]["l"] == 9
    selected = load(experiment_root / "experiments/routing_structure/results/routers.csv").query("budget == 4")
    assert selected.set_index("block").router.loc[[3, 9]].tolist() == [6, lock["router_id"]]
    discovery(experiment_root, phase, retry, data, from_runs=from_runs)
    pronoun_edits(phase, data)
    article_edits(retry, lock, data)


def tex(text):
    translations = {
        "\\": r"\textbackslash{}", "⟨": r"$\langle$", "⟩": r"$\rangle$",
        "^": r"\textasciicircum{}", "~": r"\textasciitilde{}",
        **{c: "\\" + c for c in "#$%&_{}"},
    }
    return "".join(translations.get(c, c) for c in text)


def row(*cells):
    return " & ".join(cells) + r" \\"


def begin(spec):
    return r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}" + spec + r"@{}}"


def write_table(out, stem, body, size=r"\small"):
    lines = [r"\begingroup%", size + "%", r"\setlength{\tabcolsep}{1.2pt}%",
             r"\renewcommand{\arraystretch}{1.15}%", *body, r"\endgroup%"]
    # The arXiv article examples fragment ends at the final percent sign.
    ending = "" if stem == F1 else "\n"
    (out / (stem + ".tex")).write_text("\n".join(lines) + ending, encoding="utf-8")


def examples(data, out, stem):
    df = load(data / f"{stem}.csv", keep_default_na=False)
    lines = [begin("llll"), r"\toprule",
             row("Type", "Feature", r"\multicolumn{2}{c}{Activating snippets}"),
             r"\midrule"]
    previous = None
    for feature, group in df.groupby("feature", sort=False):
        role = "Read" if feature.startswith("R") else "Write"
        if previous and previous != role:
            lines.append(r"\addlinespace[3pt]")
        previous = role
        assert sorted(group["rank"]) == [1, 2]
        excerpts = []
        for r in group.sort_values("rank").itertuples():
            lead = "" if stem == I2 and r.excerpt_start == r.passage_start else r"\ldots\,"
            scored = r"\underline{%s}" % tex(r.token.strip())
            excerpts.append(lead + tex(r.excerpt) + " " + scored + tex(getattr(r, "word_suffix", "")))
        label = tex(group.label.iloc[0])
        if feature in ("R1421", "W1506"):
            label = r"\textit{" + label + "}"
        elif stem == I2 and role == "Read":
            label = gemma_read_tex(group.label.iloc[0])
        lines.append(row(role, label, *excerpts))
    lines.extend([r"\bottomrule", r"\end{tabular*}%"])
    size = r"\footnotesize\spaceskip=.25em" if stem == I2 else r"\small"
    write_table(out, stem, lines, size=size)


def interventions(data, out, stem):
    def rank(k, n):
        return "---" if pd.isna(n) else f"{int(k)}/{int(n)}"

    frame = load(data / f"{stem}.csv")
    if stem == E2:
        frame = frame.query("display_order > 0").sort_values("display_order")
    left = r"\multirow{2.6}{*}[1pt]{\shortstack[l]{%s}}"
    first = left % r"Read\\configuration" if stem == E2 else r"\multirow{2.6}{*}{Category}"
    lines = [begin("lllccccc"), r"\toprule\addlinespace[3pt]",
             row(first, left % r"Read\\intervention", left % r"Measured\\write",
                 r"\multicolumn{2}{c}{Median $\Delta$}", r"\multirow{2.6}{*}{Sign Matches}",
                 r"\multicolumn{2}{c}{Matched rank}"),
             r"\cmidrule(lr){4-5}\cmidrule(l){7-8}",
             row("", "", "", "QAP Prediction", "MLP", "", "Read", "Write"),
             r"\addlinespace[4pt]\midrule"]
    for i, r in enumerate(frame.itertuples()):
        if i and i % 2 == 0:
            lines.append(r"\midrule")
        if stem == E2:
            if r.cohort == "both reads active":
                group = "Both"
            else:
                pronoun = (r.read == 826) == (r.kind == "remove")
                group = "Pronoun only" if pronoun else "Starter only"
        else:
            group = r.context
        edit = ("Delete " if r.kind == "remove" else "Add ") + read_name(r.read)
        lines.append(row(group, edit, write_name(r.write),
                         "$%+.3f$" % r.intended, "$%+.3f$" % r.native,
                         f"{int(r.sign_matches)}/{r.eligible}",
                         rank(r.read_rank, r.read_controls), rank(r.write_rank, r.write_controls)))
    write_table(out, stem, [*lines, r"\bottomrule", r"\end{tabular*}%"], size=r"\footnotesize")


def render(data, out):
    for stem in [E1, F1, I2]:
        examples(data, out, stem)
    for stem in [E2, F2]:
        interventions(data, out, stem)
