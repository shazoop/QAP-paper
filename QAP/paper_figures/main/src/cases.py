"""Regenerate the main case-study tables, TikZ weights and paired comparison plots."""
from pathlib import Path
import re

import numpy as np
import pandas as pd

MAIN = Path(__file__).resolve().parents[1]
EXPERIMENTS = MAIN.parents[1] / "experiments"
CASE = EXPERIMENTS / "case_studies/results"
RETRY = CASE / "study_B_retry"
METHODS = ["focal_pred", "named_pred", "full_pred", "native"]


def conditional_firing():
    cohorts = pd.read_csv(CASE / "cohorts.csv", float_precision="round_trip")
    selected = cohorts.query("study == 'A' and block == 3 and write in [247, 1580, 519]")
    rates = selected.pivot(index=["cohort", "n"], columns="write", values="firing_rate")
    rates = rates.reset_index("n").loc[["neither", "A_only", "B_only", "both"]]
    if rates.shape != (4, 4) or rates.isna().any().any() or rates.n.sum() != 9600:
        raise ValueError("Incomplete block 3 test-position cohorts")
    labels = ["Neither", "Pronoun only", "Starter only", "Both"]
    body = [r"""\begin{tabular}{@{}lrccc@{}}
\toprule
\multirow{2}{*}{\shortstack[l]{Read\\configuration}}
 & \multirow{2}{*}{Positions}
 & W247 (\%) & W1580 (\%) & W519 (\%) \\
 & & {\footnotesize \shortstack{Initial\\pronoun}}
 & {\footnotesize \shortstack{Noninitial\\pronoun}}
 & {\footnotesize \shortstack{Initial\\``The''}} \\
\midrule"""]
    for label, (_, row) in zip(labels, rates.iterrows()):
        cells = [label, f"{int(row.n):,}", *(f"{row[w]*100:.1f}" for w in [247, 1580, 519])]
        body.append(" & ".join(cells) + r" \\")
    return "\n".join([*body, r"\bottomrule", r"\end{tabular}", ""])


def intervention_table():
    data = pd.read_csv(CASE / "family_effects.csv.gz", float_precision="round_trip")
    rows = data.query("study == 'A' and matched_panel in ['target', 'read']")
    groups = rows.groupby(["cohort", "kind", "read", "target_write"])
    names = {247: "Sentence-initial", 1580: "Noninitial-pronoun", 519: "Initial-``The''"}
    body = [r"""\begin{tabular}{@{}llccc@{}}
\toprule
\shortstack[l]{Read\\intervention}
 & \shortstack[l]{Measured\\write}
 & \shortstack{Intervention\\IQR}
 & \shortstack{Matched control\\IQR}
 & \shortstack{ \# Decrease / \\ \# Passages} \\
\midrule"""]

    def interval(values):
        q1, q3 = values.quantile([.25, .75])
        return f"$[{q1:+.2f},{q3:+.2f}]$"

    for i, (read, write) in enumerate([(826, 247), (1208, 247), (826, 1580),
                                       (1208, 519), (826, 519), (1208, 1580)]):
        if i in (2, 4):
            body.append(r"\midrule")
        if i < 4:
            cohort, kind, action = "own exclusive", "remove", "Delete"
        else:
            cohort, kind, action = "opposite and write active", "introduce", "Add"
        group = groups.get_group((cohort, kind, read, write))
        wide = group.pivot(index="family", columns=["matched_panel", "direction_id"],
                           values="native_delta")
        expected = {826: 32, 1208: 19}[read]
        if wide.shape[1] != 1 + expected or not np.isfinite(wide.to_numpy()).all():
            raise ValueError(f"Expected one target and {expected} controls per family at R{read}, W{write}")
        # First reduce matched directions within each family, then compare families.
        target = wide["target", read]
        controls = wide["read"].median(axis=1)
        label = action + (" Pronoun" if read == 826 else " Starter")
        cells = [label, names[write], interval(target), interval(controls),
                 f"{(target < 0).sum()}/{len(target)}"]
        body.append(" & ".join(cells) + r" \\")
    return "\n".join([*body, r"\bottomrule", r"\end{tabular}", ""])


def circuits(overleaf, out):
    """Use the paper's TikZ geometry and replace every label in TeX source order."""
    deletion = pd.read_csv(EXPERIMENTS / "routing_structure/results/deletion.csv.gz",
                           float_precision="round_trip")
    # Both circuits use cap 4. The 25 bp sensitivity run includes R1421 (47 hits),
    # omitted by the primary threshold of 48 hits. Both runs use the same router.
    weights = deletion.query("budget == 4 and bp == 25").set_index(["block", "read", "write"]).weight
    for name, block, digits, edges in [
        ("pronoun_start_circuit.tex", 3, 5,
         [(826, 519), (1208, 1580), (826, 1580), (826, 247), (1208, 247), (1208, 519)]),
        ("CaseStudyB_subgraph.tex", 9, 3,
         [(15, 1397), (1984, 1397), (1984, 1506), (1421, 1506)]),
    ]:
        source = (overleaf / "figures" / name).read_text(encoding="utf-8")
        slots = re.compile(r"(?<=\$)[+-]\d+\.\d+(?=\$)")
        if len(slots.findall(source)) != len(edges):
            raise ValueError(f"Unexpected number of weights in {name}")
        labels = iter(f"{weights.loc[block, r, w]:+.{digits}f}" for r, w in edges)
        rendered = slots.sub(lambda match: next(labels), source)
        (out / name).write_text(rendered, encoding="utf-8")


def write_projections(results):
    """Pair clean projections and measured MLP changes on the same passage and write."""
    keys = ["family", "context", "n", "write"]
    clean = pd.read_csv(results / "confirmation_clean.csv.gz", float_precision="round_trip")
    edits = pd.read_csv(results / "confirmation_edits.csv.gz", float_precision="round_trip")
    targets = edits.query(
        "panel == 'target' and edited_read == ref and target == write and "
        "((context == 'a' and ref == 15) or (context == 'b' and ref == 1421))"
    )
    # retry_eval.py stores the clean projection in clean.native and the
    # projected MLP output difference in edits.native, both on unit decoders.
    rows = clean[keys + ["native"]].merge(
        targets[keys + ["edited_read", "native"]], on=keys, validate="one_to_one",
        how="right", suffixes=("_clean", "_delta"),
    )
    rows["native_edited"] = rows.native_clean + rows.native_delta
    points = rows.pivot(index=["context", "edited_read", "family"], columns="write",
                        values=["native_clean", "native_edited", "native_delta"])
    if (points.shape != (46, 6) or not np.isfinite(points.to_numpy()).all()
            or not points.loc["a", 15].index.equals(points.loc["b", 1421].index)
            or rows.groupby(["context", "family"]).n.nunique().ne(1).any()):
        raise ValueError("Expected both write projections for 23 matched passage pairs")
    return points


def prediction_data():
    """Compute the four projected contrasts independently on the 23 matched pairs."""
    clean = pd.read_csv(RETRY / "confirmation_clean.csv.gz", float_precision="round_trip")
    keyed = clean.set_index(["context", "family", "write"])[METHODS]
    if not keyed.index.is_unique:
        raise ValueError("Duplicate Case B confirmation projection")
    contrasts = (keyed.loc["a"] - keyed.loc["b"]).sort_index()
    archive = pd.read_csv(RETRY / "paired_contrasts.csv", float_precision="round_trip")
    paired = archive.set_index(["family", "write"])[METHODS].sort_index()
    pd.testing.assert_frame_equal(contrasts, paired, rtol=0, atol=1e-12)
    if contrasts.unstack("write").shape != (23, 8) or contrasts.unstack("write").isna().any().any():
        raise ValueError("Expected 23 paired contrasts on both writes")
    return contrasts.groupby("write").median().T
