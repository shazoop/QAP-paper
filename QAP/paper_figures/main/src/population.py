"""Recompute the two population tables from recorded feature and pair counts."""
from textwrap import indent

import numpy as np
import pandas as pd

BLOCKS = (0, 3, 9, 15, 21, 27)
THRESHOLDS = (1, 2, 4)
T2 = "02_qwen_neighbors_table_with_unconditional"
T3 = "03_qwen_non-overlap_table"


def render(exp, data, out):
    source = exp / "routing_structure/results"
    tails = pd.read_csv(source / "tails.csv.gz").rename(columns={"T": "M"})
    tails = tails.query("bp == 50 and budget == 4 and M in @THRESHOLDS").copy()
    assert len(tails) == 22116 and tails.corrected_eligible.all()
    assert tails.support.ge(48).all() and tails.degree.ge(tails.M).all()
    assert tails.all_hits.between(tails.active_hits, 9600).all()
    tails["observed"] = tails.active_hits / tails.support
    tails["unconditional"] = tails.all_hits / 9600
    np.testing.assert_allclose(tails.unconditional, tails.background)
    pairs = pd.read_csv(source / "pairs.csv.gz").query(
        "budget == 4 and bp == 50 and cohort == 'ordinary' and retained and neighbor_minimum == 10").copy()
    smaller = np.minimum(pairs.n1, pairs.n2)
    assert len(pairs) == 5833 and smaller.ge(10).all() and pairs.n.ge(48).all()
    assert pairs.joint.between(0, smaller).all()
    pairs["observed"] = 1 - pairs.joint / smaller
    pairs["independent"] = 1 - np.maximum(pairs.n1, pairs.n2) / pairs.n
    for name, frame in [(T2, summarize(tails, ["direction", "M"], "unconditional")),
                        (T3, summarize(pairs, ["direction"], "independent"))]:
        frame.to_csv(data / f"{name}.csv", index=False)
        (out / f"{name}.tex").write_text(table_body(name, frame))


def summarize(frame, keys, reference):
    """Means and empirical population SDs across the same eligible focal features."""
    rows = []
    measures = {"observed": "sd", reference: reference + "_sd"}
    for group, subset in frame.groupby(keys, sort=False):
        meta = dict(zip(keys, group))
        parts = []
        for b, data in subset.groupby("block"):
            assert data.feature.is_unique and data[list(measures)].notna().all().all()
            part = dict(**meta, block=str(b), count=len(data))
            for rate, sd in measures.items():
                part[rate] = data[rate].mean()
                part[sd] = data[rate].std(ddof=0)
            parts.append(part)
        assert tuple(int(x["block"]) for x in parts) == BLOCKS
        strata = pd.DataFrame(parts)
        rows.extend(parts)
        pooled = dict(**meta, block="All blocks", count=len(subset))
        # Every block contributes 1/B. Center all observations on the shared
        # mean so differences between the block means contribute to the SD.
        weights = 1 / (len(parts) * subset.groupby("block").feature.transform("size"))
        for rate, sd in measures.items():
            mean = pooled[rate] = strata[rate].mean()
            variance = (weights * (subset[rate] - mean)**2).sum()
            pooled[sd] = np.sqrt(variance)
            # Independent cross-check by the law of total variance.
            np.testing.assert_allclose(variance, strata[sd].pow(2).mean() +
                                       strata[rate].var(ddof=0), rtol=1e-13)
        rows.append(pooled)
    return pd.DataFrame(rows)


def table_rows(name, frame):
    body = []
    if name == T2:
        selected = frame[frame.block == "All blocks"].set_index(["M", "direction"])
        assert selected.index.is_unique and len(selected) == len(THRESHOLDS)*2
        for m in THRESHOLDS:
            cells = [str(m)]
            for direction in ("out", "in"):
                x = selected.loc[(m, direction), :]
                cells.append(rf"\({100*x.observed:.1f}\,({100*x.sd:.1f})\)")
                cells.append(rf"\({100*x.unconditional:.1f}\,({100*x.unconditional_sd:.1f})\)")
            body.append(" & ".join(cells) + r" \\")
        return body
    selected = frame.set_index(["block", "direction"])
    order = [str(b) for b in BLOCKS] + ["All blocks"]
    assert selected.index.is_unique and len(selected) == len(order)*2
    for k in order:
        if k == "All blocks":
            body.append(r"\midrule")
        cells = [str(k)]
        for direction in ("out", "in"):
            x = selected.loc[(k, direction), :]
            cells.extend([rf"\({100*x.observed:.1f}\,({100*x.sd:.1f})\)",
                          rf"\({100*x.independent:.1f}\,({100*x.independent_sd:.1f})\)",
                          f"{int(x['count']):,}"])
        body.append(" & ".join(cells) + r" \\")
    return body


def standalone(name, frame, span, title, compact, wide):
    """Use the narrow and wide layouts from the paper."""
    def header(columns):
        return "\n".join([
            r"\toprule", " & " + title + r" \\",
            rf"\cmidrule(lr){{2-{span+1}}}\cmidrule(lr){{{span+2}-{2*span+1}}}",
            columns + r" \\", r"\midrule", r"\QAProws", r"\bottomrule",
        ])

    group = "cc" if name == T2 else "ccr"
    stub = "c" if name == T2 else "l"
    return "\n".join([
        r"\begingroup%", r"\ifvmode\noindent\fi%", r"\setlength{\tabcolsep}{2pt}%",
        r"\def\QAProws{%", indent("\n".join(table_rows(name, frame)), "  "), "}%",
        r"\ifdim\linewidth<42.9em%",
        r"  \resizebox{\linewidth}{!}{%",
        r"    \begin{tabular}{@{}" + stub + group + r"@{\hspace{8pt}}" + group + "@{}}",
        indent(header(compact), "      "),
        r"    \end{tabular}%", "  }%",
        r"\else%", r"  \small%",
        r"  \begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}" + stub + group * 2 + "@{}}",
        indent(header(wide), "    "),
        r"  \end{tabular*}%", r"\fi%", r"\endgroup%", "",
    ])


def table_body(name, frame):
    """Report means and population SDs in percent."""
    if name == T2:
        groups = ("Write coactivation", "Read coactivation")
        headings = [(rate, r"(\%)") for rate in ["Conditional", "Unconditional"]]*2
        span = 2
        compact = r"$M$ & " + " & ".join(rf"\small\shortstack{{{a}\\{b}}}" for a, b in headings)
        wide = r"$M$ & " + " & ".join(f"{a} {b}" for a, b in headings)
    else:
        groups = (r"Outgoing non-overlap $\bar{H}$ (\%)", r"Incoming non-overlap $\bar{K}$ (\%)")
        span = 3
        compact = r"Block & Avg. & Ref. & Reads & Avg. & Ref. & Writes"
        wide = compact.replace("Ref.", "Reference")

    title = " & ".join(rf"\multicolumn{{{span}}}{{c}}{{{g}}}" for g in groups)
    return standalone(name, frame, span, title, compact, wide)
