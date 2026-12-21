"""Appendix B. Extract the selected Qwen fits and render from compact CSVs."""
import hashlib
import json

import numpy as np
import pandas as pd

BLOCKS = (0, 3, 9, 15, 21, 27)
COLORS = ("#3b5687", "#a34d21", "#137367", "#8c4574", "#737029", "#43364e")
SIDES = ("out", "in")
N = 9600
WIDTH = 2048
GRAPH = "tab_B1_graph"
HEAT = "fig_B1_coactivation"
HIST = "fig_B2_non-overlap"
STRENGTH = "fig_B3_read_strength"


def read(path):
    return pd.read_csv(path, float_precision="round_trip")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def selected_fits(base):
    info = json.loads((base / "manifest.json").read_text())
    assert info["model"]["id"] == "Qwen/Qwen2.5-1.5B"
    assert info["blocks"] == list(BLOCKS) and info["split_sizes"]["test"] == N
    lock = base / "selection_lock.json"
    run = json.loads((base / "all_budgets/analysis_lock.json").read_text())
    assert run["primary_bp"] == 50 and run["selection_lock_sha256"] == sha(lock)
    for path, digest in json.loads(lock.read_text()).items():
        assert sha(base / path) == digest, path
    fits, candidates = read(base / "routers.csv"), read(base / "candidates.csv")
    for row in fits.itertuples():
        pool = candidates[(candidates.block == row.block) & (candidates.degree <= row.budget)]
        best = pool.sort_values(["validation_mse", "degree", "router"]).iloc[0]
        assert row.router == best.router and row.sha256 == best.sha256
    selected = fits[fits.budget == 4].sort_values("block")
    assert tuple(selected.block) == BLOCKS
    return selected


def graph_table(base, weights, fits, counts):
    edges = read(base / "deletion.csv.gz").query("budget == 4 and bp == 50")
    assert np.isfinite(edges.D).all() and not edges.duplicated(["block", "read", "write"]).any()
    rows = []
    for fit in fits.itertuples():
        path = weights / f"A_{fit.block}_{fit.router}.npz"
        assert sha(path) == fit.sha256
        with np.load(path) as archive:
            src, dst, weight = archive["src"], archive["out"], archive["weight"]
        assert np.count_nonzero(weight) == len(src) == fit.nonzero
        assert len(src) / WIDTH == fit.degree and (weight > 0).sum() == fit.positive
        r = counts.loc[fit.block, "z"].sort_index()
        w = counts.loc[fit.block, "u"].sort_index()
        assert len(r) == len(w) == WIDTH
        # Verify the archived per-edge mask independently against the full signed fit.
        mask = ((r.train_count[src].to_numpy() > 0) & (r.test_count[src].to_numpy() >= 48)
                & (w.train_count[dst].to_numpy() > 0))
        e = edges[edges.block == fit.block].sort_values(["write", "read"])
        assert (e.router == fit.router).all()
        order = np.lexsort((src[mask], dst[mask]))
        for values, saved in [(src, e.read), (dst, e.write), (weight, e.weight)]:
            np.testing.assert_array_equal(values[mask][order], saved)
        np.testing.assert_array_equal(e.source_support, r.test_count[e.read])
        quartiles = e.D.quantile([.25, .50, .75])
        rows.append(dict(block=fit.block, router=fit.router, sha256=fit.sha256, width=WIDTH,
                         degree=fit.degree, nonzero=len(src), positive=fit.positive,
                         connected_reads=len(np.unique(src)), connected_writes=len(np.unique(dst)),
                         eligible=len(e), eligible_positive=(e.weight > 0).sum(),
                         eligible_negative=(e.weight < 0).sum(), helpful=(e.D > 0).sum(),
                         delta_q25=quartiles[.25], delta_median=quartiles[.50],
                         delta_q75=quartiles[.75]))
    graph = pd.DataFrame(rows)
    assert (graph.connected_reads.sum(), graph.connected_writes.sum()) == (6370, 9424)
    assert (graph.eligible.sum(), graph.helpful.sum()) == (22108, 21684)
    return graph


def tail_moments(features, eligible):
    """Compute the two feature distributions and their zero-padded sensitivity variants."""
    n = len(features)
    assert n <= eligible and features.feature.is_unique
    stats = {}
    for name, probabilities in (("conditional", features.active_hits / features.support),
                                ("background", features.all_hits / N)):
        np.testing.assert_array_equal(probabilities, features[name])
        # Only the all-eligible variant includes features with too few neighbors.
        all_rates = np.pad(probabilities.to_numpy(), (0, eligible - n))
        stats[name] = probabilities.mean()
        stats[name + "_sd"] = probabilities.std(ddof=0)
        stats[name + "_all"] = probabilities.sum()/eligible
        stats[name + "_all_sd"] = all_rates.std(ddof=0)
    return stats


def coactivation(base, data, fits, counts):
    tails = read(base / "tails.csv.gz").query("budget == 4 and bp == 50 and T <= 16")
    saved = read(base / "heatmap_bins.csv.gz").query(
        "budget == 4 and bp == 50 and T <= 16 and panel == 'corrected'")
    assert tails.corrected_eligible.all() and (tails.degree >= tails["T"]).all()
    assert (tails.support >= 48).all() and not tails.duplicated(
        ["block", "direction", "feature", "T"]).any()
    heat, means = [], []
    for fit in fits.itertuples():
        for direction in SIDES:
            block = fit.block
            focal = counts.loc[block, "z" if direction == "out" else "u"]
            eligible = focal[(focal.train_count > 0) & (focal.test_count >= 48)]
            group = tails[(tails.block == block) & (tails.direction == direction)]
            assert (group.router == fit.router).all()
            np.testing.assert_array_equal(eligible.test_count[group.feature], group.support)
            bins = saved[(saved.block == block) & (saved.direction == direction)]
            for m in range(1, 17):
                key = dict(block=block, direction=direction, M=m)
                features = group[group["T"] == m]
                n = len(features)
                # Exact integer binning with 1 in the rightmost bin.
                index = np.minimum(19, (20 * features.active_hits) // features.support)
                hist = np.bincount(index, minlength=20)
                grid = bins[bins["T"] == m].sort_values("lower")
                if n:
                    np.testing.assert_array_equal(grid.lower, np.arange(20) / 20)
                    np.testing.assert_array_equal(grid.upper, np.arange(1, 21) / 20)
                    np.testing.assert_array_equal(grid["count"], hist)
                    assert (grid.denominator == n).all() and np.isclose((hist / n).sum(), 1)
                for i, count in enumerate(hist):
                    heat.append(dict(**key, lower=i/20, upper=(i+1)/20, count=count,
                                     qualifying=n, fraction=count/n if n else np.nan))
                means.append(dict(**key, eligible=len(eligible), qualifying=n,
                                  **tail_moments(features, len(eligible))))
    means = pd.DataFrame(means)
    m2 = means[means.M == 2].groupby("direction")
    assert list(m2.qualifying.sum().loc[list(SIDES)]) == [3309, 4311]
    np.testing.assert_allclose(m2.conditional.mean().loc[list(SIDES)], [.260, .219], atol=.0005)
    np.testing.assert_allclose(m2.conditional_all.mean().loc[list(SIDES)], [.092, .110], atol=.0005)
    means.to_csv(data / f"{HEAT}_means.csv", index=False)
    pd.DataFrame(heat).to_csv(data / f"{HEAT}.csv", index=False)


def pair_statistics(base):
    pairs = read(base / "all_budgets/pairs.csv.gz")
    assert (pairs.neighbor_minimum == 10).all()
    keep = ((pairs.n >= N * pairs.bp // 10000) & (pairs.n1 >= 10) & (pairs.n2 >= 10)
            & (pairs.j1 >= 0) & (pairs.j2 >= 0))
    np.testing.assert_array_equal(keep, pairs.retained)
    p = pairs[keep].copy()
    keys = ["block", "router", "direction", "feature"]
    ranks = read(base / "validation_pairs.csv.gz")
    p = p.merge(ranks[keys + ["j1", "j2"]], on=keys, how="left",
                validate="many_to_one", suffixes=("", "_locked"))
    assert (p.j1 == p.j1_locked).all() and (p.j2 == p.j2_locked).all()
    assert p.joint.between(0, np.minimum(p.n1, p.n2)).all()
    p[["n1", "n2", "joint"]] = p[["n1", "n2", "joint"]].astype(int)
    p["smaller"] = np.minimum(p.n1, p.n2)
    p["exclusivity"] = 1 - p.joint / p.smaller
    p["joint_rate"] = p.joint / p.n
    np.testing.assert_array_equal(p.E[p.direction == "in"], p.exclusivity[p.direction == "in"])
    np.testing.assert_array_equal(p.y[p.direction == "out"], p.joint_rate[p.direction == "out"])
    return p


def pair_plots(base, data, p):
    p = p[(p.budget == 4) & (p.bp == 50)]
    ordinary = p[p.cohort == "ordinary"]
    assert not ordinary.duplicated(["block", "feature", "direction"]).any()
    hist = []
    for (block, direction), g in ordinary.groupby(["block", "direction"]):
        # Count exact endpoints directly, before the ten-bin aggregation.
        zero, one = (g.joint == g.smaller).sum(), (g.joint == 0).sum()
        bins = np.minimum(9, 10 * (g.smaller - g.joint) // g.smaller)
        heights = np.bincount(bins, minlength=10)
        assert np.isclose((heights / len(g)).sum(), 1)
        mean, sd = g.exclusivity.mean(), g.exclusivity.std(ddof=0)
        for i, count in enumerate(heights):
            hist.append(dict(block=block, direction=direction, lower=i/10, upper=(i+1)/10,
                             count=count, supported=len(g), fraction=count/len(g),
                             exact_zero=zero, exact_one=one, mean=mean, sd=sd))
    assert list(ordinary.groupby("direction").size().loc[list(SIDES)]) == [2549, 3284]
    by_block = ordinary.groupby(["direction", "block"]).exclusivity.mean()
    np.testing.assert_allclose(by_block.groupby("direction").mean().loc[list(SIDES)],
                               [.410, .431], atol=.0005)
    pd.DataFrame(hist).to_csv(data / f"{HIST}.csv", index=False)

    keys = ["block", "feature", "j1", "j2"]
    fields = keys + ["n", "n1", "n2", "joint", "exclusivity", "joint_rate"]
    high = p[(p.direction == "out") & (p.cohort == "high")]
    paired = ordinary[ordinary.direction == "out"][fields].merge(
        high[fields + ["high_cutoff"]], on=keys, suffixes=("_ordinary", "_high"),
        validate="one_to_one")
    assert len(paired) == len(high) == 326 and (paired.n_ordinary >= paired.n_high).all()
    cutoffs = read(base / "high_cutoffs.csv").set_index(["block", "feature"])
    np.testing.assert_array_equal(cutoffs.loc[list(zip(paired.block, paired.feature)), "cutoff"],
                                  paired.high_cutoff)
    assert (paired.exclusivity_high < paired.exclusivity_ordinary).sum() == 269
    assert (paired.joint_rate_high > paired.joint_rate_ordinary).sum() == 308
    np.testing.assert_allclose(
        paired[["exclusivity_ordinary", "exclusivity_high",
                "joint_rate_ordinary", "joint_rate_high"]].median(),
        [.4233, .2546, .1416, .2753], atol=.00005)
    paired.rename(columns={"feature": "read", "j1": "write_1", "j2": "write_2"}).to_csv(
        data / f"{STRENGTH}.csv", index=False)
    summary = []
    for block, g in [*paired.groupby("block"), ("all", paired)]:
        summary.append(dict(
            block=block, pairs=len(g),
            median_H_ordinary=g.exclusivity_ordinary.median(),
            median_H_high=g.exclusivity_high.median(),
            median_joint_ordinary=g.joint_rate_ordinary.median(),
            median_joint_high=g.joint_rate_high.median(),
            H_falls=(g.exclusivity_high < g.exclusivity_ordinary).sum(),
            joint_rises=(g.joint_rate_high > g.joint_rate_ordinary).sum()))
    pd.DataFrame(summary).to_csv(data / f"{STRENGTH}_summary.csv", index=False)


def extract(experiment_root, data, *, from_runs):
    base = experiment_root / "experiments/routing_structure/results"
    fits = selected_fits(base)
    counts = read(base / "training_counts.csv.gz").set_index(["block", "side", "feature"]).sort_index()
    if from_runs:
        graph = graph_table(base, experiment_root / "runs/phase1", fits, counts)
    else:
        graph = read(experiment_root / "paper_figures/appendix/data/tab_B1_graph.csv")
        columns = ["block", "router", "sha256", "degree", "nonzero", "positive"]
        pd.testing.assert_frame_equal(graph[columns], fits[columns].reset_index(drop=True))
        edges = read(base / "deletion.csv.gz").query("budget == 4 and bp == 50")
        for r in graph.itertuples():
            values = edges.loc[edges.block == r.block, "D"]
            assert len(values) == r.eligible and (values > 0).sum() == r.helpful
            np.testing.assert_allclose(values.median(), r.delta_median)
    graph.to_csv(data / f"{GRAPH}.csv", index=False)
    coactivation(base, data, fits, counts)
    pairs = pair_statistics(base)
    pair_plots(base, data, pairs)


def table(graph, out):
    lines = [r"""\begingroup%
\small%
\setlength{\tabcolsep}{3pt}%
\renewcommand{\arraystretch}{1.15}%
\newcommand{\qapTopLine}[1]{\raisebox{-.75em}[0pt][0pt]{#1}}%
\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}ccccccc@{}}
\toprule
 & \qapTopLine{Average} & \qapTopLine{Positive} & \multicolumn{2}{c}{Connected (\%)} & \qapTopLine{Eligible} & \qapTopLine{Median} \\
\cmidrule(lr){4-5}
Block & out-degree & edges (\%) & Reads & Writes & signed edges & projected $\Delta\mathrm{MSE}$ \\
\midrule"""]
    for r in graph.itertuples():
        lines.append(f"{r.block} & {r.degree:.2f} & {100*r.positive/r.nonzero:.1f} & "
                     f"{100*r.connected_reads/r.width:.1f} & {100*r.connected_writes/r.width:.1f} & "
                     f"{r.eligible:,} & ${r.delta_median:+.3f}$ " + r"\\")
    lines.append(r"""\bottomrule
\end{tabular*}%
\endgroup%""")
    (out / f"{GRAPH}.tex").write_text("\n".join(lines) + "\n")


def grid(plt, height, titles, ylabel, bottom):
    fig, axes = plt.subplots(6, 2, figsize=(5.95, height))
    fig.subplots_adjust(left=.169, right=.98, top=.952, bottom=bottom,
                        hspace=.20, wspace=.10)
    for j, title in enumerate(titles):
        axes[0, j].set_title(title, pad=7)
    for i, block in enumerate(BLOCKS):
        axes[i, 0].set_ylabel(f"Block {block}", rotation=0, ha="right",
                              va="center", labelpad=6, size=9)
        for j, ax in enumerate(axes[i]):
            ax.tick_params(labelbottom=i == 5, labelleft=j == 0)
    fig.text(.018, (.952 + bottom) / 2, ylabel, rotation=90,
             ha="center", va="center", size=10)
    return fig, axes


def heatmap(plt, data, out):
    from matplotlib.colors import PowerNorm
    from matplotlib.patches import Patch

    titles = ("Write Coactivation", "Read Coactivation")
    fig, axes = grid(plt, 7.1, titles, "Conditional probability", .15)
    missing = "#c6c8cc"
    for (i, j), ax in np.ndenumerate(axes):
        rows = data[(data.block == BLOCKS[i]) & (data.direction == SIDES[j])]
        fractions = rows.pivot(index="lower", columns="M", values="fraction")
        assert fractions.shape == (20, 16)
        active = fractions.dropna(axis=1, how="all")
        assert active.notna().all().all()
        np.testing.assert_allclose(active.sum(axis=0), 1)
        ax.set_facecolor(missing)
        image = ax.pcolormesh(np.arange(17) + .5, np.arange(21) / 20, fractions,
                              cmap="viridis", norm=PowerNorm(.5, 0, 1),
                              edgecolors="face", linewidth=.22)
        ax.set_xticks(range(1, 17))
        ax.set_yticks([0, 1], labels=["0", "1"])
        ax.tick_params(bottom=i == 5, left=j == 0)
        ax.spines[:].set_visible(False)
        if i == 5:
            ax.set_xlabel(r"Neighbor threshold $M$")

    bar = fig.colorbar(image, cax=fig.add_axes([.169, .06, .46, .018]),
                       orientation="horizontal", ticks=[0, .05, .1, .2, .4, .6, .8, 1])
    bar.set_ticklabels(["0", "0.05", "0.1", "0.2", "0.4", "0.6", "0.8", "1"])
    bar.set_label("Fraction of qualifying features", labelpad=3)
    bar.solids.set_rasterized(False)
    bar.solids.set_edgecolor("face")
    bar.outline.set_visible(False)
    bar.ax.tick_params(length=2, pad=2)
    fig.legend(handles=[Patch(facecolor=missing, label="No qualifying features")],
               loc="center", bbox_to_anchor=(.82, .056), frameon=False, fontsize=9)
    fig.savefig(out / f"{HEAT}.pdf")
    plt.close(fig)


def histogram(plt, data, out):
    titles = ("Outgoing Non-Overlap", "Incoming Non-Overlap")
    fig, axes = grid(plt, 5.9, titles, "Fraction of features", .052)
    for (i, j), ax in np.ndenumerate(axes):
        group = data[(data.block == BLOCKS[i]) & (data.direction == SIDES[j])]
        assert len(group) == 10 and np.isclose(group.fraction.sum(), 1)
        ax.bar(group.lower, group.fraction, width=.1, align="edge", color=COLORS[i],
               edgecolor="white", linewidth=.5)
        ax.set(xlim=(0, 1), ylim=(0, .30))
        ax.set_xticks(np.arange(6)/5, ["0", "0.2", "0.4", "0.6", "0.8", "1"])
        ax.set_yticks([0, .1, .2, .3], ["0", "0.1", "0.2", "0.3"])
        ax.set_axisbelow(True)
        ax.grid(axis="y", linewidth=.4, color=".86")
    fig.savefig(out / f"{HIST}.pdf")
    plt.close(fig)


def scatter(plt, pairs, out):
    from matplotlib.lines import Line2D

    fig, axes = plt.subplots(1, 2, figsize=(5.95, 3.48))
    fig.subplots_adjust(left=.077, right=.982, top=.916, bottom=.199, wspace=.23)
    assert len(pairs) == 326
    for ax, metric, title in zip(axes, ("exclusivity", "joint_rate"),
                                 ("Outgoing Non-overlap", "Joint Write Activation")):
        ax.plot([0, 1], [0, 1], color=".42", linewidth=.7)
        # Keep the full markers at the endpoints. Coordinates remain unjittered.
        ax.scatter(pairs[metric + "_ordinary"], pairs[metric + "_high"],
                   c=pairs.block.map(dict(zip(BLOCKS, COLORS))), s=12, alpha=.56,
                   clip_on=False, linewidths=0, zorder=3)
        ax.set(xlim=(0, 1), ylim=(0, 1), aspect="equal", xlabel="Ordinary activation")
        ax.set_title(title, pad=7)
        for ticks in (ax.set_xticks, ax.set_yticks):
            ticks(np.arange(6)/5, ["0", "0.2", "0.4", "0.6", "0.8", "1"])
    axes[0].set_ylabel("High activation")
    handles = [Line2D([], [], color=c, marker="o", ms=4.5, ls="none", label=f"Block {b}")
               for b, c in zip(BLOCKS, COLORS)]
    fig.legend(handles=handles, ncol=6, frameon=False, loc="lower center", borderaxespad=.2,
               handlelength=.7, handletextpad=.4, columnspacing=1.4, fontsize=9)
    fig.savefig(out / f"{STRENGTH}.pdf")
    plt.close(fig)


def render(data, out, table_dir):
    import matplotlib.pyplot as plt

    table(read(data / f"{GRAPH}.csv"), table_dir)
    with plt.rc_context({"font.size": 8, "axes.titlesize": 10, "axes.labelsize": 9,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.linewidth": .55, "xtick.major.size": 2, "ytick.major.size": 2,
                         "xtick.major.pad": 2, "ytick.major.pad": 2,
                         "figure.constrained_layout.use": False}):
        heatmap(plt, read(data / f"{HEAT}.csv"), out)
        histogram(plt, read(data / f"{HIST}.csv"), out)
        scatter(plt, read(data / f"{STRENGTH}.csv"), out)
