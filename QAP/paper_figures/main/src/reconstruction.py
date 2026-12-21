"""Compute held-out NMSE and helpful edge fractions at the published caps."""
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

blocks = [0, 3, 9, 15, 21, 27]
colors = ['#3b5687', '#a34d21', '#137367', '#8c4574', '#737029', '#43364e']


def extract(exp, data):
    curves = pd.read_csv(exp/'reconstruction/results/curves.csv').rename(
        columns={'layer': 'block', 'average_out_degree': 'degree'})
    scores = pd.read_csv(exp/'generalization/results/qwen/quality.csv')
    variance = scores.query("method == 'write_sae'").set_index('block').test_variance
    curves['nmse'] = curves.test_mse / curves.block.map(variance)
    assert len(curves) == 42 and curves.nmse.gt(0).all()
    curves.to_csv(data/'curves.csv', index=False)
    return curves


def helpful_edges(exp):
    directory = exp/'routing_structure/results/all_budgets'
    summary = pd.read_csv(directory/'deletion_summary.csv').query("bp == 50")
    fractions = summary.pivot(index='block', columns='budget', values='positive')
    assert list(fractions.columns) == [1, 4, 16] and list(fractions.index) == blocks
    assert np.isfinite(fractions).all().all()
    header = r"""\begin{tabular}{@{}c|ccc@{}}
\toprule
\multicolumn{4}{c}{\textbf{Helpful Edges (\%)}} \\
\midrule
\multirow{2}{*}{\textbf{Block}}
 & \multicolumn{3}{c}{\textbf{Out-Degree Cap}} \\
 & 1 & 4 & 16 \\
\hline"""
    rows = [" & ".join([str(b), *(f"{100*x:.1f}" for x in fractions.loc[b])]) + r" \\"
            for b in blocks]
    return "\n".join([header, *rows, r"\bottomrule", r"\end{tabular}", ""])


@mpl.rc_context({'figure.constrained_layout.use': False, 'axes.linewidth': .65, 'font.size': 9.5})
def nmse_sweep(curves, out):
    """Plot one point per fitted penalty, including the intercept-only router."""
    f, ax = plt.subplots(figsize=(232/72, 174/72))
    f.subplots_adjust(left=.156, right=.977, bottom=.19, top=.971)
    marker = dict(marker='o', ms=3.65, mec='white', mew=.33)
    for block, color in zip(blocks, colors):
        path = curves[curves.block == block].sort_values('penalty', ascending=False)
        if len(path) != 7 or path.penalty.nunique() != 7:
            raise ValueError(f'Expected seven distinct penalties for Block {block}')
        # Keep markers above crossing lines, with equal weight for every fit.
        ax.plot(path.degree, path.nmse, color=color, lw=1.1, label=str(block))
        ax.plot(path.degree, path.nmse, color=color, ls='none', zorder=3, **marker)

    # All nonzero degrees lie above the linear interval next to zero.
    ax.set_xscale('symlog', linthresh=.001, linscale=.72)
    ticks = [0, .001, .01, .1, 1, 10, 100]
    ax.set_xticks(ticks, [str(x) for x in ticks])
    ax.minorticks_off()
    ax.set_ylim(.38, 1.025)
    ax.margins(x=.03)
    ax.set_xlabel('Average Out-Degree', fontsize=11, labelpad=3)
    ax.set_ylabel('NMSE', fontsize=11, labelpad=2)
    ax.tick_params(width=.6, length=2.7, pad=2)
    legend = ax.legend(title='Block', loc='lower left', ncol=2, fontsize=9, title_fontsize=10,
                       frameon=False, columnspacing=1.2, handlelength=1.6, handletextpad=.45,
                       borderaxespad=.4, labelspacing=.45)
    for line in legend.get_lines():
        line.set(**marker)
    f.savefig(out / '01_reconstruction_deletion_MSEonly.pdf')
    plt.close(f)
