"""Draw the paired Case B panels for cases.py."""
import os
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from matplotlib.offsetbox import AnnotationBbox, DrawingArea, HPacker, TextArea, VPacker

WRITE_NAMES = {1397: "general-article", 1506: "in-a/an"}


def configure_plot():
    """Use the paper's Latin Modern Roman when installed."""
    if "QAP_FONT_DIR" in os.environ:
        for weight in ("regular", "bold", "italic"):
            path = Path(os.environ["QAP_FONT_DIR"]) / f"lmroman10-{weight}.otf"
            font_manager.fontManager.addfont(path)
    fonts = ["DejaVu Serif"]
    if any(f.name == "Latin Modern Roman" for f in font_manager.fontManager.ttflist):
        fonts.insert(0, "Latin Modern Roman")
    mpl.rcParams.update({
        "font.family": fonts, "font.size": 8, "mathtext.fontset": "cm",
        "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42,
    })


def prompt_arrows(points, output):
    """Plot the original native projections and report the within-passage contrasts."""
    # Share one range across both writes, including clean sources and edited tips.
    xy = points[['native_clean', 'native_edited']].to_numpy()
    padding = .10 * xy.max()
    limits = (xy.min() - padding, xy.max() + padding)
    ticks = np.arange(np.ceil(limits[0]), np.floor(limits[1]) + 1)
    fig, ax = plt.subplots(figsize=(6.5, 6.5), layout='none')
    fig.subplots_adjust(left=.105, right=.98, bottom=.105, top=.98)
    ax.set(xticks=ticks, yticks=ticks, xlim=limits, ylim=limits, aspect='equal')
    # Use text italics so the hyphen and slash keep their normal text spacing.
    for write, rotation, anchor, offset in [
        (1397, 0, (.5, 0), (0, -24)),
        (1506, 90, (0, .5), (-23, 0)),
    ]:
        style = dict(fontsize=15, rotation=rotation)
        prefix = TextArea('Projection onto', textprops=style)
        suffix = TextArea(WRITE_NAMES[write], textprops=dict(style, fontstyle='italic'))
        label = (VPacker(children=[suffix, prefix], align='center', pad=0, sep=3)
                 if rotation else HPacker(children=[prefix, suffix], align='baseline', pad=0, sep=3))
        # Keep the full ascender box of the rotated label inside the cropped PDF.
        ax.add_artist(AnnotationBbox(label, anchor, xycoords='axes fraction', xybox=offset,
                                     boxcoords='offset points', frameon=False, pad=.42 if rotation else 0))
    ax.tick_params(labelsize=9, length=2.5, color='#6e7780')
    ax.spines[['left', 'bottom']].set_color('#6e7780')
    ax.spines[['left', 'bottom']].set_linewidth(.65)
    ax.set_axisbelow(True)
    ax.grid(color='#e8ebed', lw=.45)
    ax.axline((0, 0), slope=1, color='#757c81', lw=.9, ls='-', zorder=1)
    white = dict(facecolor='white', edgecolor='none', pad=1)
    # Reflect the two label centers across the equal-projection line.
    center = (6.18, 4.12)
    ax.text(3.75, 3.75, 'Equal projections', rotation=45, ha='center', va='center',
            bbox=white, color='#4b545a', fontsize=10)

    # Separate nearly coincident numerals by a few points. Arrow coordinates stay exact.
    offsets = {
        'A': {1: (-2, 2), 2: (2, -2), 6: (0, 3), 7: (0, -3), 8: (-2, -1),
              9: (3, -2), 14: (2, 1), 19: (-3, 2)},
        'B': {1: (0, -1), 3: (3.5, 0), 4: (1, 2), 11: (-4.5, 0), 12: (0, 1),
              14: (-3, 1), 16: (-2, -2), 19: (2, 1)},
    }
    for context, read, associated, alternative, color, description, anchor in [
        ('A', 15, 1397, 1506, '#0966a1', 'article-context', center),
        ('B', 1421, 1506, 1397, '#be4b0b', '… in <article>…', center[::-1]),
    ]:
        group = points.loc[context.lower(), read]
        start = group.native_clean[[1397, 1506]].to_numpy()
        end = group.native_edited[[1397, 1506]].to_numpy()
        # Start each dash pattern at the solid arrowhead to avoid a gap at the tip.
        direction = (end-start) / np.linalg.norm(end-start, axis=1, keepdims=True)
        base = end - .10 * direction
        side = .04 * direction[:, ::-1] * [-1, 1]
        ax.plot(*np.stack([base, start]).transpose(2, 0, 1), color=color, alpha=.63,
                lw=1.05, ls=(0, (3.5, 2)), zorder=2)
        ax.fill(*np.stack([end, base+side, base-side]).transpose(2, 0, 1),
                color=color, alpha=.63, lw=0, zorder=2)
        for family, xy in zip(group.index, start):
            ax.annotate(str(family), xy, xytext=offsets[context].get(family, (0, 0)),
                        textcoords='offset points', color=color, ha='center', va='center',
                        weight='bold', fontsize=8.5, zorder=5, gid=f'pair-{family}-{context}',
                        bbox=dict(facecolor='white', edgecolor='none', pad=.1))
        # Compare signed native projection changes within each passage.
        delta = group.native_delta
        contrast = delta[associated] - delta[alternative]
        count = int((contrast < 0).sum())
        label = VPacker(children=[
            TextArea(f'{context} · Remove R{read}', textprops=dict(color=color, weight='bold', size=14, bbox=white)),
            TextArea(description, textprops=dict(color=color, fontstyle='italic', size=14, bbox=white)),
            TextArea(f'{count}/{len(group)} larger decrease', textprops=dict(size=13.5, bbox=white)),
        ], align='center', pad=0, sep=2)
        ax.add_artist(AnnotationBbox(label, anchor, box_alignment=(.5, .5), frameon=False))
        # Wrap the statistic without moving the original legend headings.
        direction_label = HPacker(children=[
            TextArea('along', textprops=dict(size=13.5)),
            TextArea(WRITE_NAMES[associated], textprops=dict(size=13.5, fontstyle='italic')),
        ], align='baseline', pad=0, sep=4)
        ax.add_artist(AnnotationBbox(direction_label, (.5, 0), xycoords=label,
                                     xybox=(0, -1.5), boxcoords='offset points',
                                     box_alignment=(.5, 1), pad=.1,
                                     bboxprops=dict(facecolor='white', edgecolor='none')))

    fig.savefig(output, bbox_inches='tight', pad_inches=.022)
    plt.close(fig)


def prediction_by_method(medians, output):
    """Show the two writes side by side for each prediction method."""
    labels = ["Indefinite\narticle", "All three\ncircuit reads", "Full router", "Observed\nMLP"]
    columns = np.arange(len(labels))
    fig = plt.figure(figsize=(5.05, 3.35), layout="none")
    ax = fig.add_axes([.105, .10, .865, .81])
    ax.set(ylim=(-3.92, 2.02), xlim=(columns[0]-.36, columns[-1]+.40), yticks=range(-3, 3),
           xticks=columns, xticklabels=labels)
    ax.set_ylabel("Median projected contrast (A-B)", fontsize=12, labelpad=6)
    ax.get_xticklabels()[-1].set_weight("bold")
    ax.axhline(0, color="#7c878f", lw=.85)
    ax.axvline(columns[-2:].mean(), color="#c1c9ce", lw=.75)
    ax.spines[:].set_visible(False)
    ax.tick_params(axis="x", length=0, pad=5, labelsize=13)
    ax.tick_params(axis="y", length=0, pad=5, labelsize=12)
    ax.grid(axis="y", color="#e1e5e7", lw=.55)
    legend_items = []
    for write, color, marker, side, description in [
        (1397, "#0966a1", "o", 1, "general article"),
        (1506, "#be4b0b", "D", -1, "… in a/an…"),
    ]:
        ax.axhline(medians.loc["native", write], color=color, ls=(0, (4, 3)),
                   lw=.9, alpha=.7, zorder=1.8)
        key = DrawingArea(14, 14)
        key.add_artist(plt.Line2D([7], [7], marker=marker, color=color, ms=10, ls="none"))
        caption = HPacker(children=[
            TextArea(f"W{write}:", textprops=dict(size=14)),
            TextArea(description, textprops=dict(size=14, fontstyle="italic")),
        ], align="baseline", pad=0, sep=0 if write == 1506 else 3)
        legend_items.append(HPacker(children=[key, caption], align="center", pad=0, sep=3))
        for i, (col, value) in enumerate(medians[write].items()):
            # Stagger the near-zero pair only along the categorical axis.
            x = columns[i] - (side * .06 if col == "focal_pred" else 0)
            above = side > 0 and col in ("focal_pred", "native")
            text = format(value, "+.3f" if col == "focal_pred" else "+.2f").replace("-", "−")
            ax.plot(x, value, marker=marker, ms=6, color=color, ls="none", zorder=3)
            ax.annotate(text, (x, value), xytext=(0, 6 if above else -6),
                        textcoords="offset points", va="bottom" if above else "top", ha="center",
                        color=color, weight="bold" if col == "native" else "normal", fontsize=9.5,
                        bbox=dict(facecolor="white", edgecolor="none", pad=.6))
    legend = HPacker(children=legend_items, align="center", pad=0, sep=25)
    ax.add_artist(AnnotationBbox(legend, (.5, .98), xycoords=fig.transFigure, frameon=False, pad=0))
    fig.savefig(output, bbox_inches="tight", pad_inches=.068)
    plt.close(fig)
