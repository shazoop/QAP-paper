"""Booktabs fragments and vector artwork for the five read-deletion exhibits."""
from decimal import Decimal, ROUND_HALF_UP


def display(field, value):
    """Round only for display. Reference-only values use decimal half-up."""
    places = 2 if "_pct" in field else 3
    unit = Decimal(1).scaleb(-places)
    return str(Decimal(str(value)).quantize(unit, rounding=ROUND_HALF_UP))


def cell(row, field):
    mean = display(field, row[field])
    sd = display(field, row[field + "_sd"])
    return rf"${mean}\,({sd})$"


def performance(row):
    return [cell(row, key) for key in ("direct_sign_pct", "direct_rae", "full_rae")]


def table(name, rows):
    """Return a float-free fragment. Preserve the single-column transposed option."""
    compact = name == "intervention_sign_rotated_mean"
    name = name.removesuffix("_mean")
    if name == "intervention_sign":
        cols = "lrccc"
        header = r"Coefficient sign & Edges & Sign agreement (\%) & Edge RAE & Full column RAE"
        body = [[r["coefficient"], f'{r["edges"]:,}', *performance(r)] for r in rows]
    elif name == "intervention_sign_rotated":
        cols = "lccc"
        header = (r"& \multicolumn{3}{c}{Edges} \\" "\n"
                  r"\cmidrule(l){2-4}" "\n" r"Metric & Positive & Negative & "
                  r"\multicolumn{1}{@{\qapDivider}c@{}}{All}")
        metrics = ["Edge count", r"Sign agreement (\%)", "Edge RAE",
                   r"$\mathrm{RAE}_{\mathrm{Full}} - \mathrm{RAE}_{\mathrm{QAP}}$"]
        columns = [[f'{r["edges"]:,}', cell(r, "direct_sign_pct"), cell(r, "direct_rae"),
                    cell(r, "full_minus_edge_rae")] for r in rows]
        body = list(zip(metrics, *columns, strict=True))
    elif name == "intervention_blocks":
        cols = "cccc"
        header = r"Block & Sign agreement (\%) & Edge RAE & Full column RAE"
        body = [[r["block"], *performance(r)] for r in rows]
    elif name == "intervention_inactive":
        cols = "cccccc"
        header = (r"& & & \multicolumn{3}{c}{Full column} \\" "\n"
                  r"\cmidrule{4-6}" "\n"
                  r"Block & \smash{\shortstack{Inactive write\\examples (\%)}} & Edge RAE"
                  r" & Sign agreement (\%) & RAE & \% edges with RAE $< 1$")
        body = [[r["block"], display("coverage_pct", r["coverage_pct"]), cell(r, "direct_rae"),
                 cell(r, "full_sign_pct"), cell(r, "full_rae"),
                 display("edges_full_rae_lt_1_pct", r["edges_full_rae_lt_1_pct"])] for r in rows]
    elif name == "intervention_progression":
        cols = "lc"
        header = r"Predictor & RAE"
        labels = {"Shuffled magnitudes": "Permuted edge", "Learned magnitudes": "Learned edge"}
        body = [[labels.get(r["predictor"], r["predictor"]), cell(r, "rae")] for r in rows]
    else:
        raise KeyError(name)

    lines = [r"\begingroup%"]
    if name == "intervention_sign_rotated":
        if compact:
            lines.extend([r"\footnotesize%", r"\setlength{\tabcolsep}{3pt}%"])
        else:
            lines.extend([r"\small%", r"\setlength{\tabcolsep}{6pt}%"])
        # A tabular | would leave gaps above and below each booktabs rule.
        lines.append(r"""% Draw one divider from the center of the cmidrule to the center of the bottomrule.
\makeatletter%
\newcommand{\qapDivider}{%
  \hspace{-.5\arrayrulewidth}%
  \smash{\vrule width\arrayrulewidth
    height\dimexpr\ht\@arstrutbox+\belowrulesep+.5\cmidrulewidth\relax
    depth\dimexpr\dp\@arstrutbox+(\ht\@arstrutbox+\dp\@arstrutbox)*""" + str(len(body)) + r"""
      +2\aboverulesep+\lightrulewidth+\belowrulesep+.5\heavyrulewidth\relax}%
  \hspace{\dimexpr\tabcolsep-.5\arrayrulewidth\relax}}%
\makeatother%""")
        begin = r"\begin{tabular}{@{}" + cols + "@{}}"
        end = r"\end{tabular}%"
        if compact:
            begin = r"\resizebox{\linewidth}{!}{%" + "\n" + begin
            end += "\n}%"
    else:
        lines.extend([r"\small%", r"\setlength{\tabcolsep}{1.5pt}%"])
        begin = r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}" + cols + "@{}}"
        end = r"\end{tabular*}%"
    lines.extend([r"\renewcommand{\arraystretch}{1.18}%", begin,
                  r"\toprule", header + r" \\", r"\midrule"])
    for i, cells in enumerate(body):
        if i == 2 and name == "intervention_inactive":
            lines.append(r"\addlinespace[4pt]")
        if i == 2 and name == "intervention_sign":
            lines.append(r"\midrule")
        lines.append(" & ".join(map(str, cells)) + r" \\")
    return "\n".join([*lines, r"\bottomrule", end, r"\endgroup%", ""])


# All coordinates are TeX points.
LEFT, RIGHT, XMIN, XMAX = 27, 168, -0.56, 0.12
TICKS = (-.5, -.4, -.3, -.2, -.1, 0, .1)


def x(value):
    return LEFT + (value - XMIN) * (RIGHT - LEFT) / (XMAX - XMIN)


def y(i):
    return 124 - 17 * i


def plot(rows):
    """One interval per block, with a common horizontal scale and true positions."""
    code = [r"""\begin{tikzpicture}[x=1pt,y=1pt,every node/.style={inner sep=0pt,font=\small}]
\definecolor{point}{HTML}{095F92}
\definecolor{bar}{HTML}{485A67}
\definecolor{guide}{HTML}{D7DDE1}
\definecolor{axis}{HTML}{687781}""",
            r"\node[font=\footnotesize] at (13,140) {Block};",
            rf"\node at ({(LEFT + RIGHT)/2},7) "
            r"{$\mathrm{RAE}_{\mathrm{learned}} - \mathrm{RAE}_{\mathrm{shuffled}}$};",
            rf"\draw[axis,line width=.45pt] ({LEFT},30) -- ({RIGHT},30);"]
    for tick in TICKS:
        style = "axis,dash pattern=on 2pt off 1.5pt,line width=.35pt" if tick == 0 else "guide,line width=.32pt"
        code += [rf"\draw[{style}] ({x(tick):.6f},30) -- ({x(tick):.6f},133);",
                 rf"\draw[axis,line width=.45pt] ({x(tick):.6f},30) -- +(0,-2);"]
        if tick in (-.4, -.2, 0):
            code.append(rf"\node[font=\footnotesize] at ({x(tick):.6f},21) {{${tick}$}};")
    for i, row in enumerate(rows):
        lo, mid, hi = [x(row["learned_minus_shuffled_" + key]) for key in ("q1", "median", "q3")]
        cy = y(i)
        code += [rf"\node at (13,{cy}) {{{row['block']}}};",
                 rf"\draw[bar,line width=.92pt] ({lo:.6f},{cy}) -- ({hi:.6f},{cy});"]
        for cap in (lo, hi):
            code.append(rf"\draw[bar,line width=.60pt] ({cap:.6f},{cy-2.9}) -- +(0,5.8);")
        code.append(rf"\filldraw[fill=point,draw=white,line width=.7pt] ({mid:.6f},{cy}) circle[radius=3pt];")
    return "\n".join(code + [r"\end{tikzpicture}%", ""])
