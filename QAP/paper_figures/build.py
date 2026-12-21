"""Rebuild the exhibits cited by the Overleaf sources and check the published values."""
import argparse
from hashlib import sha256
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
EXP = ROOT / "experiments"
REFERENCE = ROOT.parent / "QAP_overleaf_project"
sys.path[:0] = [str(HERE / "main/src"), str(HERE / "appendix/src")]
os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("SOURCE_DATE_EPOCH", "0")

import matplotlib as mpl
import pandas as pd
import activity
import case_plots
import cases
import circuits
import fonts
import intervention_data
import intervention_render
import models
import population
import reconstruction
import routing
import selection
import training

INLINE = ["01_helpful_edges", "04_conditional_firing", "04b_pronoun_and_start_interventions"]
TIKZ = ["intervention_magnitude", "fig_I1_gemma_circuit"]


def check_overleaf(tables, figures):
    """Discover active inputs so a missing exhibit cannot silently go unchecked."""
    main, appendix = [re.sub(r"(?<!\\)%[^\n]*", "", (REFERENCE / name).read_text())
                      for name in ("main.tex", "appendix.tex")]
    linked = re.findall(r"\\(?:input|includegraphics)(?:\[[^]]*\])?\s*\{((?:figures|tables)/[^}]+)\}",
                        main + appendix)
    sources = [Path(name) if "." in name else Path(name + ".tex") for name in linked]
    for path in sources:
        if path.suffix == ".tex":
            built = (tables if path.parent.name == "tables" else figures) / path.name
            if built.read_bytes() != (REFERENCE / path).read_bytes():
                raise ValueError(f"Overleaf fragment differs: {path}")
    # Inline tabulars differ only in alignment whitespace between cells.
    tabulars = re.findall(r"\\begin\{tabular\}.*?\\end\{tabular\}", main + appendix, re.S)
    for name, text in zip(INLINE, tabulars, strict=True):
        generated = (tables / (name + ".tex")).read_text()
        if text.split() != generated.split():
            raise ValueError(f"Inline table differs: {name}")
    expected = {path.name for path in sources if path.parent.name == "tables"}
    assert expected | {name + ".tex" for name in INLINE} == {p.name for p in tables.glob("*.tex")}
    pdfs = {p.name for p in sources if p.suffix == ".pdf"}
    hashes = {}
    for line in (HERE / "published_pdfs.sha256").read_text().splitlines():
        digest, name = line.split()
        hashes[name] = digest
    assert pdfs == set(hashes)
    rendered = {path.name for path in figures.glob("*.pdf")}
    assert pdfs - {stem + ".pdf" for stem in TIKZ} <= rendered
    for name in pdfs:
        if sha256((REFERENCE / "figures" / name).read_bytes()).hexdigest() != hashes[name]:
            raise ValueError(f"Published PDF has changed: {name}")
    print(f"Matched {len(expected)} linked and {len(tabulars)} inline tables, "
          f"{len(sources)-len(expected)-len(pdfs)} circuit sources and {len(pdfs)} published PDF hashes.")


def compare_plot_data(data, points, medians):
    """Compare numbers with the original plotting inputs, independent of PDF layout."""
    pending = {name: HERE / "appendix/data" for name in (
        routing.HEAT, routing.HIST, routing.STRENGTH, "fig_C1_estimators", "fig_I1_gemma_circuit")}
    pending.update(curves=HERE / "data", intervention_magnitude=HERE / "main/data")
    for stem, folder in pending.items():
        file = stem + ".csv"
        new, old = [models.read(d / file) for d in (data, folder)]
        # Checkpoints are authenticated within each run. Serialization headers
        # may change across runs without affecting any plotted measurements.
        if stem == "fig_C1_estimators":
            fields = [c for c in old if not c.endswith("_sha256")]
            new, old = new[fields], old[fields]
        pd.testing.assert_frame_equal(new, old, check_dtype=False, atol=1e-12, rtol=1e-12, obj=stem)
    projection = models.read(HERE / "data/caseB_write_projections.csv")
    original = projection.pivot(index=["context", "edited_read", "family"], columns="write",
                                values=["native_clean", "native_edited", "native_delta"])
    pd.testing.assert_frame_equal(points, original, atol=1e-12, rtol=1e-12)
    pairs = models.read(HERE / "data/caseB_predictions.csv")
    pd.testing.assert_frame_equal(medians, pairs.groupby("write")[cases.METHODS].median().T,
                                  atol=1e-12, rtol=1e-12)
    print("Matched the recorded plotting data for all nine PDFs.")


def typeset(figures):
    """Compile only the two vector figures drawn using TikZ."""
    for name, width, margin in zip(TIKZ, (207, 430), (0.5, 3), strict=True):
        with TemporaryDirectory() as folder:
            tmp = Path(folder)
            shutil.copy2(figures / (name + ".tex"), tmp)
            shutil.copy2(HERE / "appendix/src/wrapper.tex", tmp)
            args = ["pdflatex", "-no-shell-escape", "-halt-on-error", "-interaction=nonstopmode",
                    "-jobname=wrapper", rf"\def\plotwidth{{{width}pt}}\def\marginwidth{{{margin}pt}}"
                    rf"\def\fragment{{{name}.tex}}\input{{wrapper.tex}}"]
            process = subprocess.run(args, cwd=tmp, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            if process.returncode:
                raise RuntimeError(process.stdout[-2000:])
            shutil.copy2(tmp / "wrapper.pdf", figures / (name + ".pdf"))


def build(out, from_runs, compile_tex):
    tables, figures, data = [out / name for name in ("tables", "figures", "data")]
    for folder in (tables, figures, data):
        folder.mkdir(parents=True, exist_ok=True)
    curves = reconstruction.extract(EXP, data)
    for stem, contents in zip(INLINE, (reconstruction.helpful_edges(EXP), cases.conditional_firing(),
                                       cases.intervention_table()), strict=True):
        (tables / (stem + ".tex")).write_text(contents)
    population.render(EXP, data, tables)
    cases.circuits(REFERENCE, figures)
    medians = cases.prediction_data()
    points = cases.write_projections(cases.RETRY)
    medians.to_csv(data / "caseB_medians.csv")
    points.to_csv(data / "caseB_projections.csv")

    frames, stats = intervention_data.extract(EXP / "population_interventions")
    print(f"Checked {stats['edges']:,} edges, {stats['read_deletions']:,} deletions "
          f"and {stats['shuffles']:,} shuffles.")
    for key in ("sign_mean", "blocks", "inactive", "progression", "magnitude"):
        name = "intervention_" + key
        frame = frames[name]
        frame.to_csv(data / (name + ".csv"), index=False)
        rows = frame.to_dict("records")
        if key == "magnitude":
            (figures / (name + ".tex")).write_text(intervention_render.plot(rows))
        else:
            if key == "sign_mean":
                name = "intervention_sign_rotated_mean"
            (tables / (name + ".tex")).write_text(intervention_render.table(name, rows))

    for module in (training, routing, models, circuits, selection):
        module.extract(ROOT, data, from_runs=from_runs)
    activity.extract(ROOT, data)
    for module in (activity, training, circuits, selection):
        module.render(data, tables)
    (figures / "fig_I1_gemma_circuit.tex").write_text(selection.diagram(data))
    with mpl.rc_context():
        case_plots.configure_plot()
        reconstruction.nmse_sweep(curves, figures)
        case_plots.prompt_arrows(points, figures / "05_intervention_arrows_v_2.pdf")
        case_plots.prediction_by_method(medians, figures / "05_prediction_dotplot_by_method_rotated.pdf")
    with mpl.rc_context(), TemporaryDirectory() as tmp:
        fonts.plot_font(Path(tmp))
        routing.render(data, figures, tables)
        models.render(data, figures, tables)
    check_overleaf(tables, figures)
    compare_plot_data(data, points, medians)
    if compile_tex:
        typeset(figures)
        assert len(list(figures.glob("*.pdf"))) == 9


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--from-runs", action="store_true",
                        help="use fresh checkpoints and replay counts after the full experiments")
    parser.add_argument("--check", action="store_true",
                        help="check all values in a temporary directory without invoking pdfLaTeX")
    parser.add_argument("--no-tex", action="store_true",
                        help="save the two TikZ plots as TeX sources only")
    parser.add_argument("--out", type=Path, default=ROOT / "build",
                        help="destination for figures, tables and CSVs (default QAP/build)")
    args = parser.parse_args()
    if not __debug__:
        parser.error("Run Python without -O so numerical checks are enabled.")
    if args.check:
        with TemporaryDirectory() as directory:
            build(Path(directory), args.from_runs, False)
    else:
        if not args.no_tex and not shutil.which("pdflatex"):
            parser.error("Full rendering needs pdfLaTeX. Use --check to verify the numbers without TeX.")
        out = args.out.resolve()
        if out.is_relative_to(REFERENCE.resolve()) or out == REFERENCE.parent:
            parser.error("Choose an output directory separate from the manuscript.")
        build(out, args.from_runs, not args.no_tex)
        print(f"Wrote figures, tables and their data to {out}")


if __name__ == "__main__":
    main()
