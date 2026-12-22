# Rebuild the exhibits

Run from `QAP/` with Python 3.11. Install the CPU dependencies with `python -m pip install -r paper_figures/requirements.txt`. The full training environment also includes these packages.

| Command | What it produces |
| --- | --- |
| `python paper_figures/build.py --check` | Checks the numbers and renders the seven Matplotlib figures in a temporary directory. No TeX installation needed. |
| `python paper_figures/build.py --no-tex` | Saves the same outputs in `build/`, including TeX sources for both TikZ plots. |
| `python paper_figures/build.py` | Also compiles the magnitude and Gemma plots with pdfLaTeX. |
| `python paper_figures/build.py --from-runs` | Uses the new fits, activation codes and feature counts after all [native measurements and replay steps](../REPRODUCE.md). |

Use `--out PATH` for a different output directory. The tables go to `tables/`, the figures to `figures/` and intermediate values to `data/`. The two main circuit diagrams are TeX inputs in the paper and remain TeX inputs here. Use pdfLaTeX with geometry, booktabs, multirow, amsmath, amsfonts, graphicx, TikZ and its arrows.meta library. For Latin Modern Roman, set `QAP_FONT_DIR` to the directory containing the regular, bold and italic `lmroman10-*.otf` fonts. For example, with TeX Live installed, run `export QAP_FONT_DIR="$(dirname "$(kpsewhich lmroman10-regular.otf)")"` if that file is available. The plots fall back to DejaVu Serif. PDF metadata, fonts and text placement can vary across rendering environments.

## Where the numbers come from

The [build script](build.py) follows active figure and table inclusions in [main.tex](../../QAP_overleaf_project/main.tex) and [appendix.tex](../../QAP_overleaf_project/appendix.tex). Unused variants in the snapshot are outside the build. The three tables embedded directly in the main text get standalone fragments in the output.

| Paper content | Generator | Measurement source under `experiments/` |
| --- | --- | --- |
| NMSE curves and inline helpful edges | [reconstruction.py](main/src/reconstruction.py) | `reconstruction/results/curves.csv`, Qwen native write variance in `generalization`, and `routing_structure/results/all_budgets/deletion_summary.csv` |
| Edge sign, magnitude, block, inactive and predictor comparisons | [intervention_data.py](main/src/intervention_data.py), [intervention_render.py](main/src/intervention_render.py) | [Population interventions](../experiments/population_interventions/README.md), including 22,108 edge scores and 1,000 magnitude permutations |
| Conditional and unconditional coactivation, non-overlap | [population.py](main/src/population.py) | `routing_structure/results/{tails,pairs}.csv.gz` |
| Main circuits and inline pronoun tables, article arrows and prediction dots | [cases.py](main/src/cases.py), [case_plots.py](main/src/case_plots.py) | `case_studies/results/`, including `study_B_retry/`, and the signed deletion rows in `routing_structure` |
| Training table A1 | [training.py](appendix/src/training.py) | Reconstruction manifest, epoch summaries, frozen path and validation selections |
| Graph table B1, coactivation, non-overlap and read strength plots | [routing.py](appendix/src/routing.py) | Routing selections, signed edges, heatmap bins and held-out pair counts |
| Estimator plot and comparison C1 | [models.py](appendix/src/models.py) | `transcoder_comparison/results/`, including paired document errors and Pearson graph measurements |
| Pronoun and article examples, interventions and inactive writes | [circuits.py](appendix/src/circuits.py), [activity.py](appendix/src/activity.py) | Discovery panels, paired prompts, native interventions and matched controls from `case_studies` |
| Model comparison and H1 | [models.py](appendix/src/models.py) | Qwen, Gemma and 7B selections, sample-specific feature counts and intervention summaries |
| Gemma circuit and intervention table I1 | [selection.py](appendix/src/selection.py) | `generalization/followup/results/`, including the intended-code replay and original native effects |
| Gemma how-and-what examples I2 | [selection.py](appendix/src/selection.py), [circuits.py](appendix/src/circuits.py) | The two strongest distinct snippets per feature from [32 recorded candidates](appendix/data/gemma_discovery.csv). With `--from-runs`, these come from `generalization/followup/results/shortlist_examples.csv` and the Gemma token offsets. |

The population tables weight blocks equally, then features equally within each block. Intervention statistics give each eligible signed edge equal weight. The helpful-edge percentage in the main model comparison pools edges. The estimator comparison averages block percentages.

## What the check establishes

* The linked table fragments must match the snapshot exactly. The inline tables must match after whitespace normalization. The main circuits use the paper's TikZ geometry. The code fills in all ten signed edge labels using the cap-4 router. The 25-basis-point sensitivity rows include R1421, which has 47 test firings.
* For the nine PDFs the check compares regenerated numerical inputs to the archived plotting data, including the 42 penalty points, paired arrow endpoints, contrast medians, histogram bins and Gemma weights. [Published PDF hashes](published_pdfs.sha256) identify the original files independently of local rendering.
* The recorded build uses the archived graph connectivity totals, article token offsets and [Gemma and 7B feature counts](data/). The full workflow recomputes these from native runs with [replay.py](replay.py), [replay_nmse.py](replay_nmse.py) and `--from-runs`. It checks the local selections and fits before comparing with the paper. Hardware and kernel differences can change feature identities and trigger these checks.
