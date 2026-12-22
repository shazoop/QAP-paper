# Many-to-Many Sparse Routing between Interpretable Features

This repository reproduces the tables and figures in the [main text](QAP_overleaf_project/main.tex) and [appendix](QAP_overleaf_project/appendix.tex). The Overleaf snapshot supplies the reference values, figure layouts and filenames. Generated outputs stay separate under `QAP/build/`.

## Check the recorded results

Start at the repository root with Python 3.11. This check runs on CPU, uses the recorded measurements and requires no model downloads or LaTeX installation.

```bash
cd QAP
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r paper_figures/requirements.txt
python paper_figures/build.py --check
```

The check covers 19 linked tables, three inline tables, two TikZ circuit diagrams and the data behind nine PDF figures. It also checks the published PDF files against hashes from the original figure archive.

* [Rebuild the exhibits](QAP/paper_figures/README.md) for output options, TeX dependencies, and the mapping from exhibits to measurements and code.
* [Reproduce the measurements](QAP/REPRODUCE.md) for the full GPU workflow, from corpus acquisition through SAE training, router fitting and interventions.
* [Data sources](QAP/DATA.md) gives the corpus checksums and notices.

Model weights, SAE and router checkpoints, native activations, sparse code caches and full corpora are excluded. The scripts generate those locally or obtain the pinned inputs during a new run.
