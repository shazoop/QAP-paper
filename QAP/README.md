# QAP replication

Run commands from this directory with Python 3.11 and assertions enabled.

```bash
python -m pip install -r paper_figures/requirements.txt
python paper_figures/build.py --check
python paper_figures/build.py --no-tex
```

The first build checks the recorded measurements in a temporary directory. The second saves the tables, numerical inputs, seven Matplotlib PDFs and TikZ sources under `build/`. For all nine PDFs, install pdfLaTeX and run `python paper_figures/build.py`.

See the [figure and table guide](paper_figures/README.md) for the source of each result. The [full reproduction protocol](REPRODUCE.md) uses `experiments/new_run.py` to prepare a separate working copy. This prevents old selections and resumable training scripts from mixing measurements across runs. The full workflow uses [the CUDA environment](requirements.txt), the shared dictionary in [src/sae.py](src/sae.py) and the [corpus inputs](DATA.md).
