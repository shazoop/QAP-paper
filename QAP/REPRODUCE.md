# Reproduce the measurements

Use this workflow to train the SAEs, fit routers and measure interventions. For rendering from the recorded measurements, use [the exhibit instructions](README.md).

## Set up an isolated run

Start in `QAP/` with Python 3.11 on Linux. The native experiments need a CUDA GPU with BF16 support. The original smaller models used an RTX 4080 SUPER. The 7B runner checks for one visible GPU with at least 38 GiB of memory. It originally ran on a 40 GB A100. If your machine has several GPUs, select one with `CUDA_VISIBLE_DEVICES`. Obtain access to [Gemma 3 1B pretrained](https://huggingface.co/google/gemma-3-1b-pt) and authenticate the Hugging Face CLI before Gemma extraction.

Run the blocks below in order in one Bash session. The first command creates a new directory outside the checkout. The copy keeps the fixed sampling inputs, model revisions, exhibit files and 1.5B reference for the 7B comparison. It omits old training caches, experiment outputs and selection locks. Several scripts resume from existing files and would otherwise mix fresh estimates with historical selections.

```bash
set -euo pipefail
python3.11 experiments/new_run.py ../../qap-rerun
cd ../../qap-rerun/QAP
python3.11 -m venv ../venv
source ../venv/bin/activate
python -m pip install -r requirements.txt
mkdir -p runs/data
curl -fL https://raw.githubusercontent.com/nltk/nltk_data/gh-pages/packages/corpora/brown.zip -o runs/data/brown.zip
curl -fL https://raw.githubusercontent.com/nltk/nltk_data/gh-pages/packages/corpora/gutenberg.zip -o runs/data/gutenberg.zip
sha256sum -c <<'CHECKSUMS'
9b275f9b3b95d7bd66ccfb7cd259f445a13bbe5d1f4107aba09fd3e8364bafa6  runs/data/brown.zip
2d3c3ab548c653944310f37f536443ec85d0a0ad855fcae217a0c9efdce2d611  runs/data/gutenberg.zip
CHECKSUMS
hf download Qwen/Qwen2.5-1.5B --revision 8faed761d45a263340a0528343f099c05c9a4323 --cache-dir runs/data/model-hub
hf download Qwen/Qwen2.5-1.5B-Instruct --revision 989aa7980e4cf806f80c7fef2b1adb7bc71aa306 --cache-dir runs/phase1/explainer-hub
```

See [corpus notes](DATA.md) for provenance. Keep assertions enabled throughout. Do not run Python with `-O`.

## Qwen2.5-1.5B reconstruction and graph measurements

The fixed Brown windows identify the exact token positions, including the 9,600 held-out positions. The second command recreates the prior exposure windows used to exclude overlap in the case studies. It requires only Brown and the tokenizer. Training fits a read and a write SAE at each of six blocks. The explainer labels the discovery panels locally. The seven-point penalty path is frozen before test extraction.

```bash
python experiments/reconstruction/collect.py restore
python experiments/reconstruction/collect.py prior-excerpts
python experiments/reconstruction/collect.py train discovery fragments
python experiments/reconstruction/train.py
python experiments/reconstruction/catalogs.py panels
python experiments/reconstruction/catalogs.py explain
python experiments/reconstruction/finish.py
python experiments/reconstruction/budget_sweep.py
python experiments/routing_structure/test_phase2.py
python experiments/routing_structure/run.py gate
python experiments/routing_structure/run.py full
python experiments/routing_structure/run.py all-budgets
```

The historical budget sweep supplies checks for caps 1 and 4. The routing analysis selects caps 1, 4 and 16 for the paper. The gate should select 50 basis points, or 48 firings on 9,600 positions. The full analysis writes the selection lock and sparse codes that the later experiments check. The original cap-4 deletion result was 21,684 helpful edges among 22,108 eligible edges.

## Pronoun and indefinite-article cases

The first sequence recreates discovery, controlled prompts, matched controls and the original comparisons. The second uses disjoint development and confirmation books for the block-9 article case. The discovery screens and confirmation controls depend on the original feature identities. The scripts implement the recorded choices of features, labels and prompts.

```bash
export OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4
for stage in audit screen development lock evaluate matched
do
    python experiments/case_studies/run.py "$stage"
done
export OPENBLAS_NUM_THREADS=3 OMP_NUM_THREADS=3
python experiments/case_studies/retry_screen.py
python experiments/case_studies/retry_data.py development
python experiments/case_studies/retry_eval.py development
python experiments/case_studies/retry_lock.py
python experiments/case_studies/retry_data.py confirmation
python experiments/case_studies/retry_eval.py confirmation
python experiments/case_studies/retry_stats.py
python experiments/case_studies/interpretation/audit.py
```

The article confirmation screen produced 23 paired families out of 24 attempted. The interpretation audit checks all 141,680 screened positions.

## Transcoder and correlation baselines

The first report produces the paired MSE table used for the document-level comparison. The second incorporates its intervals.

```bash
python experiments/transcoder_comparison/transcoders.py
python experiments/transcoder_comparison/features.py
python experiments/transcoder_comparison/correlation.py
python experiments/transcoder_comparison/graph_metrics.py
python experiments/transcoder_comparison/report.py
python experiments/transcoder_comparison/paired.py
python experiments/transcoder_comparison/report.py
python experiments/transcoder_comparison/verify.py
```

## Gemma and the shared-write case

The extractor downloads Gemma revision `fcf18a2a879aab110ca39f8bffbccd5d49d8eb29` under `runs/phase5/hub`. It scores the same Brown character spans using Gemma's tokenizer.

```bash
python experiments/generalization/passages.py
python experiments/generalization/score.py qwen
python experiments/generalization/extract.py
python experiments/generalization/fit_gemma.py
python experiments/generalization/score.py gemma
python experiments/generalization/followup/discover.py
for stage in possessive_pilot development lock evaluate
do
    python experiments/generalization/followup/case.py "$stage"
done
python experiments/generalization/followup/intended.py
```

The Gemma examples table uses `followup/results/shortlist_examples.csv` from the discovery step. The interventions table uses `followup/results/intended/summary.csv`. The final step projects the intended read change through the full router column. It checks the archived clean amplitudes and compares all 6,240 replayed native projections and edit norms to the preceding evaluation.

## Qwen2.5-7B scaling

The 7B runner fetches revision `d149729398750b98c0af14eb82c78cfe92750796` and uses the exact Brown token sample from the shared passages. Its matched sample has 9,600 positions. The expanded sample has 22,500. The reference hashes in `STARTING_FILES.json` check the original 1.5B comparison stored separately by the setup command. The newly measured 1.5B rows stay in `experiments/generalization/results/qwen/`.

```bash
python experiments/scaling/tests.py
python experiments/scaling/runner.py
mkdir -p experiments/scaling/results/blocks
cp runs/phase6/results/{inputs.json,test_samples.json,status.json,support_by_sample.csv} experiments/scaling/results/
cp -R runs/phase6/results/{0,3,9,15,21,27} experiments/scaling/results/blocks/
```

The copy step exposes compact score tables to the exhibit builders. Fits and native activations stay in `runs/phase6/`.

## Population interventions and exhibits

Follow [the population intervention commands](experiments/population_interventions/README.md) in this working copy for Qwen 1.5B, Gemma and Qwen 7B. Then regenerate the Gemma and 7B feature counts and the expanded-sample NMSE. These commands read the local native arrays and fits. They do not require an external checkpoint archive.

```bash
python paper_figures/replay.py gemma
python paper_figures/replay.py 7b
python paper_figures/replay_nmse.py
python paper_figures/build.py --from-runs
```

The [exhibit instructions](paper_figures/README.md) explain the TeX packages and the `--no-tex` option. Build outputs go to `build/`. The final command compares your regenerated tables and plot inputs with the published ones.

Exact replay is sensitive to GPU kernels, numerical precision and library builds. A changed SAE can alter feature identities, support counts and selected routers. Several scripts stop on deviations from the recorded selections or sample fingerprints. The Gemma intended-edit replay also requires an exact match to the original clean attempts file. Investigate the first failed check before interpreting downstream claims. Preserve new measurements separately from the published ones.
