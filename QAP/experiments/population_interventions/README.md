# Population read deletions

Run commands from the QAP directory with Python 3.11 and the project dependencies. Leave Python assertions enabled. Native measurements use BF16 CUDA, and the 7B run used a 40 GB A100. These experiments expect the recorded router choices, edge IDs and supports. Different training hardware or library versions can cause a validation failure.

## Check the saved results on CPU

```sh
D=experiments/population_interventions
python "$D/check_population.py" "$D/results/eligible_edges.csv"
python "$D/test_scoring.py"
python "$D/gemma/test_score_gemma.py"
python "$D/gemma/test_measure.py"
python "$D/qwen7b/test_scores.py"
python "$D/qwen7b/test_measure.py"
```

The Qwen2.5-1.5B files in `results/` and `followups/` support the intervention plots and tables. Each edge has one score over all positions where its read fired. The inactive subset uses only positions where its write code was zero before and after deletion. The paper uses population SD over edges. The magnitude plot uses the median and quartiles of each edge's direct RAE minus its mean RAE under 1,000 magnitude permutations within block and sign.

The cross-model tables use `gemma/results/gemma_summary.csv`, `qwen7b/results/qwen7b_summary.csv` and the all-position subset of `results/edges.csv.gz`. Keep the two 7B samples separate. Each has its own 48-position eligibility threshold. The main table displays both samples and the appendix shows only the expanded sample for 7B.

## Recreate measurements

Use a fresh reproduction directory. The commands replace results in place and write large intermediate arrays under `runs/population_interventions/`.

1. Complete reconstruction and routing structure. Keep the pinned Qwen2.5-1.5B snapshot in `runs/data/model-hub`, the Brown archive and the regenerated `runs/phase1` and `runs/phase2` caches. The driver verifies the frozen inputs, measures each native read deletion, checks all projections independently, and computes the shuffle control.

   ```sh
   bash experiments/population_interventions/run.sh
   ```

2. After the generalization experiment, use its authorized Gemma snapshot in `runs/phase5/hub`. The scoring script also checks the Qwen2.5-1.5B results from step 1.

   ```sh
   G=experiments/population_interventions/gemma
   python "$G/frozen.py"
   python "$G/measure.py"
   python "$G/score_gemma.py"
   python "$G/verify_predictions.py"
   ```

3. After the scaling experiment, keep its local `runs/phase6` model cache, native arrays, fits and completed results. The local runner reuses the expanded test activations, checks clean and zero-dose replay, then scores both the 22,500 positions and their original 9,600-position subset. The output includes the summaries and per-edge scores.

   ```sh
   python experiments/population_interventions/qwen7b/run.py
   ```

Use the [paper figure instructions](../../paper_figures/README.md) to rebuild the exhibits from these results.
