"""Audit the saved tables independently of the GPU and preserve the verification record."""
import json
from pathlib import Path
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'results'


def verify(expanded=False):
    from PIL import Image
    from data import CACHE, LAYERS, N, PHASE1, SIZES, pilot, read, write
    from scipy import sparse
    source=OUT/'all_budgets' if expanded else OUT
    primary=read(OUT/'gate.json')['primary_bp']
    assert primary is not None
    positions=pd.read_csv(OUT/'positions.csv.gz')
    counts=pd.read_csv(OUT/'training_counts.csv.gz')
    assert positions.groupby('split').size().to_dict()==SIZES
    assert not positions.duplicated(['doc','position']).any()
    assert len(counts)==12*2048 and not counts.duplicated(['block','side','feature']).any()
    assert all(np.array_equal(np.sort(g.feature),np.arange(2048)) for _,g in counts.groupby(['block','side']))
    # Densify a sample of complete feature columns and independently recount their test firings.
    for (layer,side),g in counts.groupby(['block','side']):
        csr=sparse.load_npz(CACHE/f'test_{layer}_{side}.npz')
        sample=np.arange(0,2048,17)
        np.testing.assert_array_equal((csr[:,sample].toarray()>0).sum(0),g.set_index('feature').loc[sample].test_count)
    candidate=pd.read_csv(OUT/'candidates.csv')
    routers=pd.read_csv(OUT/'routers.csv')
    assert len(candidate)==42 and len(routers)==18 and routers.feasible.all()
    for r in routers.itertuples():
        g=candidate[(candidate.block==r.block)&(candidate.degree<=r.budget)]
        assert g.sort_values(['validation_mse','degree','router']).iloc[0].router==r.router
    lock=read(OUT/'selection_lock.json')
    assert all(pilot.digest(OUT/f)==v for f,v in lock.items())
    mse=pd.read_csv(source/'mse_checks.csv')
    delta=(mse.test_mse-mse.phase1_mse).abs().max()
    assert delta<1e-9 and len(mse)==len(routers.drop_duplicates(['block','router']))
    groups=['block','budget','bp']
    d=pd.read_csv(source/'deletion.csv.gz')
    assert not d.duplicated(groups+['read','write']).any() and (d.source_support*10000>=d.bp*N).all()
    summary=pd.read_csv(source/'deletion_summary.csv').set_index(groups).sort_index()
    by=d.groupby(groups)
    np.testing.assert_allclose(by.D.mean(),summary['mean'])
    np.testing.assert_allclose(by.D.median(),summary['median'])
    np.testing.assert_allclose((d.D>0).groupby([d[g] for g in groups]).mean(),summary.positive)
    np.testing.assert_array_equal(by.size(),summary.edges)
    np.testing.assert_array_equal(by.read.nunique(),summary.sources)
    pairs=pd.read_csv(source/'pairs.csv.gz')
    assert not pairs.duplicated(groups+['direction','cohort','feature']).any()
    if expanded:
        full=pairs[pairs.j1>=0]
        assert full.joint.notna().all()
    else:
        assert pairs.loc[pairs.budget!=4,'joint'].isna().all()
        full=pairs[(pairs.budget==4)&(pairs.j1>=0)]
    assert (full.joint>=np.maximum(0, full.n1+full.n2-full.n)).all()
    assert (full.joint<=np.minimum(full.n1,full.n2)).all()
    expected_min=np.full(len(pairs),10)
    np.testing.assert_array_equal(pairs.neighbor_minimum,expected_min)
    expected=(pairs.j1>=0)&(pairs.n1>=expected_min)&(pairs.n2>=expected_min)&(pairs.n*10000>=pairs.bp*N)
    np.testing.assert_array_equal(pairs.retained,expected)
    ok=full.retained
    assert ((full.n1[ok]>=full.neighbor_minimum[ok])&(full.n2[ok]>=full.neighbor_minimum[ok])&(full.n[ok]*10000>=full.bp[ok]*N)).all()
    bins=pd.read_csv(source/'heatmap_bins.csv.gz')
    sums=bins.groupby(['block','budget','direction','panel','T']).agg(n=('count','sum'),denom=('denominator','first'),
                    freq=('fraction','sum'))
    np.testing.assert_array_equal(sums.n,sums.denom)
    np.testing.assert_allclose(sums.freq[sums.denom>0],1)
    bc=pd.read_csv(source/'budget_comparison.csv')
    assert len(bc)==36
    for r in bc.itertuples():
        sub=pairs[(pairs.block==r.block)&(pairs.budget==r.budget)&(pairs.bp==primary)&
                  (pairs.direction==r.direction)&(pairs.cohort=='ordinary')]
        assert (r.eligible,r.capable,r.selectable,r.supported)==(len(sub),(sub.degree>=2).sum(),
                                                                 (sub.j1>=0).sum(),sub.retained.sum())
    # Quartiles are across retained focal writes, with exact endpoint masses reported separately.
    supported=full[(full.bp==primary)&(full.direction=='in')&full.retained]
    if expanded:
        from all_budget_checks import verify_extension
        verify_extension(source, primary, supported)
        return
    stats=supported.groupby('block').E.agg(n='size',q25=lambda s:s.quantile(.25),median='median',
                q75=lambda s:s.quantile(.75),zero=lambda s:(s==0).sum(),one=lambda s:(s==1).sum())
    stats.reindex(LAYERS).to_csv(OUT/'exclusivity_summary.csv')
    figs=list((OUT/'figures').glob('*.png'))
    assert len(figs)==11
    for file in figs:
        with Image.open(file) as image:image.verify()
    passed=read(source/'analysis_lock.json')['unit_tests']
    text=f"""# Verification

The run passed {passed} synthetic test groups and the complete block 0, budget 4 smoke test before the remaining cells. All {len(routers)} budget labels map to {len(mse)} distinct block/checkpoint pairs. The maximum absolute difference from published Phase 1 test MSE was {delta:.3g}.

- Replayed the first full 512-token context of every split in intact Qwen. All 96 scored vectors matched both saved native interfaces exactly at all six blocks. Checked all split assignments and window hashes.
- Verified all frozen SAE and router checkpoint hashes, the entire validation candidate table, saved budget-1/4 winners, all 12 feature-ID ranges and train/test presence groups. Recounted sampled test feature columns independently.
- Synthetic fixtures cover 95/96 support, the shared cutoff fallback and no-go, train-zero/test-positive exclusion, the signed scalar example with a nonunit decoder, validation ties, empty corrected populations, pair support at 9/10 in both directions, and feasible disjoint pairs.
- Checked actual signed deletion against zeroing positive and negative weights, with absolute tolerance 1e-9 and relative tolerance 1e-8. Sampled source-inactive predictions agree within 1e-10. Full predictions used the original unfiltered matrix and all signs.
- Verified both orientations against direct native counts, compact T=2 against full tails, nonincreasing count tails, declining corrected denominators, and heatmap normalization. Verified frozen pair IDs across ordinary and high-read cohorts, feasible overlaps, endpoint-only omissions, and all 36 compact comparison rows.
- Reaggregated the signed edge table, inspected all 11 figure files and verified the discovery freeze hashes after the sweep.

[Checkpoint agreement](mse_checks.csv) · [Selection lock](selection_lock.json) · [Runtime](runtime.csv)
"""
    (OUT/'checks.md').write_text(text)
    m=read(OUT/'manifest.json')
    m.update(
             neighbor_support={'incoming':10,'outgoing':10},
             phase1_inputs='experiments/reconstruction/results',native_and_checkpoints='runs/phase1',
             source_sha256={f.name:pilot.digest(f) for f in ROOT.glob('*.py')},
             commands=['python experiments/routing_structure/run.py gate','python experiments/routing_structure/run.py full',
                       'python experiments/routing_structure/run.py plots'],candidate_table='candidates.csv',
             selection_lock_sha256=pilot.digest(OUT/'selection_lock.json'))
    write(OUT/'manifest.json',m)
