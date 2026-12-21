"""Verify the numerical outputs, checkpoint identities and interpretation coverage."""
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
ART=HERE/'results'
RAW=ROOT/'runs/phase4'
P1=HERE.parent/'reconstruction/results'
P2=HERE.parent/'routing_structure/results'


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def verify_models():
    original=json.loads((P2/'manifest.json').read_text())
    explainer=json.loads((P1/'catalogs/explainer.json').read_text())
    sources=[(original['model']['id'],original['model']['revision'],ROOT/'runs/data/model-hub'),
             (explainer['model'],explainer['revision'],ROOT/'runs/phase1/explainer-hub')]
    hashes={}
    for model,rev,folder in sources:
        path=folder/('models--'+model.replace('/','--'))/'snapshots'/rev/'model.safetensors'
        value=digest(path)
        assert path.resolve().name==value
        hashes[model]=dict(revision=rev,safetensors_sha256=value)
    return hashes


def verify():
    hashes=verify_models()
    cells={(b,c) for b in [0,3,9,15,21,27] for c in [1,4,16]}
    tc=pd.read_csv(ART/'transcoders.csv')
    graphs=pd.read_csv(ART/'router_comparison.csv')
    pool=pd.read_csv(ART/'pearson_candidates.csv')
    assert len(graphs)==36 and len(pool)==42 and len(tc)==6
    for _,rows in graphs.groupby('estimator'):
        assert set(zip(rows.block,rows.budget))==cells
        assert (rows.degree<=rows.budget).all()
    for r in pool.itertuples():
        assert digest(RAW/f'pearson_{r.block}_{r.router}.npz')==r.sha256
    curves=pd.read_csv(ART/'epochs.csv')
    assert (curves[['train_mse','validation_mse']]>0).all().all()
    assert ((curves[['train_active','validation_active']]>=0)&(curves[['train_active','validation_active']]<=16)).all().all()
    coverage=pd.read_csv(ART/'feature_coverage.csv')
    examples=pd.read_csv(ART/'illustrative_panels.csv',keep_default_na=False)
    assert len(coverage)==18 and len(examples)==36
    assert (ART/'catalogs/fragments.json').read_bytes()==(P1/'catalogs/fragments.json').read_bytes()
    assert json.loads((ART/'catalogs/explainer.json').read_text())==json.loads((P1/'catalogs/explainer.json').read_text())
    for r in tc.itertuples():
        assert digest(RAW/f'tc_{r.block}_18.pt')==r.final_sha256
        assert digest(RAW/f'tc_{r.block}_best.pt')==r.best_sha256
        curve=curves[curves.block==r.block]
        assert curve.epoch.tolist()==list(range(1,19)) and r.best_epoch==int(curve.loc[curve.validation_mse.idxmin(),'epoch'])
        with gzip.open(ART/f'catalogs/{r.block}_tc.jsonl.gz','rt') as f:
            labels=[json.loads(line) for line in f]
        assert [e['feature'] for e in labels]==list(range(2048))
        eligible=[e for e in labels if e['varying_fragments']>=20]
        assert all(len(e['examples'])==5 and e['status']=='interpreted' and 'raw_response' in e for e in eligible)
        n=coverage[(coverage.family=='transcoder')&(coverage.block==r.block)].eligible.item()
        assert n==len(eligible)
    replay=pd.read_csv(ART/'reconstruction_replay.csv')
    intervals=pd.read_csv(ART/'paired_intervals.csv')
    assert len(intervals)==54 and (intervals.documents==100).all()
    record=dict(models=hashes,transcoders=len(tc),primary_epoch=18,epoch_rows=len(curves),
                validated_pearson_candidates=len(pool),max_relative_normal_equation_residual=pool.relative_normal_residual.max(),
                selected_qap_labels=len(graphs),largest_qap_replay_mse_difference=float((replay.test_mse-replay.archived_mse).abs().max()),
                blinded_transcoder_labels=int(coverage[coverage.family=='transcoder'].eligible.sum()),
                qualitative_cohorts=len(coverage),seeded_examples=len(examples),document_interval_rows=len(intervals),
                phase2_manifest_sha256=digest(P2/'manifest.json'))
    (ART/'verification.json').write_text(json.dumps(record,indent=2)+'\n')


if __name__=='__main__':
    verify()
