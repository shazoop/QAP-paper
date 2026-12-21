"""Apply the Phase 1 discovery protocol to the epoch-18 latents."""
import gzip
import json

import numpy as np
import pandas as pd

from transcoders import HERE, LAYERS, RAW, RESULTS, SEED, WEIGHTS, Transcoder, pilot, read, torch, write
import catalogs
import publish

CAT = RESULTS / 'catalogs'
PHASE1 = HERE.parent / 'reconstruction/results/catalogs'
SAMPLE_SEED = SEED + 400


def check_catalog_inputs():
    identity = dict(final_checkpoints={str(b):read(RESULTS/f'tc_{b}.json')['final_sha256'] for b in LAYERS},
                    panels_sha256=pilot.digest(PHASE1/'fragments.json'),
                    explainer_sha256=pilot.digest(PHASE1/'explainer.json'), seed=SAMPLE_SEED)
    lock=RESULTS/'catalog_inputs.json'
    if lock.exists():
        if read(lock)!=identity:
            raise ValueError('The saved label database belongs to a different checkpoint or panel protocol.')
    else:
        write(lock,identity)


def load_final(block, side):
    state = torch.load(WEIGHTS / f'tc_{block}_18.pt', weights_only=True)
    assert pilot.digest(WEIGHTS/f'tc_{block}_18.pt') == read(RESULTS/f'tc_{block}.json')['final_sha256']
    dummy = torch.randn_like(state['W'])
    model = Transcoder(dummy, dummy)
    model.load_state_dict(state)
    return model.eval().requires_grad_(False)


def summarize():
    choices = pd.read_csv(HERE.parent/'routing_structure/results/routers.csv')
    coverage = []
    examples = []
    for block in LAYERS:
        choice = choices[(choices.block==block) & (choices.budget==4)].iloc[0]
        checkpoint = RAW/f'A_{block}_{choice.router}.npz'
        assert pilot.digest(checkpoint) == choice.sha256
        with np.load(checkpoint) as weights:
            connected = set(weights['src'][weights['weight']!=0].tolist())
        for family, folder, side in [('QAP read',PHASE1,'z'),('transcoder',CAT,'tc')]:
            with gzip.open(folder/f'{block}_{side}.jsonl.gz','rt') as f:
                rows = [json.loads(line) for line in f]
            assert len(rows)==2048
            cohorts = [('all',rows)]
            if family=='QAP read':
                cohorts.append(('cap-4 connected',[r for r in rows if r['feature'] in connected]))
            for cohort, members in cohorts:
                eligible = [r for r in members if r['varying_fragments']>=20]
                assert all(r['status']=='interpreted' for r in eligible)
                coverage.append(dict(block=block,family=family,cohort=cohort,total=len(members),
                                     eligible=len(eligible),coverage=len(eligible)/len(members)))
                rng = np.random.default_rng(SAMPLE_SEED+block)
                for idx in rng.choice(len(eligible),size=min(2,len(eligible)),replace=False):
                    r=eligible[idx]
                    examples.append(dict(block=block,family=family,cohort=cohort,feature=r['feature'],
                               label=r['label'],explanation=r['explanation'],peaks=json.dumps(r['peak_tokens_by_fragment']),
                               fragment_ids=json.dumps([e['fragment'] for e in r['examples']])))
    pd.DataFrame(coverage).to_csv(RESULTS/'feature_coverage.csv',index=False)
    pd.DataFrame(examples).to_csv(RESULTS/'illustrative_panels.csv',index=False)


if __name__=='__main__':
    CAT.mkdir(parents=True,exist_ok=True)
    check_catalog_inputs()
    torch.set_float32_matmul_precision('highest')
    catalogs.panels(sides=('tc',), model_loader=load_final,native_side='z',raw_dir=WEIGHTS,catalog=CAT)
    assert read(CAT/'fragments.json')==read(PHASE1/'fragments.json')
    catalogs.explain(sides=('tc',),raw_dir=WEIGHTS,catalog=CAT,panel_seed=SAMPLE_SEED)
    publish.publish(CAT,expected_count=len(LAYERS))
    summarize()
