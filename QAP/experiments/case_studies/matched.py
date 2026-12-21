"""Discovery-matched reference distributions for the eight locked block 3 decreases."""
from collections import defaultdict
from datetime import datetime, timezone
import json
import os

import numpy as np
import pandas as pd
import torch

from shared import OUT, REV, ROUTERS, codes, digest, fit, read, save, state
from lock import verify

READS = [826, 1208]
WRITES = [247, 1580, 519]
CLAIMS = [
    ('own exclusive', 'remove', 826, 247), ('own exclusive', 'remove', 1208, 247),
    ('both reads active', 'remove', 826, 247), ('both reads active', 'remove', 1208, 247),
    ('own exclusive', 'remove', 826, 1580), ('own exclusive', 'remove', 1208, 519),
    ('opposite and write active', 'introduce', 826, 519), ('opposite and write active', 'introduce', 1208, 1580)]
SECTION = 'study_A_matched_controls'

def freeze():
    plan = verify()['cases']['A']
    a, _ = fit(3, 4)
    sets = {}
    for side, refs in [('z', READS), ('u', WRITES)]:
        freq = codes('discovery', 3, side).getnnz(axis=0)
        atoms = state(3, side)['D'].numpy()
        unit = atoms / np.linalg.norm(atoms, axis=1)[:, None]
        cos = unit @ unit[refs].T
        disconnected = ((a[WRITES + [321]].getnnz(0) == 0) if side == 'z'
                        else (a[:, READS].getnnz(1) == 0))
        for ref in refs:
            valid = disconnected & (np.abs(cos).max(1) < .25) & (4*abs(freq-freq[ref]) <= freq[ref])
            valid[refs] = False
            ids = sorted(map(int, np.flatnonzero(valid)), key=lambda j:(abs(freq[j]-freq[ref]), j))
            selected = [dict(id=j, count=int(freq[j]), cosine_to_references=cos[j].tolist()) for j in ids[:32]]
            sets[str(ref)] = dict(side=side, count=int(freq[ref]), available=len(ids), refs=refs, controls=selected)
    for ref,first in [(826,plan['control_reads']['826']), (1208,plan['control_reads']['1208']), (247,plan['control_write'])]:
        assert sets[str(ref)]['controls'][0]['id'] == first
    qa = read('verification.json')
    if SECTION in qa:
        assert qa[SECTION]['sets'] == sets and qa[SECTION]['case_lock_sha256'] == digest(OUT/'case_lock.json')
    else:
        qa[SECTION] = dict(frozen_utc=datetime.now(timezone.utc).isoformat(), case_lock_sha256=digest(OUT/'case_lock.json'),
                           rule='Discovery firing counts within inclusive 25%, rank by absolute count distance then ID. Absolute cosine below 0.25 with every same-side case feature. Read controls have no edges to 247/1580/519/321. Write controls have no incoming edge from 826/1208. Exclude same-side focal IDs. Take up to 32.',
                           sets=sets)
        save('verification.json', qa)

def original(name):
    df = pd.read_csv(OUT/name, float_precision='round_trip')
    if 'matched_panel' in df:
        df = df[df.matched_panel.isna()]
    return df

def positions_for(cohort, kind, j, i, base, clean):
    own = 'pronoun' if j == 826 else 'initial'
    other = 'initial' if j == 826 else 'pronoun'
    alt = 'h1208' if j == 826 else 'h826'
    sub = base[(base.kind == kind) & (base['read'] == j) & (base.write == i) & ~base.control].merge(
        clean[['family','variant','n',alt]], on=['family','variant'], validate='one_to_one')
    if cohort == 'own exclusive':
        return sub[(sub.variant == own) & (sub[alt] == 0)]
    if cohort == 'both reads active':
        return sub[sub[alt] > 0]
    return sub[(sub.variant == other) & (sub[alt] > 0) & (sub.clean_code > 0)]

def atomic_csv(name, data):
    temp = OUT/('tmp_' + name)
    data.to_csv(temp, index=False)
    os.replace(temp, OUT/name)

@torch.inference_mode()
def evaluate():
    from evaluate import CACHE, pilot, load_sae
    sp = verify()['cases']['A']
    qa = read('verification.json')
    frozen = qa[SECTION]
    assert frozen['case_lock_sha256'] == digest(OUT/'case_lock.json')
    sets = {int(ref):[p['id'] for p in v['controls']] for ref,v in frozen['sets'].items()}
    original_rows = original('interventions.csv.gz')
    base = original_rows.query("study=='A'")
    clean = pd.read_csv(OUT/'confirmation_clean.csv').query("study=='A'").reset_index(drop=True)
    clean['n'] = clean.index
    requests = defaultdict(list)
    for claim in CLAIMS:
        cohort, kind, j, i = claim
        mask = positions_for(*claim,base,clean)
        assert mask.family.nunique() == (22 if (cohort=='own exclusive' and j==826) or (kind=='introduce' and j==1208) else 24)
        for n in mask.n:
            requests[n,kind,j,j].append((claim,'target',i))
            for w in sets[i]:
                requests[n,kind,j,j].append((claim,'write',w))
            for c in sets[j]:
                requests[n,kind,j,c].append((claim,'read',i))
    raw = []
    norm_errors = []
    torch.backends.cuda.matmul.allow_tf32 = False
    with pilot.frozen_qwen() as lm:
        z = torch.load(CACHE/f'{REV}-{frozen["case_lock_sha256"]}-3-r{int(ROUTERS.loc[(3,4),"router"])}.pt',
                       map_location='cuda',weights_only=True)
        branch = lm.layers[3].mlp
        sa, sw = load_sae(3,'z'), load_sae(3,'u')
        u = branch(z.bfloat16()).float()
        h, g = sa.codes(z), sw.codes(u)
        for j in READS:
            np.testing.assert_allclose(clean[f'h{j}'],h[:,j].cpu().numpy(),atol=1e-5)
        wi = sorted(set(WRITES).union(*(sets[i] for i in WRITES)))
        wi_index = {i:k for k,i in enumerate(wi)}
        V = torch.nn.functional.normalize(sw.D[wi].double())
        tasks = list(requests)
        for start in range(0,len(tasks),96):
            batch = tasks[start:start+96]
            ns,kinds,js,cs = zip(*batch)
            n,j,c = [torch.tensor(vals,device='cuda') for vals in (ns,js,cs)]
            target_dose = torch.where(torch.tensor([s=='remove' for s in kinds],device='cuda'),
                                      -h[n,j],torch.tensor([sp['quantiles'][str(v)][2] for v in js],device='cuda'))
            dose = target_dose * (sa.D[j].norm(dim=1)/sa.D[c].norm(dim=1))
            change = dose[:,None]*sa.D[c]*sa.scale
            wanted = (target_dose[:,None]*sa.D[j]*sa.scale).norm(dim=1)
            pre = change.norm(dim=1)
            torch.testing.assert_close(pre,wanted,rtol=2e-6,atol=1e-7)
            norm_errors.append(float(((pre-wanted).abs()/wanted).max()))
            zp = (z[n]+change).bfloat16().float()
            realized = (zp-z[n]).norm(dim=1)
            up = branch(zp.bfloat16()).float()
            gp = sw.codes(up)
            proj = ((up-u[n]).double() @ V.T).cpu().numpy()
            g0,g1 = [v[:,wi].cpu().numpy() for v in (g[n],gp)]
            doses,before,after,refnorm = [v.cpu().numpy() for v in (dose,pre,realized,wanted)]
            for k,(idx,kind,ref,actual) in enumerate(batch):
                row = clean.iloc[idx]
                for (cohort,_,_,target),panel,i in requests[batch[k]]:
                    col = wi_index[i]
                    raw.append(dict(study='A',block=3,family=row.family,variant=row.variant,token=row.token,
                                    position=row.position,kind=kind,read=ref,write=i,control=panel=='read',
                                    matched_panel=panel,cohort=cohort,target_write=target,
                                    direction_id=i if panel=='write' else actual,actual_edit=json.dumps({str(actual):float(doses[k])}),
                                    native_delta=proj[k,col],clean_code=g0[k,col],edited_code=g1[k,col],
                                    target_pre_norm=refnorm[k],pre_norm=before[k],realized_norm=after[k]))
    rows=pd.DataFrame(raw)
    # Compare every target and the original matched controls position by position.
    checks={}
    for panel in ['target','read','write']:
        sel=rows[rows.matched_panel==panel]
        if panel=='read':
            sel=sel[sel.direction_id==sel['read'].map({826:1017,1208:604})]
        if panel=='write':
            sel=sel[(sel.target_write==247)&(sel.write==321)]
        joined=sel.merge(base,on=['study','family','variant','kind','read','write','control'],suffixes=('','_old'),validate='many_to_one')
        assert len(joined)==len(sel)>0
        checks[panel]={}
        for col in ['native_delta','clean_code','edited_code']:
            err=float(abs(joined[col]-joined[col+'_old']).max())
            checks[panel][col]=err
            assert err<2e-4,(panel,col,err)
    family, summary = aggregate(rows,sets)
    atomic_csv('interventions.csv.gz',pd.concat([original_rows,rows],ignore_index=True))
    atomic_csv('family_effects.csv.gz',pd.concat([original('family_effects.csv.gz'),family],ignore_index=True))
    atomic_csv('summary.csv',summary)
    frozen['scoring_checks']=dict(unique_edit_forwards=len(tasks),position_readouts=len(rows),max_relative_pre_norm_error=max(norm_errors),
                                  agreement_with_original=checks,case_lock_unchanged=True)
    save('verification.json',qa)

def aggregate(rows,sets):
    summary=original('summary.csv')
    keys=['study','cohort','kind','read','target_write','matched_panel','direction_id','family']
    r=rows.assign(code_delta=rows.edited_code-rows.clean_code,
                  on=(rows.edited_code>0)&(rows.clean_code==0),off=(rows.edited_code==0)&(rows.clean_code>0))
    family=r.groupby(keys,as_index=False).agg(native_delta=('native_delta','mean'),code_delta=('code_delta','mean'),
                                             eligible_positions=('variant','size'),on_positions=('on','sum'),off_positions=('off','sum'))
    for cohort,kind,j,i in CLAIMS:
        f=family[(family.cohort==cohort)&(family.kind==kind)&(family['read']==j)&(family.target_write==i)]
        by=f.groupby(['matched_panel','direction_id']).native_delta.median()
        target=by.loc['target'].item()
        reads=by.loc['read']; writes=by.loc['write'].abs()
        idx=(summary.study=='A')&(summary.cohort==cohort)&(summary.kind==kind)&(summary['read']==j)&(summary.write==i)&~summary.control
        old=summary[idx].iloc[0]
        assert idx.sum()==1 and abs(old.native_delta-target)<2e-4 and target<0
        assert len(reads)==len(sets[j]) and len(writes)==len(sets[i])
        assert f.groupby(['matched_panel','direction_id']).family.nunique().eq(old.eligible_families).all()
        for col,val in dict(read_as_large=(reads<=target).sum(),read_controls=len(reads),read_control_median=reads.median(),
                            write_as_large=(writes>=abs(target)).sum(),write_controls=len(writes),write_control_abs_median=writes.median()).items():
            summary.loc[idx,col]=val
    return family,summary
