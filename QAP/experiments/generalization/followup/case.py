"""Lock and evaluate the single Gemma appendix case on fresh, paired text."""
import argparse
from datetime import datetime, timezone
import json
import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from discover import BLOCK, HERE, OUT, RAW, RESULTS, ROUTER, WORK, load_fit, load_sae, material, pilot, read, write
from extract import capture

R,S,W,V = 1930,1471,1688,676
INPUTS=read(RESULTS/'gemma_inputs.json')
SNAP=WORK/'hub/models--google--gemma-3-1b-pt/snapshots'/INPUTS['revision']
LABELS={f'R{R}':'manner and how',f'R{S}':'embedded what clauses',
        f'W{W}':'manner and interrogative-clause cues',f'W{V}':'how tokens'}


def model():
    return AutoModelForCausalLM.from_pretrained(SNAP,local_files_only=True,dtype=torch.bfloat16,
                    attn_implementation='sdpa').eval().requires_grad_(False).cuda().model


def prompts(name):
    tok=AutoTokenizer.from_pretrained(SNAP,local_files_only=True)
    df=pd.read_csv(HERE/f'{name}.tsv',sep='\t')
    rows=[]
    for family,row in enumerate(df.itertuples(index=False),1):
        for context in ('A','B'):
            text=getattr(row,context)
            enc=tok(text,return_offsets_mapping=True)
            end=enc.offset_mapping[-1]
            token=text[end[0]:end[1]].strip()
            assert text.endswith(token) and token.lower() in ('how','what','way','his','her','their')
            rows.append(dict(family=family,context=context,text=text,position=len(enc.input_ids)-1,
                             token=token,token_id=enc.input_ids[-1],ids=enc.input_ids))
    assert len({r['text'] for r in rows})==len(rows)
    return rows


def controls(freq, unit, focal, disconnected):
    result={}
    for j in focal:
        valid=(np.abs(freq-freq[j])<=.25*freq[j]) & (np.abs(unit@unit[focal].T).max(1)<.25) & disconnected
        ids=sorted((int(i) for i in np.flatnonzero(valid) if i not in focal),key=lambda i:(abs(freq[i]-freq[j]),i))
        result[str(j)]=[dict(id=i,discovery_count=int(freq[i]),focal_count=int(freq[j]),
                             max_abs_cos=float(abs(unit[i]@unit[focal].T).max())) for i in ids[:32]]
    return result


@torch.inference_mode()
def lock():
    if (OUT/'case_lock.json').exists():
        raise RuntimeError('Use the released case lock to rerun confirmation.')
    h,g,a,rd,wd=material()
    cases=prompts('confirmation')
    assert len(cases)==48 and len({p['family'] for p in cases})==24
    old=[p['text'] for stage in ('development','possessive_pilot') for p in prompts(stage)]
    import re
    normalize=lambda s: ' '.join(re.findall(r"\w+",s.lower()))
    prior=[normalize(t['text']) for t in read(WORK/'passages.json')]+list(map(normalize,old))
    for p in cases: assert not any(normalize(p['text']) in t for t in prior)
    files=[RAW/f'sae_{BLOCK}_{side}.pt' for side in ('z','u')]+[RAW/f'A_{BLOCK}_{ROUTER}.npz']
    for side,path in zip(('z','u'),files):
        assert pilot.digest(path)==read(RESULTS/f'gemma/sae_{BLOCK}_{side}.json')['sha256']
    selection=pd.read_csv(RESULTS/'gemma/selections.csv').query('block == @BLOCK and budget == 4').iloc[0]
    assert selection.router==ROUTER and pilot.digest(files[-1])==selection.sha256
    for filename in INPUTS['files']:
        assert pilot.digest(SNAP/filename)==INPUTS['files'][filename]
    write(OUT/'prompts.json',cases)
    info=dict(utc=datetime.now(timezone.utc).isoformat(),block=BLOCK,router=ROUTER,revision=SNAP.name,
              weights_sha256=INPUTS['files']['model.safetensors'],files={p.name:pilot.digest(p) for p in files},
              prompts_sha256=pilot.digest(OUT/'prompts.json'),search_sha256=pilot.digest(OUT/'screen.csv'),
              read_ids=[R,S],write_ids=[W,V],labels=LABELS,three_edges=True,
              weights={f'{j}->{i}':float(a[i,j]) for j in [R,S] for i in [W,V]},cosine_WV=float(wd[W]@wd[V]),
              eligibility={'A':'R positive, S zero; opening how question','B':'S positive, R zero; embedded what clause'},
              predictions=['W decreases in A and B','V decreases in A',
                           'supplementary: abs(delta V) in B < abs(delta V) in A on jointly eligible pairs'],
              edit='Subtract clean focal activation times read-SAE scale and decoder row from native MLP input; BF16 branch; re-encode.',
              controls='Up to 32 per feature, within 25% of discovery count, nearest count then ID; abs cosine < .25 with each same-side case atom, no signed edges to opposite-side case atoms. Rank same-sign decreases for read edits and absolute changes for write projections.',
              read_controls=controls((h>0).sum(0),rd,[R,S],(a[[W,V]]==0).all(0)),
              write_controls=controls((g>0).sum(0),wd,[W,V],(a[:,[R,S]]==0).all(1)),
              sampling='Exactly 24 fixed pairs, one scored final token per context, all attempts; effects missing for ineligible contexts; no replacement.',
              summary='Median over eligible families, sign agreement between full re-encoded prediction and native delta. Paired differential median of within-family absolute differences. Equalities count against the target in control ranks.')
    write(OUT/'case_lock.json',info)
    (OUT/'case_lock.sha256').write_text(pilot.digest(OUT/'case_lock.json')+'\n')


@torch.inference_mode()
def evaluate(dev=False):
    torch.set_float32_matmul_precision('highest')
    if dev:
        cases=prompts(dev if isinstance(dev,str) else 'development')
    else:
        info=read(OUT/'case_lock.json')
        assert pilot.digest(OUT/'case_lock.json')==(OUT/'case_lock.sha256').read_text().strip()
        assert pilot.digest(OUT/'prompts.json')==info['prompts_sha256']
        assert all(pilot.digest(RAW/k)==v for k,v in info['files'].items())
        assert info['read_ids']==[R,S] and info['write_ids']==[W,V] and info['revision']==SNAP.name
        cases=read(OUT/'prompts.json')
    body=model()
    mlp=body.layers[BLOCK].mlp
    sa,sw=[load_sae(BLOCK,s,RAW) for s in ('z','u')]
    mat,_=load_fit(BLOCK,ROUTER,RAW)
    write_ids=[W,V] if dev else sorted(set([W,V]+[x['id'] for xs in info['write_controls'].values() for x in xs]))
    dirs=torch.nn.functional.normalize(sw.D[write_ids].double())
    proj=(mat.T@sw.D.double())@dirs.T
    clean,edits=[],[]
    for p in cases:
        values,_=capture(body,torch.tensor([p['ids']],device='cuda'),[BLOCK])
        z,u=[t[0,p['position']].float() for t in values[BLOCK]]
        h=sa.codes(z[None])[0]
        g=sw.codes(u[None])[0]
        is_a=p['context']=='A'
        j,k=(R,S) if is_a else (S,R)
        active=bool(h[j]>0 and h[k]==0)
        base={s:p[s] for s in ('family','context','token')}
        clean.append(dict(**base,eligible=active,h_R=float(h[R]),h_S=float(h[S]),g_W=float(g[W]),g_V=float(g[V])))
        if not active: continue
        ref=[j] if dev else [j]+[item['id'] for item in info['read_controls'][str(j)]]
        # Include clean row in the same kernel call for paired changes and zero-edit check.
        change= -h[j]*sa.scale*sa.D[ref]*(sa.D[j].norm()/sa.D[ref].norm(dim=1))[:,None]
        norms=change.norm(dim=1)
        torch.testing.assert_close(norms,norms[0].expand_as(norms),rtol=1e-5,atol=1e-6)
        all_z=torch.cat([z[None],z[None],z+change]).bfloat16()
        up=mlp(all_z).float()
        hp=sa.codes(all_z.float())
        gp=sw.codes(up)
        transfer=(hp[2:]-hp[:1]).double()@proj
        native=(up[2:]-up[:1]).double()@dirs.T
        assert torch.equal(up[0],up[1]) and torch.equal(hp[0],hp[1])
        assert torch.equal(hp[0]>0,h>0)
        torch.testing.assert_close(hp[0],h,rtol=.0001,atol=2e-5)
        replay=float((up[0]-u).abs().max())
        clean[-1]['max_abs_native_replay']=replay
        for ix,edited in enumerate(ref):
            ids=write_ids if ix==0 else [W,V]
            for i in ids:
                m=write_ids.index(i)
                edits.append(dict(**base,read=j,edit_id=edited,write=i,pre_norm=float(norms[ix]),
                    realized_norm=float((all_z[ix+2].float()-z).norm()),target_after=float(hp[ix+2,j]),
                    new_reads=int(((hp[ix+2]>0)&(hp[0]==0)).sum()),pred=float(transfer[ix,m]),
                    native=float(native[ix,m]),write_before=float(g[i]),write_after=float(gp[ix+2,i])))
    name=(dev+'_' if isinstance(dev,str) else 'development_') if dev else ''
    pd.DataFrame(clean).to_csv(OUT/f'{name}attempts.csv',index=False)
    pd.DataFrame(edits).to_csv(OUT/f'{name}effects.csv.gz',index=False)
    print(pd.DataFrame(clean).groupby('context').eligible.agg(['sum','count']))
    if edits:
        print(pd.DataFrame(edits).query('edit_id == read and write in [@W,@V]').groupby(['context','write'])[['native','pred','realized_norm']].median())


if __name__=='__main__':
    action=argparse.ArgumentParser()
    action.add_argument('stage',choices=['possessive_pilot','development','lock','evaluate'])
    stage=action.parse_args().stage
    if stage=='possessive_pilot':
        R,S,W,V=2015,1888,429,1403
        evaluate(stage)
    elif stage=='lock': lock()
    else: evaluate(stage=='development')
