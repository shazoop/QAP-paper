"""Deterministic disjoint book samples. Recorded token offsets identify every prefix."""
import sys, zipfile, re
from contextlib import ExitStack
from retry_screen import *
from capture import pilot, load_sae
from lock import verify
BOOKS={'development':['austen-emma','chesterton-brown','bryant-stories','milton-paradise'],
       'confirmation':['austen-sense','austen-persuasion','chesterton-ball','chesterton-thursday','edgeworth-parents','carroll-alice','melville-moby_dick','burgess-busterbrown']}
HASH='2d3c3ab548c653944310f37f536443ec85d0a0ad855fcae217a0c9efdce2d611'
def dump(name,obj):
    (R/name).write_text(json.dumps(obj,indent=2,default=lambda x:x.item())+'\n')
def load(name):
    return json.loads((R/name).read_text())
def specs():
    s=pd.read_csv(R/'search.csv.gz')
    shortlist=s.query('rank_score>0').groupby('block').head(2)
    rows=pd.concat([s.query('block==27 and r==340'),shortlist]).drop_duplicates(['block','r'])
    return [dict(l=int(p.block),r=int(p.r),w=[int(p.w1),int(p.w2)],c=[int(p.ctx1),int(p.ctx2)]+([865] if p.r==340 and p.block==27 else [])) for p in rows.itertuples() if p.ctx1!=p.ctx2]
def windows(split):
    path=ROOT/'runs/data/gutenberg.zip'
    assert digest(path)==HASH
    rng=np.random.default_rng(27934 if split=='development' else 27935)
    # Compare token ngrams in scored local contexts with the earlier exposure windows/prompts.
    import gzip
    past=set()
    def register(ids):past.update(tuple(ids[k:k+12]) for k in range(len(ids)-11))
    for ws in json.loads((RAW/'windows.json').read_text()).values():
        for w in ws:register(w['ids'])
    for p in (ROOT/'runs/single_mlp_qap').glob('*_excerpts.json'):
        for w in json.loads(p.read_text()).values():register(w['ids'])
    for line in (OUT/'prompts.jsonl').read_text().splitlines():register(json.loads(line)['ids'])
    if split=='confirmation':
        for w in load('development_windows.json'):register(w['ids'])
    ws=[]
    with zipfile.ZipFile(path) as f:
        for book in BOOKS[split]:
            txt=f.read('gutenberg/'+book+'.txt').decode('latin1')
            ids=TOK.encode(re.sub(r'\s+',' ',txt)).ids
            starts=np.arange(384,len(ids)-128,128)
            n=min(len(starts),100 if split=='development' else 160)
            for start in sorted(rng.choice(starts,n,replace=False)):
                section=ids[start:start+128]
                if any(tuple(section[k:k+12]) in past for k in range(117)):continue
                register(section)
                ws.append(dict(book=book,start=int(start),ids=section))
    return ws
def verify_retry():
    assert digest(R/'case_lock.json')==(R/'case_lock.sha256').read_text().strip()
    spec=load('case_lock.json')
    assert spec['original_case_lock']==digest(OUT/'case_lock.json')
    for f,sha in spec['script_hashes'].items():assert digest(BASE/f)==sha,f
    for f,sha in spec['hashes'].items():assert digest(R/f)==sha,f
    return spec
@torch.inference_mode()
def collect(split):
    if split=='confirmation':cfg=[verify_retry()['graph']]
    else:cfg=specs()
    ws=windows(split);dump(split+'_windows.json',ws)
    layers=sorted(set(p['l'] for p in cfg));values={};indices={}
    for l in layers:
        for side in ('z','u') if split=='development' else ('z',):
            features=sorted(set(j for p in cfg if p['l']==l for j in ([p['r']]+p['c'] if side=='z' else p['w'])))
            indices[l,side]=features;values[l,side]=[]
    with pilot.frozen_qwen() as lm:
        torch.backends.cuda.matmul.allow_tf32=False
        models={k:load_sae(*k) for k in indices}
        for start in range(0,len(ws),8):
            part=ws[start:start+8]
            with ExitStack() as st:
                for l in layers:
                    def hook(m,args,out,l=l):
                        for side,x in [('z',args[0]),('u',out)]:
                            key=l,side
                            if key in indices:
                                x=x[:,16:].reshape(-1,x.shape[-1]).float()
                                values[key].append(models[key].codes(x)[:,indices[key]].cpu().numpy())
                    st.enter_context(lm.layers[l].mlp.register_forward_hook(hook))
                lm.model.model(input_ids=torch.tensor([p['ids'] for p in part],device='cuda'),use_cache=False)
    fields={f'{l}_{s}_{j}':np.concatenate(values[l,s])[:,k] for (l,s),js in indices.items() for k,j in enumerate(js)}
    np.savez_compressed(CACHE/(split+'.npz'),**fields)
    print(split,len(ws),'128-token windows from',len(BOOKS[split]),'books',flush=True)
def corpus(split):
    ws=load(split+'_windows.json')
    data=np.load(CACHE/(split+'.npz'))
    ids=np.array([v['ids'][16:] for v in ws]).reshape(-1)
    return ws,data,ids
if __name__=='__main__':collect(sys.argv[1])
