"""Extract the six scored MLP boundaries only, recording the token-position decision."""
import gzip
import json
import numpy as np
import torch
from huggingface_hub import snapshot_download
from transformers import AutoModel, AutoTokenizer
from common import *

def positions(tokenizer):
    source=ROOT/'experiments/generalization/results/passages.json'
    provenance=read(source)
    packed=ROOT/'experiments/reconstruction/results/windows.json.gz'
    with gzip.open(packed,'rb') as f: data=f.read()
    windows=json.loads(data)
    canonical=(json.dumps(windows,indent=2,ensure_ascii=False)+'\n').encode()
    assert hashlib.sha256(canonical).hexdigest()==provenance['frozen_windows_sha256']
    passages=ROOT/'runs/phase5/passages.json'
    assert digest(passages)==provenance['passages_sha256']
    lookup={w['doc']:w for split in SPLITS for w in windows[split]}
    records=[]
    mismatch=[]
    for row in read(passages):
        ref=lookup[row['doc']]
        tok=tokenizer(row['text'],add_special_tokens=True,return_special_tokens_mask=True,return_offsets_mapping=True)
        eligible=[i for i,(t,s,(a,b)) in enumerate(zip(tok.input_ids,tok.special_tokens_mask,tok.offset_mapping))
                  if not s and t not in tokenizer.all_special_ids and b>a]
        same=(tok.input_ids==ref['ids'] and list(map(tuple,ref['offsets']))==tok.offset_mapping
              and set(ref['positions']).issubset(eligible))
        if not same: mismatch.append(row['doc'])
        records.append(dict(doc=row['doc'],split=row['split'],start=row['start'],end=row['end'],sha256=row['sha256'],
                            ids=tok.input_ids,offsets=tok.offset_mapping,eligible=eligible,positions=ref['positions']))
    assert len(records)==len(lookup)==len({r['doc'] for r in records})==500
    if mismatch:
        raise ValueError(f'Cannot preserve exact matched positions: tokenization differs in {mismatch}')
    rng=np.random.Generator(np.random.PCG64(TEST_EXPANSION_SEED))
    for row in records:
        pool=row.pop('eligible')
        original=row['positions']
        if len(original)!=MATCHED_PER_DOC or len(set(original))!=MATCHED_PER_DOC or not set(original).issubset(pool):
            raise ValueError(f"Invalid frozen positions in {row['doc']}")
        if row['split']=='test':
            remaining=np.setdiff1d(pool,original)
            if len(remaining)<EXPANDED_PER_DOC-MATCHED_PER_DOC:
                raise ValueError(f"Too few eligible positions in {row['doc']}")
            additions=rng.choice(remaining,EXPANDED_PER_DOC-MATCHED_PER_DOC,replace=False)
            row['matched_positions']=original
            row['positions']=sorted(original+additions.tolist())
    fingerprints={}
    for split in (*SPLITS,'test_expanded'):
        items=[]
        for row in (r for r in records if r['split']==split.removesuffix('_expanded')):
            indices=row['matched_positions'] if split=='test' else row['positions']
            for i in indices:
                items.append((row['split'],len(items),row['doc'],i,row['ids'][i]))
        fingerprints[split]=hashlib.sha256(json.dumps(items,separators=(',',':')).encode()).hexdigest()
    assert {s:fingerprints[s] for s in SPLITS}==read(REF/'checks.json')['split_fingerprints']
    if fingerprints['test_expanded']!='434179bb49722cf168394930a1e56f3903964bf49da81bdaa6c74a4d7486e120':
        raise ValueError('Expanded test positions differ from the verified local preflight')
    return records,dict(split_fingerprints=fingerprints,model=MODEL,revision=REV,tokenizer_revision=REV,
                        expansion_seed=TEST_EXPANSION_SEED,mismatched_documents=mismatch,
                        sampling='frozen positions plus uniform held-out extension',matched_test_positions=9600,
                        source=provenance,positions={s:sum(len(r['positions']) for r in records if r['split']==s) for s in SPLITS})


def test_samples(docs):
    passages=[]
    matched_rows=[]
    cursor=0
    for r in (d for d in docs if d['split']=='test'):
        full=np.asarray(r['positions'])
        matched=r['matched_positions']
        local=np.searchsorted(full,matched)
        np.testing.assert_array_equal(full[local],matched)
        matched_rows.extend((cursor+local).tolist())
        passages.append(dict(doc=r['doc'],matched=matched,expanded=r['positions']))
        cursor+=len(full)
    assert len(matched_rows)==len(set(matched_rows))==9600 and cursor==22500
    return dict(passages=passages,matched_rows=matched_rows,expanded_count=cursor,
                seed=TEST_EXPANSION_SEED,bit_generator='PCG64',focal_minimum=FOCAL_MINIMUM,pair_minimum=10)


from contextlib import ExitStack

@torch.inference_mode()
def capture(decoder, ids, blocks, smoke=False):
    values={}
    errors={}
    with ExitStack() as stack:
        for block in blocks:
            mlp=decoder.layers[block].mlp
            def hook(module,args,output,block=block):
                values[block]=args[0],output
            stack.enter_context(mlp.register_forward_hook(hook))
        decoder(input_ids=ids,use_cache=False)
    assert len(values)==len(blocks)
    if smoke:
        for block,(z,u) in values.items():
            assert z.shape==u.shape and z.shape[:2]==ids.shape
            assert z.shape[-1]==decoder.config.hidden_size
            assert torch.isfinite(z).all() and torch.isfinite(u).all()
            replay=decoder.layers[block].mlp(z)
            torch.testing.assert_close(replay,u,rtol=.01,atol=1e-5)
            errors[str(block)]=float((replay-u).float().abs().max())
    return values,errors


def extract():
    RAW.mkdir(parents=True,exist_ok=True)
    path=Path(snapshot_download(MODEL,revision=REV,cache_dir=WORK/'hub',
                               allow_patterns=['*.json','*.safetensors','merges.txt','vocab.json']))
    assert path.name==REV
    docs,info=positions(AutoTokenizer.from_pretrained(path,local_files_only=True,use_fast=True))
    samples=test_samples(docs)
    if (OUT/'inputs.json').exists() and not (OUT/'test_samples.json').exists():
        raise ValueError('Existing inputs use the old evaluation protocol. Use a fresh run directory.')
    manifests = [(OUT/'test_samples.json', samples, 'test_samples_sha256'),
                 (RAW/'positions.json', docs, 'mask_sha256')]
    for manifest, data, key in manifests:
        serialized=(json.dumps(data,indent=2,allow_nan=False)+'\n').encode()
        info[key]=hashlib.sha256(serialized).hexdigest()
        if manifest.exists() and digest(manifest)!=info[key]:
            raise ValueError(f'Existing token manifest differs from this protocol: {manifest}')
    info['files']={p.name:digest(p) for p in path.iterdir() if p.is_file()}
    if (OUT/'inputs.json').exists(): assert read(OUT/'inputs.json')==info
    for manifest,data,key in manifests:
        if not manifest.exists(): write(manifest,data)
    write(OUT/'inputs.json',info)
    body=AutoModel.from_pretrained(path,local_files_only=True,dtype=torch.bfloat16,attn_implementation='sdpa').eval().requires_grad_(False).cuda()
    assert body.config.hidden_size==HIDDEN and len(body.layers)==28
    with torch.inference_mode():
        _,errors=capture(body,torch.tensor([docs[0]['ids']],device='cuda'),LAYERS,True)
        assert docs[0]['split']=='train'
        write(OUT/'hooks.json',dict(document=docs[0]['doc'],hook='model.layers[L].mlp input and raw return',precision='BF16',rtol=.01,atol=1e-5,max_abs=errors))
        for split in SPLITS:
            marker=RAW/f'{split}.json'
            if marker.exists():
                assert all(digest(RAW/k)==v for k,v in read(marker).items())
                continue
            shape=(info['positions'][split],HIDDEN)
            arrays={(b,s):np.lib.format.open_memmap(RAW/f'{split}_{b}_{s}.npy',mode='w+',dtype='float32',shape=shape) for b in LAYERS for s in SIDES}
            cursor=0
            for row in (r for r in docs if r['split']==split):
                values,_=capture(body,torch.tensor([row['ids']],device='cuda'),LAYERS)
                ix=row['positions']
                for b in LAYERS:
                    for s,val in zip(SIDES,values[b]):
                        v=val[0,ix].float().cpu().numpy()
                        assert np.isfinite(v).all()
                        arrays[b,s][cursor:cursor+len(ix)]=v
                cursor+=len(ix)
            assert cursor==shape[0]
            for arr in arrays.values(): arr.flush()
            del arrays
            write(marker,{p.name:digest(p) for p in RAW.glob(f'{split}_*.npy')})
