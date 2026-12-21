"""Extract the native Gemma MLP input and pre-postnorm output on frozen passages."""
import argparse
from contextlib import ExitStack
from pathlib import Path
import re
import numpy as np
import torch
import transformers
from huggingface_hub import snapshot_download
from transformers import AutoModelForCausalLM, AutoTokenizer
from passages import prepare, native_positions
from settings import GEMMA, MODEL, RAW, RESULTS, SEED, SPLITS, WORK, pilot, read, write


def resolve(snapshot):
    lock = RESULTS/'gemma_inputs.json'
    if snapshot:
        path=Path(snapshot).resolve()
    else:
        revision=read(lock)['revision'] if lock.exists() else 'main'
        path=Path(snapshot_download(MODEL,revision=revision,cache_dir=WORK/'hub',
            allow_patterns=['*.json','*.model','*.safetensors']))
    if not re.fullmatch('[0-9a-f]{40}', path.name):
        raise ValueError('Use the official Hugging Face snapshots/<commit> directory to identify the model and tokenizer revision.')
    return path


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


def extract(snapshot=None):
    RAW.mkdir(parents=True,exist_ok=True)
    rows=prepare()
    path=resolve(snapshot)
    tokenizer=AutoTokenizer.from_pretrained(path,local_files_only=True,use_fast=True)
    docs=native_positions(rows,tokenizer)
    inputs=RESULTS/'gemma_inputs.json'
    index=RAW/'positions.json'
    if index.exists():
        assert read(index)==docs, 'Frozen Gemma positions differ'
    else:
        write(index,docs)
    identity=dict(model=MODEL,revision=path.name,tokenizer_revision=path.name,
        files={p.name:pilot.digest(p) for p in sorted(path.iterdir()) if p.is_file() and p.suffix in ('.json','.model','.safetensors')},
        positions_sha256=pilot.digest(index),passages_sha256=read(RESULTS/'passages.json')['passages_sha256'],
        seed=SEED+500,split_positions={s:sum(len(w['positions']) for w in docs if w['split']==s) for s in SPLITS},
        shortfalls=[dict(doc=w['doc'],split=w['split'],shortfall=w['shortfall']) for w in docs if w['shortfall']],
        offsets='relative to raw character span; add start for document offsets',transformers=transformers.__version__)
    if inputs.exists(): assert read(inputs)==identity
    else: write(inputs,identity)
    lm=AutoModelForCausalLM.from_pretrained(path,local_files_only=True,dtype=torch.bfloat16,
                                            attn_implementation='sdpa').eval().requires_grad_(False).cuda()
    body=lm.model
    assert len(body.layers)==26 and body.config.hidden_size==1152
    check=next(w for w in docs if w['split']=='train')
    _,errors=capture(body,torch.tensor([check['ids']],device='cuda'),GEMMA,smoke=True)
    del _
    write(RESULTS/'hook_checks.json',dict(hook='model.layers[L].mlp argument 0 and return',
        training_doc=check['doc'],precision='bfloat16',rtol=.01,atol=1e-5,max_abs_errors=errors))
    for split in SPLITS:
        marker=RAW/f'{split}_native.json'
        if marker.exists():
            assert all(pilot.digest(RAW/name)==v for name,v in read(marker).items())
            continue
        shape=identity['split_positions'][split],1152
        arrays={(b,s):np.lib.format.open_memmap(RAW/f'{split}_{b}_{s}.npy',mode='w+',dtype='float32',shape=shape)
                for b in GEMMA for s in ('z','u')}
        offset=0
        for w in (r for r in docs if r['split']==split):
            idx=w['positions']
            values,_=capture(body,torch.tensor([w['ids']],device='cuda'),GEMMA)
            for b in GEMMA:
                for s,x in zip(('z','u'),values[b]):
                    v=x[0,idx].float().cpu().numpy()
                    assert np.isfinite(v).all()
                    arrays[b,s][offset:offset+len(idx)]=v
            offset+=len(idx)
            del values
        assert offset==shape[0]
        for a in arrays.values(): a.flush()
        del arrays
        write(marker,{p.name:pilot.digest(p) for p in RAW.glob(f'{split}_*.npy')})
        print(split,shape,'captured',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--snapshot',help='Official local snapshot at snapshots/<commit>')
    extract(parser.parse_args().snapshot)
