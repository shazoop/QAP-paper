"""Build discovery-only panels and label them locally with a fixed blind explainer."""
import csv
import time
import gzip
import json
import re
import sqlite3
import sys
from common import LAYERS, OUT, RAW, SIDES, WIDTH, load_sae, native, np, read, torch, write

MODEL='Qwen/Qwen2.5-1.5B-Instruct'
REV='989aa7980e4cf806f80c7fef2b1adb7bc71aa306'
PROMPT=('Each token has an activation from 0 to 10. What pattern best explains which tokens receive high scores '
        'across these five fragments? Give a short label and one sentence describing when the feature fires. '
        'Point to supporting tokens and flag exceptions. If no coherent pattern is visible, return unclear.')
FORMAT=('Delimiters ¦ separate tokens; [n] marks a nonzero score immediately after its token. Unmarked tokens score zero. '
        'The peaks below repeat only the highest-scoring tokens of each example. Look for the common lexical or grammatical '
        'property of those tokens. If there is no clear commonality answer unclear. '
        'Answer in under 35 words on one line: short label | one sentence quoting supporting peaks and flagging exceptions.')
CAT=OUT/'catalogs'
CAT.mkdir(exist_ok=True)

def fragment_rows():
    fragments=read(RAW/'windows.json')['fragments']
    return [dict(id=i,doc=w['doc'],line=w['line'],offset=w['start'],ids=w['ids'],
                 offsets=w['offsets'],tokens=[w['text'][a:b] for a,b in w['offsets']])
            for i,w in enumerate(fragments)]


@torch.inference_mode()
def panels(layers=LAYERS, *, sides=SIDES, model_loader=load_sae, native_side=None, raw_dir=RAW, catalog=CAT):
    from scipy.sparse import csr_matrix, save_npz
    fragments=fragment_rows()
    write(catalog/'fragments.json',fragments)
    for l in layers:
        for side in sides:
            key=f'{l}_{side}'
            m=model_loader(l,side)
            x=native('fragments',l,native_side or side)
            h=torch.cat([m.codes(v) for v in x.split(256)]).cpu().numpy()
            save_npz(raw_dir/f'fragment_codes_{key}.npz',csr_matrix(h))
            h=h.reshape(len(fragments),64,WIDTH)
            maxima=h.max(1)
            counts=(maxima>h.min(1)).sum(0)
            ranks=np.argsort(-maxima,axis=0,kind='stable')[:20]
            rows=[]
            for f in range(WIDTH):
                count=int(counts[f])
                row=dict(feature=f,varying_fragments=count)
                if count>=20:
                    top=ranks[:,f].tolist()
                    scale=float(maxima[top[0],f])
                    examples=[]
                    for i in top[:5]:
                        raw=h[i,:,f]
                        scores=np.rint(raw.astype(np.float64)*10/scale).astype(int).tolist()
                        examples.append(dict(fragment=i,scores=scores,raw=raw.tolist()))
                    row.update(top20=top,maximum=scale,examples=examples)
                else:
                    row['skip_reason']='fewer than 20 fragments with nonzero variation'
                rows.append(row)
            with gzip.open(raw_dir/f'panels_{key}.json.gz','wt') as fp:json.dump(rows,fp,separators=(',',':'))
            print(key,int((counts>=20).sum()),'eligible',flush=True)


def message(row,fragments):
    texts,peaks=[],[]
    for ex in row['examples']:
        tokens=fragments[ex['fragment']]['tokens']
        scores=ex['scores']
        texts.append('¦'.join(t+(f'[{s}]' if s else '') for t,s in zip(tokens,scores)))
        peaks.append(', '.join(repr(t) for t,s in zip(tokens,scores) if s==max(scores))+f' (score {max(scores)})')
    return (PROMPT+'\n'+FORMAT+'\n\n'+'\n\n'.join(texts)+'\n\nPeak tokens per fragment:\n'+
            '\n'.join(f'{i+1}. {line}' for i,line in enumerate(peaks))+'\n'+FORMAT)



def parse(text,ended):
    cleaned=re.sub(r'\*\*','',text).strip()
    parts=cleaned.splitlines()
    if not parts or not ended:
        return 'unclear','No complete explanation returned.'
    first=re.sub(r'^\s*(?:label|short label)\s*:\s*','',parts[0],flags=re.I).strip()
    if '|' in cleaned:
        label,description=cleaned.split('|',1)
        return re.sub(r'^label:\s*','',label.strip(),flags=re.I),description.strip()
    if first.lower().strip(' .')=='unclear':
        return 'unclear',' '.join(parts[1:]).strip() or 'No coherent pattern identified by the explainer.'
    if len(parts)==1:
        return (first if len(first)<70 else 'unclear'),cleaned
    return first,' '.join(p.strip() for p in parts[1:] if p.strip())


@torch.inference_mode()
def explain(layers=LAYERS, *, sides=SIDES, raw_dir=RAW, catalog=CAT, panel_seed=None):
    from huggingface_hub import snapshot_download
    from transformers import AutoModelForCausalLM,AutoTokenizer
    path=snapshot_download(MODEL,revision=REV,cache_dir=RAW/'explainer-hub',local_files_only=True)
    tok=AutoTokenizer.from_pretrained(path,local_files_only=True)
    tok.padding_side='left'
    model=AutoModelForCausalLM.from_pretrained(path,dtype=torch.bfloat16,attn_implementation='sdpa',
        local_files_only=True).cuda().eval()
    fragments=read(catalog/'fragments.json')
    write(catalog/'explainer.json',dict(model=MODEL,revision=REV,prompt=PROMPT,format=FORMAT,decoding='greedy, max_new_tokens=80',
          training_or_router_information_in_prompt=False))
    db=sqlite3.connect(raw_dir/'labels_v2.sqlite')
    db.execute('create table if not exists labels (key text, feature integer, raw text, ended integer, primary key(key,feature))')
    for l in layers:
        for side in sides:
            key=f'{l}_{side}'
            with gzip.open(raw_dir/f'panels_{key}.json.gz','rt') as fp:rows=json.load(fp)
            done={t[0] for t in db.execute('select feature from labels where key=?',(key,))}
            todo=[r for r in rows if 'examples' in r and r['feature'] not in done]
            if panel_seed is not None:
                np.random.default_rng(panel_seed+l).shuffle(todo)
            batch_size=16
            started=time.monotonic()
            for i in range(0,len(todo),batch_size):
                batch=todo[i:i+batch_size]
                chats=[tok.apply_chat_template([dict(role='user',content=message(r,fragments))],
                    tokenize=False,add_generation_prompt=True) for r in batch]
                t=tok(chats,padding=True,pad_to_multiple_of=64,add_special_tokens=False,return_tensors='pt').to('cuda')
                generated=model.generate(**t,max_new_tokens=80,do_sample=False,temperature=None,top_p=None,top_k=None,
                    pad_token_id=tok.pad_token_id)[:,t.input_ids.shape[1]:].cpu()
                for r,ids in zip(batch,generated):
                    ans=tok.decode(ids,skip_special_tokens=True)
                    ended=any(x in model.generation_config.eos_token_id for x in ids.tolist()) if isinstance(model.generation_config.eos_token_id,list) else bool((ids==tok.eos_token_id).any())
                    db.execute('insert into labels values (?,?,?,?)',(key,r['feature'],ans,ended))
                db.commit()
                if i%256==0:
                    print('label batch',key,i+len(batch),round(time.monotonic()-started,1),'seconds',
                          round(torch.cuda.max_memory_allocated()/2**30,2),'GiB peak',flush=True)
            results={f:(raw,ended) for f,raw,ended in db.execute('select feature,raw,ended from labels where key=?',(key,))}
            with gzip.open(catalog/f'{key}.jsonl.gz','wt',encoding='utf8') as fp, (catalog/f'{key}.tsv').open('w') as short:
                writer=csv.writer(short,delimiter='\t')
                writer.writerow(['feature','varying_fragments','status','label','explanation'])
                for row in rows:
                    if 'examples' in row:
                        raw,ended=results[row['feature']]
                        label,note=parse(raw,ended)
                        row.update(status='interpreted',label=label,explanation=note,raw_response=raw,ended=bool(ended))
                        for ex in row['examples']:ex['tokens']=fragments[ex['fragment']]['tokens']
                    else:row.update(status='skipped',label='',explanation=row['skip_reason'])
                    row.update(layer=l,side=side,explainer=MODEL,revision=REV,prompt=PROMPT)
                    fp.write(json.dumps(row,ensure_ascii=False,separators=(',',':'))+'\n')
                    writer.writerow([row[k] for k in ('feature','varying_fragments','status','label','explanation')])
            print(key,len(results),'explanations saved',flush=True)
    db.close()


if __name__=='__main__':
    if sys.argv[1]=='panels':panels()
    elif sys.argv[1]=='explain':explain()
