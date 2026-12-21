"""Freeze the original text boundaries, then sample eligible Gemma token positions."""
import hashlib
import zipfile
import numpy as np
from tokenizers import Tokenizer
from settings import P1, QRAW, RESULTS, ROOT, SEED, SPLITS, WORK, pilot, read, write


def prepare():
    manifest = read(P1/'manifest.json')
    assert pilot.digest(QRAW/'windows.json') == manifest['windows_sha256']
    assert pilot.digest(pilot.BROWN) == manifest['source_sha256']
    windows = read(QRAW/'windows.json')
    tokenizer = Tokenizer.from_file(str(ROOT/'runs/data/model-hub/models--Qwen--Qwen2.5-1.5B/snapshots'/manifest['model']['revision']/'tokenizer.json'))
    rows = []
    seen = set()
    with zipfile.ZipFile(pilot.BROWN) as archive:
        for split in SPLITS:
            for w in windows[split]:
                assert w['doc'] not in seen
                seen.add(w['doc'])
                lines = [' '.join(word.rsplit('/', 1)[0] for word in line.split())
                         for line in archive.read(w['doc']).decode('ascii').splitlines() if line.strip()]
                start = sum(len(line)+1 for line in lines[:w['line']])
                assert start == w['start']
                passage = ' '.join(lines[w['line']:])
                encoded = tokenizer.encode(passage,add_special_tokens=False)
                assert encoded.ids[:512] == w['ids']
                assert encoded.offsets[:512] == [tuple(o) for o in w['offsets']]
                text = passage[:w['offsets'][-1][1]]
                rows.append(dict(split=split,doc=w['doc'],start=start,end=start+len(text),
                                 text=text,sha256=hashlib.sha256(text.encode()).hexdigest()))
    path = WORK/'passages.json'
    write(path, rows)
    write(RESULTS/'passages.json',dict(frozen_windows_sha256=manifest['windows_sha256'],
        brown_sha256=manifest['source_sha256'],passages_sha256=pilot.digest(path),
        documents={s:sum(r['split']==s for r in rows) for s in SPLITS},verified_qwen_tokens_per_document=512))
    return rows


def native_positions(rows, tokenizer):
    docs = []
    rng = np.random.default_rng(SEED+500)
    specials = set(tokenizer.all_special_ids)
    for r in rows:
        enc = tokenizer(r['text'],add_special_tokens=True,return_attention_mask=True,
                        return_offsets_mapping=True,return_special_tokens_mask=True,truncation=False)
        allowed = [i for i,(token,special,attention,(a,b)) in enumerate(zip(enc.input_ids,enc.special_tokens_mask,
                    enc.attention_mask,enc.offset_mapping)) if attention and not special and token not in specials and b>a]
        n = min(96,len(allowed))
        scored = sorted(rng.choice(allowed,n,replace=False).tolist()) if n else []
        selected = set(scored)
        docs.append(dict(split=r['split'],doc=r['doc'],start=r['start'],end=r['end'],sha256=r['sha256'],
            ids=enc.input_ids,offsets=[list(pair) for pair in enc.offset_mapping],positions=scored,mask=[i in selected for i in range(len(enc.input_ids))],
            special_mask=enc.special_tokens_mask,eligible=len(allowed),shortfall=96-n))
    return docs


if __name__=='__main__':
    prepare()
