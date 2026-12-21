"""Restore the fixed Brown sample and cache the six native MLP interfaces."""
import gzip
import json
import sys
import re
from contextlib import ExitStack
import zipfile
from common import LAYERS, OUT, RAW, SEED, SIDES, np, pilot, read, torch, write
from tokenizers import Tokenizer


def prior_excerpts():
    """Rebuild prior exposure windows for the two case-study overlap checks.

    Replay the pilot's document permutation, sentence starts and draws in
    order. Its confirmation excerpts differ from the main test windows.
    No model forwards or pilot checkpoints are needed.
    """
    assert pilot.digest(pilot.BROWN) == pilot.BROWN_SHA256
    snap = pilot.ROOT/'runs/data/model-hub/models--Qwen--Qwen2.5-1.5B/snapshots'/pilot.QWEN['revision']
    tokenizer = Tokenizer.from_file(str(snap/'tokenizer.json'))
    manifest = read(OUT/'manifest.json')
    frozen = read(RAW/'windows.json')
    rng = np.random.default_rng(SEED)
    with zipfile.ZipFile(pilot.BROWN) as archive:
        names = sorted(n for n in archive.namelist() if re.fullmatch(r"brown/c[a-z][0-9]+", n))
        order = rng.permutation(names).tolist()
        for split, start, stop in [('train', 0, 300), ('discovery', 300, 400), ('confirmation', 400, 500)]:
            assert order[start:stop] == manifest['splits'][split]
            excerpts = {}
            for i, name in enumerate(order[start:stop]):
                lines = [line for line in archive.read(name).decode('ascii').splitlines() if line.strip()]
                line = int(rng.integers(0, max(1, len(lines)//2)))
                text = ' '.join(w.rsplit('/', 1)[0] for row in lines[line:] for w in row.split())
                ids = tokenizer.encode(text, add_special_tokens=False).ids[:512]
                assert len(ids) == 512
                positions = sorted(rng.choice(512, 96, replace=False).tolist())
                if split != 'confirmation':
                    ref = frozen[split][i]
                    assert (name, ids, positions) == (ref['doc'], ref['ids'], ref['positions'])
                excerpts[name] = dict(start_sentence=line, ids=ids)
            write(pilot.RAW/f'{split}_excerpts.json', excerpts)


@torch.inference_mode()
def collect(splits):
    manifest=read(RAW/'windows.json')
    with pilot.frozen_qwen() as lm:
        assert len(lm.layers)==28 and not lm.model.training
        for s in splits:
            windows=manifest[s]
            rows=sum(len(w['positions']) for w in windows)
            # The original split-wide marker covers only its original six blocks.
            legacy = (0, 3, 8, 14, 20, 27) if (RAW/f'{s}.complete').exists() else ()
            pending = [l for l in LAYERS if not (
                (l in legacy or (RAW/f'{s}_{l}.complete').exists())
                and all((RAW/f'{s}_{l}_{key}.npy').is_file() for key in SIDES))]
            if not pending:continue
            arrays={(l,key):np.lib.format.open_memmap(RAW/f'{s}_{l}_{key}.npy',mode='w+',dtype=np.float32,
                shape=(rows,lm.model.config.hidden_size)) for l in pending for key in SIDES}
            offset=0
            for w in windows:
                idx=w['positions']
                def capture(layer):
                    def hook(module,args,output):
                        for key,x in [('z',args[0]),('u',output)]:
                            arrays[layer,key][offset:offset+len(idx)]=x[0,idx].float().cpu().numpy()
                        if offset==0:
                            torch.testing.assert_close(module.forward(args[0]),output,atol=0,rtol=0)
                    return hook
                with ExitStack() as stack:
                    for l in pending:
                        mlp=lm.model.get_submodule(f'model.layers.{l}.mlp')
                        assert lm.layers[l].mlp is mlp
                        stack.enter_context(mlp.register_forward_hook(capture(l)))
                    lm.model.model(input_ids=torch.tensor([w['ids']],device='cuda'),use_cache=False)
                offset+=len(idx)
            for a in arrays.values():a.flush()
            for l in pending:(RAW/f'{s}_{l}.complete').touch()
            print(s,rows,flush=True)


if __name__=='__main__':
    if sys.argv[1]=='prior-excerpts':prior_excerpts()
    elif sys.argv[1]=='restore':
        with gzip.open(OUT/'windows.json.gz','rt',encoding='utf8') as fp:write(RAW/'windows.json',json.load(fp))
        assert pilot.digest(RAW/'windows.json')==read(OUT/'manifest.json')['windows_sha256']
    else:
        if 'test' in sys.argv[1:] and not (OUT/'frozen_path.json').exists():
            raise RuntimeError('Freeze the complete training path before extracting test activations.')
        collect(sys.argv[1:])
