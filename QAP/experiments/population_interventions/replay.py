"""Replay all 100 Brown test windows with the original Phase 1 hooks, read-only."""
import os
import sys
from contextlib import ExitStack
from pathlib import Path
from importlib.metadata import version
import platform
import json
import time
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RESULTS = HERE / 'results'
CACHE = ROOT / 'runs/population_interventions'
os.environ['HF_HUB_CACHE'] = str(ROOT / 'runs/data/model-hub')
os.environ['HF_HUB_OFFLINE'] = '1'
sys.path[:0] = [str(HERE.parent / p) for p in ('case_studies','reconstruction')]
from common import load_sae, pilot, BATCH, LAYERS
from shared import SNAP, native, codes, fit, RAW, P2, REV

MODEL_HASH = 'a961db72e75d52b18e6b0c9d379e51a26973b233385e0e127fdda7d648aec796'


def setup():
    if not __debug__:
        raise RuntimeError('Validation requires Python assertions to be enabled.')
    torch.set_float32_matmul_precision('highest')
    torch.set_num_threads(4)
    assert torch.cuda.is_bf16_supported()
    assert BATCH == 256
    assert pilot.QWEN == pilot.read_json(P2/'manifest.json')['model']
    assert REV == pilot.QWEN['revision'] and SNAP.name == REV
    for folder in (CACHE,RESULTS):
        folder.mkdir(parents=True, exist_ok=True)


@torch.inference_mode()
def run():
    start = time.monotonic()
    setup()
    weights = SNAP / 'model.safetensors'
    assert pilot.digest(weights) == MODEL_HASH
    assert pilot.digest(pilot.BROWN) == pilot.BROWN_SHA256
    assert pilot.digest(RAW/'windows.json') == pilot.read_json(P2/'manifest.json')['windows_sha256']
    windows = pilot.read_json(RAW/'windows.json')['test']
    assert len(windows) == 100
    info = dict(model=pilot.QWEN, model_sha256=MODEL_HASH, snapshot=str(SNAP.relative_to(ROOT)),
                tokenizer_sha256=pilot.digest(SNAP/'tokenizer.json'), brown_sha256=pilot.BROWN_SHA256,
                python=sys.version, platform=platform.platform(), gpu=torch.cuda.get_device_name(),
                cuda=torch.version.cuda, packages={k:version(k) for k in
                ('numpy','scipy','pandas','torch','matplotlib','transformers','tokenizers','huggingface-hub')},
                documents=len(windows), scored_per_document=96, hook='model.layers[b].mlp argument 0 and return')
    expected = {(b,k):native('test',b,k) for b in LAYERS for k in ('z','u')}
    errors = {k:torch.zeros((),device='cuda') for k in expected}
    visits = {b:0 for b in LAYERS}
    with pilot.frozen_qwen() as lm, ExitStack() as stack:
        assert not lm.model.training and len(lm.layers) == 28
        def capture(b):
            def check(module, args, output):
                assert visits[b] == n
                for side, tensor in [('z',args[0]), ('u',output)]:
                    assert tensor.dtype == torch.bfloat16
                    ref = torch.tensor(expected[b,side][96*n:96*(n+1)],device='cuda')
                    error = (tensor[0,indices].float()-ref).abs().max()
                    errors[b,side] = torch.maximum(errors[b,side],error)
                visits[b] += 1
            return check
        for b in LAYERS:
            module = lm.model.get_submodule(f'model.layers.{b}.mlp')
            assert module is lm.layers[b].mlp
            stack.enter_context(module.register_forward_hook(capture(b)))
        for n,window in enumerate(windows):
            assert len(window['positions']) == 96 and len(window['ids']) == 512
            indices = torch.tensor(window['positions'],device='cuda')
            lm.model.model(input_ids=torch.tensor([window['ids']],device='cuda'),use_cache=False)
    info['max_abs_error'] = {f'{b}_{side}':v.item() for (b,side),v in errors.items()}
    info['passed'] = all(v==100 for v in visits.values()) and all(x==0 for x in info['max_abs_error'].values())
    info['seconds'] = time.monotonic()-start
    pilot.write_json(RESULTS/'replay.json',info)
    print(json.dumps(info,indent=2))
    assert info['passed'], 'Clean MLP hook replay failed'


if __name__=='__main__':
    run()
