"""Single-GPU sequential run. Each finished block is independently recoverable."""
from datetime import datetime, timezone
import fcntl
from importlib import metadata
import platform
import sys
import time
import pandas as pd
from common import *
from extract import extract
from train import train
from router import fit
from polish import polish
from selection import freeze
from score import score
from publish import publish, reference, TABLES
from bundle import BASELINE, INPUTS, REFS, safe

def environment():
    if torch.cuda.device_count()!=1 or not torch.cuda.is_bf16_supported():
        raise RuntimeError('Requires one BF16 GPU')
    prop=torch.cuda.get_device_properties(0)
    if prop.total_memory < 38*1024**3:
        raise RuntimeError('Expected the planned 40 GB A100 or 48 GB A6000')
    return dict(python=sys.version,platform=platform.platform(),gpu=prop.name,device_bytes=prop.total_memory,
                cuda=torch.version.cuda,packages={d.metadata['Name']:d.version for d in metadata.distributions()},
                seed_read=SEED,seed_write=SEED+1,epochs=DICT_EPOCHS,width=WIDTH,top_k=K,
                batch=BATCH,relative_dual_gap=.0001,relative_kkt=.01)

def forecast(timings,launch,done):
    count=len(done)
    if not count:return
    block_times=[timings[str(b)]['total_seconds'] for b in done]
    remaining_blocks=len(LAYERS)-count
    # This is revised at every block. Different LASSO active sets can dominate the spread.
    left=np.mean(block_times)*remaining_blocks
    transfer_seconds=900  # initial planning allowance, replace with measured link rate operationally
    elapsed=datetime.now(timezone.utc).timestamp()-launch.timestamp()
    hrs=(elapsed+left+transfer_seconds)/3600
    result=dict(completed_blocks=count,block_seconds=block_times,remaining_compute_hours=left/3600,
                estimated_transfer_minutes=15,projected_hours_since_launch=hrs,exceeds_six_hours=bool(hrs>6))
    write(OUT/'forecast.json',result)
    print('FORECAST',json.dumps(result),flush=True)

def run(launch):
    if launch.utcoffset() is None or launch.timestamp()>time.time()+5:raise ValueError('Supply the original UTC launch time.')
    for p in (OUT,FIT):p.mkdir(parents=True,exist_ok=True)
    for rel,expected in read(ROOT/BASELINE).items():
        if rel in INPUTS+REFS: assert digest(safe(ROOT,rel))==expected
    write(OUT/'runtime.json',environment())
    reference()
    incomplete=[]
    timings=read(OUT/'timing.json') if (OUT/'timing.json').exists() else {}
    start=time.monotonic()
    try:
        if not all((RAW/f'{s}.json').exists() for s in SPLITS):
            extract()
        for s in SPLITS:
            for n,h in read(RAW/f'{s}.json').items():assert digest(RAW/n)==h
        if 'extraction_seconds' not in timings:timings['extraction_seconds']=time.monotonic()-start
        inputs=read(OUT/'inputs.json')
        assert inputs['revision']==REV and inputs['positions']['test']==22500
        assert digest(OUT/'test_samples.json')==inputs['test_samples_sha256']
        done=[]
        for b in LAYERS:
            dest=OUT/str(b)
            dest.mkdir(exist_ok=True)
            if (dest/'complete.json').exists():
                assert all(digest(dest/n)==v for n,v in read(dest/'complete.json').items())
                done.append(b)
                continue
            started=time.monotonic()
            torch.cuda.reset_peak_memory_stats()
            for side in SIDES:train(b,side,FIT,dest)
            torch.set_float32_matmul_precision('highest')
            t=time.monotonic()
            try:
                fit(b,FIT,polish)
            except RuntimeError as exc:
                if not str(exc).startswith(('Unconverged fit:', 'Coordinate refinement failed', 'Backtracking failed')):
                    raise
                write(dest/'incomplete.json',dict(reason=str(exc),router_seconds=time.monotonic()-t))
                incomplete.append(b)
                publish('incomplete path')
                continue
            fitted=time.monotonic()
            if not (dest/'selection_lock.json').exists():freeze(b,dest)
            score(b,dest)
            timings[str(b)]=dict(sae_seconds=t-started,router_seconds=fitted-t,
                                 total_seconds=time.monotonic()-started,peak_cuda_bytes=torch.cuda.max_memory_allocated())
            write(OUT/'timing.json',timings)
            write(dest/'complete.json',{n:digest(dest/n) for n in TABLES if n!='complete.json'})
            (dest/'incomplete.json').unlink(missing_ok=True)
            done.append(b)
            forecast(timings,launch,done)
            if len(done)<6:publish('partial')
        if incomplete: raise RuntimeError(f'Incomplete penalty paths in blocks {incomplete}')
        publish('complete')
    except (Exception,KeyboardInterrupt) as exc:
        print('Stage failed',type(exc).__name__,flush=True)
        publish('interrupted')
        raise

if __name__=='__main__':
    WORK.mkdir(parents=True,exist_ok=True)
    with (WORK/'runner.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run(datetime.now(timezone.utc))
