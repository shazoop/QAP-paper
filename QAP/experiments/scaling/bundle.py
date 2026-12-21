"""Frozen reference files required by the scaling experiment."""
from pathlib import Path
from common import REF, ROOT

REFS=['experiments/generalization/results/qwen/'+n for n in ('quality.csv','structure.csv','tails.csv','selections.csv','aggregate.csv','checks.json')]
INPUTS=['experiments/scaling/reference_activity.csv','runs/phase5/passages.json','experiments/reconstruction/results/windows.json.gz','experiments/generalization/results/passages.json']
BASELINE='STARTING_FILES.json'

def safe(root,rel):
    path = REF / Path(rel).name if rel in REFS else root / rel
    if path.resolve()!=path or not path.is_file() or any(p.startswith('.') for p in Path(rel).parts):
        raise ValueError('Expected an allowlisted regular file: '+rel)
    return path

