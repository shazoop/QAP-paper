"""Phase 5 paths and the fixed relative-depth pairing."""
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(HERE.parent/'reconstruction'), str(HERE.parent/'routing_structure')]
from common import BATCH, K, WIDTH, SEED, LAYERS as QWEN, load_sae, native, pilot, read, write

GEMMA = (0, 3, 8, 14, 19, 25)
MODEL = 'google/gemma-3-1b-pt'
SPLITS = ('train', 'discovery', 'test')
RESULTS = HERE/'results'
WORK = ROOT/'runs/phase5'
RAW = WORK/'gemma'
P1 = HERE.parent/'reconstruction/results'
P2 = HERE.parent/'routing_structure/results'
QRAW = ROOT/'runs/phase1'
