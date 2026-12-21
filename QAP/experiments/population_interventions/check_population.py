import csv
import hashlib
import math
import sys
from collections import defaultdict

# reads with edges, positive, negative, eligible, deletions, projections
expected = {
    0:  (752, 2671, 94, 2765, 73355, 571413),
    3:  (725, 3268, 555, 3823, 91771, 1827118),
    9:  (1376, 5113, 489, 5602, 122516, 668433),
    15: (1174, 4399, 849, 5248, 109311, 825644),
    21: (756, 2112, 29, 2141, 79724, 326857),
    27: (308, 1642, 887, 2529, 49567, 893985),
}
edges = {}
supports = defaultdict(dict)
with open(sys.argv[1], newline="", encoding="utf-8-sig") as f:
    for r in csv.DictReader(f):
        b, j, i = (int(r[k]) for k in ("block", "read", "write"))
        w, n = float(r["weight"]), int(r["source_support"])
        key = (b, j, i)
        if key in edges or b not in expected or not (0 <= j < 2048 and 0 <= i < 2048):
            raise SystemExit(f"Duplicate or invalid edge {key}")
        if not math.isfinite(w) or w == 0 or not 48 <= n <= 9600:
            raise SystemExit(f"Invalid weight or source support at {key}")
        if supports[b].setdefault(j, n) != n:
            raise SystemExit(f"Inconsistent support at {key}")
        edges[key] = (1 if w > 0 else -1, n)

counts = []
for b, target in expected.items():
    subset = [v for k, v in edges.items() if k[0] == b]
    pos = sum(s > 0 for s, n in subset)
    got = (len(supports[b]), pos, len(subset) - pos, len(subset),
           sum(supports[b].values()), sum(n for s, n in subset))
    print("Block", b, "observed", got, "expected", target)
    if got != target:
        raise SystemExit(f"Block {b} count mismatch")
    counts.append(got)
total = tuple(map(sum, zip(*counts)))
if total != (5091, 19205, 2903, 22108, 526244, 5113450):
    raise SystemExit(f"Total mismatch {total}")

digest = hashlib.sha256()
for (b, j, i), (s, n) in sorted(edges.items()):
    digest.update(f"{b},{j},{i},{s},{n}\n".encode("ascii"))
if digest.hexdigest() != "1b619d6b8bc0c13f00d7006d7ecd30f69b2f7f2cda18789d607bfa4456633b6c":
    raise SystemExit("IDs, signs or source supports differ from Phase 2")
print("PASS", total, digest.hexdigest())
