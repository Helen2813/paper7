"""Check this release without network access or third-party packages."""
from collections import Counter
import csv
from hashlib import sha256
import json
from pathlib import Path

root = Path(__file__).resolve().parent
def check(ok, label):
    if not ok:
        raise ValueError(label)
def rows(name):
    with (root / "results" / name).open(encoding="utf-8") as f:
        return list(csv.DictReader(f))

entries = (root / "SHA256SUMS").read_text().splitlines()
for line in entries:
    digest, name = line.split("  ", 1)
    check(sha256((root / name).read_bytes()).hexdigest() == digest, name)
print("Verified", len(entries), "release files")
candidate = rows("v04/possible.csv")
check(len(set((r["source_row"], r["culture"]) for r in candidate)) == len(candidate) == 2315, "record identity")
nonflat = [r for r in candidate if r["flat"] == "False"]
joint = [r for r in candidate if r["joint"] == "True"]
check(all(float(r["minD"]) < .05 for r in candidate), "minimum error")
check(sum(float(r["maxD"]) < .05 for r in candidate) == 216, "all choices")
check(sum(float(r["midD"]) < .05 for r in candidate) == 852, "linear interpolation")
check(len(nonflat) == 2314 and [sum(float(r[k]) >= .20 for r in nonflat) for k in ("L", "early", "only_measured")] == [2177, 2030, 583], "shape bounds")
check(Counter(r["culture"] for r in joint) == dict(S169=3, S170=19, S506=43, S508=26), "joint outcomes")
check(all(r["atten"] == "True" and r["flat"] == "False" and float(r["L"]) < .2 for r in joint), "joint slopes")
check(len({r["source_row"] for r in joint}) == 82 and sum(r["CPM"] == "True" for r in joint) == 30, "expression screen")
check(len(rows("v04/examples.csv")) == 8, "markers")
qc = json.loads((root / "results/v04/checks.json").read_text())
check(qc["root_check_mismatches"] == 0 and qc["max_error"] < 1e-10, "cross-check")
print("PASS | 2,315 candidates | 2,314 varying | 137 unresolved by the bound | 91 joint | 30 after CPM screen")
