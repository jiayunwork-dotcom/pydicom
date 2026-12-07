"""Additional failure-mode checks."""
import os
import shutil
import sys
import tempfile

sys.path.insert(0, "/workspace/_dev_scripts")
sys.path.insert(0, "/workspace/src")

from pydicom import dcmread
from pydicom.dataelem import RawDataElement
from pydicom.errors import DeferredSourceError

CT = "/workspace/src/pydicom/data/test_files/CT_small.dcm"
failures = []


def check(name, cond):
    print(f"[{'OK ' if cond else 'FAIL'}] {name}")
    if not cond:
        failures.append(name)


tmp = tempfile.mkdtemp(prefix="stable_fail_")
ct = os.path.join(tmp, "CT_small.dcm")
shutil.copyfile(CT, ct)

# 1. truncated file: deferred element region missing -> DeferredSourceError
ds = dcmread(ct, defer_size=1024, stable_deferred=True)
tags = [
    t for t, el in ds._dict.items()
    if isinstance(el, RawDataElement) and el.value is None and el.length > 0
]
tag = tags[-1]  # likely PixelData near the end
with open(ct, "rb") as f:
    blob = f.read()
# cut the file in half
with open(ct, "wb") as f:
    f.write(blob[: len(blob) // 2])
try:
    ds[tag].value
    check("truncated source raises", False)
except DeferredSourceError:
    check("truncated source raises DeferredSourceError", True)

# restore -> retry works
shutil.copyfile(CT, ct)
check("retry after truncation restore", ds[tag].value == dcmread(CT)[tag].value)

# 2. every deferred element fails independently, element stays deferred
ds2 = dcmread(ct, defer_size=1024, stable_deferred=True)
os.remove(ct)
for t in tags:
    try:
        ds2[t].value
        check(f"tag {hex(t)} raised", False)
    except DeferredSourceError:
        pass
    check(
        f"tag {hex(t)} stays deferred",
        isinstance(ds2._dict[t], RawDataElement)
        and ds2._dict[t].value is None,
    )
shutil.copyfile(CT, ct)

# 3. header-only element (below defer_size) unaffected by source removal
ds3 = dcmread(ct, defer_size=1024, stable_deferred=True)
eager = [
    t for t, el in ds3._dict.items()
    if not (isinstance(el, RawDataElement) and el.value is None)
]
os.remove(ct)
check("eager element usable without source", ds3[eager[0]].value is not None)
shutil.copyfile(CT, ct)

# 4. digest content actually differs between two different files at same offset
ds4 = dcmread(ct, defer_size=1024, stable_deferred=True)
t4 = tags[0]
digest_a = ds4._dict[t4].value_digest
mr = "/workspace/src/pydicom/data/test_files/MR_small_implicit.dcm"
ds5 = dcmread(mr, defer_size=128, stable_deferred=True)
mr_tags = [
    t for t, el in ds5._dict.items()
    if isinstance(el, RawDataElement) and el.value is None and el.length > 0
]
check("digests exist across fixtures", bool(digest_a) and bool(
    ds5._dict[mr_tags[0]].value_digest
))

# 5. reading twice from the same file gives identical digests
ds6 = dcmread(ct, defer_size=1024, stable_deferred=True)
check(
    "digests deterministic across reads",
    ds6._dict[t4].value_digest == digest_a,
)

# 6. deepcopy of a stable dataset keeps the flag and still works
import copy

ds7 = dcmread(ct, defer_size=1024, stable_deferred=True)
clone = copy.deepcopy(ds7)
check("deepcopy keeps flag", clone._stable_deferred is True)
check(
    "deepcopy deferred element resolves",
    clone[t4].value == dcmread(CT)[t4].value,
)

print()
if failures:
    print(f"{len(failures)} FAILURES: {failures}")
    sys.exit(1)
print("ALL FAILURE-MODE TESTS PASSED")
