"""Checks for save_as, DicomBytesIO targets, and dataset method access."""
import io
import os
import shutil
import sys
import tempfile

sys.path.insert(0, "/workspace/_dev_scripts")
sys.path.insert(0, "/workspace/src")

from pydicom import dcmread, dcmwrite
from pydicom.errors import DeferredSourceError
from pydicom.filebase import DicomBytesIO

CT = "/workspace/src/pydicom/data/test_files/CT_small.dcm"
failures = []


def check(name, cond):
    print(f"[{'OK ' if cond else 'FAIL'}] {name}")
    if not cond:
        failures.append(name)


tmp = tempfile.mkdtemp(prefix="stable_save_")
ct = os.path.join(tmp, "CT_small.dcm")
shutil.copyfile(CT, ct)

# 1. save_as works
ds = dcmread(ct, defer_size=1024, stable_deferred=True)
out = os.path.join(tmp, "save_as.dcm")
ds.save_as(out)
check("save_as output exists", os.path.exists(out))
check("save_as content", dcmread(out).PixelData == dcmread(CT).PixelData)

# 2. save_as failure leaves DicomBytesIO untouched
ds2 = dcmread(ct, defer_size=1024, stable_deferred=True)
buf = DicomBytesIO()
buf.write(b"KEEP" * 10)
buf.seek(4)
raw_before = buf.getvalue()
pos_before = buf.tell()
os.remove(ct)
try:
    ds2.save_as(buf)
    check("save_as buffer failure raised", False)
except DeferredSourceError:
    check("save_as buffer failure raised DeferredSourceError", True)
check("DicomBytesIO bytes unchanged", buf.getvalue() == raw_before)
check("DicomBytesIO cursor unchanged", buf.tell() == pos_before)
shutil.copyfile(CT, ct)

# 3. keyword-style access (ds.PixelData) and .get()
ds3 = dcmread(ct, defer_size=1024, stable_deferred=True)
ref = dcmread(CT)
check("keyword access", ds3.PixelData == ref.PixelData)
check("get(tag) access", ds3.get(0x7FE00010).value == ref.PixelData)
check("get(keyword) access", ds3.get("PixelData") == ref.PixelData)
check("get missing default", ds3.get(0x00000001, "default") == "default")

# 4. get_item(keep_deferred=True) doesn't force deferred reads, while plain
#    elements() resolves them (existing pydicom behaviour)
ds4 = dcmread(ct, defer_size=1024, stable_deferred=True)
from pydicom.dataelem import RawDataElement


def _count_deferred_raw(d):
    return sum(
        1
        for el in d._dict.values()
        if isinstance(el, RawDataElement) and el.value is None and el.length > 0
    )


before = _count_deferred_raw(ds4)
for t in sorted(ds4._dict):
    ds4.get_item(t, keep_deferred=True)
check(
    "get_item(keep_deferred=True) does not resolve",
    before > 0 and _count_deferred_raw(ds4) == before,
)
list(ds4.elements())
check("elements() resolves deferred values", _count_deferred_raw(ds4) == 0)

# 5. 'in' and keys don't resolve
check("'in' works", 0x7FE00010 in ds4)
check("'in' does not resolve", _count_deferred_raw(ds4) == 0)

# 6. write then write again (second write uses already-resolved values)
ds5 = dcmread(ct, defer_size=1024, stable_deferred=True)
b1 = DicomBytesIO()
dcmwrite(b1, ds5)
b2 = DicomBytesIO()
dcmwrite(b2, ds5)
check("second write identical", b1.getvalue() == b2.getvalue())

# 7. overwrite=False path with a deferred failure
ds6 = dcmread(ct, defer_size=1024, stable_deferred=True)
target = os.path.join(tmp, "existing2.dcm")
with open(target, "wb") as f:
    f.write(b"ORIGINAL")
os.remove(ct)
try:
    dcmwrite(target, ds6, overwrite=False)
    check("overwrite=False failure raised", False)
except DeferredSourceError:
    check("overwrite=False failure raised DeferredSourceError", True)
with open(target, "rb") as f:
    check("overwrite=False target untouched", f.read() == b"ORIGINAL")

print()
if failures:
    print(f"{len(failures)} FAILURES: {failures}")
    sys.exit(1)
print("ALL SAVE TESTS PASSED")
