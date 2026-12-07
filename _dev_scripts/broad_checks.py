"""Broader feature checks on stable datasets."""
import copy
import os
import shutil
import sys
import tempfile

sys.path.insert(0, "/workspace/_dev_scripts")
sys.path.insert(0, "/workspace/src")

from pydicom import dcmread, dcmwrite
from pydicom.filebase import DicomBytesIO

CT = "/workspace/src/pydicom/data/test_files/CT_small.dcm"
MR_IMPL = "/workspace/src/pydicom/data/test_files/MR_small_implicit.dcm"
failures = []


def check(name, cond):
    print(f"[{'OK ' if cond else 'FAIL'}] {name}")
    if not cond:
        failures.append(name)


tmp = tempfile.mkdtemp(prefix="stable_broad_")
for name, src in (("ct.dcm", CT), ("mr.dcm", MR_IMPL)):
    p = os.path.join(tmp, name)
    shutil.copyfile(src, p)
    ref = dcmread(src)
    ds = dcmread(p, defer_size=128, stable_deferred=True)

    # JSON round trip (forces conversion of everything)
    js = ds.to_json()
    check(f"{name}: to_json works", isinstance(js, str) and "7FE00010" in js)

    # iterate with __iter__ (which resolves via __getitem__)
    tags_seen = list(t.tag for t in ds)
    check(f"{name}: iteration covers all tags", set(tags_seen) == set(ref.keys()))

    # shallow/deep copies
    shallow = ds.copy()
    deep = copy.deepcopy(ds)
    check(f"{name}: copy keeps flag", shallow._stable_deferred)
    check(f"{name}: deepcopy keeps flag", deep._stable_deferred)
    check(
        f"{name}: deepcopy pixel data",
        deep.PixelData == ref.PixelData,
    )

    # write explicit VR and implicit VR and read back
    for implicit in (False, True):
        buf = DicomBytesIO()
        dcmwrite(
            buf,
            ds,
            implicit_vr=implicit,
            little_endian=True,
            force_encoding=True,
        )
        buf.seek(0)
        rt = dcmread(buf)
        check(
            f"{name}: roundtrip implicit={implicit}",
            rt.PixelData == ref.PixelData and rt.PatientName == ref.PatientName,
        )

    # walk() still works
    walked = []
    ds.walk(lambda d, el: walked.append(el.tag), recursive=True)
    check(f"{name}: walk covers elements", set(walked) >= set(ref.keys()))

    # add a new element and write
    from pydicom.dataelem import DataElement

    ds.add_new(0x00101000, "LO", "NEWVALUE")
    buf = DicomBytesIO()
    dcmwrite(buf, ds)
    buf.seek(0)
    check(
        f"{name}: added element written",
        dcmread(buf)[0x00101000].value == "NEWVALUE",
    )

print()
if failures:
    print(f"{len(failures)} FAILURES: {failures}")
    sys.exit(1)
print("ALL BROAD TESTS PASSED")
