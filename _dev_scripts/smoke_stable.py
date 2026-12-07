"""Manual smoke tests for the stable_deferred feature."""
import hashlib
import io
import os
import shutil
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, "/workspace/_dev_scripts")
sys.path.insert(0, "/workspace/src")

import pydicom
from pydicom import dcmread, dcmwrite
from pydicom.errors import DeferredSourceError
from pydicom.dataelem import RawDataElement

CT = "/workspace/src/pydicom/data/test_files/CT_small.dcm"
MR_IMPL = "/workspace/src/pydicom/data/test_files/MR_small_implicit.dcm"
JPEG = "/workspace/src/pydicom/data/test_files/JPEG-lossy.dcm"
BIGEND = "/workspace/src/pydicom/data/test_files/ExplVR_BigEnd.dcm"

failures = []


def check(name, cond):
    status = "OK " if cond else "FAIL"
    print(f"[{status}] {name}")
    if not cond:
        failures.append(name)


def expect_value_error(name, fn, match=None):
    try:
        fn()
    except ValueError as exc:
        ok = match is None or match in str(exc)
        check(f"{name} (ValueError: {exc})", ok)
        return
    except Exception as exc:
        check(f"{name} (wrong exception {type(exc).__name__}: {exc})", False)
        return
    check(f"{name} (no exception)", False)


tmpdir = tempfile.mkdtemp(prefix="stable_deferred_")
ct = os.path.join(tmpdir, "CT_small.dcm")
mr = os.path.join(tmpdir, "MR_small_implicit.dcm")
shutil.copyfile(CT, ct)
shutil.copyfile(MR_IMPL, mr)

# ---------------------------------------------------------------- validation
expect_value_error(
    "stable_deferred wrong type",
    lambda: dcmread(ct, defer_size=1, stable_deferred=1),
    "must be a bool",
)
expect_value_error(
    "defer_size bool rejected",
    lambda: dcmread(ct, defer_size=True, stable_deferred=True),
    "positive int",
)
expect_value_error(
    "defer_size zero",
    lambda: dcmread(ct, defer_size=0, stable_deferred=True),
)
expect_value_error(
    "defer_size negative",
    lambda: dcmread(ct, defer_size=-4, stable_deferred=True),
)
expect_value_error(
    "defer_size string",
    lambda: dcmread(ct, defer_size="1 KB", stable_deferred=True),
)
expect_value_error(
    "defer_size float",
    lambda: dcmread(ct, defer_size=1.5, stable_deferred=True),
)
expect_value_error(
    "defer_size missing",
    lambda: dcmread(ct, stable_deferred=True),
)
expect_value_error(
    "file-like rejected",
    lambda: dcmread(open(ct, "rb"), defer_size=1, stable_deferred=True),
)
expect_value_error(
    "empty string path rejected",
    lambda: dcmread("", defer_size=1, stable_deferred=True),
)
expect_value_error(
    "specific_tags rejected",
    lambda: dcmread(ct, defer_size=1, specific_tags=["PatientName"],
                    stable_deferred=True),
)
expect_value_error(
    "stop_before_pixels rejected",
    lambda: dcmread(ct, defer_size=1, stop_before_pixels=True,
                    stable_deferred=True),
)
expect_value_error(
    "force rejected",
    lambda: dcmread(ct, defer_size=1, force=True, stable_deferred=True),
)
expect_value_error(
    "compressed TS rejected",
    lambda: dcmread(JPEG, defer_size=1, stable_deferred=True),
    "transfer syntax",
)
expect_value_error(
    "big endian TS rejected",
    lambda: dcmread(BIGEND, defer_size=1, stable_deferred=True),
    "transfer syntax",
)
# PathLike accepted
ds_pl = dcmread(Path(ct), defer_size=1024, stable_deferred=True)
check("PathLike accepted", ds_pl._stable_deferred is True)

# ---------------------------------------------------------------- basic flow
normal = dcmread(ct)
ds = dcmread(ct, defer_size=1024, stable_deferred=True)
check("flag set", ds._stable_deferred is True)

# deferred elements present, value None, digest recorded
deferred_tags = [
    t for t, el in ds._dict.items()
    if isinstance(el, RawDataElement) and el.value is None
]
check("there are deferred elements", len(deferred_tags) > 0)
check(
    "all deferred have digests",
    all(ds._dict[t].value_digest for t in deferred_tags),
)
check(
    "get_item(keep_deferred=True).value is None",
    ds.get_item(deferred_tags[0], keep_deferred=True).value is None,
)

# no deferred value bytes retained: value field None everywhere
check(
    "no deferred value bodies in memory",
    all(
        not isinstance(ds._dict[t], RawDataElement) or ds._dict[t].value is None
        or ds._dict[t].length <= 1024
        for t in ds._dict
    ),
)

# values match a normal read
all_match = True
for elem in normal:
    t = elem.tag
    if hasattr(elem.value, "all"):
        import numpy
        all_match &= bool(numpy.array_equal(elem.value, ds[t].value))
    else:
        all_match &= elem.value == ds[t].value
check("all values identical to normal read", all_match)

# after access, element converted and digest gone
raw0 = ds._dict[deferred_tags[0]]
_ = ds[deferred_tags[0]].value
check(
    "element converted after access",
    not isinstance(ds._dict[deferred_tags[0]], RawDataElement),
)

# MR implicit
mrds = dcmread(mr, defer_size=512, stable_deferred=True)
mr_normal = dcmread(mr)
check(
    "MR implicit pixel data matches",
    mr_normal.PixelData == mrds.PixelData,
)

# ------------------------------------------------------------- source changes
ds2 = dcmread(ct, defer_size=1024, stable_deferred=True)
remaining = [
    t for t, el in ds2._dict.items()
    if isinstance(el, RawDataElement) and el.value is None
]
tag = remaining[0]
expected = normal[tag].value

# 1. source removed
os.remove(ct)
try:
    ds2[tag].value
    check("removed file raises", False)
except DeferredSourceError:
    check("removed file raises DeferredSourceError", True)
# still deferred -> can be retried
check(
    "stays deferred after failure",
    isinstance(ds2._dict[tag], RawDataElement) and ds2._dict[tag].value is None,
)

# 2. replaced by a different file (MR instead of CT)
shutil.copyfile(MR_IMPL, ct)
try:
    ds2[tag].value
    check("replaced file raises", False)
except DeferredSourceError:
    check("replaced file raises DeferredSourceError", True)

# 3. restore exact bytes -> retry succeeds
shutil.copyfile(CT, ct)
check("restored file retries successfully", ds2[tag].value == expected)

# 4. same length + same mtime, different bytes
ds3 = dcmread(ct, defer_size=1024, stable_deferred=True)
tag3 = next(
    t for t, el in ds3._dict.items()
    if isinstance(el, RawDataElement) and el.value is None
)
orig_stat = os.stat(ct)
with open(ct, "rb") as f:
    data = bytearray(f.read())
# flip a byte inside the deferred element's value region
raw = ds3._dict[tag3]
flip_pos = raw.value_tell
data[flip_pos] ^= 0xFF
with open(ct, "wb") as f:
    f.write(data)
os.utime(ct, ns=(orig_stat.st_atime_ns, orig_stat.st_mtime_ns))
new_stat = os.stat(ct)
check("same size after rewrite", new_stat.st_size == orig_stat.st_size)
check("same mtime after rewrite", new_stat.st_mtime_ns == orig_stat.st_mtime_ns)
try:
    ds3[tag3].value
    check("same-length same-mtime rewrite raises", False)
except DeferredSourceError:
    check("same-length same-mtime rewrite raises DeferredSourceError", True)
# restore
shutil.copyfile(CT, ct)
check("restore after rewrite works", ds3[tag3].value == normal[tag3].value)

# ----------------------------------------------------------- caller edits etc
ds4 = dcmread(ct, defer_size=1024, stable_deferred=True)
# already retrieved value remains usable after source disappears
t_kept = next(
    t for t, el in ds4._dict.items()
    if isinstance(el, RawDataElement) and el.value is None
)
kept_value = ds4[t_kept].value
# caller-assigned value
ds4.PatientName = "REPLACED^Test"
# deleted element
t_del = next(iter(ds4._dict))
del ds4[t_del]
os.remove(ct)
check("retrieved value still usable", ds4[t_kept].value == kept_value)
check("caller assigned value kept", str(ds4.PatientName) == "REPLACED^Test")
check("deleted element stays gone", t_del not in ds4._dict)
shutil.copyfile(CT, ct)

# ----------------------------------------------------------------- pixel array
if pydicom.config.have_numpy:
    ds5 = dcmread(ct, defer_size=1024, stable_deferred=True)
    arr = ds5.pixel_array
    check("pixel_array matches normal", (arr == normal.pixel_array).all())

# --------------------------------------------------------------------- writing
ds6 = dcmread(ct, defer_size=1024, stable_deferred=True)
ds6.PatientName = "WRITTEN^Stable"
out = os.path.join(tmpdir, "out.dcm")
dcmwrite(out, ds6)
check("output file written", os.path.exists(out))
written = dcmread(out)
check("write kept edit", str(written.PatientName) == "WRITTEN^Stable")
check("write kept pixel data", written.PixelData == normal.PixelData)

# write failure: new path must not appear, existing file unchanged,
# BytesIO bytes/cursor unchanged
ds7 = dcmread(ct, defer_size=1024, stable_deferred=True)
new_path = os.path.join(tmpdir, "never.dcm")
existing_path = os.path.join(tmpdir, "existing.dcm")
with open(existing_path, "wb") as f:
    f.write(b"UNTOUCHED" * 100)
with open(existing_path, "rb") as f:
    existing_bytes = f.read()
buf = io.BytesIO(b"PADDING" * 50)
buf.seek(7)
buf_bytes_before = buf.getvalue()
buf_pos_before = buf.tell()
os.remove(ct)
for label, target in (("new path", new_path), ("existing path", existing_path),
                      ("BytesIO", buf)):
    try:
        dcmwrite(target, ds7)
        check(f"write to {label} raised", False)
    except DeferredSourceError:
        check(f"write to {label} raised DeferredSourceError", True)
check("new target path never created", not os.path.exists(new_path))
with open(existing_path, "rb") as f:
    check("existing target bytes unchanged", f.read() == existing_bytes)
check("BytesIO bytes unchanged", buf.getvalue() == buf_bytes_before)
check("BytesIO cursor unchanged", buf.tell() == buf_pos_before)
shutil.copyfile(CT, ct)

# -------------------------------------------------- stable_deferred=False path
plain = dcmread(ct, defer_size=1024)
check("flag false by default", plain._stable_deferred is False)
os.remove(ct)
# old behavior: OSError on missing file
try:
    plain[next(
        t for t, el in plain._dict.items()
        if isinstance(el, RawDataElement) and el.value is None
    )].value
    check("legacy mode still raises OSError", False)
except OSError:
    check("legacy mode still raises OSError", True)
shutil.copyfile(CT, ct)

print()
if failures:
    print(f"{len(failures)} FAILURES: {failures}")
    sys.exit(1)
print("ALL SMOKE TESTS PASSED")
