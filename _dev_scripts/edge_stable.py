"""Edge case tests for the stable_deferred feature."""
import os
import shutil
import sys
import tempfile

sys.path.insert(0, "/workspace/_dev_scripts")
sys.path.insert(0, "/workspace/src")

from pydicom import dcmread, dcmwrite
from pydicom.dataelem import RawDataElement
from pydicom.errors import DeferredSourceError
from pydicom.filebase import DicomBytesIO
from pydicom.filewriter import write_file_meta_info
from pydicom.dataset import FileDataset, FileMetaDataset
from pydicom.uid import ExplicitVRLittleEndian, ImplicitVRLittleEndian

CT = "/workspace/src/pydicom/data/test_files/CT_small.dcm"

failures = []


def check(name, cond):
    print(f"[{'OK ' if cond else 'FAIL'}] {name}")
    if not cond:
        failures.append(name)


tmpdir = tempfile.mkdtemp(prefix="stable_edge_")
ct = os.path.join(tmpdir, "CT_small.dcm")
shutil.copyfile(CT, ct)

# 1. keyword-only: passing stable_deferred positionally must be a TypeError
try:
    dcmread(ct, 1024, False, False, None, True)
    check("positional stable_deferred rejected", False)
except TypeError:
    check("positional stable_deferred rejected", True)

# 2. source file untouched by dcmread (stat identical)
before = os.stat(ct)
ds = dcmread(ct, defer_size=1024, stable_deferred=True)
after = os.stat(ct)
check(
    "source stat unchanged after dcmread",
    (before.st_size, before.st_mtime_ns) == (after.st_size, after.st_mtime_ns),
)

# 3. build an explicit-VR LE file with an undefined-length non-SQ element
def make_undefined_length_file(path):
    meta = FileMetaDataset()
    meta.MediaStorageSOPClassUID = "1.2.3.4"
    meta.MediaStorageSOPInstanceUID = "1.2.3.4.5"
    meta.TransferSyntaxUID = ExplicitVRLittleEndian
    fds = FileDataset(None, {}, file_meta=meta, preamble=b"\0" * 128)
    fds.is_little_endian = True
    fds.is_implicit_VR = False
    # (0009,1000) private OB, 2000 bytes so it defers
    payload = bytes((i * 7) & 0xFF for i in range(2000))
    elem = RawDataElement(
        0x00091000, "OB", 0xFFFFFFFF, payload, 0, False, True
    )
    fds[0x00091000] = elem
    from pydicom.dataelem import DataElement

    fds[0x00091001] = DataElement(0x00091001, "LO", "TRAILER ")
    dcmwrite(path, fds, enforce_file_format=True)


undef = os.path.join(tmpdir, "undef.dcm")
make_undefined_length_file(undef)
uds = dcmread(undef, defer_size=1024, stable_deferred=True)
raw = uds.get_item(0x00091000, keep_deferred=True)
check("undefined-length element deferred", isinstance(raw, RawDataElement))
check("undefined-length digest recorded", bool(raw.value_digest))
check("undefined-length value is None pre-access", raw.value is None)
expected_payload = bytes((i * 7) & 0xFF for i in range(2000))
check("undefined-length value resolves", uds[0x00091000].value == expected_payload)
check("trailing element still parses", uds[0x00091001].value == "TRAILER")

# failure + retry on the undefined length element
uds2 = dcmread(undef, defer_size=1024, stable_deferred=True)
os.remove(undef)
try:
    uds2[0x00091000].value
    check("undefined-length missing source raises", False)
except DeferredSourceError:
    check("undefined-length missing source raises DeferredSourceError", True)
make_undefined_length_file(undef)
check(
    "undefined-length retry after restore",
    uds2[0x00091000].value == expected_payload,
)

# 4. implicit VR fixture: digest mismatch on a content change
mr = "/workspace/src/pydicom/data/test_files/MR_small_implicit.dcm"
mrcopy = os.path.join(tmpdir, "MR_small_implicit.dcm")
shutil.copyfile(mr, mrcopy)
mrds = dcmread(mrcopy, defer_size=256, stable_deferred=True)
dtag = next(
    t for t, el in mrds._dict.items()
    if isinstance(el, RawDataElement) and el.value is None and el.length > 0
)
dref = dcmread(mrcopy)[dtag].value
st = os.stat(mrcopy)
with open(mrcopy, "rb") as f:
    blob = bytearray(f.read())
raw_el = mrds._dict[dtag]
blob[raw_el.value_tell] ^= 0x01
with open(mrcopy, "wb") as f:
    f.write(blob)
os.utime(mrcopy, ns=(st.st_atime_ns, st.st_mtime_ns))
try:
    mrds[dtag].value
    check("implicit VR content change raises", False)
except DeferredSourceError:
    check("implicit VR content change raises DeferredSourceError", True)
shutil.copyfile(mr, mrcopy)
check("implicit VR retry restores value", mrds[dtag].value == dref)

# 5. writing the stable ds to BytesIO and reading it back gives same values
ds2 = dcmread(ct, defer_size=1024, stable_deferred=True)
buf = DicomBytesIO()
dcmwrite(buf, ds2)
buf.seek(0)
roundtrip = dcmread(buf)
ref = dcmread(ct)
check(
    "BytesIO round trip preserves all values",
    all(roundtrip[t].value == ref[t].value for t in ref.keys()),
)

# 6. small defer_size that defers nothing: ds still marked and behaves normally
ds3 = dcmread(ct, defer_size=1, stable_deferred=True)
check("tiny defer_size still stable", ds3._stable_deferred is True)
eager_tag = next(
    t for t, el in ds3._dict.items()
    if not (isinstance(el, RawDataElement) and el.value is None)
)
eager_value = ds3[eager_tag].value
os.remove(ct)
# elements read eagerly need no source access
check(
    "eager elements work after source removal",
    ds3[eager_tag].value == eager_value,
)
shutil.copyfile(CT, ct)

# 7. sequence contents are never deferred (value is present in memory)
ds4 = dcmread(ct, defer_size=1024, stable_deferred=True)
for el in ds4.elements():
    if el.VR == "SQ":
        check(
            "sequence elements are not deferred",
            not (isinstance(el, RawDataElement) and el.value is None),
        )

print()
if failures:
    print(f"{len(failures)} FAILURES: {failures}")
    sys.exit(1)
print("ALL EDGE TESTS PASSED")
