"""Regression checks (unittest, no pytest needed) for existing dcmread/dcmwrite
behaviour after adding the stable_deferred feature."""
import gzip
import io
import os
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, "/workspace/_dev_scripts")
sys.path.insert(0, "/workspace/src")

import pydicom
from pydicom import dcmread, dcmwrite
from pydicom.data import get_testdata_file
from pydicom.dataelem import RawDataElement
from pydicom.filebase import DicomBytesIO
from pydicom.filereader import (
    data_element_generator,
    read_dataset,
    read_file_meta_info,
)
from pydicom.errors import InvalidDicomError

CT = get_testdata_file("CT_small.dcm")
MR_IMPL = get_testdata_file("MR_small_implicit.dcm")
GZ = get_testdata_file("zipMR.gz")
IMAGE_DFL = get_testdata_file("image_dfl.dcm")
JPEG = get_testdata_file("JPEG-lossy.dcm")


class RegressionTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="reg_")
        self.ct = os.path.join(self.tmp, "CT_small.dcm")
        shutil.copyfile(CT, self.ct)

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_plain_read_unchanged(self):
        ds = dcmread(self.ct)
        self.assertFalse(ds._stable_deferred)
        self.assertEqual(ds.PatientName, dcmread(CT).PatientName)

    def test_legacy_deferred(self):
        ds = dcmread(self.ct, defer_size=2000)
        ds_norm = dcmread(self.ct)
        for elem in ds_norm:
            self.assertEqual(ds[elem.tag].value, elem.value)

    def test_legacy_deferred_warns_on_mtime_change(self):
        import warnings

        ds = dcmread(self.ct, defer_size="2 kB")
        with open(self.ct, "r+") as f:
            f.write("\0")
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            ds.PixelData
        self.assertTrue(
            any("modification time has changed" in str(w.message) for w in caught)
        )

    def test_legacy_deferred_missing_file_is_oserror(self):
        ds = dcmread(self.ct, defer_size=2000)
        os.remove(self.ct)
        with self.assertRaises(OSError):
            ds.PixelData

    def test_legacy_filelike_deferred(self):
        with open(CT, "rb") as f:
            ds = dcmread(f, defer_size=1024)
            self.assertEqual(32768, len(ds.PixelData))

    def test_legacy_buffer_deferred(self):
        with open(CT, "rb") as fp:
            buf = io.BytesIO(fp.read())
        ds = dcmread(buf, defer_size=1024)
        self.assertEqual(32768, len(ds.PixelData))

    def test_legacy_named_buffer(self):
        ds = dcmread(IMAGE_DFL, defer_size=1024)
        self.assertEqual(262144, len(ds.PixelData))

    def test_zipped_deferred(self):
        with gzip.open(GZ) as fobj:
            ds = dcmread(fobj, defer_size=1)
        _ = ds.InstanceNumber

    def test_legacy_compressed_still_reads(self):
        ds = dcmread(JPEG)
        self.assertEqual("1.2.840.10008.1.2.4.51", str(ds.file_meta.TransferSyntaxUID))

    def test_implicit_fixture(self):
        ds = dcmread(MR_IMPL)
        self.assertEqual(8192, len(ds.PixelData))

    def test_implicit_legacy_deferred(self):
        mr = os.path.join(self.tmp, "mr.dcm")
        shutil.copyfile(MR_IMPL, mr)
        ds = dcmread(mr, defer_size=512)
        ref = dcmread(MR_IMPL)
        self.assertEqual(ds.PixelData, ref.PixelData)

    def test_write_roundtrip_legacy_defer(self):
        ds = dcmread(self.ct, defer_size=1024)
        out = os.path.join(self.tmp, "out.dcm")
        dcmwrite(out, ds)
        rt = dcmread(out)
        self.assertEqual(rt.PixelData, dcmread(CT).PixelData)

    def test_write_to_bytesio(self):
        ds = dcmread(self.ct)
        buf = DicomBytesIO()
        dcmwrite(buf, ds)
        buf.seek(0)
        rt = dcmread(buf)
        self.assertEqual(rt.PatientName, ds.PatientName)

    def test_overwrite_false(self):
        out = os.path.join(self.tmp, "x.dcm")
        with open(out, "wb") as f:
            f.write(b"x")
        with self.assertRaises(FileExistsError):
            dcmwrite(out, dcmread(self.ct), overwrite=False)

    def test_invalid_path_typeerror(self):
        with self.assertRaises(TypeError):
            dcmread(None)

    def test_missing_header_invalid(self):
        with open(self.ct, "rb") as f:
            data = f.read()[132:]
        raw = os.path.join(self.tmp, "noheader.dcm")
        with open(raw, "wb") as f:
            f.write(data)
        with self.assertRaises(InvalidDicomError):
            dcmread(raw)

    def test_get_item_keep_deferred_legacy(self):
        ds = dcmread(self.ct, defer_size=1024)
        t = next(
            t for t, el in ds._dict.items()
            if isinstance(el, RawDataElement) and el.value is None
        )
        self.assertIsNone(ds.get_item(t, keep_deferred=True).value)
        self.assertIsNotNone(ds[t].value)

    def test_raw_data_element_default_digest(self):
        # existing positional construction must keep working
        raw = RawDataElement(0x100010, "PN", 0, b"x", 100, True, True)
        self.assertIsNone(raw.value_digest)
        raw2 = RawDataElement(
            0x100010, "PN", 0, None, 100, True, True, True, False, "digest"
        )
        self.assertEqual("digest", raw2.value_digest)

    def test_read_file_meta_info(self):
        meta = read_file_meta_info(self.ct)
        self.assertIn("TransferSyntaxUID", meta)

    def test_data_element_generator_signature(self):
        with open(self.ct, "rb") as fp:
            gen = data_element_generator(fp, True, True)
            self.assertTrue(hasattr(next(gen), "tag"))

    def test_dataset_edits_preserved_on_write_stable(self):
        from pydicom.errors import DeferredSourceError

        ds = dcmread(self.ct, defer_size=1024, stable_deferred=True)
        ds.PatientName = "CHANGED^A"
        out = os.path.join(self.tmp, "stable_out.dcm")
        dcmwrite(out, ds)
        self.assertEqual(str(dcmread(out).PatientName), "CHANGED^A")
        # ds keeps working after the write
        self.assertEqual(str(ds.PatientName), "CHANGED^A")
        # and the DeferredSourceError exists in pydicom.errors
        self.assertTrue(hasattr(pydicom.errors, "DeferredSourceError"))

    def test_pathlib_stable(self):
        ds = dcmread(Path(self.ct), defer_size=1024, stable_deferred=True)
        self.assertTrue(ds._stable_deferred)
        self.assertEqual(ds.PixelData, dcmread(CT).PixelData)

    def test_stable_retry_keeps_dataset_usable(self):
        from pydicom.errors import DeferredSourceError

        ds = dcmread(self.ct, defer_size=1024, stable_deferred=True)
        tags = [
            t for t, el in ds._dict.items()
            if isinstance(el, RawDataElement) and el.value is None and el.length > 0
        ]
        t = tags[0]
        expected = dcmread(CT)[t].value
        os.remove(self.ct)
        with self.assertRaises(DeferredSourceError):
            ds[t].value
        # header element still accessible
        self.assertIsNotNone(ds.get_item(0x00080005, keep_deferred=False))
        shutil.copyfile(CT, self.ct)
        self.assertEqual(ds[t].value, expected)


if __name__ == "__main__":
    unittest.main(verbosity=2)
