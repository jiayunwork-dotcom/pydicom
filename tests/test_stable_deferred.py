# Copyright 2008-2024 pydicom authors. See LICENSE file for details.
"""Tests for the stable_deferred keyword argument of dcmread."""

import io
import os
import shutil
from pathlib import Path

import pytest

import pydicom
from pydicom import dcmread, dcmwrite
from pydicom.data import get_testdata_file
from pydicom.dataelem import DataElement, RawDataElement
from pydicom.dataset import FileDataset, FileMetaDataset
from pydicom.errors import DeferredSourceError
from pydicom.filebase import DicomBytesIO
from pydicom.uid import ExplicitVRLittleEndian

ct_name = get_testdata_file("CT_small.dcm")
mr_implicit_name = get_testdata_file("MR_small_implicit.dcm")
jpeg_lossy_name = get_testdata_file("JPEG-lossy.dcm")
big_endian_name = get_testdata_file("ExplVR_BigEnd.dcm")
deflate_name = get_testdata_file("image_dfl.dcm")


@pytest.fixture
def ct_file(tmp_path):
    path = tmp_path / "CT_small.dcm"
    shutil.copyfile(ct_name, path)
    return str(path)


@pytest.fixture
def mr_implicit_file(tmp_path):
    path = tmp_path / "MR_small_implicit.dcm"
    shutil.copyfile(mr_implicit_name, path)
    return str(path)


def _deferred_tags(ds):
    return [
        tag
        for tag, elem in ds._dict.items()
        if isinstance(elem, RawDataElement)
        and elem.value is None
        and elem.length > 0
    ]


class TestStableDeferredValidation:
    """The stable_deferred switch and its pre-conditions."""

    def test_switch_must_be_bool(self, ct_file):
        msg = "'stable_deferred' must be a bool"
        with pytest.raises(ValueError, match=msg):
            dcmread(ct_file, defer_size=1, stable_deferred=1)
        with pytest.raises(ValueError, match=msg):
            dcmread(ct_file, defer_size=1, stable_deferred="true")

    def test_switch_is_keyword_only(self, ct_file):
        with pytest.raises(TypeError):
            dcmread(ct_file, 1024, False, False, None, True)

    def test_default_is_off(self, ct_file):
        ds = dcmread(ct_file, defer_size=1024)
        assert ds._stable_deferred is False

    @pytest.mark.parametrize("bad", [None, 0, -1, 1.5, "1 KB", True, False])
    def test_defer_size_must_be_positive_int(self, ct_file, bad):
        with pytest.raises(ValueError, match="positive int"):
            dcmread(ct_file, defer_size=bad, stable_deferred=True)

    @pytest.mark.parametrize("bad", ["", b""])
    def test_path_must_be_non_empty_string(self, ct_file, bad):
        with pytest.raises(ValueError, match="non-empty file path"):
            dcmread(bad, defer_size=1, stable_deferred=True)

    def test_filelike_rejected(self, ct_file):
        with open(ct_file, "rb") as f:
            with pytest.raises(ValueError, match="non-empty file path"):
                dcmread(f, defer_size=1, stable_deferred=True)

    def test_buffer_rejected(self, ct_file):
        with open(ct_file, "rb") as f:
            buf = io.BytesIO(f.read())
        with pytest.raises(ValueError, match="non-empty file path"):
            dcmread(buf, defer_size=1, stable_deferred=True)

    def test_pathlike_accepted(self, ct_file):
        ds = dcmread(Path(ct_file), defer_size=1024, stable_deferred=True)
        assert ds._stable_deferred is True

    def test_other_read_arguments_must_be_default(self, ct_file):
        with pytest.raises(ValueError, match="stop_before_pixels"):
            dcmread(
                ct_file,
                defer_size=1,
                stop_before_pixels=True,
                stable_deferred=True,
            )
        with pytest.raises(ValueError, match="force"):
            dcmread(ct_file, defer_size=1, force=True, stable_deferred=True)
        with pytest.raises(ValueError, match="specific_tags"):
            dcmread(
                ct_file,
                defer_size=1,
                specific_tags=["PatientName"],
                stable_deferred=True,
            )

    @pytest.mark.parametrize(
        "fixture_name",
        [jpeg_lossy_name, big_endian_name, deflate_name],
    )
    def test_transfer_syntax_restriction(self, fixture_name):
        with pytest.raises(ValueError, match="transfer syntax"):
            dcmread(fixture_name, defer_size=1, stable_deferred=True)

    def test_validation_runs_before_reading(self, ct_file):
        stat_before = os.stat(ct_file)
        with pytest.raises(ValueError):
            dcmread(ct_file, defer_size=0, stable_deferred=True)
        stat_after = os.stat(ct_file)
        assert stat_before.st_size == stat_after.st_size
        assert stat_before.st_mtime_ns == stat_after.st_mtime_ns


class TestStableDeferredRead:
    """Behaviour of datasets returned with stable_deferred=True."""

    def test_deferred_elements_carry_digest_only(self, ct_file):
        ds = dcmread(ct_file, defer_size=1024, stable_deferred=True)
        tags = _deferred_tags(ds)
        assert tags
        for tag in tags:
            elem = ds._dict[tag]
            assert elem.value is None
            assert isinstance(elem.value_digest, str)
            assert len(elem.value_digest) == 64
            # keep_deferred must not trigger the source read
            assert ds.get_item(tag, keep_deferred=True).value is None

    def test_no_deferred_value_bodies_in_memory(self, ct_file):
        ds = dcmread(ct_file, defer_size=1024, stable_deferred=True)
        for elem in ds._dict.values():
            if isinstance(elem, RawDataElement) and elem.length > 1024:
                assert elem.value is None

    def test_values_match_normal_read(self, ct_file):
        ds = dcmread(ct_file, defer_size=1024, stable_deferred=True)
        ref = dcmread(ct_file)
        for elem in ref:
            assert ds[elem.tag].value == elem.value

    def test_element_converted_after_first_access(self, ct_file):
        ds = dcmread(ct_file, defer_size=1024, stable_deferred=True)
        tag = _deferred_tags(ds)[0]
        ds[tag].value
        assert not isinstance(ds._dict[tag], RawDataElement)

    def test_implicit_vr_fixture(self, mr_implicit_file):
        ds = dcmread(
            mr_implicit_file, defer_size=512, stable_deferred=True
        )
        assert ds.PixelData == dcmread(mr_implicit_file).PixelData

    def test_source_file_unchanged_during_dcmread(self, ct_file):
        stat_before = os.stat(ct_file)
        dcmread(ct_file, defer_size=1024, stable_deferred=True)
        stat_after = os.stat(ct_file)
        assert stat_before.st_size == stat_after.st_size
        assert stat_before.st_mtime_ns == stat_after.st_mtime_ns

    def test_missing_source_raises_and_stays_deferred(self, ct_file):
        ds = dcmread(ct_file, defer_size=1024, stable_deferred=True)
        tag = _deferred_tags(ds)[0]
        os.remove(ct_file)
        with pytest.raises(DeferredSourceError):
            ds[tag].value
        # the element must remain deferred, so a restore allows a retry
        assert isinstance(ds._dict[tag], RawDataElement)
        assert ds._dict[tag].value is None
        shutil.copyfile(ct_name, ct_file)
        assert ds[tag].value == dcmread(ct_name)[tag].value

    def test_replaced_source_raises(self, ct_file, mr_implicit_file):
        ds = dcmread(ct_file, defer_size=1024, stable_deferred=True)
        tag = _deferred_tags(ds)[0]
        shutil.copyfile(mr_implicit_file, ct_file)
        with pytest.raises(DeferredSourceError):
            ds[tag].value

    def test_same_length_and_mtime_rewrite_raises(self, ct_file):
        ds = dcmread(ct_file, defer_size=1024, stable_deferred=True)
        tag = _deferred_tags(ds)[0]
        raw = ds._dict[tag]
        stat = os.stat(ct_file)
        with open(ct_file, "rb") as f:
            data = bytearray(f.read())
        # flip a byte inside the deferred value
        data[raw.value_tell] ^= 0xFF
        with open(ct_file, "wb") as f:
            f.write(data)
        os.utime(ct_file, ns=(stat.st_atime_ns, stat.st_mtime_ns))
        new_stat = os.stat(ct_file)
        assert new_stat.st_size == stat.st_size
        assert new_stat.st_mtime_ns == stat.st_mtime_ns
        with pytest.raises(DeferredSourceError):
            ds[tag].value
        # restoring the exact bytes makes the same ds work again
        shutil.copyfile(ct_name, ct_file)
        assert ds[tag].value == dcmread(ct_name)[tag].value

    def test_unchanged_source_always_works(self, ct_file):
        ds = dcmread(ct_file, defer_size=1024, stable_deferred=True)
        for tag in _deferred_tags(ds):
            assert ds[tag].value == dcmread(ct_name)[tag].value

    def test_retrieved_and_assigned_values_keep_working(self, ct_file):
        ds = dcmread(ct_file, defer_size=1024, stable_deferred=True)
        kept_tag = _deferred_tags(ds)[0]
        kept_value = ds[kept_tag].value
        ds.PatientName = "ASSIGNED^Test"
        deleted_tag = next(iter(ds._dict))
        del ds[deleted_tag]
        os.remove(ct_file)
        assert ds[kept_tag].value == kept_value
        assert str(ds.PatientName) == "ASSIGNED^Test"
        assert deleted_tag not in ds._dict

    def test_pixel_data_access(self, ct_file, mr_implicit_file):
        for path in (ct_file, mr_implicit_file):
            ref = dcmread(path)
            ds = dcmread(path, defer_size=512, stable_deferred=True)
            assert ds.PixelData == ref.PixelData

    @pytest.mark.skipif(
        not pydicom.config.have_numpy, reason="NumPy is not installed"
    )
    def test_pixel_array_access(self, ct_file):
        ds = dcmread(ct_file, defer_size=1024, stable_deferred=True)
        ref = dcmread(ct_file)
        assert (ds.pixel_array == ref.pixel_array).all()

    def test_undefined_length_element(self, tmp_path):
        # A non-SQ element with undefined length can be deferred as well
        path = tmp_path / "undef.dcm"
        meta = FileMetaDataset()
        meta.MediaStorageSOPClassUID = "1.2.3.4"
        meta.MediaStorageSOPInstanceUID = "1.2.3.4.5"
        meta.TransferSyntaxUID = ExplicitVRLittleEndian
        fds = FileDataset(
            None, {}, file_meta=meta, preamble=b"\0" * 128
        )
        fds.is_little_endian = True
        fds.is_implicit_VR = False
        payload = bytes((i * 7) & 0xFF for i in range(2000))
        fds[0x00091000] = RawDataElement(
            0x00091000, "OB", 0xFFFFFFFF, payload, 0, False, True
        )
        fds[0x00091001] = DataElement(0x00091001, "LO", "TRAILER ")
        dcmwrite(str(path), fds, enforce_file_format=True)

        ds = dcmread(str(path), defer_size=1024, stable_deferred=True)
        raw = ds.get_item(0x00091000, keep_deferred=True)
        assert isinstance(raw, RawDataElement)
        assert raw.value is None
        assert raw.value_digest is not None
        assert ds[0x00091000].value == payload
        # the defined-length element after the delimiter still parses
        assert ds.get_item(0x00091001).value == b"TRAILER "


class TestStableDeferredWrite:
    """dcmwrite of datasets with stable deferred values."""

    def test_write_resolves_values_and_keeps_edits(self, ct_file, tmp_path):
        ds = dcmread(ct_file, defer_size=1024, stable_deferred=True)
        ds.PatientName = "WRITTEN^Stable"
        out = tmp_path / "out.dcm"
        dcmwrite(str(out), ds)
        written = dcmread(str(out))
        assert str(written.PatientName) == "WRITTEN^Stable"
        assert written.PixelData == dcmread(ct_name).PixelData

    def test_failure_leaves_new_path_absent(self, ct_file, tmp_path):
        ds = dcmread(ct_file, defer_size=1024, stable_deferred=True)
        out = tmp_path / "never.dcm"
        os.remove(ct_file)
        with pytest.raises(DeferredSourceError):
            dcmwrite(str(out), ds)
        assert not out.exists()

    def test_failure_leaves_existing_file_untouched(
        self, ct_file, tmp_path
    ):
        ds = dcmread(ct_file, defer_size=1024, stable_deferred=True)
        out = tmp_path / "existing.dcm"
        original = b"UNTOUCHED" * 100
        out.write_bytes(original)
        os.remove(ct_file)
        with pytest.raises(DeferredSourceError):
            dcmwrite(str(out), ds)
        assert out.read_bytes() == original

    def test_failure_leaves_bytesio_untouched(self, ct_file):
        ds = dcmread(ct_file, defer_size=1024, stable_deferred=True)
        buf = io.BytesIO(b"PADDING" * 50)
        buf.seek(7)
        bytes_before = buf.getvalue()
        pos_before = buf.tell()
        os.remove(ct_file)
        with pytest.raises(DeferredSourceError):
            dcmwrite(buf, ds)
        assert buf.getvalue() == bytes_before
        assert buf.tell() == pos_before

    def test_successful_write_to_bytesio(self, ct_file):
        ds = dcmread(ct_file, defer_size=1024, stable_deferred=True)
        buf = DicomBytesIO()
        dcmwrite(buf, ds)
        buf.seek(0)
        roundtrip = dcmread(buf)
        ref = dcmread(ct_file)
        for tag in ref.keys():
            assert roundtrip[tag].value == ref[tag].value


class TestLegacyDeferredBehaviour:
    """With stable_deferred left at its default nothing changes."""

    def test_missing_file_still_raises_oserror(self, ct_file):
        ds = dcmread(ct_file, defer_size=1024)
        tag = _deferred_tags(ds)[0]
        os.remove(ct_file)
        with pytest.raises(OSError):
            ds[tag].value

    def test_legacy_values_identical(self, ct_file):
        ds = dcmread(ct_file, defer_size=2000)
        ref = dcmread(ct_file)
        for elem in ref:
            assert ds[elem.tag].value == elem.value

    def test_raw_data_element_digest_defaults_none(self, ct_file):
        ds = dcmread(ct_file, defer_size=1024)
        for elem in ds._dict.values():
            if isinstance(elem, RawDataElement):
                assert elem.value_digest is None
