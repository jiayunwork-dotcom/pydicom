# Copyright 2026 pydicom authors. See LICENSE file for details.
"""Tests for :meth:`pydicom.dataset.FileDataset.redact_pixels` and the
:mod:`pydicom.redaction` module."""

import copy
import io
import threading

import pytest

import pydicom
from pydicom.data import get_testdata_file
from pydicom.dataset import FileDataset
from pydicom.filereader import dcmread
from pydicom.filewriter import dcmwrite
from pydicom.pixels.utils import pack_bits
from pydicom.uid import (
    ExplicitVRBigEndian,
    ExplicitVRLittleEndian,
    ImplicitVRLittleEndian,
    JPEGBaseline8Bit,
    RLELossless,
)

try:
    import numpy as np

    HAVE_NP = True
except ImportError:
    HAVE_NP = False


OVERLAY_PATH = get_testdata_file("examples_overlay.dcm")
RTDOSE_PATH = get_testdata_file("rtdose.dcm")
RTDOSE_1FRAME_PATH = get_testdata_file("rtdose_1frame.dcm")

OVERLAY_GROUP = 0x6000


def _make_dataset(
    rows=4,
    columns=5,
    frames=1,
    bits_allocated=8,
    transfer_syntax=ImplicitVRLittleEndian,
    pixel_array=None,
):
    """Return an in-memory native integer FileDataset."""
    ds = FileDataset(
        "mem",
        pydicom.Dataset(),
        file_meta=pydicom.FileMetaDataset(),
        is_implicit_VR=True,
        is_little_endian=True,
    )
    preamble = b"\x00" * 128
    ds.preamble = preamble
    ds.file_meta.MediaStorageSOPClassUID = "1.2.840.10008.5.1.4.1.1.7"
    ds.file_meta.MediaStorageSOPInstanceUID = "1.2.3.4"
    ds.file_meta.TransferSyntaxUID = transfer_syntax
    ds.Rows = rows
    ds.Columns = columns
    ds.SamplesPerPixel = 1
    ds.PhotometricInterpretation = "MONOCHROME2"
    ds.BitsAllocated = bits_allocated
    ds.BitsStored = bits_allocated
    ds.HighBit = bits_allocated - 1
    ds.PixelRepresentation = 0
    if frames > 1:
        ds.NumberOfFrames = frames

    if pixel_array is None:
        rng = np.random.default_rng(42)
        dtype = {8: np.uint8, 16: np.uint16, 32: np.uint32}[bits_allocated]
        pixel_array = rng.integers(
            1, np.iinfo(dtype).max, size=(frames, rows, columns), dtype=dtype
        )

    ds.PixelData = pixel_array.tobytes()
    return ds, pixel_array


def _add_overlay(ds, overlay_array, group=OVERLAY_GROUP, origin=(1, 1),
                 frame_origin=None, pad=True):
    """Add a packed overlay group to `ds`."""
    rows, columns = overlay_array.shape[-2:]
    frames = overlay_array.shape[0] if overlay_array.ndim == 3 else 1
    ds.add_new((group, 0x0010), "US", rows)
    ds.add_new((group, 0x0011), "US", columns)
    if frames > 1:
        ds.add_new((group, 0x0015), "IS", str(frames))
    if frame_origin is not None:
        ds.add_new((group, 0x0020), "US", frame_origin)
    ds.add_new((group, 0x0050), "SS", list(origin))
    ds.add_new((group, 0x0100), "US", 1)
    ds.add_new((group, 0x0102), "US", 0)
    ds.add_new(
        (group, 0x3000), "OW", pack_bits(overlay_array.ravel(), pad=pad)
    )


@pytest.mark.skipif(not HAVE_NP, reason="Numpy is available")
class TestRedactPixelsFixtures:
    """Tests against the shipped example fixtures."""

    def test_examples_overlay_fixture(self):
        ds = dcmread(OVERLAY_PATH)
        pixels_before = ds.pixel_array.copy()
        overlay_before = ds.overlay_array(OVERLAY_GROUP).copy()
        region = (0, 10, 20, 50, 60)

        assert ds.redact_pixels([region]) is None

        pixels_after = ds.pixel_array
        overlay_after = ds.overlay_array(OVERLAY_GROUP)
        assert (pixels_after[10:50, 20:60] == 0).all()
        assert (overlay_after[10:50, 20:60] == 0).all()
        # Everything outside the region is byte-identical
        assert np.array_equal(
            np.delete(pixels_before, np.s_[20:60], axis=1),
            np.delete(pixels_after, np.s_[20:60], axis=1),
        )
        assert np.array_equal(
            np.delete(overlay_before, np.s_[20:60], axis=1),
            np.delete(overlay_after, np.s_[20:60], axis=1),
        )
        # Only PixelData and OverlayData changed
        assert len(ds.PixelData) == len(pixels_before.tobytes())

    def test_rtdose_fixture_multiframe_32bit(self):
        ds = dcmread(RTDOSE_PATH)
        before = ds.pixel_array.copy()
        assert ds.BitsAllocated == 32
        assert ds.NumberOfFrames == 15

        ds.redact_pixels([(3, 2, 1, 8, 9), (0, 0, 0, 1, 1)])

        after = ds.pixel_array
        assert (after[3, 2:8, 1:9] == 0).all()
        assert after[0, 0, 0] == 0
        mask = np.ones(after.shape, dtype=bool)
        mask[3, 2:8, 1:9] = False
        mask[0, 0, 0] = False
        assert np.array_equal(before[mask], after[mask])

    def test_rtdose_1frame_implicit(self):
        ds = dcmread(RTDOSE_1FRAME_PATH)
        before = ds.pixel_array.copy()
        ds.redact_pixels([(0, 0, 0, 10, 10)])
        assert (ds.pixel_array == 0).all()
        # Whole-frame redaction leaves nothing of the original values
        assert not np.array_equal(before, ds.pixel_array)

    def test_explicit_and_implicit_transfer_syntaxes(self):
        for tsyntax in (ImplicitVRLittleEndian, ExplicitVRLittleEndian):
            ds, arr = _make_dataset(transfer_syntax=tsyntax)
            ds.redact_pixels([(0, 1, 1, 3, 4)])
            assert (ds.pixel_array[1:3, 1:4] == 0).all()
            assert ds.file_meta.TransferSyntaxUID == tsyntax

    def test_write_roundtrip_shows_redaction(self):
        ds = dcmread(OVERLAY_PATH)
        ds.redact_pixels([(0, 10, 20, 50, 60)])
        buffer = io.BytesIO()
        dcmwrite(buffer, ds, enforce_file_format=True)
        buffer.seek(0)
        reread = dcmread(buffer)
        assert (reread.pixel_array[10:50, 20:60] == 0).all()
        assert (
            reread.overlay_array(OVERLAY_GROUP)[10:50, 20:60] == 0
        ).all()

    def test_repeat_redaction_is_idempotent(self):
        ds = dcmread(OVERLAY_PATH)
        region = (0, 10, 20, 50, 60)
        ds.redact_pixels([region])
        first = ds.PixelData
        first_overlay = ds[OVERLAY_GROUP, 0x3000].value
        ds.redact_pixels([region])
        assert ds.PixelData == first
        assert ds[OVERLAY_GROUP, 0x3000].value == first_overlay


@pytest.mark.skipif(not HAVE_NP, reason="Numpy is available")
class TestRegionValidation:
    def test_regions_must_be_nonempty_list(self):
        ds, _ = _make_dataset()
        with pytest.raises(ValueError):
            ds.redact_pixels([])

    @pytest.mark.parametrize(
        "region",
        [
            (0, 0, 0, 1),            # too few values
            (0, 0, 0, 1, 1, 2),      # too many values
            (True, 0, 0, 1, 1),      # boolean frame
            (0, False, 0, 1, 1),     # boolean top
            (0, 0, True, 1, 1),      # boolean left
            (0, 0, 0, True, 1),      # boolean bottom
            (0, 0, 0, 1, False),     # boolean right
            (0.5, 0, 0, 1, 1),       # float
            ("0", 0, 0, 1, 1),       # string
            (-1, 0, 0, 1, 1),        # negative frame
            (0, -1, 0, 1, 1),        # negative top
        ],
    )
    def test_invalid_region_values(self, region):
        ds, _ = _make_dataset()
        with pytest.raises(ValueError):
            ds.redact_pixels([region])

    def test_rectangle_must_be_nonempty(self):
        ds, _ = _make_dataset()
        with pytest.raises(ValueError, match="non-empty"):
            ds.redact_pixels([(0, 2, 2, 2, 4)])  # top == bottom
        with pytest.raises(ValueError, match="non-empty"):
            ds.redact_pixels([(0, 2, 2, 4, 2)])  # left == right

    def test_rectangle_must_be_within_frame(self):
        ds, _ = _make_dataset(rows=4, columns=5)
        with pytest.raises(ValueError):
            ds.redact_pixels([(0, 0, 0, 5, 1)])   # bottom beyond rows
        with pytest.raises(ValueError):
            ds.redact_pixels([(0, 0, 0, 1, 6)])   # right beyond columns
        with pytest.raises(ValueError):
            ds.redact_pixels([(1, 0, 0, 1, 1)])   # frame out of range

    def test_regions_not_a_list(self):
        ds, _ = _make_dataset()
        with pytest.raises(ValueError):
            ds.redact_pixels((0, 0, 0, 1, 1))

    @pytest.mark.parametrize(
        "dtype",
        (
            np.int8,
            np.int16,
            np.int32,
            np.int64,
            np.uint8,
            np.uint16,
            np.uint32,
            np.uint64,
        ),
    )
    def test_numpy_integer_scalars_accepted(self, dtype):
        ds, _ = _make_dataset(rows=10, columns=10)
        ds.redact_pixels(
            [(dtype(0), dtype(0), dtype(0), dtype(2), dtype(2))]
        )
        assert (ds.pixel_array[0:2, 0:2] == 0).all()

    @pytest.mark.parametrize("position", range(5))
    def test_numpy_boolean_scalars_rejected(self, position):
        ds, _ = _make_dataset()
        region = [0, 0, 0, 1, 1]
        region[position] = np.bool_(True)
        with pytest.raises(ValueError):
            ds.redact_pixels([tuple(region)])

    def test_single_pixel_region_at_corner(self):
        ds, arr = _make_dataset(rows=4, columns=5)
        ds.redact_pixels([(0, 3, 4, 4, 5)])  # bottom-right pixel
        after = ds.pixel_array
        assert after[3, 4] == 0
        assert after[3, 3] == arr[0, 3, 3]
        assert after[2, 4] == arr[0, 2, 4]


@pytest.mark.skipif(not HAVE_NP, reason="Numpy is available")
class TestPixelFormatValidation:
    @pytest.mark.parametrize("bits", (1, 12, 64))
    def test_unsupported_bits_allocated(self, bits):
        ds, _ = _make_dataset()
        ds.BitsAllocated = bits
        with pytest.raises(ValueError):
            ds.redact_pixels([(0, 0, 0, 1, 1)])

    @pytest.mark.parametrize("bits", (8, 16, 32))
    def test_supported_bits_allocated(self, bits):
        ds, arr = _make_dataset(bits_allocated=bits)
        ds.redact_pixels([(0, 0, 0, 2, 2)])
        assert (ds.pixel_array[0:2, 0:2] == 0).all()

    def test_multisample_unsupported(self):
        ds, _ = _make_dataset()
        ds.SamplesPerPixel = 3
        with pytest.raises(ValueError):
            ds.redact_pixels([(0, 0, 0, 1, 1)])

    def test_compressed_transfer_syntax_unsupported(self):
        ds, _ = _make_dataset()
        ds.file_meta.TransferSyntaxUID = JPEGBaseline8Bit
        with pytest.raises(ValueError):
            ds.redact_pixels([(0, 0, 0, 1, 1)])

    def test_rle_transfer_syntax_unsupported(self):
        ds, _ = _make_dataset()
        ds.file_meta.TransferSyntaxUID = RLELossless
        with pytest.raises(ValueError):
            ds.redact_pixels([(0, 0, 0, 1, 1)])

    def test_big_endian_transfer_syntax_unsupported(self):
        ds, _ = _make_dataset()
        ds.file_meta.TransferSyntaxUID = ExplicitVRBigEndian
        with pytest.raises(ValueError):
            ds.redact_pixels([(0, 0, 0, 1, 1)])

    def test_pixel_data_length_mismatch(self):
        ds, _ = _make_dataset(bits_allocated=16)
        ds.PixelData = ds.PixelData + b"\x00\x00"
        with pytest.raises(ValueError, match="PixelData length"):
            ds.redact_pixels([(0, 0, 0, 1, 1)])

    def test_missing_pixel_data(self):
        ds, _ = _make_dataset()
        del ds.PixelData
        with pytest.raises(ValueError):
            ds.redact_pixels([(0, 0, 0, 1, 1)])

    def test_missing_required_elements(self):
        ds, _ = _make_dataset()
        del ds.Rows
        with pytest.raises(ValueError):
            ds.redact_pixels([(0, 0, 0, 1, 1)])

    def test_invalid_number_of_frames(self):
        ds, _ = _make_dataset(frames=2)
        ds.NumberOfFrames = 0
        with pytest.raises(ValueError):
            ds.redact_pixels([(0, 0, 0, 1, 1)])

    def test_bytes_outside_region_preserved_16bit(self):
        ds, arr = _make_dataset(bits_allocated=16)
        before = ds.PixelData
        ds.redact_pixels([(0, 0, 0, 1, 2)])
        after = ds.PixelData
        # First 4 bytes are zeroed, the rest identical
        assert after[:4] == b"\x00\x00\x00\x00"
        assert after[4:] == before[4:]


@pytest.mark.skipif(not HAVE_NP, reason="Numpy is available")
class TestOverlays:
    def test_overlay_bit_cleared_at_set_position(self):
        ds = dcmread(OVERLAY_PATH)
        overlay = ds.overlay_array(OVERLAY_GROUP)
        ys, xs = np.nonzero(overlay)
        row, column = int(ys[0]), int(xs[0])
        ds.redact_pixels([(0, row, column, row + 1, column + 1)])
        result = ds.overlay_array(OVERLAY_GROUP)
        assert result[row, column] == 0
        assert result.sum() == overlay.sum() - 1

    def test_overlay_origin_shifts_mapping(self):
        ds = dcmread(OVERLAY_PATH)
        overlay = ds.overlay_array(OVERLAY_GROUP)
        ys, xs = np.nonzero(overlay)
        row, column = int(ys[0]), int(xs[0])
        # OverlayOrigin (5, 10): overlay (row, column) -> image
        #   (row + 4, column + 9)
        ds[OVERLAY_GROUP, 0x0050].value = [5, 10]
        image_row = row + 4
        image_column = column + 9
        ds.redact_pixels(
            [(0, image_row, image_column, image_row + 1, image_column + 1)]
        )
        result = ds.overlay_array(OVERLAY_GROUP)
        assert result[row, column] == 0
        assert result.sum() == overlay.sum() - 1

    def test_overlay_extending_beyond_image(self):
        ds = dcmread(OVERLAY_PATH)
        overlay = ds.overlay_array(OVERLAY_GROUP).copy()
        # Origin places most of the overlay outside the 300x484 image
        ds[OVERLAY_GROUP, 0x0050].value = [100, 200]
        ds.redact_pixels([(0, 299, 483, 300, 484)])
        result = ds.overlay_array(OVERLAY_GROUP)
        # Image (299, 483) maps to overlay (200, 284)
        assert result[200, 284] == 0
        # Bits beyond the image are untouched
        assert np.array_equal(result[250:, :], overlay[250:, :])

    def test_disjoint_region_leaves_overlay_unchanged(self):
        ds = dcmread(OVERLAY_PATH)
        ds[OVERLAY_GROUP, 0x0050].value = [5, 10]
        before = ds[OVERLAY_GROUP, 0x3000].value
        ds.redact_pixels([(0, 0, 0, 4, 9)])
        assert ds[OVERLAY_GROUP, 0x3000].value == before

    def test_multiframe_overlay_and_image_frame_origin(self):
        ds, _ = _make_dataset(rows=10, columns=10, frames=5, bits_allocated=32)
        overlay = np.zeros((3, 10, 10), dtype=np.uint8)
        overlay[2, 5, 5] = 1  # overlay frame 3 -> image frame 4
        _add_overlay(ds, overlay, frame_origin=2)
        # Image frame index 3 (fourth frame) intersects overlay frame 3
        ds.redact_pixels([(3, 5, 5, 6, 6)])
        result = ds.overlay_array(OVERLAY_GROUP)
        assert result[2, 5, 5] == 0
        assert result.sum() == 0
        assert ds.pixel_array[3, 5, 5] == 0

    def test_image_frame_origin_overflow_raises(self):
        ds, _ = _make_dataset(frames=1)
        overlay = np.zeros((1, 4, 5), dtype=np.uint8)
        _add_overlay(ds, overlay, frame_origin=2)
        with pytest.raises(ValueError, match="frame"):
            ds.redact_pixels([(0, 0, 0, 1, 1)])

    def test_overlay_bits_in_pixel_data_raises(self):
        ds, _ = _make_dataset()
        overlay = np.zeros((1, 4, 5), dtype=np.uint8)
        _add_overlay(ds, overlay)
        ds[OVERLAY_GROUP, 0x0100].value = 16
        with pytest.raises(ValueError, match="PixelData"):
            ds.redact_pixels([(0, 0, 0, 1, 1)])

    def test_missing_overlay_data_raises(self):
        ds, _ = _make_dataset()
        _add_overlay(ds, np.zeros((1, 4, 5), dtype=np.uint8))
        del ds[OVERLAY_GROUP, 0x3000]
        with pytest.raises(ValueError, match="OverlayData"):
            ds.redact_pixels([(0, 0, 0, 1, 1)])

    def test_missing_overlay_origin_raises(self):
        ds, _ = _make_dataset()
        _add_overlay(ds, np.zeros((1, 4, 5), dtype=np.uint8))
        del ds[OVERLAY_GROUP, 0x0050]
        with pytest.raises(ValueError, match="OverlayOrigin"):
            ds.redact_pixels([(0, 0, 0, 1, 1)])

    @pytest.mark.parametrize("origin", ([0, 1], [1, 0], [1], [1, 1, 1]))
    def test_invalid_overlay_origin_raises(self, origin):
        ds, _ = _make_dataset()
        _add_overlay(ds, np.zeros((1, 4, 5), dtype=np.uint8))
        ds[OVERLAY_GROUP, 0x0050].value = origin
        with pytest.raises(ValueError):
            ds.redact_pixels([(0, 0, 0, 1, 1)])

    def test_invalid_image_frame_origin_raises(self):
        ds, _ = _make_dataset()
        _add_overlay(
            ds, np.zeros((1, 4, 5), dtype=np.uint8), frame_origin=0
        )
        with pytest.raises(ValueError, match="ImageFrameOrigin"):
            ds.redact_pixels([(0, 0, 0, 1, 1)])

    def test_overlay_data_length_mismatch_raises(self):
        ds, _ = _make_dataset()
        _add_overlay(ds, np.zeros((1, 4, 5), dtype=np.uint8))
        elem = ds[OVERLAY_GROUP, 0x3000]
        # 20 bits need 3 bytes (unpadded) or 4 (padded); 2 bytes is neither
        elem.value = elem.value[:-2]
        with pytest.raises(ValueError, match="OverlayData length"):
            ds.redact_pixels([(0, 0, 0, 1, 1)])

    def test_invalid_overlay_dimensions_raise(self):
        ds, _ = _make_dataset()
        _add_overlay(ds, np.zeros((1, 4, 5), dtype=np.uint8))
        ds[OVERLAY_GROUP, 0x0010].value = 0
        with pytest.raises(ValueError):
            ds.redact_pixels([(0, 0, 0, 1, 1)])

    def test_odd_length_overlay_data_accepted(self):
        # 2 x 9 = 18 bits packs into 3 (odd) bytes when unpadded
        ds, _ = _make_dataset(rows=2, columns=9)
        overlay = np.zeros((1, 2, 9), dtype=np.uint8)
        overlay[0, 0] = 1
        _add_overlay(ds, overlay, pad=False)
        ds.redact_pixels([(0, 0, 0, 1, 1)])
        with pytest.warns(UserWarning, match="odd"):
            result = ds.overlay_array(OVERLAY_GROUP)
        assert result[0, 0] == 0

    def test_two_overlay_groups_both_redacted(self):
        ds, _ = _make_dataset(rows=4, columns=5)
        overlay_a = np.zeros((1, 4, 5), dtype=np.uint8)
        overlay_b = np.zeros((1, 4, 5), dtype=np.uint8)
        overlay_a[0, 1, 1] = 1
        overlay_b[0, 1, 1] = 1
        _add_overlay(ds, overlay_a, group=0x6000)
        _add_overlay(ds, overlay_b, group=0x6002)
        ds.redact_pixels([(0, 1, 1, 2, 2)])
        assert ds.overlay_array(0x6000).sum() == 0
        assert ds.overlay_array(0x6002).sum() == 0

    def test_two_multiframe_overlay_groups_with_origins(self):
        ds, arr = _make_dataset(
            rows=6, columns=6, frames=4, bits_allocated=16
        )
        overlay_first = np.ones((2, 6, 6), dtype=np.uint8)
        overlay_second = np.ones((3, 6, 6), dtype=np.uint8)
        # Group 6000 covers image frames 1-2 at origin (1, 1)
        _add_overlay(
            ds, overlay_first, group=0x6000, frame_origin=1
        )
        # Group 6002 covers image frames 2-4 at origin (2, 2)
        _add_overlay(
            ds, overlay_second, group=0x6002, origin=(2, 2), frame_origin=2
        )

        # Redact image frame index 1, rows/columns 1..3
        ds.redact_pixels([(1, 1, 1, 4, 4)])

        first = ds.overlay_array(0x6000)
        assert first[1, 1:4, 1:4].sum() == 0
        assert first[0].sum() == 36
        assert first[1].sum() == 36 - 9

        second = ds.overlay_array(0x6002)
        # Image (row, column) maps to overlay (row - 1, column - 1)
        assert second[0, 0:3, 0:3].sum() == 0
        assert second[0].sum() == 36 - 9
        assert second[1].sum() == 36

        pixels = ds.pixel_array
        assert (pixels[1, 1:4, 1:4] == 0).all()
        assert pixels[0].sum() == arr[0].sum()

    def test_dataset_without_overlays(self):
        # rtdose has no overlay groups
        ds = dcmread(RTDOSE_PATH)
        before = ds.PixelData
        ds.redact_pixels([(0, 0, 0, 1, 1)])
        assert ds.PixelData != before
        assert not any(
            0x6000 <= tag.group <= 0x601E for tag in ds.keys()
        )


@pytest.mark.skipif(not HAVE_NP, reason="Numpy is available")
class TestUnionSemantics:
    def test_overlapping_regions_exact_union(self):
        ds, arr = _make_dataset(rows=4, columns=5, frames=2)
        ds.redact_pixels([
            (0, 0, 0, 3, 3),
            (0, 2, 2, 4, 5),
            (1, 2, 3, 3, 4),
        ])
        after = ds.pixel_array
        expected = np.zeros_like(arr, dtype=bool)
        expected[0, 0:3, 0:3] = True
        expected[0, 2:4, 2:5] = True
        expected[1, 2:3, 3:4] = True
        assert np.array_equal(after == 0, expected)
        # Pixels in the bounding box but outside both rectangles survive
        assert after[0, 0, 3] == arr[0, 0, 3]
        assert after[0, 3, 0] == arr[0, 3, 0]

    def test_touching_but_disjoint_rectangles(self):
        ds, arr = _make_dataset(rows=4, columns=6)
        # Side by side, sharing the excluded/included boundary
        ds.redact_pixels([
            (0, 0, 0, 2, 3),
            (0, 0, 3, 2, 6),
        ])
        after = ds.pixel_array
        assert (after[0:2, 0:3] == 0).all()
        assert (after[0:2, 3:6] == 0).all()
        assert (after[2:] == arr[0, 2:]).all()

    def test_same_region_in_two_calls_matches_single_union(self):
        ds_a, arr = _make_dataset()
        ds_b, _ = _make_dataset()
        regions = [(0, 0, 0, 3, 3), (0, 2, 2, 4, 5)]
        ds_a.redact_pixels(regions)
        for region in regions:
            ds_b.redact_pixels([region])
        assert ds_a.PixelData == ds_b.PixelData


class TestFailureLeavesDataUnchanged:
    def test_pixel_and_overlay_bytes_preserved_on_error(self):
        ds = dcmread(OVERLAY_PATH)
        pixel_before = ds.PixelData
        overlay_before = ds[OVERLAY_GROUP, 0x3000].value
        ds.BitsAllocated = 12
        with pytest.raises(ValueError):
            ds.redact_pixels([(0, 0, 0, 1, 1)])
        assert ds.PixelData == pixel_before
        assert ds[OVERLAY_GROUP, 0x3000].value == overlay_before

    def test_overlay_error_preserves_pixel_data(self):
        ds, _ = _make_dataset()
        _add_overlay(ds, np.zeros((1, 4, 5), dtype=np.uint8))
        pixel_before = ds.PixelData
        ds[OVERLAY_GROUP, 0x0010].value = 0
        with pytest.raises(ValueError):
            ds.redact_pixels([(0, 0, 0, 1, 1)])
        assert ds.PixelData == pixel_before


@pytest.mark.skipif(not HAVE_NP, reason="Numpy is available")
class TestConcurrency:
    def test_concurrent_redaction_and_writing(self):
        ds = dcmread(RTDOSE_PATH)
        errors = []

        def worker(worker_id):
            try:
                for iteration in range(20):
                    frame = (worker_id + iteration) % 15
                    top = iteration % 10
                    left = (worker_id * 3) % 10
                    ds.redact_pixels([
                        (frame, top, left, min(10, top + 1),
                         min(10, left + 1))
                    ])
            except ValueError as exc:
                errors.append(exc)

        threads = [
            threading.Thread(target=worker, args=(i,)) for i in range(8)
        ]
        for thread in threads:
            thread.start()

        for _ in range(10):
            buffer = io.BytesIO()
            dcmwrite(buffer, ds, enforce_file_format=True)
            buffer.seek(0)
            reread = dcmread(buffer)
            # Every written file must decode to a consistent pixel array
            reread.pixel_array

        for thread in threads:
            thread.join()

        assert not errors

        # The final state equals applying every redaction serially
        reference = dcmread(RTDOSE_PATH)
        for worker_id in range(8):
            for iteration in range(20):
                frame = (worker_id + iteration) % 15
                top = iteration % 10
                left = (worker_id * 3) % 10
                reference.redact_pixels([
                    (frame, top, left, min(10, top + 1),
                     min(10, left + 1))
                ])

        assert np.array_equal(
            reference.pixel_array, ds.pixel_array
        )

    def test_lock_is_lazy(self):
        ds, _ = _make_dataset()
        assert ds._redaction_lock is None
        ds.redact_pixels([(0, 0, 0, 1, 1)])
        assert ds._redaction_lock is not None

    def test_deepcopy_is_independent(self):

        ds = dcmread(OVERLAY_PATH)
        ds.redact_pixels([(0, 0, 0, 1, 1)])
        duplicate = copy.deepcopy(ds)
        assert duplicate._redaction_lock is not ds._redaction_lock
        # The copy keeps the earlier redaction and can be redacted on its own
        assert duplicate.pixel_array[0, 0] == 0
        duplicate.redact_pixels([(0, 1, 1, 2, 2)])
        assert duplicate.pixel_array[1, 1] == 0
        original = dcmread(OVERLAY_PATH)
        assert ds.pixel_array[1, 1] == original.pixel_array[1, 1]

    def test_deepcopy_without_prior_redaction(self):

        ds = dcmread(OVERLAY_PATH)
        duplicate = copy.deepcopy(ds)
        assert duplicate._redaction_lock is None
        duplicate.redact_pixels([(0, 0, 0, 1, 1)])
        assert duplicate.pixel_array[0, 0] == 0


class TestNeverRedacted:
    def test_unredacted_dataset_writes_as_before(self):
        ds = dcmread(OVERLAY_PATH)
        buffer = io.BytesIO()
        dcmwrite(buffer, ds, enforce_file_format=True)
        buffer.seek(0)
        reread = dcmread(buffer)
        assert reread.PixelData == ds.PixelData
        assert (
            reread[OVERLAY_GROUP, 0x3000].value
            == ds[OVERLAY_GROUP, 0x3000].value
        )

    def test_unredacted_dataset_has_no_lock(self):
        ds = dcmread(RTDOSE_PATH)
        assert getattr(ds, "_redaction_lock", None) is None
