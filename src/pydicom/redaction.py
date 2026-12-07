# Copyright 2026 pydicom authors. See LICENSE file for details.
"""Redaction of pixel data and overlay data within :class:`FileDataset`
instances.

The :func:`redact_pixels` function clears whole pixel words and overlay bits
inside user supplied rectangular regions while leaving the bytes outside the
regions untouched.
"""

from __future__ import annotations

import threading
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from typing import Any

from pydicom.dataelem import DataElement, RawDataElement, convert_raw_data_element
from pydicom.tag import BaseTag, Tag
from pydicom.uid import UID, ImplicitVRLittleEndian, ExplicitVRLittleEndian

try:
    import numpy

    HAVE_NUMPY = True
except ImportError:
    HAVE_NUMPY = False


# (7FE0,0010) Pixel Data
TAG_PIXEL_DATA = Tag(0x7FE00010)

# First and last valid overlay group numbers
OVERLAY_GROUP_FIRST = 0x6000
OVERLAY_GROUP_LAST = 0x601E

# Element numbers within an overlay group (60xx,eeee)
TAG_OVERLAY_ROWS = 0x0010
TAG_OVERLAY_COLUMNS = 0x0011
TAG_NUMBER_OF_FRAMES_IN_OVERLAY = 0x0015
TAG_OVERLAY_ORIGIN = 0x0050
TAG_IMAGE_FRAME_ORIGIN = 0x0020
TAG_OVERLAY_BITS_ALLOCATED = 0x0100
TAG_OVERLAY_BIT_POSITION = 0x0102
TAG_OVERLAY_DATA = 0x3000


class RedactionError(ValueError):
    """ValueError subclass used internally, kept private to the module."""


def _redaction_lock(ds: Any) -> threading.RLock:
    """Return the re-entrant lock serialising redaction and writing for `ds`.

    The lock is created lazily so datasets that are never redacted pay no
    cost. The same object is returned for every subsequent call.
    """
    lock = getattr(ds, "_redaction_lock", None)
    if lock is None:
        lock = threading.RLock()
        ds._redaction_lock = lock

    return lock


@contextmanager
def redaction_write_context(ds: Any) -> Iterator[None]:
    """Context manager used by :func:`~pydicom.filewriter.dcmwrite`.

    When `ds` has been the target of a redaction the context serialises the
    write against concurrent redaction calls so the written pixel and overlay
    bytes always correspond to a single serial point in time. Datasets that
    have never been redacted are unaffected.
    """
    lock = getattr(ds, "_redaction_lock", None)
    if lock is None:
        yield
        return

    with lock:
        yield


def _is_int(value: Any) -> bool:
    """Return ``True`` if `value` is an integer but not a boolean.

    Both Python integers and NumPy integer scalars are accepted; Python
    :class:`bool` and NumPy boolean scalars are rejected.
    """
    if isinstance(value, bool):
        return False

    if HAVE_NUMPY:
        if isinstance(value, numpy.bool_):
            return False

        return isinstance(value, (int, numpy.integer))

    return isinstance(value, int)


def _validate_regions(
    regions: Any, rows: int, columns: int, number_of_frames: int
) -> dict[int, list[tuple[int, int, int, int]]]:
    """Validate `regions` and return the rectangles grouped by frame.

    Returns a dict of ``{frame: [(top, left, bottom, right), ...]}``.

    Raises
    ------
    ValueError
        If any region is malformed or falls (partly) outside its frame.
    """
    if not isinstance(regions, (list, tuple)) or len(regions) == 0:
        raise ValueError(
            "'regions' must be a non-empty list of "
            "(frame, top, left, bottom, right) tuples"
        )

    frame_rects: dict[int, list[tuple[int, int, int, int]]] = {}
    for index, region in enumerate(regions):
        if not isinstance(region, (list, tuple)) or len(region) != 5:
            raise ValueError(
                f"Region at index {index} must be a 5-tuple of "
                "(frame, top, left, bottom, right) integers"
            )

        frame, top, left, bottom, right = region
        if not all(_is_int(v) for v in (frame, top, left, bottom, right)):
            raise ValueError(
                f"Region at index {index} contains a non-integer value "
                "(booleans are not accepted)"
            )

        # Normalise NumPy integer scalars to Python ints so downstream index
        #   arithmetic cannot hit fixed-width scalar overflow
        frame, top, left, bottom, right = (
            int(frame),
            int(top),
            int(left),
            int(bottom),
            int(right),
        )

        if any(v < 0 for v in (frame, top, left, bottom, right)):
            raise ValueError(
                f"Region at index {index} contains a negative value"
            )

        if top >= bottom or left >= right:
            raise ValueError(
                f"Region at index {index} must be a non-empty rectangle "
                "(top < bottom and left < right)"
            )

        if frame >= number_of_frames:
            raise ValueError(
                f"Region at index {index} references frame {frame} but the "
                f"dataset only has {number_of_frames} frame(s)"
            )

        if bottom > rows or right > columns:
            raise ValueError(
                f"Region at index {index} extends outside the frame of size "
                f"({rows} rows, {columns} columns)"
            )

        frame_rects.setdefault(frame, []).append((top, left, bottom, right))

    return frame_rects


def _merge_intervals(
    intervals: Sequence[tuple[int, int]],
) -> list[tuple[int, int]]:
    """Merge overlapping 1D half-open ``[start, stop)`` intervals."""
    merged: list[tuple[int, int]] = []
    for start, stop in sorted(intervals):
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], stop))
        else:
            merged.append((start, stop))

    return merged


def _row_coverage(
    rects: Sequence[tuple[int, int, int, int]],
    rows: int,
) -> list[list[tuple[int, int]]]:
    """Return the union of `rects` as column intervals per image row.

    Each rectangle is ``(top, left, bottom, right)`` with the bottom and right
    edges excluded. Overlapping rectangles contribute their exact union:
    merging their bounding boxes would clear pixels outside any region.

    Returns a list of length `rows`; entry ``r`` holds the half-open column
    intervals ``[left, right)`` covered on row ``r``.
    """
    by_row: list[list[tuple[int, int]]] = [[] for _ in range(rows)]
    for top, left, bottom, right in rects:
        for image_row in range(top, bottom):
            by_row[image_row].append((left, right))

    return [_merge_intervals(intervals) for intervals in by_row]


def _coverage_by_frame(
    frame_rects: dict[int, list[tuple[int, int, int, int]]],
    rows: int,
) -> dict[int, list[list[tuple[int, int]]]]:
    """Return :func:`_row_coverage` output grouped by frame."""
    return {
        frame: _row_coverage(rects, rows)
        for frame, rects in frame_rects.items()
    }


def _required_int(ds: Any, group: int, element: int, name: str) -> int:
    """Return the single integer value of (group, element)."""
    elem = ds.get(Tag(group, element), None)
    if elem is None:
        raise RedactionError(
            f"Overlay group 0x{group:04X} is missing required element "
            f"'{name}'"
        )

    value = elem.value
    if not _is_int(value):
        raise RedactionError(
            f"Overlay group 0x{group:04X} element '{name}' must contain a "
            f"single integer, got {value!r}"
        )

    return int(value)


def _validate_pixel_data(ds: Any) -> tuple[int, int, int, int, int]:
    """Validate the image pixel module and return the geometry information.

    Returns ``(rows, columns, number_of_frames, bits_allocated, byte_count)``.
    """
    pixel_elem = ds.get(TAG_PIXEL_DATA, None)
    if pixel_elem is None:
        raise RedactionError("The dataset is missing the 'PixelData' element")

    pixel_data = pixel_elem.value
    if not isinstance(pixel_data, (bytes, bytearray)):
        raise RedactionError(
            "Only native (uncompressed) PixelData can be redacted"
        )

    rows = ds.get(Tag(0x00280010), None)
    columns = ds.get(Tag(0x00280011), None)
    samples = ds.get(Tag(0x00280002), None)
    bits_allocated = ds.get(Tag(0x00280100), None)
    pixel_rep = ds.get(Tag(0x00280103), None)
    frames_elem = ds.get(Tag(0x00280008), None)

    required = {
        "Rows": rows,
        "Columns": columns,
        "SamplesPerPixel": samples,
        "BitsAllocated": bits_allocated,
        "PixelRepresentation": pixel_rep,
    }
    for name, elem in required.items():
        if elem is None:
            raise RedactionError(f"The dataset is missing required '{name}'")
        if not _is_int(elem.value):
            raise RedactionError(
                f"Element '{name}' must contain a single integer, got "
                f"{elem.value!r}"
            )

    rows_value = rows.value
    columns_value = columns.value
    samples_value = samples.value
    bits_value = bits_allocated.value
    pixel_rep_value = pixel_rep.value

    if rows_value <= 0 or columns_value <= 0:
        raise RedactionError("'Rows' and 'Columns' must be positive integers")

    if samples_value != 1:
        raise RedactionError(
            "Only single channel (SamplesPerPixel = 1) pixel data can be "
            "redacted"
        )

    if bits_value not in (8, 16, 32):
        raise RedactionError(
            "Only pixel data with BitsAllocated of 8, 16 or 32 can be "
            "redacted"
        )

    if pixel_rep_value not in (0, 1):
        raise RedactionError(
            f"Invalid PixelRepresentation value {pixel_rep_value!r}, expected "
            "0 (unsigned) or 1 (two's complement)"
        )

    if frames_elem is None:
        number_of_frames = 1
    else:
        number_of_frames = frames_elem.value
        if not _is_int(number_of_frames) or number_of_frames < 1:
            raise RedactionError(
                "'NumberOfFrames' must be a positive integer when present"
            )

    file_meta = getattr(ds, "file_meta", None)
    tsyntax: UID | None = None
    if file_meta is not None:
        ts_elem = file_meta.get(Tag(0x00020010), None)
        if ts_elem is not None:
            tsyntax = ts_elem.value

    if tsyntax is None:
        # Datasets without file meta default to implicit VR little endian
        tsyntax = ImplicitVRLittleEndian

    if not isinstance(tsyntax, UID) or not tsyntax.is_transfer_syntax:
        raise RedactionError(
            f"The transfer syntax UID {tsyntax!r} is not a valid transfer "
            "syntax"
        )

    if tsyntax not in (ImplicitVRLittleEndian, ExplicitVRLittleEndian):
        raise RedactionError(
            "Only native pixel data encoded as implicit or explicit VR little "
            "endian can be redacted"
        )

    word_bytes = bits_value // 8
    expected_len = number_of_frames * rows_value * columns_value * word_bytes
    if len(pixel_data) != expected_len:
        raise RedactionError(
            f"The PixelData length ({len(pixel_data)} bytes) does not match "
            f"the length declared by the dataset ({expected_len} bytes)"
        )

    return rows_value, columns_value, number_of_frames, bits_value, expected_len


def _overlay_groups(ds: Any) -> list[int]:
    """Return the sorted overlay group numbers present in `ds`."""
    groups = {
        tag.group
        for tag in ds.keys()
        if OVERLAY_GROUP_FIRST <= tag.group <= OVERLAY_GROUP_LAST
        and tag.group % 2 == 0
    }
    return sorted(groups)


def _overlay_origin(ds: Any, group: int) -> tuple[int, int]:
    """Return the 1-based ``(row, column)`` OverlayOrigin for `group`."""
    elem = ds.get(Tag(group, TAG_OVERLAY_ORIGIN), None)
    if elem is None:
        raise RedactionError(
            f"Overlay group 0x{group:04X} is missing required "
            "'OverlayOrigin'"
        )

    value = elem.value
    if not isinstance(value, Sequence) or len(value) != 2:
        raise RedactionError(
            f"Overlay group 0x{group:04X} has an invalid 'OverlayOrigin': "
            "expected a 2-tuple of (row, column) integers"
        )

    row, column = value
    if not all(_is_int(v) for v in (row, column)) or row < 1 or column < 1:
        raise RedactionError(
            f"Overlay group 0x{group:04X} has an invalid 'OverlayOrigin' "
            f"{value!r}: both values must be integers >= 1"
        )

    return row, column


def _validate_overlay(
    ds: Any,
    group: int,
    number_of_image_frames: int,
) -> dict[str, Any]:
    """Validate one overlay group and return its parsed information."""
    info: dict[str, Any] = {}

    data_elem = ds.get(Tag(group, TAG_OVERLAY_DATA), None)
    if data_elem is None:
        raise RedactionError(
            f"Overlay group 0x{group:04X} is missing required 'OverlayData'"
        )

    overlay_data = data_elem.value
    if not isinstance(overlay_data, (bytes, bytearray)):
        raise RedactionError(
            f"Overlay group 0x{group:04X} 'OverlayData' must contain packed "
            "bytes"
        )

    overlay_rows = _required_int(
        ds, group, TAG_OVERLAY_ROWS, "OverlayRows"
    )
    overlay_columns = _required_int(
        ds, group, TAG_OVERLAY_COLUMNS, "OverlayColumns"
    )
    if overlay_rows < 1 or overlay_columns < 1:
        raise RedactionError(
            f"Overlay group 0x{group:04X} 'OverlayRows' and "
            "'OverlayColumns' must be positive integers"
        )

    bits_allocated = _required_int(
        ds, group, TAG_OVERLAY_BITS_ALLOCATED, "OverlayBitsAllocated"
    )
    bit_position_elem = ds.get(Tag(group, TAG_OVERLAY_BIT_POSITION), None)
    bit_position = (
        bit_position_elem.value if bit_position_elem is not None else 0
    )
    if not _is_int(bit_position):
        raise RedactionError(
            f"Overlay group 0x{group:04X} 'OverlayBitPosition' must be an "
            "integer when present"
        )

    # OverlayBitsAllocated = 1 means a separate OverlayData bitstream; any
    #   other value means the bits are embedded in PixelData
    if bits_allocated != 1:
        raise RedactionError(
            f"Overlay group 0x{group:04X} stores its bits within PixelData "
            f"(OverlayBitsAllocated = {bits_allocated}), which cannot be "
            "redacted"
        )

    if bit_position != 0:
        raise RedactionError(
            f"Overlay group 0x{group:04X} has invalid OverlayBitPosition "
            f"{bit_position} for OverlayBitsAllocated = 1 (expected 0)"
        )

    frames_elem = ds.get(
        Tag(group, TAG_NUMBER_OF_FRAMES_IN_OVERLAY), None
    )
    if frames_elem is None:
        overlay_frames = 1
    else:
        overlay_frames = frames_elem.value
        if not _is_int(overlay_frames) or overlay_frames < 1:
            raise RedactionError(
                f"Overlay group 0x{group:04X} 'NumberOfFramesInOverlay' must "
                "be a positive integer when present"
            )

    origin_row, origin_column = _overlay_origin(ds, group)

    frame_origin_elem = ds.get(
        Tag(group, TAG_IMAGE_FRAME_ORIGIN), None
    )
    if frame_origin_elem is None:
        image_frame_origin = 1
    else:
        image_frame_origin = frame_origin_elem.value
        if not _is_int(image_frame_origin) or image_frame_origin < 1:
            raise RedactionError(
                f"Overlay group 0x{group:04X} 'ImageFrameOrigin' must be an "
                "integer >= 1 when present"
            )

    # ImageFrameOrigin and overlay frames are both 1-based
    first_image_frame = image_frame_origin
    last_image_frame = image_frame_origin + overlay_frames - 1
    if (
        first_image_frame > number_of_image_frames
        or last_image_frame > number_of_image_frames
    ):
        raise RedactionError(
            f"Overlay group 0x{group:04X} references image frame(s) "
            f"{first_image_frame}..{last_image_frame} but the dataset only "
            f"has {number_of_image_frames} frame(s)"
        )

    nr_pixels = overlay_rows * overlay_columns * overlay_frames
    expected_len = nr_pixels // 8 + (nr_pixels % 8 > 0)
    actual_len = len(overlay_data)
    # An even-length padding byte is allowed for odd-length data, nothing
    #   else
    if actual_len not in (expected_len, expected_len + expected_len % 2):
        raise RedactionError(
            f"The OverlayData length for group 0x{group:04X} "
            f"({actual_len} bytes) does not match the length declared by the "
            f"overlay ({expected_len} bytes)"
        )

    info.update(
        {
            "element": data_elem,
            "data": bytes(overlay_data),
            "rows": overlay_rows,
            "columns": overlay_columns,
            "frames": overlay_frames,
            "origin_row": origin_row,
            "origin_column": origin_column,
            "image_frame_origin": image_frame_origin,
            "expected_len": expected_len,
        }
    )
    return info


def _clear_overlay_bits(
    data: bytearray,
    info: dict[str, Any],
    coverage_by_frame: dict[int, list[list[tuple[int, int]]]],
) -> None:
    """Clear overlay bits in `data` for the region coverage of one overlay.

    `coverage_by_frame` maps a zero-based image frame index to the covered
    column intervals per image row (see :func:`_coverage_by_frame`).
    """
    overlay_rows = info["rows"]
    overlay_columns = info["columns"]
    overlay_frames = info["frames"]
    origin_row = info["origin_row"]
    origin_column = info["origin_column"]
    image_frame_origin = info["image_frame_origin"]

    frame_size = overlay_rows * overlay_columns
    overlay_first_row = origin_row - 1
    overlay_first_column = origin_column - 1

    for overlay_frame in range(overlay_frames):
        # Overlay frame numbering starts at 1, as does the image frame number
        image_frame = image_frame_origin + overlay_frame
        # Convert to the zero-based frame index used by the regions
        coverage = coverage_by_frame.get(image_frame - 1)
        if not coverage:
            continue

        frame_offset = overlay_frame * frame_size
        for image_row, intervals in enumerate(coverage):
            overlay_row = image_row - overlay_first_row
            if not 0 <= overlay_row < overlay_rows:
                continue

            for left, right in intervals:
                # Clip the interval to the overlay columns that lie within
                #   the image; bits outside the intersection are preserved
                col_start = max(left, overlay_first_column)
                col_stop = min(right, overlay_first_column + overlay_columns)
                for image_column in range(col_start, col_stop):
                    overlay_column = image_column - overlay_first_column
                    bit_index = (
                        frame_offset
                        + overlay_row * overlay_columns
                        + overlay_column
                    )
                    # Match the packing used by pydicom's overlay handler
                    #   (numpy packbits/unpackbits with bitorder="little"):
                    #   the first bit of each byte is the least significant bit
                    byte_index = bit_index // 8
                    bit_mask = 1 << (bit_index % 8)
                    data[byte_index] &= ~bit_mask & 0xFF


def _replace_element(ds: Any, tag: BaseTag, new_value: bytes) -> None:
    """Replace the value of the element at `tag` with `new_value`.

    A new :class:`~pydicom.dataelem.DataElement` is created so the pixel
    array identity cache notices the change. Raw elements are converted first
    and their VR is preserved.
    """
    elem = ds[tag]
    if isinstance(elem, RawDataElement):
        elem = convert_raw_data_element(elem, ds=ds)

    ds[tag] = DataElement(tag, elem.VR, new_value)


def redact_pixels(ds: Any, regions: Any) -> None:
    """Clear pixel words and overlay bits within rectangular regions.

    The modification is performed in place; only the (7FE0,0010) *Pixel Data*
    and the (60xx,3000) *Overlay Data* elements are changed.

    Parameters
    ----------
    ds : FileDataset
        The dataset to redact.
    regions : list[tuple[int, int, int, int, int]]
        A non-empty list of ``(frame, top, left, bottom, right)`` tuples. All
        values are zero-based integers (booleans are not accepted). Each
        rectangle must be non-empty and lie completely within its frame; the
        top and left edges are included while the bottom and right edges are
        excluded. Overlapping rectangles are treated as their union.

    Raises
    ------
    ValueError
        If any argument or element required for redaction is invalid, if the
        pixel format is unsupported, if the pixel or overlay data lengths do
        not match their declared lengths, or if an overlay references frames
        outside the image. On failure the dataset is left unchanged.
    """
    lock = _redaction_lock(ds)
    with lock:
        # Validate everything before touching the dataset so an error leaves
        #   the original bytes in place
        rows, columns, number_of_frames, bits_allocated, _ = (
            _validate_pixel_data(ds)
        )

        rects_by_frame = _validate_regions(
            regions, rows, columns, number_of_frames
        )
        # Exact union of the rectangles, per frame and image row
        coverage_by_frame = _coverage_by_frame(rects_by_frame, rows)

        overlay_infos = [
            _validate_overlay(ds, group, number_of_frames)
            for group in _overlay_groups(ds)
        ]

        # --- Pixel data: clear whole words inside the regions ---
        pixel_buffer = bytearray(ds[TAG_PIXEL_DATA].value)
        word_bytes = bits_allocated // 8
        frame_pixel_count = rows * columns
        zero_word = b"\x00" * word_bytes
        for frame, coverage in coverage_by_frame.items():
            frame_start = frame * frame_pixel_count * word_bytes
            for image_row, intervals in enumerate(coverage):
                row_start = frame_start + image_row * columns * word_bytes
                for left, right in intervals:
                    offset = row_start + left * word_bytes
                    row_span = right - left
                    pixel_buffer[offset : offset + row_span * word_bytes] = (
                        zero_word * row_span
                    )

        # --- Overlay data: clear the corresponding packed bits ---
        new_overlay_values: list[tuple[Any, bytes]] = []
        for info in overlay_infos:
            overlay_buffer = bytearray(info["data"])
            _clear_overlay_bits(overlay_buffer, info, coverage_by_frame)
            new_overlay_values.append(
                (info["element"].tag, bytes(overlay_buffer))
            )

        # --- Commit: every replacement is an atomic element value swap ---
        _replace_element(ds, TAG_PIXEL_DATA, bytes(pixel_buffer))
        for tag, value in new_overlay_values:
            _replace_element(ds, tag, value)

        # Force pixel_array/overlay_array to be rebuilt from the new bytes on
        #   the next access
        ds._pixel_array = None
        ds._pixel_id = {}
