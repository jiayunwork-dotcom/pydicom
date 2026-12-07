.. _redacting_pixels:
.. title:: Redacting Pixel Data

Redacting Pixel Data and Overlays
==================================

.. currentmodule:: pydicom

.. rubric:: How to erase annotations from pixel data and overlay data.

Introduction
------------

DICOM annotations may be burned into the *Pixel Data* itself, or stored
separately as one or more bit-packed *Overlay Data* elements in the repeating
groups ``6000`` to ``601E``. The
:meth:`~pydicom.dataset.FileDataset.redact_pixels` method erases both kinds of
annotation inside the same rectangular regions in a single call.

The method modifies the dataset in place and returns ``None``. Only the
(7FE0,0010) *Pixel Data* and the (60xx,3000) *Overlay Data* elements are
changed; every other element is left untouched.

Regions
-------

A region is a ``(frame, top, left, bottom, right)`` tuple:

* All five values are zero-based integers; booleans are not accepted.
* The rectangle must be non-empty (``top < bottom`` and ``left < right``) and
  lie completely within its frame.
* The top and left edges are included, the bottom and right edges excluded
  (half-open intervals), so ``(0, 0, 0, 1, 1)`` redacts exactly the top-left
  pixel.
* Overlapping rectangles are treated as their exact union.

Supported datasets
------------------

Redaction is supported for native (uncompressed), little-endian, single
channel integer *Pixel Data* with *Bits Allocated* of 8, 16 or 32, using either
the implicit or explicit VR little endian transfer syntaxes. Whole pixel
words inside a region are set to zero; the bytes outside the regions are
preserved byte for byte.

Each overlay must store its bits in a separate *Overlay Data* element
(*Overlay Bits Allocated* = 1). Overlays whose bits are embedded in the pixel
data cannot be redacted and raise :class:`ValueError`. The *Overlay Origin*
(1-based row and column) and *Image Frame Origin* (1-based frame, default 1)
locate the overlay relative to the image; *Number of Frames in Overlay*
defaults to 1 when absent. An overlay may extend beyond the image, in which
case only the intersecting bits are cleared.

Basic usage
-----------

Redact a 40 by 40 rectangle in the only frame of the ``examples.overlay``
dataset, which contains both 16-bit pixel data and an overlay::

  >>> from pydicom import examples
  >>> ds = examples.overlay
  >>> ds.redact_pixels([(0, 10, 20, 50, 60)])

After the call both the pixel values and the overlay bits inside the region
read back as zero::

  >>> bool((ds.pixel_array[10:50, 20:60] == 0).all())
  True
  >>> bool((ds.overlay_array(0x6000)[10:50, 20:60] == 0).all())
  True

The bytes outside the region are left untouched::

  >>> before = examples.overlay
  >>> before.redact_pixels([(0, 0, 0, 1, 1)])
  >>> reference = examples.overlay
  >>> bool((before.pixel_array[1:, :] == reference.pixel_array[1:, :]).all())
  True

Multiple regions, including regions in different frames of a multi-frame
dataset, are passed together. The ``examples.rt_dose`` dataset has 15 frames
of 32-bit pixel data and no overlays::

  >>> dose = examples.rt_dose
  >>> dose.redact_pixels([(3, 2, 1, 8, 9), (0, 0, 0, 1, 1)])
  >>> int(dose.pixel_array[3, 2:8, 1:9].max())
  0
  >>> int(dose.pixel_array[0, 0, 0])
  0

Writing the redacted dataset
----------------------------

Write the result with :func:`~pydicom.filewriter.dcmwrite` or
:meth:`~pydicom.dataset.Dataset.save_as` as usual::

  >>> from pydicom.filewriter import dcmwrite
  >>> import io
  >>> buffer = io.BytesIO()
  >>> dcmwrite(buffer, dose, enforce_file_format=True)
  >>> buffer.seek(0)
  0
  >>> from pydicom.filereader import dcmread
  >>> reread = dcmread(buffer)
  >>> int(reread.pixel_array[3, 2:8, 1:9].max())
  0

Repeating the same redaction changes nothing, so redaction is safe to apply
more than once::

  >>> first = ds.PixelData
  >>> ds.redact_pixels([(0, 10, 20, 50, 60)])
  >>> ds.PixelData == first
  True

If an argument is invalid, the pixel format is unsupported, the data lengths
do not match their declared lengths, or an overlay location field is invalid,
:class:`ValueError` is raised and the dataset is left unchanged::

  >>> examples.rt_dose.redact_pixels([(15, 0, 0, 1, 1)])
  Traceback (most recent call last):
  ...
  ValueError: Region at index 0 references frame 15 but the dataset only has 15 frame(s)

Concurrent use
--------------

Redaction uses a per-dataset lock. When :meth:`redact_pixels` calls run
concurrently on the same dataset (for example from a thread pool), each call is
serialised against the others and against :func:`~pydicom.filewriter.dcmwrite`.
The pixel and overlay bytes written to disk therefore always correspond to a
single serial point in time, including every redaction that completed before
the write started. All successful redactions eventually take effect and the
final state equals applying the same redactions one after another.
Applications that modify the *Pixel Data* or *Overlay Data* elements directly
are responsible for keeping their own state in sync.
