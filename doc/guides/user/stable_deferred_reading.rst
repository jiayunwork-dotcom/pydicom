.. _stable_deferred_reading:
.. title:: Stable deferred reading

Stable deferred reading
=======================

.. currentmodule:: pydicom

.. rubric:: Read only the header of a DICOM file and fetch large values later,
   while guaranteeing that the values still come from the same file contents.

Introduction
------------

When reading DICOM files from a shared directory you may want to inspect the
header first and only read large values, such as *Pixel Data*, when they are
actually needed. :func:`dcmread` supports this through its ``defer_size``
argument: any data element whose stored value is larger than ``defer_size`` is
left out of memory and read from the source again on first access.

With the regular deferred read, that later access re-opens the source path and
reads whatever the file at that path contains at that moment. If the file has
been removed, replaced or overwritten in the meantime, the access may fail or -
worse - silently return data that does not belong to the dataset that was
returned originally.

The keyword-only ``stable_deferred`` switch changes this: when enabled, a
deferred value can only ever be read from the exact file contents present when
:func:`dcmread` returned.

Enabling stable deferred reading
--------------------------------

Read the file with a positive integer ``defer_size`` (in bytes) and
``stable_deferred=True``::

    >>> from pydicom import dcmread
    >>> ds = dcmread("CT_small.dcm", defer_size=1024, stable_deferred=True)

Header elements and any value not larger than ``defer_size`` are read into
memory as usual. Every larger element is deferred: its value is not kept in
memory. Instead, a SHA-256 digest of the encoded value is recorded while the
file is parsed.

Before the first access the deferred element still exists in the dataset, but
its value is ``None``::

    >>> from pydicom.dataelem import RawDataElement
    >>> deferred = [
    ...     tag for tag, elem in ds._dict.items()
    ...     if isinstance(elem, RawDataElement) and elem.value is None
    ... ]
    >>> ds.get_item(deferred[0], keep_deferred=True).value is None
    True

Requirements
------------

``stable_deferred`` must be a :class:`bool` and is keyword-only. When it is
``True`` all of the following must hold, otherwise :class:`ValueError` is
raised before anything is read:

* ``fp`` is a non-empty file path :class:`str` or a path-like object that
  resolves to one (file-like and buffer objects are not accepted, since the
  source has to be re-openable by path).
* ``defer_size`` is a positive :class:`int` expressed in bytes. :class:`bool`,
  floats, strings (such as ``"2 kB"``) and non-positive values are rejected.
* The other read arguments keep their defaults: ``stop_before_pixels=False``,
  ``force=False`` and ``specific_tags=None``.
* The transfer syntax is uncompressed *Implicit VR Little Endian*
  (``1.2.840.10008.1.2``) or *Explicit VR Little Endian*
  (``1.2.840.10008.1.2.1``). Compressed transfer syntaxes, big endian and
  deflated transfer syntaxes are rejected.

Accessing deferred values
-------------------------

The usual access patterns transparently trigger the stable read:

* ``ds[tag].value`` and keyword access such as ``ds.PixelData``
* :attr:`~pydicom.dataset.Dataset.pixel_array`
* :func:`dcmwrite`, which has to encode every element of the dataset

On access pydicom re-opens the source file, parses the element at its original
position and compares the value with the digest recorded during
:func:`dcmread`. The value is returned only if the bytes are exactly the ones
present when the dataset was read.

If the original value cannot be retrieved - the source path is missing, points
to a different file, or the relevant bytes have changed even if the file size
and modification time are unchanged - then
:class:`~pydicom.errors.DeferredSourceError` is raised. The element is left in
its deferred state, so restoring the file to its original bytes and retrying
the same access works without re-reading the dataset::

    >>> import os
    >>> os.remove("CT_small.dcm")
    >>> ds.PixelData  # doctest: +SKIP
    Traceback (most recent call last):
        ...
    pydicom.errors.DeferredSourceError: Deferred read -- original file ...
    >>> # restore the original file bytes, then:
    >>> ds.PixelData  # doctest: +SKIP

Values that have already been retrieved, values assigned by the caller and
deleted elements are not affected by later changes to the source file:
retrieved and assigned values keep working, and deleted elements do not
reappear.

Writing datasets with deferred values
-------------------------------------

:func:`dcmwrite` resolves all remaining stable deferred values *before* the
destination is opened. If a value cannot be retrieved and
:class:`~pydicom.errors.DeferredSourceError` is raised:

* a new destination path is never created,
* an existing destination file keeps its original bytes,
* a writeable buffer such as :class:`io.BytesIO` keeps its bytes and its
  current cursor position.

Any edits made to the dataset, such as changed or added elements, are of course
still included once the write succeeds::

    >>> ds.PatientName = "CITIZEN^Joan"
    >>> dcmwrite("copy.dcm", ds)  # doctest: +SKIP

Switching the feature off
-------------------------

``stable_deferred`` defaults to ``False`` and the regular deferred-read
behaviour is then unchanged: ``defer_size`` accepts strings and floats,
file-like objects and buffers work as before, and a missing source file still
raises :class:`OSError` rather than
:class:`~pydicom.errors.DeferredSourceError`.
