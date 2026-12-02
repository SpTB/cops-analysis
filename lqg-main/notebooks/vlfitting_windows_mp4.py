"""H.264 MP4 writer using Windows Media Foundation when FFmpeg is unavailable."""

from contextlib import contextmanager
from ctypes import (
    POINTER, WINFUNCTYPE, Structure, WinDLL, byref, c_int64, c_long, c_ubyte,
    c_uint32, c_uint64, c_void_p, c_wchar_p, cast, memmove,
)
from uuid import UUID

import numpy as np
from PIL import Image


_mfplat = WinDLL("mfplat")
_mfreadwrite = WinDLL("mfreadwrite")
_ole32 = WinDLL("ole32")


class _Guid(Structure):
    _fields_ = [("bytes", c_ubyte * 16)]

    def __init__(self, value):
        super().__init__((c_ubyte * 16).from_buffer_copy(UUID(value).bytes_le))


_MAJOR_TYPE = _Guid("48eba18e-f8c9-4687-bf11-0a74c9f96a8f")
_SUBTYPE = _Guid("f7e34c9a-42e8-4714-b74b-cb29d72c35e5")
_AVERAGE_BITRATE = _Guid("20332624-fb0d-4d9e-bd0d-cbf6786c102e")
_INTERLACE_MODE = _Guid("e2724bb8-e676-4806-b4b2-a8d6efb44ccd")
_FRAME_SIZE = _Guid("1652c33d-d6b2-4012-b834-72030849a37d")
_FRAME_RATE = _Guid("c459a2e8-3d2c-4e44-b132-fee5156c7bb0")
_PIXEL_ASPECT = _Guid("c6376a1e-8d0a-4027-be45-6d9a0ad39bb6")
_VIDEO = _Guid("73646976-0000-0010-8000-00aa00389b71")
_H264 = _Guid("34363248-0000-0010-8000-00aa00389b71")
_NV12 = _Guid("3231564e-0000-0010-8000-00aa00389b71")
_LUMA_LUT = [round(16 + value * 219 / 255) for value in range(256)]
_CHROMA_LUT = [round(128 + (value - 128) * 224 / 255) for value in range(256)]


def _native(library, name, *args, result=c_long):
    function = getattr(library, name)
    function.argtypes = args
    function.restype = result
    return function


def _check(result, operation):
    if result < 0:
        raise OSError(f"{operation} failed (HRESULT 0x{result & 0xffffffff:08X})")


def _method(handle, slot, name, types=(), *args):
    """Call a documented COM interface slot, including the inherited methods."""
    table = cast(handle, POINTER(POINTER(c_void_p))).contents
    if slot == 2:  # IUnknown::Release returns an unsigned reference count.
        WINFUNCTYPE(c_uint32, c_void_p)(table[slot])(handle)
    else:
        function = WINFUNCTYPE(c_long, c_void_p, *types)(table[slot])
        _check(function(handle, *args), name)


@contextmanager
def _object(library, name, types=(), *args):
    handle = c_void_p()
    create = _native(library, name, *types, POINTER(c_void_p))
    _check(create(*args, byref(handle)), name)
    try:
        yield handle
    finally:
        _method(handle, 2, "Release")


@contextmanager
def _media_type(codec, size, fps, *, bitrate=None):
    with _object(_mfplat, "MFCreateMediaType") as media:
        for key, value in ((_MAJOR_TYPE, _VIDEO), (_SUBTYPE, codec)):
            _method(media, 24, "SetGUID", (POINTER(_Guid), POINTER(_Guid)),
                    byref(key), byref(value))
        _method(media, 21, "SetUINT32", (POINTER(_Guid), c_uint32), byref(_INTERLACE_MODE), 2)
        for key, (first, second) in ((_FRAME_SIZE, size), (_FRAME_RATE, (fps, 1)),
                                     (_PIXEL_ASPECT, (1, 1))):
            _method(media, 22, "SetUINT64", (POINTER(_Guid), c_uint64),
                    byref(key), (first << 32) | second)
        if bitrate is not None:
            _method(media, 21, "SetUINT32", (POINTER(_Guid), c_uint32),
                    byref(_AVERAGE_BITRATE), bitrate)
        yield media


def _nv12_frame(frame):
    # Convert BT.601 YCbCr to video range and interleave the downsampled chroma.
    luma, cb, cr = frame.convert("RGB").convert("YCbCr").split()
    width, height = frame.size
    chroma_size = (width // 2, height // 2)
    chroma = np.empty((height // 2, width), dtype=np.uint8)
    for offset, channel in enumerate((cb, cr)):
        reduced = channel.resize(chroma_size, Image.Resampling.BOX).point(_CHROMA_LUT)
        chroma[:, offset::2] = np.asarray(reduced)
    return luma.point(_LUMA_LUT).tobytes() + chroma.tobytes()


def _write_frame(writer, stream, frame, number, fps):
    pixels = _nv12_frame(frame)
    with _object(_mfplat, "MFCreateMemoryBuffer", (c_uint32,), len(pixels)) as buffer:
        address = c_void_p()
        _method(buffer, 3, "Lock", (POINTER(c_void_p), c_void_p, c_void_p),
                byref(address), None, None)
        try:
            memmove(address, pixels, len(pixels))
        finally:
            _method(buffer, 4, "Unlock")
        _method(buffer, 6, "SetCurrentLength", (c_uint32,), len(pixels))
        with _object(_mfplat, "MFCreateSample") as sample:
            _method(sample, 42, "AddBuffer", (c_void_p,), buffer)
            start = number * 10_000_000 // fps
            end = (number + 1) * 10_000_000 // fps
            _method(sample, 36, "SetSampleTime", (c_int64,), start)
            _method(sample, 38, "SetSampleDuration", (c_int64,), end - start)
            _method(writer, 6, "WriteSample", (c_uint32, c_void_p), stream, sample)


def write_mp4(path, size, frames, fps):
    """Stream Pillow frames to a silent H.264 MP4."""
    initialize = _native(_ole32, "CoInitializeEx", c_void_p, c_uint32)
    uninitialize = _native(_ole32, "CoUninitialize", result=None)
    startup = _native(_mfplat, "MFStartup", c_uint32, c_uint32)
    shutdown = _native(_mfplat, "MFShutdown")
    # MF can also use an already-initialized apartment in a notebook kernel.
    result = initialize(None, 0)
    if result & 0xffffffff != 0x80010106:  # RPC_E_CHANGED_MODE
        _check(result, "CoInitializeEx")
    try:
        _check(startup(0x00020070, 0), "MFStartup")
        try:
            with _object(_mfreadwrite, "MFCreateSinkWriterFromURL",
                         (c_wchar_p, c_void_p, c_void_p), str(path), None, None) as writer:
                stream = c_uint32()
                with _media_type(_H264, size, fps, bitrate=5_000_000) as media:
                    _method(writer, 3, "AddStream", (c_void_p, POINTER(c_uint32)),
                            media, byref(stream))
                with _media_type(_NV12, size, fps) as media:
                    _method(writer, 4, "SetInputMediaType", (c_uint32, c_void_p, c_void_p),
                            stream.value, media, None)
                _method(writer, 5, "BeginWriting")
                for number, frame in enumerate(frames):
                    _write_frame(writer, stream.value, frame, number, fps)
                _method(writer, 11, "Finalize")
        finally:
            shutdown()
    finally:
        if result >= 0:
            uninitialize()
