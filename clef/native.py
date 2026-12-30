"""One DS4 engine and one serialized Metal prefill session."""
import ctypes as C
import os
from contextlib import contextmanager
from pathlib import Path

import numpy as np


class Tokens(C.Structure):
    _fields_ = [("v", C.POINTER(C.c_int)), ("len", C.c_int), ("cap", C.c_int)]


def _bind(lib, name, restype, *args):
    fn = getattr(lib, name)
    fn.argtypes, fn.restype = args, restype
    return fn


class Engine:
    def __init__(self, path: Path, context: int):
        lib = C.CDLL(str(Path(__file__).with_name("libds4-clef.dylib")))
        handle, i32 = C.c_void_p, C.c_int
        ptr = C.POINTER(handle)
        array = np.ctypeslib.ndpointer(dtype=np.float32, flags=("C_CONTIGUOUS", "WRITEABLE"))
        start = _bind(lib, "ds4_clef_open", i32, C.c_char_p, i32, ptr, ptr)
        self._rows = _bind(lib, "ds4_engine_clef_rows", C.c_bool, handle, C.POINTER(i32),
                           i32, array, C.c_size_t)
        self._prefill = _bind(lib, "ds4_session_clef_prefill", i32, handle, C.POINTER(Tokens),
                              C.POINTER(i32), i32, handle, C.c_size_t, array, C.c_size_t,
                              C.c_char_p, C.c_size_t)
        self._images = _bind(lib, "ds4_clef_images", handle)
        self._image = _bind(lib, "ds4_clef_image", i32, handle, handle, i32, C.c_char_p,
                            C.c_size_t, i32, C.c_char_p, C.c_size_t)
        self._release = _bind(lib, "ds4_clef_images_free", None, handle)
        has_vision = _bind(lib, "ds4_engine_has_vision", C.c_bool, handle)
        self._free = _bind(lib, "ds4_session_free", None, handle)
        self._close = _bind(lib, "ds4_engine_close", None, handle)
        self.engine, self.session = handle(), handle()
        self.max_ctx = context
        if start(os.fsencode(path), context, C.byref(self.engine), C.byref(self.session)):
            raise RuntimeError("expected a converted BF16 Cloudflare/clef-2 model on Metal")
        self.vision = has_vision(self.engine)

    def close(self):
        self._free(self.session)
        self._close(self.engine)

    @contextmanager
    def images(self, items):
        if not items:
            yield None
            return
        if not self.vision or len(items) > 4:
            raise ValueError("expected a vision encoder and at most four images")
        images = self._images()
        if not images:
            raise MemoryError("cannot allocate image spans")
        try:
            yield images
        finally:
            self._release(images)

    def append_image(self, ids, images, index, data):
        error = C.create_string_buffer(512)
        n = self._image(self.engine, images, index, data, len(data), len(ids) + 1,
                        error, len(error))
        if n <= 0:
            raise ValueError(error.value.decode() or "could not encode image")
        if len(ids) + n + 2 > self.max_ctx:
            raise ValueError("images exceed the configured context")
        # Clef-2 vision_start, image_pad, vision_end.
        ids.extend([248053, *([248056] * n), 248054])

    def _read(self, ids, spans, shape, images=None, count=0):
        if len(ids) > self.max_ctx:
            raise ValueError("input exceeds the configured context")
        tokens = Tokens((C.c_int * len(ids))(*ids), len(ids), len(ids))
        bounds = (C.c_int * (len(spans) * 2))(*(p for span in spans for p in span))
        out = np.empty(shape, dtype=np.float32)
        error = C.create_string_buffer(512)
        if self._prefill(self.session, C.byref(tokens), bounds if spans else None,
                         len(spans), images, count, out, out.size, error, len(error)):
            raise RuntimeError(error.value.decode())
        return out

    def clef_pointer_scores(self, ids, spans):
        start, stop = spans[0]
        return self._read(ids, spans, (160, len(spans) - 1, 4, stop - start))

    def clef_features(self, ids, options, images, count):
        hidden = self._read(ids, [], (len(ids), 2048), images, count)
        lexical = np.empty((len(options), 2048), dtype=np.float32)
        tokens = (C.c_int * len(options))(*options)
        if not self._rows(self.engine, tokens, len(options), lexical, lexical.size):
            raise RuntimeError("cannot read lexical rows")
        return hidden, lexical
