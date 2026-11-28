"""Thin stdlib-only ctypes shim for ComfyUI/Diffusers hosts over libplatos_key (zero numpy/safetensors/torch).

Safety invariants:
  - Queries immutable native d_in / d_out from pk_get_info on load; never trusts caller d_out.
  - Validates float32 array.array('f') storage type and exact input/output sizes before C calls.
  - Isolates raw host CPU pointer projection in `unsafe_project_raw_cpu_ptr` with explicit byte bounds.
  - Synchronizes close() with in-flight calls via a Condition reader/writer gate.
"""
import array
import ctypes
import os
import sys
import threading

_INKLING_TAPS_WIDTH = 4 * 2304
_U32_MAX = 0xFFFFFFFF


class _Err(ctypes.Structure):
    _fields_ = [("code", ctypes.c_int), ("message", ctypes.c_char * 256)]


class _Info(ctypes.Structure):
    _fields_ = [
        ("layout", ctypes.c_int),
        ("weight_dtype", ctypes.c_int),
        ("d_in", ctypes.c_uint32),
        ("d_out", ctypes.c_uint32),
        ("svd_rank", ctypes.c_uint32),
        ("pooled_d_in", ctypes.c_uint32),
        ("pooled_d_out", ctypes.c_uint32),
        ("num_extra_branches", ctypes.c_uint32),
        ("prefix_tokens", ctypes.c_uint32),
        ("suffix_tokens", ctypes.c_uint32),
        ("num_tensors", ctypes.c_uint32),
        ("num_metadata", ctypes.c_uint32),
        ("file_size", ctypes.c_uint64),
        ("scale", ctypes.c_double),
        ("has_donor_mean", ctypes.c_int32),
        ("has_target_mean", ctypes.c_int32),
        ("has_per_layer_scale", ctypes.c_int32),
        ("has_pooled_branch", ctypes.c_int32),
        ("has_sink_embedding", ctypes.c_int32),
        ("forbidden_coord_d2027_zero_masked", ctypes.c_int32),
        ("sink_mode", ctypes.c_int),
        ("pooled_donor_pooling", ctypes.c_int),
        ("sha256", ctypes.c_char * 65),
        ("format", ctypes.c_char * 64),
        ("schema_version", ctypes.c_char * 96),
        ("target_id", ctypes.c_char * 64),
        ("tap_spec", ctypes.c_char * 64),
        ("method", ctypes.c_char * 64),
        ("donor_model", ctypes.c_char * 128),
        ("target_model", ctypes.c_char * 128),
        ("cartridge_id", ctypes.c_char * 128),
    ]


def _find_lib(lib_path=None):
    if lib_path:
        return lib_path
    if os.environ.get("PLATOS_KEY_LIB"):
        return os.environ["PLATOS_KEY_LIB"]
    ext = ".dll" if sys.platform == "win32" else (".dylib" if sys.platform == "darwin" else ".so")
    here = os.path.dirname(os.path.abspath(__file__))
    cand = os.path.normpath(os.path.join(here, "..", "..", "..", "platos_key_c", "build", f"libplatos_key{ext}"))
    return cand if os.path.isfile(cand) else f"libplatos_key{ext}"


def _check_u32(val, name, *, min_val=0):
    if not isinstance(val, int) or isinstance(val, bool) or val < min_val or val > _U32_MAX:
        raise ValueError(f"{name} must be an integer in [{min_val}, {_U32_MAX}], got {val!r}")
    return val


class NativePlatosKey:
    def __init__(self, key_path, lib_path=None):
        self._cond = threading.Condition()
        self._in_flight = 0
        self._closed = False
        self._lib = ctypes.CDLL(_find_lib(lib_path))
        self._lib.pk_load_file.argtypes = [ctypes.c_char_p, ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(_Err)]
        self._lib.pk_load_file.restype = ctypes.c_int
        self._lib.pk_free.argtypes = [ctypes.c_void_p]
        self._lib.pk_free.restype = None
        self._lib.pk_get_info.argtypes = [ctypes.c_void_p, ctypes.POINTER(_Info)]
        self._lib.pk_get_info.restype = ctypes.c_int
        self._lib.pk_output_seq_len.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32]
        self._lib.pk_output_seq_len.restype = ctypes.c_uint32
        self._lib.pk_project_f32.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.POINTER(_Err),
        ]
        self._lib.pk_project_f32.restype = ctypes.c_int
        self._lib.pk_project_taps_f32.argtypes = self._lib.pk_project_f32.argtypes
        self._lib.pk_project_taps_f32.restype = ctypes.c_int

        self._h, err = ctypes.c_void_p(), _Err()
        if self._lib.pk_load_file(os.fsencode(key_path), None, ctypes.byref(self._h), ctypes.byref(err)) != 0:
            self._closed = True
            self._h = None
            raise RuntimeError(err.message.decode("utf-8", errors="replace"))
        info = _Info()
        if self._lib.pk_get_info(self._h, ctypes.byref(info)) != 0 or info.d_in == 0 or info.d_out == 0:
            self._lib.pk_free(self._h)
            self._closed = True
            self._h = None
            raise RuntimeError("pk_get_info failed")
        self._d_in = int(info.d_in)
        self._d_out = int(info.d_out)
        self._sha256 = info.sha256.decode("ascii", errors="replace")

    @property
    def d_in(self):
        return self._d_in

    @property
    def d_out(self):
        return self._d_out

    @property
    def sha256(self):
        return self._sha256

    def _acquire(self):
        with self._cond:
            if self._closed or not self._h:
                raise RuntimeError("NativePlatosKey handle is closed")
            self._in_flight += 1
            return self._h

    def _release(self):
        with self._cond:
            self._in_flight -= 1
            if self._in_flight == 0:
                self._cond.notify_all()

    def project(self, x_array, seq_len, d_out=None, *, flags=0, taps=False):
        """Safe projection on validated float32 array.array('f') using native immutable dimensions.

        Preserves the legacy positional ``project(x_array, seq_len, d_out)`` array form
        by validating optional ``d_out`` against the immutable native ``self.d_out``.
        ``flags`` and ``taps`` are keyword-only so positional ``d_out`` can never be
        silently interpreted as projection flags. Raw integer pointers are explicitly
        rejected; use ``unsafe_project_raw_cpu_ptr`` for raw host CPU pointers.
        """
        if isinstance(x_array, int):
            raise TypeError(
                "project() rejects raw integer pointers; pass a float32 array.array('f') "
                "or call unsafe_project_raw_cpu_ptr(in_ptr, in_nbytes, seq_len, out_ptr, out_nbytes)"
            )
        seq_len = _check_u32(seq_len, "seq_len", min_val=1)
        if d_out is not None:
            d_out = _check_u32(d_out, "d_out", min_val=1)
            if d_out != self._d_out:
                raise ValueError(f"d_out {d_out} != immutable native key d_out {self._d_out}")
        flags = _check_u32(flags, "flags", min_val=0)
        if not isinstance(x_array, array.array) or x_array.typecode != "f" or x_array.itemsize != 4:
            raise TypeError("project() requires a validated float32 array.array('f'); use unsafe_project_raw_cpu_ptr for raw pointers")
        expected_in = seq_len * (_INKLING_TAPS_WIDTH if taps else self._d_in)
        if expected_in * 4 > sys.maxsize:
            raise OverflowError("Input buffer size exceeds addressable memory")

        # Acquire a PEP-3118 exported buffer BEFORE length validation so concurrent
        # array.array resizes fail with BufferError and the C pointer remains pinned
        # through the C call return.
        with memoryview(x_array) as src_mv:
            if src_mv.format != "f" or src_mv.itemsize != 4 or src_mv.ndim != 1 or not src_mv.c_contiguous:
                raise TypeError(
                    f"Expected contiguous 1-D float32 buffer, got format={src_mv.format!r} itemsize={src_mv.itemsize}"
                )
            if len(src_mv) != expected_in:
                raise ValueError(f"Input length {len(src_mv)} != expected {expected_in}")
            src_c = (ctypes.c_float * expected_in).from_buffer(src_mv)
            try:
                h = self._acquire()
                try:
                    rows = int(self._lib.pk_output_seq_len(h, seq_len, flags))
                    if rows == 0:
                        raise OverflowError("Output sequence length overflow")
                    out_elems = rows * self._d_out
                    if out_elems * 4 > sys.maxsize:
                        raise OverflowError("Output buffer size exceeds addressable memory")
                    dst = array.array("f", [0.0]) * out_elems
                    with memoryview(dst) as dst_mv:
                        if dst_mv.format != "f" or dst_mv.itemsize != 4 or len(dst_mv) != out_elems or not dst_mv.c_contiguous:
                            raise RuntimeError("Allocated float32 output buffer invariant violated")
                        dst_c = (ctypes.c_float * out_elems).from_buffer(dst_mv)
                        try:
                            actual, err = ctypes.c_uint32(), _Err()
                            fn = self._lib.pk_project_taps_f32 if taps else self._lib.pk_project_f32
                            rc = fn(
                                h,
                                ctypes.byref(src_c),
                                seq_len,
                                flags,
                                ctypes.byref(dst_c),
                                ctypes.byref(actual),
                                ctypes.byref(err),
                            )
                            if rc != 0:
                                raise RuntimeError(err.message.decode("utf-8", errors="replace"))
                            if int(actual.value) != rows:
                                raise RuntimeError(f"Projected row count {actual.value} != expected {rows}")
                        finally:
                            del dst_c
                    return int(actual.value), dst
                finally:
                    self._release()
            finally:
                del src_c

    def unsafe_project_raw_cpu_ptr(self, in_ptr, in_nbytes, seq_len, out_ptr, out_nbytes, flags=0, taps=False):
        """Unsafe raw host CPU pointer projection with explicit byte-cap validation."""
        seq_len = _check_u32(seq_len, "seq_len", min_val=1)
        flags = _check_u32(flags, "flags", min_val=0)
        if not isinstance(in_ptr, int) or in_ptr <= 0 or not isinstance(out_ptr, int) or out_ptr <= 0:
            raise ValueError("in_ptr and out_ptr must be positive integer host CPU addresses")
        if not isinstance(in_nbytes, int) or not isinstance(out_nbytes, int) or in_nbytes < 0 or out_nbytes < 0:
            raise ValueError("in_nbytes and out_nbytes must be non-negative integers")
        req_in_bytes = seq_len * (_INKLING_TAPS_WIDTH if taps else self._d_in) * 4
        if in_nbytes < req_in_bytes:
            raise ValueError(f"in_nbytes {in_nbytes} < required {req_in_bytes}")

        h = self._acquire()
        try:
            rows = int(self._lib.pk_output_seq_len(h, seq_len, flags))
            if rows == 0:
                raise OverflowError("Output sequence length overflow")
            req_out_bytes = rows * self._d_out * 4
            if out_nbytes < req_out_bytes:
                raise ValueError(f"out_nbytes {out_nbytes} < required {req_out_bytes}")
            actual, err = ctypes.c_uint32(), _Err()
            fn = self._lib.pk_project_taps_f32 if taps else self._lib.pk_project_f32
            if fn(h, in_ptr, seq_len, flags, out_ptr, ctypes.byref(actual), ctypes.byref(err)) != 0:
                raise RuntimeError(err.message.decode("utf-8", errors="replace"))
            if int(actual.value) != rows:
                raise RuntimeError(f"Projected row count {actual.value} != expected {rows}")
            return int(actual.value)
        finally:
            self._release()

    def close(self):
        cond = getattr(self, "_cond", None)
        if cond is None:
            return
        with cond:
            if self._closed:
                return
            self._closed = True
            while self._in_flight > 0:
                cond.wait()
            h = self._h
            self._h = None
        if h:
            self._lib.pk_free(h)

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()

    __del__ = close
