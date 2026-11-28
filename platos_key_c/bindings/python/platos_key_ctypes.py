"""Zero-dependency stdlib-only ctypes bridge to libplatos_key (zero numpy/safetensors/torch).

Safety invariants:
  - Native key dimensions are immutable read-only properties queried from pk_get_info.
  - Input storage typecode ('f') and exact element lengths are validated before C calls.
  - Output element and byte counts are checked for overflow before allocating buffers.
  - close() synchronizes with in-flight calls via a Condition reader/writer gate.
  - Raw CPU pointer projection is isolated in `unsafe_project_raw_cpu_ptr` with explicit byte bounds.
"""
import array
import ctypes
import os
import sys
import threading

_INKLING_TAPS_WIDTH = 4 * 2304
_U32_MAX = 0xFFFFFFFF


class _PkError(ctypes.Structure):
    _fields_ = [("code", ctypes.c_int), ("message", ctypes.c_char * 256)]


class _PkLoadOpts(ctypes.Structure):
    _fields_ = [
        ("expected_sha256", ctypes.c_char_p),
        ("sidecar_json", ctypes.c_char_p),
        ("sidecar_json_len", ctypes.c_size_t),
        ("expected_in_dim", ctypes.c_uint32),
        ("max_header_bytes", ctypes.c_uint32),
        ("borrow_memory", ctypes.c_int32),
        ("skip_weight_finiteness_scan", ctypes.c_int32),
    ]


class _PkInfo(ctypes.Structure):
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


def _load_cdll(lib_path=None):
    lib = ctypes.CDLL(lib_path or os.environ.get("PLATOS_KEY_LIB", "libplatos_key.so"))
    lib.pk_load_file.argtypes = [
        ctypes.c_char_p,
        ctypes.POINTER(_PkLoadOpts),
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(_PkError),
    ]
    lib.pk_load_file.restype = ctypes.c_int
    lib.pk_free.argtypes = [ctypes.c_void_p]
    lib.pk_free.restype = None
    lib.pk_get_info.argtypes = [ctypes.c_void_p, ctypes.POINTER(_PkInfo)]
    lib.pk_get_info.restype = ctypes.c_int
    lib.pk_output_seq_len.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32]
    lib.pk_output_seq_len.restype = ctypes.c_uint32
    lib.pk_project_f32.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(_PkError),
    ]
    lib.pk_project_f32.restype = ctypes.c_int
    lib.pk_project_taps_f32.argtypes = lib.pk_project_f32.argtypes
    lib.pk_project_taps_f32.restype = ctypes.c_int
    lib.pk_project_pooled_f32.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_void_p,
        ctypes.POINTER(_PkError),
    ]
    lib.pk_project_pooled_f32.restype = ctypes.c_int
    return lib


def _check_u32(val, name, *, min_val=0):
    if not isinstance(val, int) or isinstance(val, bool) or val < min_val or val > _U32_MAX:
        raise ValueError(f"{name} must be an integer in [{min_val}, {_U32_MAX}], got {val!r}")
    return val


def _prepare_f32_source(buf):
    if isinstance(buf, array.array):
        if buf.typecode != "f" or buf.itemsize != 4:
            raise TypeError(f"Expected float32 array.array('f'), got typecode={buf.typecode!r} itemsize={buf.itemsize}")
        return buf
    if isinstance(buf, (bytes, bytearray, memoryview, int)):
        raise TypeError("Safe projection requires float32 array.array('f') or numeric sequence, not raw bytes/int")
    src = array.array("f", buf)
    if src.itemsize != 4:
        raise RuntimeError(f"Host float array itemsize {src.itemsize} != 4")
    return src


class PlatosKeyC:
    def __init__(self, path, expected_sha256=None, lib_path=None):
        self._cond = threading.Condition()
        self._in_flight = 0
        self._closed = False
        self._lib = _load_cdll(lib_path)
        self._h = ctypes.c_void_p()
        err = _PkError()
        opts = _PkLoadOpts(expected_sha256=expected_sha256.encode("ascii") if expected_sha256 else None)
        if self._lib.pk_load_file(os.fsencode(path), ctypes.byref(opts), ctypes.byref(self._h), ctypes.byref(err)) != 0:
            self._closed = True
            self._h = None
            raise RuntimeError(err.message.decode("utf-8", errors="replace"))
        info = _PkInfo()
        if self._lib.pk_get_info(self._h, ctypes.byref(info)) != 0 or info.d_in == 0 or info.d_out == 0:
            self._lib.pk_free(self._h)
            self._closed = True
            self._h = None
            raise RuntimeError("pk_get_info failed")
        self._d_in = int(info.d_in)
        self._d_out = int(info.d_out)
        self._pooled_d_in = int(info.pooled_d_in)
        self._pooled_d_out = int(info.pooled_d_out)
        self._sha256 = info.sha256.decode("ascii", errors="replace")
        self._target_id = info.target_id.decode("utf-8", errors="replace")
        self._info_bytes = bytes(info)

    @property
    def d_in(self):
        return self._d_in

    @property
    def d_out(self):
        return self._d_out

    @property
    def sha256(self):
        return self._sha256

    @property
    def target_id(self):
        return self._target_id

    @property
    def info(self):
        """Return a fresh copy of _PkInfo so mutations cannot corrupt wrapper dimensions."""
        return _PkInfo.from_buffer_copy(self._info_bytes)

    def _acquire(self):
        with self._cond:
            if self._closed or not self._h:
                raise RuntimeError("PlatosKeyC handle is closed")
            self._in_flight += 1
            return self._h

    def _release(self):
        with self._cond:
            self._in_flight -= 1
            if self._in_flight == 0:
                self._cond.notify_all()

    def project_f32(self, x_buf, seq_len, flags=0, taps=False):
        seq_len = _check_u32(seq_len, "seq_len", min_val=1)
        flags = _check_u32(flags, "flags", min_val=0)
        expected_in = seq_len * (_INKLING_TAPS_WIDTH if taps else self._d_in)
        if expected_in * 4 > sys.maxsize:
            raise OverflowError("Input buffer size exceeds addressable memory")
        src = _prepare_f32_source(x_buf)

        # Acquire a PEP-3118 exported buffer BEFORE length validation so concurrent
        # array.array resizes fail with BufferError and the C pointer remains pinned
        # through the C call return.
        with memoryview(src) as src_mv:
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
                    out_rows = int(self._lib.pk_output_seq_len(h, seq_len, flags))
                    if out_rows == 0:
                        raise OverflowError("Output sequence length overflow")
                    out_elems = out_rows * self._d_out
                    if out_elems * 4 > sys.maxsize:
                        raise OverflowError("Output buffer size exceeds addressable memory")
                    dst = array.array("f", [0.0]) * out_elems
                    with memoryview(dst) as dst_mv:
                        if dst_mv.format != "f" or dst_mv.itemsize != 4 or len(dst_mv) != out_elems or not dst_mv.c_contiguous:
                            raise RuntimeError("Allocated float32 output buffer invariant violated")
                        dst_c = (ctypes.c_float * out_elems).from_buffer(dst_mv)
                        try:
                            actual = ctypes.c_uint32()
                            err = _PkError()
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
                            if int(actual.value) != out_rows:
                                raise RuntimeError(f"Projected row count {actual.value} != expected {out_rows}")
                        finally:
                            del dst_c
                    return dst, int(actual.value), self._d_out
                finally:
                    self._release()
            finally:
                del src_c

    def unsafe_project_raw_cpu_ptr(self, in_ptr, in_nbytes, seq_len, out_ptr, out_nbytes, flags=0, taps=False):
        """Unsafe raw CPU pointer projection. Caller guarantees valid readable/writable host memory."""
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
            out_rows = int(self._lib.pk_output_seq_len(h, seq_len, flags))
            if out_rows == 0:
                raise OverflowError("Output sequence length overflow")
            req_out_bytes = out_rows * self._d_out * 4
            if out_nbytes < req_out_bytes:
                raise ValueError(f"out_nbytes {out_nbytes} < required {req_out_bytes}")
            actual = ctypes.c_uint32()
            err = _PkError()
            fn = self._lib.pk_project_taps_f32 if taps else self._lib.pk_project_f32
            if fn(h, in_ptr, seq_len, flags, out_ptr, ctypes.byref(actual), ctypes.byref(err)) != 0:
                raise RuntimeError(err.message.decode("utf-8", errors="replace"))
            if int(actual.value) != out_rows:
                raise RuntimeError(f"Projected row count {actual.value} != expected {out_rows}")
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
