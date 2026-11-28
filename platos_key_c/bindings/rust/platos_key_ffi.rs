// Zero-dependency Rust FFI binding over libplatos_key (std only).
//
// Safety invariants:
//   - Native dimensions are immutable private fields populated from pk_get_info.
//   - Raw C FFI declarations are isolated in a private `sys` module.
//   - An RwLock synchronizes explicit close() / Drop with in-flight projections.
//   - All slice and output buffer lengths use checked arithmetic before C calls.
//
// SPDX-License-Identifier: Apache-2.0

use std::ffi::{CStr, CString};
use std::os::raw::{c_char, c_int, c_void};
use std::ptr;
use std::sync::RwLock;

pub const PK_INKLING_HIDDEN_SIZE: usize = 2304;
pub const PK_INKLING_NUM_TAPS: usize = 4;

#[repr(C)]
pub struct PkError {
    pub code: c_int,
    pub message: [c_char; 256],
}

#[repr(C)]
pub struct PkLoadOptions {
    pub expected_sha256: *const c_char,
    pub sidecar_json: *const c_char,
    pub sidecar_json_len: usize,
    pub expected_in_dim: u32,
    pub max_header_bytes: u32,
    pub borrow_memory: i32,
    pub skip_weight_finiteness_scan: i32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PkInfo {
    pub layout: c_int,
    pub weight_dtype: c_int,
    pub d_in: u32,
    pub d_out: u32,
    pub svd_rank: u32,
    pub pooled_d_in: u32,
    pub pooled_d_out: u32,
    pub num_extra_branches: u32,
    pub prefix_tokens: u32,
    pub suffix_tokens: u32,
    pub num_tensors: u32,
    pub num_metadata: u32,
    pub file_size: u64,
    pub scale: f64,
    pub has_donor_mean: i32,
    pub has_target_mean: i32,
    pub has_per_layer_scale: i32,
    pub has_pooled_branch: i32,
    pub has_sink_embedding: i32,
    pub forbidden_coord_d2027_zero_masked: i32,
    pub sink_mode: c_int,
    pub pooled_donor_pooling: c_int,
    pub sha256: [c_char; 65],
    pub format: [c_char; 64],
    pub schema_version: [c_char; 96],
    pub target_id: [c_char; 64],
    pub tap_spec: [c_char; 64],
    pub method: [c_char; 64],
    pub donor_model: [c_char; 128],
    pub target_model: [c_char; 128],
    pub cartridge_id: [c_char; 128],
}

mod sys {
    use super::{c_char, c_int, c_void, PkError, PkInfo, PkLoadOptions};

    #[link(name = "platos_key")]
    extern "C" {
        pub fn pk_load_file(
            path: *const c_char,
            opts: *const PkLoadOptions,
            out_key: *mut *mut c_void,
            err: *mut PkError,
        ) -> c_int;
        pub fn pk_free(key: *mut c_void);
        pub fn pk_get_info(key: *const c_void, out_info: *mut PkInfo) -> c_int;
        pub fn pk_output_seq_len(key: *const c_void, in_seq_len: u32, flags: u32) -> u32;
        pub fn pk_project_f32(
            key: *const c_void,
            in_x: *const f32,
            seq_len: u32,
            flags: u32,
            out_y: *mut f32,
            out_seq_len: *mut u32,
            err: *mut PkError,
        ) -> c_int;
        pub fn pk_project_taps_f32(
            key: *const c_void,
            taps_l4h: *const f32,
            seq_len: u32,
            flags: u32,
            out_y: *mut f32,
            out_seq_len: *mut u32,
            err: *mut PkError,
        ) -> c_int;
    }
}

pub struct PlatosKey {
    raw: RwLock<*mut c_void>,
    d_in: u32,
    d_out: u32,
    info: PkInfo,
}

unsafe impl Send for PlatosKey {}
unsafe impl Sync for PlatosKey {}

fn err_to_string(err: &PkError) -> String {
    unsafe { CStr::from_ptr(err.message.as_ptr()) }
        .to_string_lossy()
        .into_owned()
}

impl PlatosKey {
    pub fn load(path: &str, expected_sha256: Option<&str>) -> Result<Self, String> {
        let c_path = CString::new(path).map_err(|e| e.to_string())?;
        let c_sha = match expected_sha256 {
            Some(s) => Some(CString::new(s).map_err(|e| e.to_string())?),
            None => None,
        };
        let opts = PkLoadOptions {
            expected_sha256: c_sha.as_ref().map_or(ptr::null(), |s| s.as_ptr()),
            sidecar_json: ptr::null(),
            sidecar_json_len: 0,
            expected_in_dim: 0,
            max_header_bytes: 0,
            borrow_memory: 0,
            skip_weight_finiteness_scan: 0,
        };
        let mut raw: *mut c_void = ptr::null_mut();
        let mut err = PkError { code: 0, message: [0; 256] };
        let rc = unsafe { sys::pk_load_file(c_path.as_ptr(), &opts, &mut raw, &mut err) };
        if rc != 0 || raw.is_null() {
            return Err(err_to_string(&err));
        }
        let mut info: PkInfo = unsafe { std::mem::zeroed() };
        let irc = unsafe { sys::pk_get_info(raw, &mut info) };
        if irc != 0 || info.d_in == 0 || info.d_out == 0 {
            unsafe { sys::pk_free(raw) };
            return Err("pk_get_info failed".to_string());
        }
        Ok(Self {
            raw: RwLock::new(raw),
            d_in: info.d_in,
            d_out: info.d_out,
            info,
        })
    }

    pub fn d_in(&self) -> u32 {
        self.d_in
    }

    pub fn d_out(&self) -> u32 {
        self.d_out
    }

    pub fn info(&self) -> PkInfo {
        self.info
    }

    pub fn close(&self) {
        if let Ok(mut guard) = self.raw.write() {
            let ptr_val = *guard;
            if !ptr_val.is_null() {
                *guard = ptr::null_mut();
                unsafe { sys::pk_free(ptr_val) };
            }
        }
    }

    pub fn project_f32(&self, in_x: &[f32], seq_len: u32, flags: u32) -> Result<(Vec<f32>, u32), String> {
        if seq_len == 0 {
            return Err("seq_len must be >= 1".to_string());
        }
        let expected_in = (seq_len as usize)
            .checked_mul(self.d_in as usize)
            .ok_or_else(|| "input element count overflow".to_string())?;
        if in_x.len() != expected_in {
            return Err("input slice length mismatch".to_string());
        }
        let guard = self.raw.read().map_err(|_| "lock poisoned".to_string())?;
        if guard.is_null() {
            return Err("PlatosKey handle is closed".to_string());
        }
        let out_rows = unsafe { sys::pk_output_seq_len(*guard, seq_len, flags) };
        if out_rows == 0 {
            return Err("output sequence length overflow".to_string());
        }
        let out_elems = (out_rows as usize)
            .checked_mul(self.d_out as usize)
            .ok_or_else(|| "output element count overflow".to_string())?;
        out_elems
            .checked_mul(std::mem::size_of::<f32>())
            .ok_or_else(|| "output byte count overflow".to_string())?;
        let mut out = vec![0.0f32; out_elems];
        let mut actual = 0u32;
        let mut err = PkError { code: 0, message: [0; 256] };
        let rc = unsafe {
            sys::pk_project_f32(*guard, in_x.as_ptr(), seq_len, flags, out.as_mut_ptr(), &mut actual, &mut err)
        };
        if rc != 0 {
            return Err(err_to_string(&err));
        }
        if actual != out_rows {
            return Err("projected row count mismatch".to_string());
        }
        Ok((out, actual))
    }

    pub fn project_taps_f32(&self, taps_l4h: &[f32], seq_len: u32, flags: u32) -> Result<(Vec<f32>, u32), String> {
        if seq_len == 0 {
            return Err("seq_len must be >= 1".to_string());
        }
        let expected_in = (seq_len as usize)
            .checked_mul(PK_INKLING_NUM_TAPS)
            .and_then(|v| v.checked_mul(PK_INKLING_HIDDEN_SIZE))
            .ok_or_else(|| "taps element count overflow".to_string())?;
        if taps_l4h.len() != expected_in {
            return Err("taps slice length mismatch".to_string());
        }
        let guard = self.raw.read().map_err(|_| "lock poisoned".to_string())?;
        if guard.is_null() {
            return Err("PlatosKey handle is closed".to_string());
        }
        let out_rows = unsafe { sys::pk_output_seq_len(*guard, seq_len, flags) };
        if out_rows == 0 {
            return Err("output sequence length overflow".to_string());
        }
        let out_elems = (out_rows as usize)
            .checked_mul(self.d_out as usize)
            .ok_or_else(|| "output element count overflow".to_string())?;
        out_elems
            .checked_mul(std::mem::size_of::<f32>())
            .ok_or_else(|| "output byte count overflow".to_string())?;
        let mut out = vec![0.0f32; out_elems];
        let mut actual = 0u32;
        let mut err = PkError { code: 0, message: [0; 256] };
        let rc = unsafe {
            sys::pk_project_taps_f32(
                *guard,
                taps_l4h.as_ptr(),
                seq_len,
                flags,
                out.as_mut_ptr(),
                &mut actual,
                &mut err,
            )
        };
        if rc != 0 {
            return Err(err_to_string(&err));
        }
        if actual != out_rows {
            return Err("projected row count mismatch".to_string());
        }
        Ok((out, actual))
    }
}

impl Drop for PlatosKey {
    fn drop(&mut self) {
        self.close();
    }
}
