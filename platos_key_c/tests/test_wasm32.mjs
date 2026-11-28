#!/usr/bin/env node
// Standalone WebAssembly execution verification for freestanding libplatos_key.wasm (ZERO imports/WASI).
import fs from "node:fs";
import assert from "node:assert/strict";

const wasmPath = process.argv[2] || "build/libplatos_key.wasm";
const wasmBytes = fs.readFileSync(wasmPath);
const { instance } = await WebAssembly.instantiate(wasmBytes, {});
const ex = instance.exports;
const mem = ex.memory;

assert.equal(ex.pk_abi_version(), 1);

// 0. Regression (P1.1): WASM pk_malloc must reject alignment wrap near 32-bit SIZE_MAX
assert.equal(ex.pk_alloc(0xfffffff8), 0, "pk_alloc(0xfffffff8) must fail closed on alignment wrap");
assert.equal(ex.pk_alloc(0xffffffff), 0, "pk_alloc(0xffffffff) must fail closed on alignment wrap");
assert.equal(ex.pk_alloc(0x7fffffff), 0, "pk_alloc(0x7fffffff) must fail closed on heap limit");

// 1. Verify built-in SHA-256 inside WASM ("abc")
const msgPtr = ex.pk_alloc(3);
assert.notEqual(msgPtr, 0);
new Uint8Array(mem.buffer, msgPtr, 3).set([0x61, 0x62, 0x63]);
const hexPtr = ex.pk_alloc(65);
ex.pk_sha256_bytes(msgPtr, 3, 0, hexPtr);
const shaHex = new TextDecoder().decode(new Uint8Array(mem.buffer, hexPtr, 64));
assert.equal(shaHex, "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
ex.pk_dealloc(msgPtr);
ex.pk_dealloc(hexPtr);

// 2. Build an in-memory safetensors Plato's Key and run pk_load_memory + pk_project_f32 inside WASM
const hdrObj = {
  __metadata__: { format: "platos_key_v2", target_id: "wasm_test" },
  R: { dtype: "F32", shape: [2, 2], data_offsets: [0, 16] },
  donor_mean: { dtype: "F32", shape: [2], data_offsets: [16, 24] },
  target_mean: { dtype: "F32", shape: [2], data_offsets: [24, 32] },
  scale: { dtype: "F32", shape: [1], data_offsets: [32, 36] },
};
const hdrBytes = new TextEncoder().encode(JSON.stringify(hdrObj));
const totalLen = 8 + hdrBytes.length + 36;
const stPtr = ex.pk_alloc(totalLen);
const dv = new DataView(mem.buffer, stPtr, totalLen);
dv.setBigUint64(0, BigInt(hdrBytes.length), true);
new Uint8Array(mem.buffer, stPtr + 8, hdrBytes.length).set(hdrBytes);
const dataOff = 8 + hdrBytes.length;
const floats = [
  1.0, 2.0, 3.0, -1.0, // R [2,2]
  0.5, -0.5,           // donor_mean
  10.0, 20.0,          // target_mean
  2.0,                 // scale
];
floats.forEach((v, i) => dv.setFloat32(dataOff + i * 4, v, true));

const keyOutPtr = ex.pk_alloc(4);
const rcLoad = ex.pk_load_memory(stPtr, totalLen, 0, keyOutPtr, 0);
assert.equal(rcLoad, 0);
const keyHandle = new DataView(mem.buffer).getUint32(keyOutPtr, true);
assert.notEqual(keyHandle, 0);

// x = [1.5, 0.5] -> centered = [1.0, 1.0] -> @ R = [4.0, 1.0] -> *2 + [10,20] = [18.0, 22.0]
const xPtr = ex.pk_alloc(8);
const yPtr = ex.pk_alloc(8);
new DataView(mem.buffer).setFloat32(xPtr, 1.5, true);
new DataView(mem.buffer).setFloat32(xPtr + 4, 0.5, true);
const rcProj = ex.pk_project_f32(keyHandle, xPtr, 1, 0, yPtr, 0, 0);
assert.equal(rcProj, 0);
const y0 = new DataView(mem.buffer).getFloat32(yPtr, true);
const y1 = new DataView(mem.buffer).getFloat32(yPtr + 4, true);
assert.equal(y0, 18.0);
assert.equal(y1, 22.0);

// 3. Regression (P1.1 32-bit size_t limits inside wasm32):
// seq_len=0x20000001, d_in=2 => elems=0x40000002 fits in uint32/size_t, but elems * sizeof(double) wraps 32-bit size_t!
const rcOvProj = ex.pk_project_f32(keyHandle, xPtr, 0x20000001, 0, yPtr, 0, 0);
assert.equal(rcOvProj, -8, "32-bit byte-mul overflow in pk_project_f32 must return PK_ERR_OVERFLOW (-8)");

// seq_len=0x40000001, d_out=2 => elems=0x80000002 fits in uint32, elems*4 wraps 32-bit size_t in pk_project_to_fp16_le!
const rcOvFp16 = ex.pk_project_to_fp16_le(keyHandle, xPtr, 0x40000001, 0, yPtr, 0, 0);
assert.equal(rcOvFp16, -8, "32-bit byte-mul overflow in pk_project_to_fp16_le must return PK_ERR_OVERFLOW (-8)");

// Padding round-up wrap near UINT32_MAX: seq_len=0xfffffff5, pad_multiple=80, out_row_cap=100
const rcOvPad = ex.pk_apply_padding_f32(xPtr, 0xfffffff5, 2, 1, 80, 80, 0, 0.0, yPtr, 100, 0, 0, 0);
assert.equal(rcOvPad, -8, "padding round-up wrap must return PK_ERR_OVERFLOW (-8)");

ex.pk_free(keyHandle);
ex.pk_dealloc(keyOutPtr);
ex.pk_dealloc(xPtr);
ex.pk_dealloc(yPtr);
ex.pk_dealloc(stPtr);

console.log(JSON.stringify({
  wasm_path: wasmPath,
  wasm_bytes: wasmBytes.length,
  wasm_imports: WebAssembly.Module.imports(new WebAssembly.Module(wasmBytes)).length,
  sha256_abc_ok: true,
  safetensors_load_and_project_ok: true,
  wasm32_overflow_guards_ok: true,
  projected_y: [y0, y1],
}));
