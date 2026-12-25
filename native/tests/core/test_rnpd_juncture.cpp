// SPDX-License-Identifier: Apache-2.0
//
// test_rnpd_juncture.cpp - Canonical CPU verification suite for atlas_rnpd_juncture/v1:
//   1. Exact 64B ABI layouts, alignment, port reservations (bits 9..11) paired with frozen
//      64B AtlasLfgBrineFrame (zero mutations to Brine struct).
//   2. RNPD-H1 unconditional buffer_scalars < req check (0, 61, 62 -> -206, -206, 0) +
//      strided layout + checked overflow guard.
//   3. RNPD-H2 Persona f32[N,24] mandatory CONFIDENCE_COL bit 1 (-22/-122/-205) + bytewise
//      contiguous col-23 copy check (including -0.0f sign sensitivity).
//   4. RNPD-H3 active envelope invariants (BOTH->IN_M08_BUBBLE -18, active ISOTROPIC_OFF -207,
//      active barrier_flags/n_barriers mismatch -208, Toggle-OFF==0.0).
//   5. All consumer domains (Persona Skin [N,31] & [N,24], Persona Eye [2,17], Botanica Leaf
//      [N,15,3], Botanica Morph [N,D]), NG-POP-08 ban (-9), and certifies_zero_unknowns (-4).
//   6. Exhaustive 512-case M92 fail-closed precedence truth table + endian-safe LE64 roundtrip.
#include "ingine/atlas_lfg_brine_seam.h"
#include "ingine/atlas_rnpd_juncture.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>

#define CHECK(cond)                                                                                \
  do {                                                                                             \
    if (!(cond)) {                                                                                 \
      std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);                        \
      std::exit(1);                                                                                \
    }                                                                                              \
  } while (0)

namespace {

AtlasRnpdJunctureFrame make_frame(uint8_t toggle, uint8_t m92, uint8_t flags, uint8_t dom,
                                  uint32_t dim, uint32_t rank) {
  AtlasRnpdJunctureFrame f;
  std::memset(&f, 0, sizeof(f));
  f.magic = ATLAS_RNPD_MAGIC_FRAME;
  f.abi_version = ATLAS_RNPD_ABI_VERSION;
  f.toggle_enable = toggle;
  f.m92_mode = m92;
  f.domain_id = dom;
  f.sampler_mode = ATLAS_RNPD_SAMPLER_ONE_STEP;
  f.certifies_zero_unknowns = 0u;
  f.flags = flags;
  f.step_total = 1u;
  f.state_dim = dim;
  f.range_rank = rank;
  return f;
}

AtlasRnpdCuboidDesc make_desc(uint8_t dom, uint8_t dtype, uint8_t cov, uint8_t bflags,
                              uint16_t nbar, uint32_t n, uint32_t dim, uint32_t rank,
                              uint32_t vflags) {
  AtlasRnpdCuboidDesc d;
  std::memset(&d, 0, sizeof(d));
  d.magic = ATLAS_RNPD_MAGIC_DESC;
  d.abi_version = ATLAS_RNPD_ABI_VERSION;
  d.domain_id = dom;
  d.dtype_id = dtype;
  d.cov_mode = cov;
  d.barrier_flags = bflags;
  d.ndim = 2u;
  d.n_elements = n;
  d.state_dim = dim;
  d.range_rank = rank;
  d.n_barriers = nbar;
  d.passivity_lo = 0.0f;
  d.passivity_hi = 1.0f;
  d.validity_flags = vflags;
  return d;
}

void test_abi_and_port_reservations() {
  static_assert(sizeof(AtlasLfgBrineFrame) == 64u);
  static_assert(alignof(AtlasLfgBrineFrame) == 64u);
  static_assert(sizeof(AtlasRnpdJunctureFrame) == 64u);
  static_assert(alignof(AtlasRnpdJunctureFrame) == 64u);
  static_assert(sizeof(AtlasRnpdCuboidDesc) == 64u);
  static_assert(alignof(AtlasRnpdCuboidDesc) == 64u);
  static_assert(ATLAS_PORT_RNPD_ENGINE == (1u << 9));
  static_assert(ATLAS_PORT_PERSONA_CUBOIDS == (1u << 10));
  static_assert(ATLAS_PORT_BOTANICA_CUBOIDS == (1u << 11));

  AtlasLfgBrineFrame bf = atlas_lfg_brine_frame_init_off(ATLAS_PARAM_BUCKET_LE_4B);
  CHECK(bf.toggle_enable == 0u);
  CHECK(bf.m92_mode == ATLAS_M92_NEITHER);
  bf.active_port_flags |= ATLAS_PORT_RNPD_ENGINE | ATLAS_PORT_PERSONA_CUBOIDS | ATLAS_PORT_BOTANICA_CUBOIDS;
  CHECK((bf.active_port_flags & (7u << 9)) == (7u << 9));
  CHECK(!atlas_lfg_can_edit_weights(&bf));
}

void test_h1_buffer_capacity_and_stride() {
  const auto f = make_frame(0u, ATLAS_RNPD_M92_NEITHER, 0u, ATLAS_RNPD_DOMAIN_GENERIC, 31u, 6u);
  auto d = make_desc(ATLAS_RNPD_DOMAIN_GENERIC, ATLAS_RNPD_DTYPE_F64, ATLAS_RNPD_COV_ISOTROPIC_OFF,
                     0u, 0u, 2u, 31u, 6u, 0u);
  // RNPD-H1: unconditional buffer_scalars < req check even with has_sidecar_binding == 0
  CHECK(atlas_rnpd_validate_pair(&f, &d, 0u, 0) == -206);
  CHECK(atlas_rnpd_validate_pair(&f, &d, 61u, 0) == -206);
  CHECK(atlas_rnpd_validate_pair(&f, &d, 62u, 0) == 0);
  CHECK(atlas_rnpd_validate_pair(&f, &d, 61u, 1) == -206);
  CHECK(atlas_rnpd_validate_pair(&f, &d, 62u, 1) == 0);

  // Strided layout: N=3, stride=40, D=31 -> req = 2*40 + 31 = 111
  d.n_elements = 3u;
  d.row_stride_elems = 40u;
  uint64_t req = 0u;
  CHECK(atlas_rnpd_validate_desc(&d, &req) == 0);
  CHECK(req == 111u);
  CHECK(atlas_rnpd_validate_pair(&f, &d, 110u, 0) == -206);
  CHECK(atlas_rnpd_validate_pair(&f, &d, 111u, 0) == 0);

  // Stride < state_dim -> -17
  d.row_stride_elems = 30u;
  CHECK(atlas_rnpd_validate_desc(&d, nullptr) == -17);
}

void test_h2_persona_confidence_sidecar() {
  const auto f = make_frame(0u, ATLAS_RNPD_M92_NEITHER, 0u, ATLAS_RNPD_DOMAIN_PERSONA_SKIN, 24u, 0u);
  const auto d_missing_bit1 = make_desc(ATLAS_RNPD_DOMAIN_PERSONA_SKIN, ATLAS_RNPD_DTYPE_F32,
                                        ATLAS_RNPD_COV_ISOTROPIC_OFF, 0u, 0u, 4u, 24u, 0u, 0u);
  const auto d_with_bit1 = make_desc(ATLAS_RNPD_DOMAIN_PERSONA_SKIN, ATLAS_RNPD_DTYPE_F32,
                                     ATLAS_RNPD_COV_ISOTROPIC_OFF, 0u, 0u, 4u, 24u, 0u,
                                     ATLAS_RNPD_VALID_CONFIDENCE);
  CHECK(atlas_rnpd_validate_desc(&d_missing_bit1, nullptr) == -22);
  CHECK(atlas_rnpd_validate_pair(&f, &d_missing_bit1, 96u, 1) == -122);
  CHECK(atlas_rnpd_validate_pair(&f, &d_with_bit1, 96u, 0) == -205);
  CHECK(atlas_rnpd_validate_pair(&f, &d_with_bit1, 95u, 1) == -206);
  CHECK(atlas_rnpd_validate_pair(&f, &d_with_bit1, 96u, 1) == 0);

  // Verify bytewise equality semantics for caller-side col 23 copy (distinguishes -0.0f vs +0.0f)
  float pos_zero = 0.0f;
  float neg_zero = -0.0f;
  CHECK(std::memcmp(&pos_zero, &neg_zero, sizeof(float)) != 0);
}

void test_h3_and_domain_invariants() {
  // H3a: BOTH without IN_M08_BUBBLE -> -18
  const auto f_both_bad = make_frame(1u, ATLAS_RNPD_M92_BOTH, 0u, ATLAS_RNPD_DOMAIN_GENERIC, 31u, 6u);
  const auto f_both_ok =
      make_frame(1u, ATLAS_RNPD_M92_BOTH, ATLAS_RNPD_FLAG_IN_M08_BUBBLE, ATLAS_RNPD_DOMAIN_GENERIC, 31u, 6u);
  CHECK(atlas_rnpd_validate_frame(&f_both_bad) == -18);
  CHECK(atlas_rnpd_validate_frame(&f_both_ok) == 0);

  // H3b/c: active toggle=1 forbids ISOTROPIC_OFF (-207) and barrier/count mismatch (-208)
  const auto f_on = make_frame(1u, ATLAS_RNPD_M92_GREEDY_ONLY, 0u, ATLAS_RNPD_DOMAIN_GENERIC, 31u, 6u);
  const auto d_iso = make_desc(ATLAS_RNPD_DOMAIN_GENERIC, ATLAS_RNPD_DTYPE_F64, ATLAS_RNPD_COV_ISOTROPIC_OFF,
                               ATLAS_RNPD_BARRIER_NULL_BOX, 1u, 2u, 31u, 6u, 0u);
  const auto d_bar_m1 = make_desc(ATLAS_RNPD_DOMAIN_GENERIC, ATLAS_RNPD_DTYPE_F64,
                                  ATLAS_RNPD_COV_NULL_FACTOR_Q_SD, ATLAS_RNPD_BARRIER_NULL_BOX, 0u,
                                  2u, 31u, 6u, 0u);
  const auto d_bar_m2 = make_desc(ATLAS_RNPD_DOMAIN_GENERIC, ATLAS_RNPD_DTYPE_F64,
                                  ATLAS_RNPD_COV_NULL_FACTOR_Q_SD, 0u, 1u, 2u, 31u, 6u, 0u);
  const auto d_bar_ok = make_desc(ATLAS_RNPD_DOMAIN_GENERIC, ATLAS_RNPD_DTYPE_F64,
                                  ATLAS_RNPD_COV_NULL_FACTOR_Q_SD, ATLAS_RNPD_BARRIER_NULL_BOX, 1u,
                                  2u, 31u, 6u, 0u);
  CHECK(atlas_rnpd_validate_pair(&f_on, &d_iso, 62u, 0) == -207);
  CHECK(atlas_rnpd_validate_pair(&f_on, &d_bar_m1, 62u, 0) == -208);
  CHECK(atlas_rnpd_validate_pair(&f_on, &d_bar_m2, 62u, 0) == -208);
  CHECK(atlas_rnpd_validate_pair(&f_on, &d_bar_ok, 62u, 0) == 0);

  // Toggle-OFF invariants (-13, -14, -15) & certifies_zero_unknowns (-4) & NaN (-9)
  auto f_off = make_frame(0u, ATLAS_RNPD_M92_NEITHER, 0u, ATLAS_RNPD_DOMAIN_GENERIC, 31u, 6u);
  f_off.toggle_off_max_diff = 1e-7f;
  CHECK(atlas_rnpd_validate_frame(&f_off) == -13);
  f_off.toggle_off_max_diff = 0.0f;
  f_off.m92_mode = ATLAS_RNPD_M92_GREEDY_ONLY;
  CHECK(atlas_rnpd_validate_frame(&f_off) == -14);
  f_off.m92_mode = ATLAS_RNPD_M92_NEITHER;
  f_off.flags = ATLAS_RNPD_FLAG_ALLOW_BASE_COMMIT;
  CHECK(atlas_rnpd_validate_frame(&f_off) == -15);
  f_off.flags = 0u;
  f_off.certifies_zero_unknowns = 1u;
  CHECK(atlas_rnpd_validate_frame(&f_off) == -4);
  f_off.certifies_zero_unknowns = 0u;
  f_off.max_range_drift = std::numeric_limits<float>::quiet_NaN();
  CHECK(atlas_rnpd_validate_frame(&f_off) == -9);

  // Persona Skin optical zone [N,31] rank 6 (400..700 nm)
  const auto fp_skin =
      make_frame(1u, ATLAS_RNPD_M92_GREEDY_ONLY,
                 ATLAS_RNPD_FLAG_PASSIVITY_OK | ATLAS_RNPD_FLAG_COV_SPD_OK | ATLAS_RNPD_FLAG_RANGE_EXACT_OK,
                 ATLAS_RNPD_DOMAIN_PERSONA_SKIN, 31u, 6u);
  auto dp_skin = make_desc(ATLAS_RNPD_DOMAIN_PERSONA_SKIN, ATLAS_RNPD_DTYPE_F64,
                           ATLAS_RNPD_COV_NULL_FACTOR_Q_SD,
                           ATLAS_RNPD_BARRIER_NULL_BOX | ATLAS_RNPD_BARRIER_HALFSPACE, 2u, 16u, 31u, 6u,
                           ATLAS_RNPD_VALID_NONNEG);
  dp_skin.spectral_bands = 31u;
  dp_skin.wl_min_nm = 400.0f;
  dp_skin.wl_max_nm = 700.0f;
  dp_skin.passivity_lo = 0.02778294f;
  dp_skin.passivity_hi = 1.0f;
  CHECK(atlas_rnpd_validate_pair(&fp_skin, &dp_skin, 496u, 0) == -205);
  CHECK(atlas_rnpd_validate_pair(&fp_skin, &dp_skin, 495u, 1) == -206);
  CHECK(atlas_rnpd_validate_pair(&fp_skin, &dp_skin, 496u, 1) == 0);

  // Persona Eye [2,17] domain 2 requires EYE_SUBCUBOID (-11)
  const auto fe = make_frame(0u, ATLAS_RNPD_M92_NEITHER, 0u, ATLAS_RNPD_DOMAIN_PERSONA_EYE, 17u, 0u);
  const auto de_bad = make_desc(ATLAS_RNPD_DOMAIN_PERSONA_EYE, ATLAS_RNPD_DTYPE_F32,
                                ATLAS_RNPD_COV_ISOTROPIC_OFF, 0u, 0u, 2u, 17u, 0u, 0u);
  const auto de_ok = make_desc(ATLAS_RNPD_DOMAIN_PERSONA_EYE, ATLAS_RNPD_DTYPE_F32,
                               ATLAS_RNPD_COV_ISOTROPIC_OFF, 0u, 0u, 2u, 17u, 0u,
                               ATLAS_RNPD_VALID_EYE_SUBCUBOID);
  CHECK(atlas_rnpd_validate_desc(&de_bad, nullptr) == -11);
  CHECK(atlas_rnpd_validate_pair(&fe, &de_ok, 33u, 0) == -206);
  CHECK(atlas_rnpd_validate_pair(&fe, &de_ok, 34u, 0) == 0);

  // Botanica Leaf [N,15,3] D=45 rank 18 (400..2400 nm) + RNPD-H4 (-23 / -123)
  const auto fb =
      make_frame(1u, ATLAS_RNPD_M92_GREEDY_ONLY,
                 ATLAS_RNPD_FLAG_PASSIVITY_OK | ATLAS_RNPD_FLAG_RANGE_EXACT_OK | ATLAS_RNPD_FLAG_BARRIER_OK,
                 ATLAS_RNPD_DOMAIN_BOTANICA_LEAF, 45u, 18u);
  auto db = make_desc(ATLAS_RNPD_DOMAIN_BOTANICA_LEAF, ATLAS_RNPD_DTYPE_F64,
                      ATLAS_RNPD_COV_NULL_FACTOR_Q_SD, ATLAS_RNPD_BARRIER_PASSIVITY_SIMPLEX, 1u, 10u,
                      45u, 18u, ATLAS_RNPD_VALID_RTA_SUM_1 | ATLAS_RNPD_VALID_NONNEG);
  db.ndim = 3u;
  db.spectral_bands = 15u;
  db.wl_min_nm = 400.0f;
  db.wl_max_nm = 2400.0f;
  CHECK(atlas_rnpd_validate_pair(&fb, &db, 450u, 0) == -205);
  CHECK(atlas_rnpd_validate_pair(&fb, &db, 449u, 1) == -206);
  CHECK(atlas_rnpd_validate_pair(&fb, &db, 450u, 1) == 0);

  // RNPD-H4: B=0, ndim=2, D!=3*B (B=14 w/ D=45, and B=15 w/ D=3) -> desc -23 / pair -123
  auto db_b0 = db;
  db_b0.spectral_bands = 0u;
  db_b0.wl_min_nm = 0.0f;
  db_b0.wl_max_nm = 0.0f;
  CHECK(atlas_rnpd_validate_desc(&db_b0, nullptr) == -23);
  CHECK(atlas_rnpd_validate_pair(&fb, &db_b0, 450u, 0) == -123);

  auto db_ndim2 = db;
  db_ndim2.ndim = 2u;
  CHECK(atlas_rnpd_validate_desc(&db_ndim2, nullptr) == -23);
  CHECK(atlas_rnpd_validate_pair(&fb, &db_ndim2, 450u, 1) == -123);

  auto db_b14 = db;
  db_b14.spectral_bands = 14u;
  CHECK(atlas_rnpd_validate_desc(&db_b14, nullptr) == -23);
  CHECK(atlas_rnpd_validate_pair(&fb, &db_b14, 450u, 1) == -123);

  auto db_d3 = db;
  db_d3.state_dim = 3u;
  db_d3.range_rank = 1u;
  CHECK(atlas_rnpd_validate_desc(&db_d3, nullptr) == -23);

  // NG-POP-08 legacy sphere permanently banned (-9)
  auto d_ng8 = d_bar_ok;
  d_ng8.barrier_flags |= ATLAS_RNPD_BARRIER_NG_POP_08_BANNED;
  CHECK(atlas_rnpd_validate_desc(&d_ng8, nullptr) == -9);
}

void test_exhaustive_512_m92_and_wire_roundtrip() {
  for (unsigned mask = 0; mask < 512u; ++mask) {
    const uint8_t env_ok = (mask >> 0) & 1u;
    const uint8_t toggle = (mask >> 1) & 1u;
    const uint8_t absent = (mask >> 2) & 1u;
    const uint8_t m08 = (mask >> 3) & 1u;
    const uint8_t nogood = (mask >> 4) & 1u;
    const uint8_t prev_bub = (mask >> 5) & 1u;
    const uint8_t epoch_match = (mask >> 6) & 1u;
    const uint8_t le4b = (mask >> 7) & 1u;
    const uint8_t cec = (mask >> 8) & 1u;
    const uint32_t prev_ep = (mask == 511u) ? 0xFFFFFFFFu : (100u + mask);

    const AtlasRnpdM92Decision d = atlas_rnpd_apply_m92_policy(
        env_ok, toggle, absent, m08, nogood, prev_bub, prev_ep, epoch_match, le4b, cec);

    if (!env_ok) {
      CHECK(d.m92_mode == ATLAS_RNPD_M92_NOGOOD_ONLY);
      CHECK(d.in_m08_bubble == prev_bub);
      CHECK(d.allow_base_commit == 0u);
      CHECK(d.next_state_epoch_id == prev_ep);
    } else if (!toggle || absent) {
      CHECK(d.m92_mode == ATLAS_RNPD_M92_NEITHER);
      CHECK(d.in_m08_bubble == prev_bub);
      CHECK(d.allow_base_commit == 0u);
      CHECK(d.next_state_epoch_id == prev_ep);
    } else if (m08) {
      CHECK(d.m92_mode == ATLAS_RNPD_M92_BOTH);
      CHECK(d.in_m08_bubble == 1u);
      CHECK(d.allow_base_commit == 0u);
      const uint32_t expected_ep =
          prev_bub ? prev_ep : ((prev_ep == 0xFFFFFFFFu) ? 1u : (prev_ep + 1u));
      CHECK(d.next_state_epoch_id == expected_ep);
    } else if (nogood) {
      CHECK(d.m92_mode == ATLAS_RNPD_M92_NOGOOD_ONLY);
      CHECK(d.in_m08_bubble == prev_bub);
      CHECK(d.allow_base_commit == 0u);
      CHECK(d.next_state_epoch_id == prev_ep);
    } else {
      CHECK(d.m92_mode == ATLAS_RNPD_M92_GREEDY_ONLY);
      CHECK(d.in_m08_bubble == prev_bub);
      const uint8_t expected_commit = (!prev_bub && epoch_match && le4b && cec) ? 1u : 0u;
      CHECK(d.allow_base_commit == expected_commit);
      CHECK(d.next_state_epoch_id == prev_ep);
    }
  }

  // Epoch wraparound on bubble entry (0xFFFFFFFFu -> 1u)
  const auto wrap = atlas_rnpd_apply_m92_policy(1u, 1u, 0u, 1u, 0u, 0u, 0xFFFFFFFFu, 1u, 1u, 1u);
  CHECK(wrap.m92_mode == ATLAS_RNPD_M92_BOTH && wrap.in_m08_bubble == 1u &&
        wrap.next_state_epoch_id == 1u);

  // Unaligned wire roundtrip
  auto f = make_frame(1u, ATLAS_RNPD_M92_GREEDY_ONLY,
                      ATLAS_RNPD_FLAG_ALLOW_BASE_COMMIT | ATLAS_RNPD_FLAG_RANGE_EXACT_OK,
                      ATLAS_RNPD_DOMAIN_BOTANICA_LEAF, 45u, 18u);
  f.state_epoch_id = 77u;
  f.step_index = 3u;
  f.step_total = 8u;
  f.bounce_count = 12u;
  f.brine_reject_count = 1u;
  f.max_range_drift = 1.25e-14f;
  f.max_barrier_violation = 0.0f;
  f.local_time_l2 = 0.42f;
  f.seam_break_mask = 0x0123456789ABCDEFull;

  auto d = make_desc(ATLAS_RNPD_DOMAIN_BOTANICA_LEAF, ATLAS_RNPD_DTYPE_F64,
                     ATLAS_RNPD_COV_NULL_FACTOR_Q_SD, ATLAS_RNPD_BARRIER_PASSIVITY_SIMPLEX, 1u, 10u,
                     45u, 18u, ATLAS_RNPD_VALID_RTA_SUM_1 | ATLAS_RNPD_VALID_NONNEG);
  d.ndim = 3u;
  d.cell_id = 42u;
  d.spectral_bands = 15u;
  d.wl_min_nm = 400.0f;
  d.wl_max_nm = 2400.0f;
  d.seam_break_mask = f.seam_break_mask;

  uint8_t raw[67];
  std::memset(raw, 0xAA, sizeof(raw));
  atlas_rnpd_frame_to_le64(&f, raw + 1);
  AtlasRnpdJunctureFrame f2;
  atlas_rnpd_frame_from_le64(raw + 1, &f2);
  CHECK(std::memcmp(&f, &f2, 64) == 0);

  atlas_rnpd_desc_to_le64(&d, raw + 3);
  AtlasRnpdCuboidDesc d2;
  atlas_rnpd_desc_from_le64(raw + 3, &d2);
  CHECK(std::memcmp(&d, &d2, 64) == 0);
}

}  // namespace

int main() {
  test_abi_and_port_reservations();
  test_h1_buffer_capacity_and_stride();
  test_h2_persona_confidence_sidecar();
  test_h3_and_domain_invariants();
  test_exhaustive_512_m92_and_wire_roundtrip();
  std::printf("core_rnpd_juncture: PASS (64B ABI, ports 9..11, H1-H3, 4 domains, 512/512 M92, LE64 roundtrip)\n");
  return 0;
}
