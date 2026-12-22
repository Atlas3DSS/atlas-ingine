// SPDX-License-Identifier: Apache-2.0
// Exhaustive S=0 verification for Visual Diphthongs & Layer-0 Art-Theory / Ophthalmologic ISA.

#include "ingine/visual_diphthongs.h"

#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace ingine::wave37;

void check_or_die(bool cond, const char* msg) {
  if (!cond) {
    std::fprintf(stderr, "FAIL: %s\n", msg);
    std::exit(1);
  }
}

template <typename Fn>
void expect_throws(Fn&& fn, const char* msg) {
  bool threw = false;
  try {
    fn();
  } catch (const std::invalid_argument&) {
    threw = true;
  }
  check_or_die(threw, msg);
}

}  // namespace

int main() {
  // 1. Exact integer YCoCg-R + CDF 5/3 bijection (0 error across 3 random 64x64 uint8 images)
  for (unsigned seed : {7u, 19u, 23u}) {
    std::mt19937 rng(seed);
    std::uniform_int_distribution<int> u8d(0, 255);
    ImageU8 img{64, 64, std::vector<std::uint8_t>(64u * 64u * 3u, 0u)};
    for (auto& v : img.data) v = static_cast<std::uint8_t>(u8d(rng));
    const auto sb = cdf53_2d_fwd_int(rgb_to_ycocg_r(img));
    const auto rec = ycocg_r_to_rgb(cdf53_2d_inv_int(sb), /*clip=*/false);
    check_or_die(rec.data == img.data, "Integer YCoCg-R + CDF 5/3 bijection failed");
  }

  // 2. Float64 continuous YCoCg + CDF 5/3 bijection <= 1e-14
  {
    std::mt19937 rng(42u);
    std::uniform_real_distribution<double> ud(0.0, 1.0);
    ImageF64 img{32, 32, std::vector<double>(32u * 32u * 3u, 0.0)};
    for (double& v : img.data) v = ud(rng);
    const auto rec = ycocg_float_to_rgb(cdf53_2d_inv_float(cdf53_2d_fwd_float(rgb_to_ycocg_float(img))), false);
    double max_err = 0.0;
    for (std::size_t i = 0; i < img.data.size(); ++i) {
      max_err = std::max(max_err, std::fabs(rec.data[i] - img.data[i]));
    }
    check_or_die(max_err < 1e-14, "Float64 YCoCg + CDF 5/3 bijection drift >= 1e-14");
  }

  // 3. Kubelka-Munk Ultramarine + Cadmium Yellow 50/50 vs naive linear RGB mud
  {
    const ImageF64 ultra{1, 1, {0.08, 0.16, 0.78}};
    const ImageF64 cadm{1, 1, {0.95, 0.86, 0.08}};
    const ImageF64 lin{1, 1, {0.515, 0.51, 0.43}};
    const ImageF64 km = op_kubelka_munk_mix(ultra, cadm, 0.5);
    const double lin_g = lin.data[1] - 0.5 * (lin.data[0] + lin.data[2]);
    const double km_g = km.data[1] - 0.5 * (km.data[0] + km.data[2]);
    const double jnd = op_macadam_jnd_distance(km, lin)[0];
    check_or_die(km_g > 2.5 * lin_g, "Kubelka-Munk green excess must exceed 2.5x naive linear RGB");
    check_or_die(jnd > 15.0 && jnd < 25.0, "Expected ~19.6 MacAdam JND separation");
  }

  // 4. Mueller/Stokes 10,000 adversarial stress test + 2,000 clean 0-FP check
  {
    std::mt19937 rng(1943u);
    std::uniform_real_distribution<double> u_neg(-1.0, -0.01);
    std::uniform_real_distribution<double> u_pos(0.1, 1.0);
    std::uniform_real_distribution<double> u_sup(1.1, 2.5);
    std::vector<std::array<double, 4>> bad(10000);
    for (int i = 0; i < 5000; ++i) bad[static_cast<std::size_t>(i)] = {u_neg(rng), 0.0, 0.0, 0.0};
    for (int i = 5000; i < 10000; ++i) {
      const double iv = u_pos(rng);
      bad[static_cast<std::size_t>(i)] = {iv, iv * u_sup(rng), 0.0, 0.0};
    }
    const auto r_bad = op_mueller_polarizer_gate(bad, 3.14159265358979323846 / 6.0);
    check_or_die(r_bad.n_blocked == 10000, "Mueller gate must block 10000/10000 adversarial Stokes vectors");
    check_or_die(r_bad.malus_idempotence_err < 1e-15, "Malus idempotence error >= 1e-15");
    for (const auto& s : r_bad.stokes_out) {
      const double pn = std::sqrt(s[1] * s[1] + s[2] * s[2] + s[3] * s[3]);
      check_or_die(s[0] >= -1e-12 && pn <= s[0] + 1e-11, "Residual Stokes realizability violation");
    }

    std::uniform_real_distribution<double> u_ci(0.2, 1.0);
    std::uniform_real_distribution<double> u_cq(-0.5, 0.5);
    std::vector<std::array<double, 4>> clean(2000);
    for (auto& s : clean) {
      const double iv = u_ci(rng);
      s = {iv, iv * u_cq(rng), iv * u_cq(rng) * 0.8, 0.0};
    }
    const auto r_clean = op_mueller_polarizer_gate(clean, 0.0);
    check_or_die(r_clean.n_blocked == 0, "Mueller gate produced false positives on clean Stokes vectors");
  }

  // 5. Chiaroscuro 1,024/1,024 shadow bleed block + Brine 5/5 spike block with 0.0 coherent brushstroke drift
  {
    ImageF64 shadow_ll{32, 32, std::vector<double>(32u * 32u * 3u, 0.04)};
    ImageF64 neon{32, 32, std::vector<double>(32u * 32u * 3u, 0.0)};
    for (std::size_t i = 0; i < 32u * 32u; ++i) neon.data[3 * i + 1] = 0.45;
    const auto [ch_out, ch_blk] = op_chiaroscuro_chevreul_lock(shadow_ll, neon);
    check_or_die(ch_blk == 1024, "Chiaroscuro must block 1024/1024 shadow chroma violations");
    for (std::size_t i = 0; i < 32u * 32u; ++i) {
      check_or_die(std::fabs(ch_out.data[3 * i + 1]) <= 0.04 * 1.15 + 1e-9, "Residual shadow bleed");
    }

    ImageF64 stroke{64, 64, std::vector<double>(64u * 64u * 3u, 0.0)};
    for (int y = 0; y < 64; ++y) {
      for (int x = 0; x < 64; ++x) {
        const std::size_t base = (static_cast<std::size_t>(y) * 64u + static_cast<std::size_t>(x)) * 3u;
        stroke.data[base + 0] = 0.12 * std::sin(0.25 * static_cast<double>(x));
        stroke.data[base + 1] = 0.08 * std::cos(0.25 * static_cast<double>(y));
      }
    }
    const auto [clean_out, clean_blk] = op_brine_nogood_block(stroke);
    check_or_die(clean_blk == 0 && clean_out.data == stroke.data, "Brine altered coherent brushstroke");

    ImageF64 corr = stroke;
    const int pts[5][2] = {{8, 8}, {16, 24}, {32, 32}, {48, 12}, {55, 55}};
    for (const auto& pt : pts) {
      corr.data[(static_cast<std::size_t>(pt[0]) * 64u + static_cast<std::size_t>(pt[1])) * 3u] = 0.95;
    }
    const auto [corr_out, corr_blk] = op_brine_nogood_block(corr);
    (void)corr_out;
    check_or_die(corr_blk == 5, "Brine must block 5/5 isolated impulse spikes");
  }

  // 6. Framer's 4-Mat Dicke Switch probes + visual_diphthongs/v1 emitter (consent=false & consent=true)
  {
    const std::array<double, 4> probes_w[4] = {
        {1.0, 0.0, 0.0, 0.0},
        {0.0, 1.0, 0.0, 0.0},
        {0.0, 0.0, 1.0, 0.0},
        {0.25, 0.25, 0.25, 0.25},
    };
    for (const auto& w : probes_w) {
      for (double pol : {0.0, 1.0, -1.0}) {
        VisualDiphthongsQuery q;
        q.simplex_weights = w;
        q.dicke_polarity = pol;
        q.consent_granted = false;
        const auto p = run_visual_diphthongs_preset(q);
        const auto j = emit_visual_diphthongs_json(p);
        check_or_die(j.at("schema_version") == "visual_diphthongs/v1", "bad schema_version");
        check_or_die(j.at("certifies_zero_unknowns") == false, "certifies_zero_unknowns must be false");
        check_or_die(j.at("sovereign_artist_pack").at("active") == false, "consent=false must be inactive");
        check_or_die(j.at("sovereign_artist_pack").at("loaded_bytes") == 0, "consent=false must load 0 bytes");
        check_or_die(j.at("sovereign_artist_pack").at("pack_sha256").is_null(), "consent=false sha must be null");
        check_or_die(j.at("framers_4mat_dicke").at("pre_downcast_ll_max_drift").get<double>() <= 1e-12,
                     "pre_downcast_ll_max_drift > 1e-12");
        if (pol == 0.0) {
          check_or_die(j.at("framers_4mat_dicke").at("toggle_off_exact_diff").get<double>() == 0.0,
                       "Toggle-OFF diff != 0.0");
          check_or_die(j.at("framers_4mat_dicke").at("mean_macadam_jnd_from_anchor").get<double>() == 0.0,
                       "Toggle-OFF JND != 0.0");
        }
      }
    }

    // Active consented packs (all 3 Kodak24 dialects, including dialect_B honest A1 seam!)
    for (const char* pid : {"dialect_A_kodim19_stone_fence", "dialect_B_kodim21_ocean_sky",
                            "dialect_C_kodim23_parrots_chroma"}) {
      VisualDiphthongsQuery q;
      q.pack_id = pid;
      q.consent_granted = true;
      const auto p = run_visual_diphthongs_preset(q);
      const auto j = emit_visual_diphthongs_json(p);
      check_or_die(j.at("sovereign_artist_pack").at("active") == true, "consented pack must be active");
      const auto bytes = j.at("sovereign_artist_pack").at("loaded_bytes").get<std::int64_t>();
      check_or_die(bytes > 0 && bytes <= 51200, "consented pack bytes out of (0..51200]");
      check_or_die(j.at("sovereign_artist_pack").at("pack_sha256").get<std::string>().size() == 64u,
                   "active pack sha256 must be 64-hex");
    }

    // Fail-closed emitter rejections
    {
      auto bad = run_visual_diphthongs_preset({});
      bad.consent_granted = false;
      bad.active = true;
      bad.loaded_bytes = 1248;
      expect_throws([&]() { (void)emit_visual_diphthongs_json(bad); },
                    "emitter must reject active pack when consent_granted=false");
    }
    {
      auto bad = run_visual_diphthongs_preset({});
      bad.certifies_zero_unknowns = true;
      expect_throws([&]() { (void)emit_visual_diphthongs_json(bad); },
                    "emitter must reject certifies_zero_unknowns=true");
    }
    {
      auto bad = run_visual_diphthongs_preset({});
      bad.dicke_polarity = 0.0;
      bad.pre_downcast_ll_max_drift = 1e-14;
      expect_throws([&]() { (void)emit_visual_diphthongs_json(bad); },
                    "emitter must reject non-zero drift when dicke_polarity==0.0");
    }
  }

  std::printf("CORE_VISUAL_DIPHTHONGS_PASS\n");
  return 0;
}
