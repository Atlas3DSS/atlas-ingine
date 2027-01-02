#ifndef ATLAS_TENET_VM_H
#define ATLAS_TENET_VM_H

// ============================================================================
// Atlas Tenet Causal Shadow-Gym Bytecode VM (atlas.tenet_vm.v1)
// ============================================================================
// Unified Runtime-as-Training Dynamical Loop in pure fixed-width integer ISA
// (strictly <= Verilog RTL semantics: ZERO float, ZERO double, ZERO <math.h>).
//
// Hard Invariants enforced by construction:
//   IS-1 (Bit-Exact Fixed-Point Determinism):
//     Pure uint8/uint16/int32/uint32 arithmetic + compile-time constexpr Q4.12
//     negative-log2 ROM (512 B). Identical bit-for-bit across CPUs, compilers,
//     and direct Verilog/RTL synthesis.
//   IS-2 (Strict Causal Blindness):
//     Explicit two-phase FSM (kPhaseIdle -> kPhasePredict -> kPhaseIdle).
//     Regime quad_id in {0..3} is frozen at OP_BEGIN_TICK using ONLY causal
//     history {0..t-1}. OP_SCORE_TICK may only fire AFTER OP_BEGIN_TICK and
//     updates ONLY the exact quad_id frozen before observation.
//   IS-3 (Bounded Ring SRAM + Monotonic Shadow-Gym Gating):
//     Every channel x quad cell maintains a saturating int32 Q4.12 prequential
//     regret accumulator (tau = 256 active ticks via arithmetic right-shift).
//     Brined cells (CRAP: regret < kThreshCrap) emit EXACT neutral 128 (0.50,
//     ZERO dilution) while STILL shadow-scoring the raw candidate prediction
//     in O(1) integer ops so seam breaks self-rehabilitate automatically.
//
// 2x2 Regime Quad Layout (2-bit index):
//   bit 1 = W_long  (0 = W- local/short regime, 1 = W+ long/beyond-window)
//   bit 0 = HS_surp (0 = MP low-surprise/easy,  1 = HS high-surprise/cliff)
//   quad 0 = (W-, MP)  |  quad 1 = (W-, HS)
//   quad 2 = (W+, MP)  |  quad 3 = (W+, HS)
//
// certifies_zero_unknowns = false (strict S=0 empirical falsification guard).
// ============================================================================

#include <stddef.h>
#include <stdint.h>
#include <string.h>

namespace atlas_tenet {

// Explicit Bytecode ISA (6 fixed-width 64-bit instructions, RTL-lowerable)
enum Opcode : uint8_t {
  OP_NOP         = 0x00,
  OP_RESET       = 0x01,  // Reset all state registers to deterministic init
  OP_BEGIN_TICK  = 0x02,  // Freeze causal quad_id = (w_long<<1) | hs_surp
  OP_GATE_READ   = 0x03,  // Stage raw p_q8[ch], return gated p_q8 (0 dilution if CRAP)
  OP_SCORE_TICK  = 0x04,  // Observe true bit & base p_q8, update active cells in Q12
  OP_SEAM_DECAY  = 0x05,  // Gentle right-shift decay across all cells at regime seam
  OP_AUDIT_CHECK = 0x06,  // Verify IS-1/IS-2/IS-3 register bounds & phase integrity
};

struct Insn {
  uint8_t op;
  uint8_t a;
  uint8_t b;
  uint8_t c;
  int32_t imm;
};
static_assert(sizeof(Insn) == 8, "Tenet bytecode Insn must be exactly 64 bits");

// 4-State Belnap / Z_4 Witness States (Q8 fixed-point gains: 256 == 1.0)
enum WitnessState : uint8_t {
  kStateCrap    = 0,  // gain =   0 / 256 (0.000: exact neutral silence!)
  kStateMaybe   = 1,  // gain = 128 / 256 (0.500: soft shrink toward neutral)
  kStateProb    = 2,  // gain = 224 / 256 (0.875: strong signal)
  kStateNotCrap = 3,  // gain = 256 / 256 (1.000: full unattenuated signal)
};

static constexpr uint8_t  kNeutralSentinelQ8 = 128u;  // Explicit Toggle-OFF=0 / neutral skip sentinel
static constexpr uint16_t kGainQ8[4] = {0u, 128u, 224u, 256u};

// Q4.12 saturating regret thresholds (1.0 bit = 4096)
static constexpr int32_t kThreshCrap    = -512;   // -0.125 bits leaky regret -> mute!
static constexpr int32_t kThreshMaybe   = +256;   // +0.0625 bits -> promote to PROBABLY
static constexpr int32_t kThreshNotCrap = +2048;  // +0.500 bits  -> promote to NOT_CRAP
static constexpr int32_t kRegretMin     = -32768; // -8.0 bits clamp
static constexpr int32_t kRegretMax     = +65535; // +16.0 bits clamp

// Compile-time 256-entry ROM: round(-log2((i + 0.5) / 256.0) * 4096.0)
// Exact Q4.12 surprise in bits (zero runtime log/float, 512 B Verilog ROM).
static constexpr uint16_t kSurpLutQ12[256] = {
  36864, 30372, 27353, 25365, 23880, 22694, 21707, 20861,
  20122, 19464, 18873, 18335, 17843, 17388, 16966, 16572,
  16202, 15854, 15526, 15215, 14919, 14638, 14369, 14112,
  13866, 13630, 13402, 13184, 12972, 12769, 12572, 12381,
  12196, 12017, 11843, 11675, 11510, 11351, 11195, 11044,
  10896, 10752, 10611, 10474, 10339, 10208, 10080,  9954,
   9831,  9710,  9592,  9476,  9362,  9251,  9142,  9034,
   8929,  8825,  8723,  8623,  8524,  8427,  8332,  8238,
   8146,  8055,  7966,  7877,  7790,  7705,  7620,  7537,
   7455,  7374,  7294,  7215,  7138,  7061,  6985,  6910,
   6837,  6764,  6692,  6620,  6550,  6480,  6412,  6344,
   6277,  6210,  6145,  6080,  6015,  5952,  5889,  5827,
   5765,  5704,  5644,  5584,  5525,  5467,  5409,  5351,
   5295,  5238,  5183,  5127,  5073,  5018,  4965,  4912,
   4859,  4806,  4755,  4703,  4652,  4602,  4552,  4502,
   4453,  4404,  4356,  4307,  4260,  4213,  4166,  4119,
   4073,  4027,  3982,  3937,  3892,  3847,  3803,  3760,
   3716,  3673,  3630,  3588,  3545,  3503,  3462,  3421,
   3380,  3339,  3298,  3258,  3218,  3178,  3139,  3100,
   3061,  3022,  2984,  2946,  2908,  2870,  2833,  2796,
   2759,  2722,  2686,  2650,  2613,  2578,  2542,  2507,
   2472,  2437,  2402,  2367,  2333,  2299,  2265,  2231,
   2197,  2164,  2131,  2098,  2065,  2032,  2000,  1968,
   1935,  1904,  1872,  1840,  1809,  1777,  1746,  1715,
   1685,  1654,  1624,  1593,  1563,  1533,  1503,  1474,
   1444,  1415,  1385,  1356,  1327,  1298,  1270,  1241,
   1213,  1185,  1156,  1128,  1101,  1073,  1045,  1018,
    990,   963,   936,   909,   882,   855,   829,   802,
    776,   750,   723,   697,   672,   646,   620,   594,
    569,   544,   518,   493,   468,   443,   418,   394,
    369,   345,   320,   296,   272,   247,   223,   200,
    176,   152,   128,   105,    81,    58,    35,    12
};

// Exact Q1.8 exponential decay ROM: round(exp(-b / 8.0) * 256.0), b in 0..63 (256 == 1.0)
static constexpr uint16_t kDecayLutQ8[64] = {
  256, 226, 199, 176, 155, 137, 121, 107,
   94,  83,  73,  65,  57,  50,  44,  39,
   35,  31,  27,  24,  21,  19,  16,  14,
   13,  11,  10,   9,   8,   7,   6,   5,
    5,   4,   4,   3,   3,   3,   2,   2,
    2,   2,   1,   1,   1,   1,   1,   1,
    1,   1,   0,   0,   0,   0,   0,   0,
    0,   0,   0,   0,   0,   0,   0,   0
};

static inline uint32_t ApplyDecayQ8(uint32_t val, uint32_t bin) {
  if (bin >= 64u) return 0u;
  return (val * (uint32_t)kDecayLutQ8[bin]) >> 8;
}

// Portable signed arithmetic decay: truncates toward zero symmetrically
// (100% compiler-independent, UB-free even for INT32_MIN, Verilog equivalent).
// Note: truncates |x| < (1<<shift) to 0 (intentional symmetric deadband [-255,+255] at shift=8).
static inline int32_t SignedDecayShift(int32_t x, uint8_t shift) {
  if (x >= 0) return x >> shift;
  const uint32_t mag = (uint32_t)(-(int64_t)x);
  return -(int32_t)(mag >> shift);
}

static inline int32_t ClampI32(int32_t x, int32_t lo, int32_t hi) {
  return (x < lo) ? lo : ((x > hi) ? hi : x);
}

// Portable count-trailing-zeros for non-zero uint32_t (avoids GCC/Clang lock-in)
static inline uint32_t Ctz32(uint32_t m) {
#if defined(__GNUC__) || defined(__clang__)
  return (uint32_t)__builtin_ctz(m);
#else
  uint32_t n = 0u;
  while ((m & 1u) == 0u) { m >>= 1; ++n; }
  return n;
#endif
}

// Templated Fixed-SRAM Tenet Shadow-Gym VM (kChannels <= 32, kQuads = 4)
template <uint32_t kChannels = 20u, uint32_t kQuads = 4u>
class Vm {
 public:
  static_assert(kChannels >= 1u && kChannels <= 32u, "kChannels must fit in 32-bit active mask");
  static_assert(kQuads == 4u, "Tenet 2x2 shadow-gym requires exactly 4 quads (W+/- x MP/HS)");

  enum Phase : uint8_t {
    kPhaseIdle    = 0,
    kPhasePredict = 1,
  };

  Vm() { Reset(); }

  inline void Reset() {
    // IS-1: Zero entire object footprint including explicit tail padding bytes
    // so placement-new over dirty stack buffers (0xAA vs 0x55) is byte-identical.
    memset(this, 0, sizeof(*this));
    for (uint32_t ch = 0; ch < kChannels; ++ch) {
      staged_p_q8_[ch] = kNeutralSentinelQ8;
    }
    phase_ = kPhaseIdle;
  }

  // Deterministic initialization of per-channel x per-quad prior regret (Q4.12)
  inline void SetPriorRegret(uint32_t ch, uint32_t quad, int32_t regret_q12) {
    if (ch < kChannels && quad < kQuads) {
      regret_q12_[ch][quad] = ClampI32(regret_q12, kRegretMin, kRegretMax);
    }
  }

  // Classify 2x2 regime quad strictly from causal past state {0..t-1}
  static inline uint8_t ClassifyQuad(bool w_long, bool hs_surp) {
    return (uint8_t)(((w_long ? 1u : 0u) << 1) | (hs_surp ? 1u : 0u));
  }

  // OP_BEGIN_TICK: Freeze causal 2x2 quad before any channel readout for this bit
  inline void BeginTick(uint8_t quad_id) {
    if (phase_ != kPhaseIdle) {
      // Previous tick was never scored (e.g., bypassed bit); clear staged cleanly
      active_mask_ = 0u;
    }
    cur_quad_ = (uint8_t)(quad_id & 3u);
    active_mask_ = 0u;
    phase_ = kPhasePredict;
  }

  // Map Q4.12 regret -> 4-State Belnap witness state
  static inline WitnessState StateOfRegret(int32_t r_q12) {
    if (r_q12 < kThreshCrap) return kStateCrap;
    if (r_q12 < kThreshMaybe) return kStateMaybe;
    if (r_q12 < kThreshNotCrap) return kStateProb;
    return kStateNotCrap;
  }

  inline WitnessState ChannelState(uint32_t ch, uint32_t quad) const {
    return (ch < kChannels) ? StateOfRegret(regret_q12_[ch][quad & 3u]) : kStateCrap;
  }

  inline uint16_t ChannelGainQ8(uint32_t ch, uint32_t quad) const {
    return kGainQ8[(uint8_t)ChannelState(ch, quad)];
  }

  inline bool IsBrinedInQuad(uint32_t ch, uint32_t quad) const {
    return ChannelState(ch, quad) == kStateCrap;
  }

  inline bool IsBrined(uint32_t ch) const {
    return IsBrinedInQuad(ch, cur_quad_);
  }

  // OP_GATE_READ (for log-odds / logit mixers where logit(0.5) == 0.0):
  // Stages raw candidate probability p_raw_q8 (0..255, 128=neutral) for
  // shadow-gym scoring even when muted, and returns gated p_q8.
  // NOTE (IS-3): Returning kNeutralSentinelQ8 (128) gives exact Toggle-OFF=0
  // ONLY in log-odds/logit mixers (or callers that explicitly skip on 128).
  // Linear probability mixers MUST use GateMixProbQ8() below for exact +0.000b!
  inline uint8_t GateReadQ8(uint32_t ch, uint8_t p_raw_q8) {
    // IS-2: Always enforce causal Predict phase BEFORE neutral/bounds short-circuits!
    if (phase_ != kPhasePredict) {
      ++invariant_faults_;
      return kNeutralSentinelQ8;
    }
    if (ch >= kChannels || p_raw_q8 == kNeutralSentinelQ8) return kNeutralSentinelQ8;
    staged_p_q8_[ch] = p_raw_q8;
    active_mask_ |= (1u << ch);

    const WitnessState st = StateOfRegret(regret_q12_[ch][cur_quad_]);
    if (st == kStateCrap) {
      ++brine_cnt_[ch][cur_quad_];
      return kNeutralSentinelQ8;  // Skip sentinel for logit mixers; shadow-scoring continues!
    }
    const uint16_t gain = kGainQ8[(uint8_t)st];
    if (gain == 256u) return p_raw_q8;
    const int32_t d = (int32_t)p_raw_q8 - 128;
    const int32_t scaled = (d >= 0) ? ((d * (int32_t)gain) >> 8)
                                    : -(((-d) * (int32_t)gain) >> 8);
    int32_t out = 128 + scaled;
    if (out < 1) out = 1;
    if (out > 255) out = 255;
    return (uint8_t)out;
  }

  // Linear probability mixer helper with EXACT Toggle-OFF=0 (+0.000 bits bleed):
  // Stages raw_p1_q8 for shadow-scoring even when brined; when CRAP (or neutral),
  // returns base_p1_q8 COMPLETELY UNMODIFIED! Otherwise mixes at weight (gain / 256) * 2^-mix_shift.
  inline uint8_t GateMixProbQ8(uint32_t ch, uint8_t base_p1_q8,
                               uint8_t raw_p1_q8, uint8_t mix_shift = 3u) {
    // IS-2: Always enforce causal Predict phase BEFORE neutral/bounds short-circuits!
    if (phase_ != kPhasePredict) {
      ++invariant_faults_;
      return base_p1_q8;
    }
    if (ch >= kChannels || raw_p1_q8 == kNeutralSentinelQ8) return base_p1_q8;
    staged_p_q8_[ch] = raw_p1_q8;
    active_mask_ |= (1u << ch);

    const WitnessState st = StateOfRegret(regret_q12_[ch][cur_quad_]);
    if (st == kStateCrap) {
      ++brine_cnt_[ch][cur_quad_];
      return base_p1_q8;  // IS-3 EXACT Toggle-OFF=0 (+0.000 bits dilution!)
    }
    const uint16_t gain = kGainQ8[(uint8_t)st];
    const uint32_t w_ch = ((uint32_t)gain + (1u << (mix_shift - 1u))) >> mix_shift;  // in [0..256>>mix_shift]
    const uint32_t w_base = 256u - w_ch;
    const uint32_t mixed = (w_base * (uint32_t)base_p1_q8 + w_ch * (uint32_t)raw_p1_q8 + 128u) >> 8;
    return (uint8_t)(mixed > 255u ? 255u : mixed);
  }

  // OP_SCORE_TICK:
  // Strictly post-observation prequential shadow-gym update in pure integer ALU.
  // Returns exact Q4.12 base surprise of observed bit (reusable by caller!).
  inline uint16_t ScoreTick(uint8_t base_p1_q8, uint8_t true_bit) {
    const uint8_t p_base_true = (true_bit & 1u) ? base_p1_q8 : (uint8_t)(255u - base_p1_q8);
    const uint16_t base_s = kSurpLutQ12[p_base_true];

    if (phase_ != kPhasePredict) {
      ++invariant_faults_;
      active_mask_ = 0u;
      return base_s;
    }

    uint32_t m = active_mask_;
    const uint8_t q = cur_quad_;
    while (m != 0u) {
      const uint32_t ch = Ctz32(m);
      m &= (m - 1u);
      const uint8_t p_ch1 = staged_p_q8_[ch];
      const uint8_t p_ch_true = (true_bit & 1u) ? p_ch1 : (uint8_t)(255u - p_ch1);
      // Shadow mix: 0.875 * base + 0.125 * raw_channel (pure shift + round)
      const uint8_t pmix_true = (uint8_t)((7u * (uint32_t)p_base_true + (uint32_t)p_ch_true + 4u) >> 3);
      const int32_t adv_q12 = (int32_t)base_s - (int32_t)kSurpLutQ12[pmix_true];
      // Tau = 256 active ticks leaky integrator (shift 8), saturating Q4.12
      const int32_t prev = regret_q12_[ch][q];
      const int32_t next = ClampI32(prev - SignedDecayShift(prev, 8u) + adv_q12,
                                    kRegretMin, kRegretMax);
      regret_q12_[ch][q] = next;
      ++obs_cnt_[ch][q];
    }

    active_mask_ = 0u;
    phase_ = kPhaseIdle;
    ++tick_seq_;
    return base_s;
  }

  // OP_SEAM_DECAY: Gentle forgetting across a major seam boundary (e.g. article boundary)
  inline void SeamDecay(uint8_t shift = 5u) {
    if (shift == 0u || shift > 15u) return;
    for (uint32_t ch = 0; ch < kChannels; ++ch) {
      for (uint32_t q = 0; q < kQuads; ++q) {
        const int32_t v = regret_q12_[ch][q];
        regret_q12_[ch][q] = v - SignedDecayShift(v, shift);
      }
    }
  }

  // OP_AUDIT_CHECK: Runtime self-verification of IS-1/IS-2/IS-3 invariants
  inline bool AuditInvariants() const {
    if (invariant_faults_ != 0u) return false;
    if (cur_quad_ >= kQuads) return false;
    for (uint32_t ch = 0; ch < kChannels; ++ch) {
      for (uint32_t q = 0; q < kQuads; ++q) {
        if (regret_q12_[ch][q] < kRegretMin || regret_q12_[ch][q] > kRegretMax) return false;
      }
    }
    return true;
  }

  // Bytecode Executor (runs explicit Insn stream deterministically)
  inline uint32_t Exec(const Insn& insn) {
    switch ((Opcode)insn.op) {
      case OP_NOP:         return 0u;
      case OP_RESET:       Reset(); return 0u;
      case OP_BEGIN_TICK:  BeginTick(insn.a); return cur_quad_;
      case OP_GATE_READ:   return (uint32_t)GateReadQ8(insn.a, insn.b);
      case OP_SCORE_TICK:  return (uint32_t)ScoreTick(insn.a, insn.b);
      case OP_SEAM_DECAY:  SeamDecay(insn.a ? insn.a : 5u); return 0u;
      case OP_AUDIT_CHECK: return AuditInvariants() ? 1u : 0u;
      default:             ++invariant_faults_; return 0u;
    }
  }

  inline int32_t RegretQ12(uint32_t ch, uint32_t q) const {
    return (ch < kChannels) ? regret_q12_[ch][q & 3u] : 0;
  }
  inline uint32_t ObsCount(uint32_t ch, uint32_t q) const {
    return (ch < kChannels) ? obs_cnt_[ch][q & 3u] : 0u;
  }
  inline uint32_t BrineCount(uint32_t ch, uint32_t q) const {
    return (ch < kChannels) ? brine_cnt_[ch][q & 3u] : 0u;
  }
  inline uint8_t CurQuad() const { return cur_quad_; }
  inline uint64_t TickSeq() const { return tick_seq_; }
  inline uint32_t InvariantFaults() const { return invariant_faults_; }

 private:
  int32_t regret_q12_[kChannels][kQuads];
  uint32_t obs_cnt_[kChannels][kQuads];
  uint32_t brine_cnt_[kChannels][kQuads];
  uint8_t staged_p_q8_[kChannels];
  uint32_t active_mask_;
  uint64_t tick_seq_;
  uint32_t invariant_faults_;
  uint8_t cur_quad_;
  Phase phase_;
  uint8_t pad_[2];  // Explicit zero-initialized tail padding (eliminates uninit bytes)
};

}  // namespace atlas_tenet

#endif
