# v4 AgentX Serving & Single-Card Economics

*Scope: WHOLE MODEL, MEASURED · EXTERNAL BENCHMARK (`agentx-harness==1.0.14`, `semianalysis_cc_traces_weka_062126`, `c=4` concurrent sessions, seed `42`, zero `--unsafe-override`) + OWNED/RENTED CARD-HOUR ECONOMICS.*

This folder collects the scrubbed scoreboards and cryptographic provenance backing the two v4 front-door figures in the root [README.md](../../../README.md):

- **v4 Measured Spec Sheet:** [docs/media/atlas_ingine_v4_spec_sheet.png](../../media/atlas_ingine_v4_spec_sheet.png) (`sha256: c9eeeef1bb9baf29e9a365a85048a433bada6199cce7db618f81b73403aae569`)
- **v4 Card-Hour Economics Chart:** [docs/media/atlas_ingine_v4_card_hour_economics.png](../../media/atlas_ingine_v4_card_hour_economics.png) (`sha256: cca68d8b90e98022100e3ec66e635df49e78e65594f68a55f751961deb3e7c31`)

## Contents

| File | Purpose |
|---|---|
| [SCOREBOARD_27B_3WAY_SUMMARY.md](SCOREBOARD_27B_3WAY_SUMMARY.md) | Same-model `Qwen3.8-27B` (`NVFP4`) 3-engine valid AgentX scoreboard on `1× RTX PRO 6000` (`SGLang 0.5.23`, `vLLM 0.34.0`, `Atlas-Ingine PR #124`), Phase 2–4 engineering progression, and the `Inkling-2-Mini` single-card ladder (`1× PRO 6000`, `1× RTX 4090`, rented `1× NVIDIA B300 SXM6 AC`). |
| [V4_PROVENANCE.md](V4_PROVENANCE.md) | Owned-card TCO and break-even (`BE50`) formula, scored-window power methodology, exact build/weight pins, and SHA-256 hashes for every source export feeding both v4 charts. |
| [SHA256SUMS.txt](SHA256SUMS.txt) | SHA-256 manifest covering the three Markdown documents in this directory. |

## Key Comparisons at a Glance

Compare strictly within the same model group. Break-even (`BE50`) uses Dec 2026 market pricing (`$16,000` RTX PRO 6000 NVIDIA direct list, `$4,000` RTX 4090 NIB street; see [V4_PROVENANCE.md](V4_PROVENANCE.md) for the full `$11.5K–$25K` turnkey sensitivity band). `llama.cpp port` and `SGLang 0.5.9` were not marked `submission_valid` by AgentX (`<95%` window coverage) and are listed for completeness only.

| Model | Engine & Hardware | Valid | Output tok/s | Total tok/s | Scored Mean Power | Output tok/s/W | 50%-Use Break-Even (`/1M` out) |
|---|---|---:|---:|---:|---:|---:|---:|
| `Qwen3.8-27B` (`NVFP4`) | `SGLang 0.5.23`, `1× RTX PRO 6000` (`900 s`) | `true` | `69.83` | `9,645` | `431.40 W` | `0.162` | `$5.41` |
| `Qwen3.8-27B` (`NVFP4`) | `vLLM 0.34.0`, `1× RTX PRO 6000` (`900 s`) | `true` | `19.04` | `4,412` | `473.78 W` | `0.040` | `$20.01` |
| `Qwen3.8-27B` (`NVFP4`) | `Atlas-Ingine` (`PR #124`), `1× RTX PRO 6000` (`900 s`) | `true` | `13.72` | `3,975` | `329.30 W` | `0.042` | `$27.00` |
| `Qwen3.8-27B` (`FP8`) | `SGLang 0.5.9`, `1× RTX PRO 6000` (`900 s`) | `false` | `12.35` | `3,481` | `421.72 W` | `0.029` | `$30.54` |
| `Inkling-2-Mini` (`NVFP4`) | `Atlas-Ingine`, `1× RTX PRO 6000` (`900 s`) | `true` | `166.10` | `20,015` | `362.66 W` | `0.458` | `$2.24` |
| `Inkling-2-Mini` (`NVFP4`) | `Atlas-Ingine`, `1× RTX 4090` (`3,600 s`) | `true` | `87.11` | `11,649` | `231.24 W` | `0.377` | `$1.29` |
| `Inkling-2-Mini` (`NVFP4`) | `Atlas-Ingine`, rented `1× B300 SXM6 AC` (`900 s`) | `true` | `140.23` | `18,254` | `416.12 W` | `0.337` | `$43.52` (rental) |
| `Inkling-2-Mini` (`Q8_0`) | `llama.cpp` branch, `1× RTX PRO 6000` (`900 s`) | `false` | `9.74` | `2,356` | `363.54 W` | `0.027` | `$38.29` |

## Related Evidence

- **Master Evidence Directory:** [docs/evidence/README.md](../README.md)
- **Raw AgentX `4090` / `PRO 6000`, `100M` `RTX 5090`, RULER `13/13`, BABILong, Hurdle & SWE-bench Pro Exports:** [docs/evidence/foveated/README.md](../foveated/README.md)
