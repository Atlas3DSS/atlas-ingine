# Provenance, Path Placeholders & Redaction Log

Verbatim path-placeholder map and pre/post-redaction SHA-256 audit log (42 published files) moved from the original `docs/evidence/README.md`.

- **Master Evidence Directory:** [README.md](README.md)
- **Full Inline Charts & Metric Summaries:** [CHARTS_AND_TABLES.md](CHARTS_AND_TABLES.md)
- **Foveated & External Benchmarks Redactions / Manifest:** [foveated/REDACTIONS.json](foveated/REDACTIONS.json) · [foveated/SHA256SUMS.txt](foveated/SHA256SUMS.txt)
- **v4 AgentX & Card-Hour Economics Provenance:** [v4_agentx_economics/V4_PROVENANCE.md](v4_agentx_economics/V4_PROVENANCE.md) · [v4_agentx_economics/SHA256SUMS.txt](v4_agentx_economics/SHA256SUMS.txt)

## Path placeholders

Local paths, machine names, internal names and hardware identifiers in the published files are replaced as follows. In Markdown text outside code spans the angle brackets are written with a backslash so that they display.

| Placeholder | Stands for |
|---|---|
| (no prefix) | the root of this repository; paths under it are written repository-relative |
| `<engines>/<name>/` | another checkout or branch worktree kept beside this repository |
| `<results>/` | the private results folder the measurements were written to |
| `<storage>/` | a local storage mount; the path after the mount point is kept |
| `<job-logs>/` | the job log folder |
| `<tracker>/` | the project's internal task tracker |
| `<home>/` | any other path under the home directory |
| `auditor` | the reviewer's internal name in path components and field values |
| `host-a`, `host-b`, `host-c` | three machine names, one placeholder per machine |
| `benchmarker` | other internal names, replaced by a role word |
| `card 0`, `card 1`, `card 2`, `card 3` | the GPU UUID and the PCI bus address of a card, replaced by the card's index in the data |
| `the figures as first reported` | the description of one source file, reworded |
| `[job-id]` | a job identifier of the internal job runner |
| `[rental-id]` | the instance number of a rented machine |
| `[receipt-id]` | an internal attestation receipt identifier |
| `[internal-ref]` / `follow-up` | an internal work-queue ticket reference |
| `branch_receipts` | normalized public section/artifact name for section `05` |

## Published files and their originals

Each published file is listed with its own sha256 and the sha256 of the private original it was derived from. The only differences between a published file and its original are the replacements in the table above; where the two hashes are equal the file is unchanged.

| File | sha256 published | sha256 original | Replacements | Note |
|---|---|---|---:|---|
| [01_thermal_memory/data.json](01_thermal_memory/data.json) | `ed52102d94668970d4353cf2e138000955d7cf105f8672f1b5507f5d10a5832a` | `c5278d944430720f5864d35ef6deb8a26ddbe017e3fe1bc04695b89a63df6e3b` | 131 |  |
| [01_thermal_memory/evidence_table.md](01_thermal_memory/evidence_table.md) | `3be0cce498e483b4320b0f923fb785179ed5ce6bfd6c20f6839ba9ecbb3600c1` | `e2161a155225a445cc469dcb72e503024833fb8173e2cb356824a544389fdf1f` | 131 |  |
| [01_thermal_memory/charts/a1_series_a_answers_grid.png](01_thermal_memory/charts/a1_series_a_answers_grid.png) | `673e4ec248ab200a647d710c686652d68ff46e9df3e3a384808e7fd60e853a9d` | `673e4ec248ab200a647d710c686652d68ff46e9df3e3a384808e7fd60e853a9d` | 0 |  |
| [01_thermal_memory/charts/a2_series_c_answers_grid.png](01_thermal_memory/charts/a2_series_c_answers_grid.png) | `f8f1df54b04cda9900a484da08593aedbaa9a15b062025bbcfe9aeebec7c5f16` | `f8f1df54b04cda9900a484da08593aedbaa9a15b062025bbcfe9aeebec7c5f16` | 0 |  |
| [01_thermal_memory/charts/b_gpu_memory_and_parked_host_ram.png](01_thermal_memory/charts/b_gpu_memory_and_parked_host_ram.png) | `84564e963ba9c7bf5ec3b9cefc94f7ea7cc405d0bb5ff2c89c146027f2c5c1c6` | `84564e963ba9c7bf5ec3b9cefc94f7ea7cc405d0bb5ff2c89c146027f2c5c1c6` | 0 |  |
| [01_thermal_memory/charts/c_decode_by_context_length.png](01_thermal_memory/charts/c_decode_by_context_length.png) | `aeb2b8bfa720ef1b99e96c4c5e74cc8d7fdf1787a2c45a56a252e4e5c789c7db` | `aeb2b8bfa720ef1b99e96c4c5e74cc8d7fdf1787a2c45a56a252e4e5c789c7db` | 0 |  |
| [01_thermal_memory/charts/d_h256_rotation_generated_vectors.png](01_thermal_memory/charts/d_h256_rotation_generated_vectors.png) | `b72159c941db67347e776dfa454fad6fd1bdd5fb1b6e34e1b6ee4568ad2ade3f` | `b72159c941db67347e776dfa454fad6fd1bdd5fb1b6e34e1b6ee4568ad2ade3f` | 0 |  |
| [01_thermal_memory/charts/e_one_v100_bounded_against_dense.png](01_thermal_memory/charts/e_one_v100_bounded_against_dense.png) | `5ba256b2c1a68a2de485802235f430f4d8ee8b0ca1b260b35d8708962ae0bd10` | `5ba256b2c1a68a2de485802235f430f4d8ee8b0ca1b260b35d8708962ae0bd10` | 0 |  |
| [02_async_packing/data.json](02_async_packing/data.json) | `4bfd375bd4017a25ace1a3abd516b1b48630aeacb429225bbe089123ee1d078d` | `464ce629a72d59cd7a2ad7acef5530a8aae279f14206af3bc0d3a486ce9ba679` | 239 |  |
| [02_async_packing/evidence_table.md](02_async_packing/evidence_table.md) | `4d2f864bbc6db11ea66778471da35ef9339e7f72396e9e8d6dab7191d3862cf5` | `682c66d2168292131e818be03bf758435d23d4c3f9897ef480d3ae384999f521` | 239 |  |
| [02_async_packing/charts/a_async_retry_1m_2m_times.png](02_async_packing/charts/a_async_retry_1m_2m_times.png) | `ba2080176620521f36907ff217f56f1b90ccd5c3b41c2bea2f3a87e24efb021e` | `ba2080176620521f36907ff217f56f1b90ccd5c3b41c2bea2f3a87e24efb021e` | 0 |  |
| [02_async_packing/charts/b_parity_check_matrix.png](02_async_packing/charts/b_parity_check_matrix.png) | `375dcf155c9251998eb5812a0a35067578088900ff8faa84614c372d6e338cee` | `375dcf155c9251998eb5812a0a35067578088900ff8faa84614c372d6e338cee` | 0 |  |
| [02_async_packing/charts/c_prefill_rate_by_context.png](02_async_packing/charts/c_prefill_rate_by_context.png) | `c5fcc96191f1ab522a802bf22d77aba1aca9e9cce2588fba2cf0bc06c0eb58d5` | `c5fcc96191f1ab522a802bf22d77aba1aca9e9cce2588fba2cf0bc06c0eb58d5` | 0 |  |
| [02_async_packing/charts/d_pair_sync_async_same_commit.png](02_async_packing/charts/d_pair_sync_async_same_commit.png) | `ac9ee9638a56267caf3c01bea9d47076a1bdc44017442dc2094eaefbcbc64afc` | `ac9ee9638a56267caf3c01bea9d47076a1bdc44017442dc2094eaefbcbc64afc` | 0 |  |
| [03_shifter_sq4/data.json](03_shifter_sq4/data.json) | `9ba6e68e62d59c47eff480f0164f9b4e864479ab4abc7d56e7965a8728788b29` | `2dea770ace5705499ed6ac0eae87051c5c1cdb4b4af55e6c5414f5ba4e94dce5` | 9 |  |
| [03_shifter_sq4/evidence_table.md](03_shifter_sq4/evidence_table.md) | `c4d938b35d40d04bdd6c51fda047935d47d17a323b0a193d73d2472e3fd2f0cc` | `de7832c00c518c3bb1fbc8716c607c85d08c736d1bcfe8804de428767f2afe9e` | 9 |  |
| [03_shifter_sq4/charts/err_vs_bpw_qwen38.png](03_shifter_sq4/charts/err_vs_bpw_qwen38.png) | `3b2f81bdd5ca05e32abf3c3f2db384b0ed608fb8327224e03aef806b0e1f3d1c` | `3b2f81bdd5ca05e32abf3c3f2db384b0ed608fb8327224e03aef806b0e1f3d1c` | 0 |  |
| [03_shifter_sq4/charts/err_vs_bpw_qwen4exp.png](03_shifter_sq4/charts/err_vs_bpw_qwen4exp.png) | `b69725019adacc256d12fae394e675df0a3f9043809cad52c9a9456230942f41` | `b69725019adacc256d12fae394e675df0a3f9043809cad52c9a9456230942f41` | 0 |  |
| [03_shifter_sq4/charts/tflops_vs_m_pro6000_qwen38.png](03_shifter_sq4/charts/tflops_vs_m_pro6000_qwen38.png) | `e95cc2bd89064d6311d31c66806bebe6ba7ad8bdaa45d7fbeb06716e6f7d7a00` | `e95cc2bd89064d6311d31c66806bebe6ba7ad8bdaa45d7fbeb06716e6f7d7a00` | 0 |  |
| [03_shifter_sq4/charts/tflops_vs_m_pro6000_qwen4exp.png](03_shifter_sq4/charts/tflops_vs_m_pro6000_qwen4exp.png) | `ad9cc1e154972adfeff18ab7692d42f43b98bed7e89f7c98678b19be9a058b87` | `ad9cc1e154972adfeff18ab7692d42f43b98bed7e89f7c98678b19be9a058b87` | 0 |  |
| [03_shifter_sq4/charts/tflops_vs_m_rtx3090_qwen38.png](03_shifter_sq4/charts/tflops_vs_m_rtx3090_qwen38.png) | `9a8872282157baf6cea51e32b56fd098ff1d1fbfe5d5183df12ab933e1946110` | `9a8872282157baf6cea51e32b56fd098ff1d1fbfe5d5183df12ab933e1946110` | 0 |  |
| [03_shifter_sq4/charts/tflops_vs_m_rtx3090_qwen4exp.png](03_shifter_sq4/charts/tflops_vs_m_rtx3090_qwen4exp.png) | `a1dd0e692be3cdc2a19a6cd4fb9d348aec6d7224d84f29932930f8a07782cbb4` | `a1dd0e692be3cdc2a19a6cd4fb9d348aec6d7224d84f29932930f8a07782cbb4` | 0 |  |
| [04_e0m3_execution/data.json](04_e0m3_execution/data.json) | `ac04392e105f5c2f843ea199baea8da93b81ddfbcd65ccae7f7355891ba5ee1a` | `cd222dca82bc0c836421302e18d9a3fff3161a6c230605403f2edaf7c98f3c2a` | 15 |  |
| [04_e0m3_execution/evidence_table.md](04_e0m3_execution/evidence_table.md) | `b700abfb3814dab330d03c2c7c919feee7180facefe313269fee1dadd362b0f7` | `c09324020519ad28e58c6aeb65f58b63cbd3eddae2fd86aef3cc82922b0ceae1` | 15 |  |
| [04_e0m3_execution/charts/tradeoff_qwen38_down.png](04_e0m3_execution/charts/tradeoff_qwen38_down.png) | `c8c11cf256408d69c9baa3d53a73e8f52203ec98b5c71992e7d212a7d2c8a0e0` | `c8c11cf256408d69c9baa3d53a73e8f52203ec98b5c71992e7d212a7d2c8a0e0` | 0 |  |
| [04_e0m3_execution/charts/tradeoff_qwen38_gate_up.png](04_e0m3_execution/charts/tradeoff_qwen38_gate_up.png) | `6e5a86a3c91fdaa23d2489cfa330b7efd1e38d603fe217b6ab18adcaa400ba67` | `6e5a86a3c91fdaa23d2489cfa330b7efd1e38d603fe217b6ab18adcaa400ba67` | 0 |  |
| [04_e0m3_execution/charts/tradeoff_qwen38_qkv.png](04_e0m3_execution/charts/tradeoff_qwen38_qkv.png) | `63c52941db73adaec980b9b1462a8d65d730e9912db0621d669e699532540797` | `63c52941db73adaec980b9b1462a8d65d730e9912db0621d669e699532540797` | 0 |  |
| [04_e0m3_execution/charts/tradeoff_qwen4exp_attn_o.png](04_e0m3_execution/charts/tradeoff_qwen4exp_attn_o.png) | `41937e4155488b876f9453f684a0a33f91026145f41cc41dd1dcdcac23252872` | `41937e4155488b876f9453f684a0a33f91026145f41cc41dd1dcdcac23252872` | 0 |  |
| [04_e0m3_execution/charts/tradeoff_qwen4exp_gdn.png](04_e0m3_execution/charts/tradeoff_qwen4exp_gdn.png) | `f2eb580a0605b36e520127d5c1326d4f40c0105cf69ad20356fdbb84383b5e36` | `f2eb580a0605b36e520127d5c1326d4f40c0105cf69ad20356fdbb84383b5e36` | 0 |  |
| [04_e0m3_execution/charts/tradeoff_qwen4exp_qkv.png](04_e0m3_execution/charts/tradeoff_qwen4exp_qkv.png) | `e8daae0dece73b5063fd6a2d6eb47622ffbcd09b078deecf546978ad5b35e057` | `e8daae0dece73b5063fd6a2d6eb47622ffbcd09b078deecf546978ad5b35e057` | 0 |  |
| [05_branch_receipts/data.json](05_branch_receipts/data.json) | `07e98c5d0cb9b700ca9687d53328906abe6015c7f9385cf1be06da410e2ceeba` | `04220dbd018774d341b10d669ad09e974c2ae824ef391aae33b7fec11b7317a8` | 65 |  |
| [05_branch_receipts/evidence_table.md](05_branch_receipts/evidence_table.md) | `fc6c3445f3f0ffda644840ad66005bb35fb1006ab31c7de008a98d1fc558b8fc` | `18e9f9e78705c559df02b0b3dbeb2a5818fe03279beb47d47b2e40c31cc3d31a` | 65 |  |
| [05_branch_receipts/charts/check_matrix.png](05_branch_receipts/charts/check_matrix.png) | `322b194ff530266a5715de0c51925dbe6865ae7e79e4dd23c499936c3094f3b5` | `322b194ff530266a5715de0c51925dbe6865ae7e79e4dd23c499936c3094f3b5` | 0 |  |
| [05_branch_receipts/charts/collapse_before_after.png](05_branch_receipts/charts/collapse_before_after.png) | `f74e9ec0a25ce86018754b640245e0fb435aca66b4b2153a23a0e3bf8b552e45` | `f74e9ec0a25ce86018754b640245e0fb435aca66b4b2153a23a0e3bf8b552e45` | 0 |  |
| [05_branch_receipts/charts/verify_time_vs_size.png](05_branch_receipts/charts/verify_time_vs_size.png) | `25703dccc48969380fb7f70e42b9e4f1b883c2e63418a4c4d205e8589763bdb0` | `25703dccc48969380fb7f70e42b9e4f1b883c2e63418a4c4d205e8589763bdb0` | 0 |  |
| [long_context_videos/video3_prefill_data.md](long_context_videos/video3_prefill_data.md) | `7826f518041739e7c60d804ea65120ff720eaaf7751917f1cbca40eb0fb1afc5` | `d604d3b61fc0691f778b01029618e186af0653120e3e368dbeb2e92299004423` | 1 |  |
| [long_context_videos/video3_later_runs.json](long_context_videos/video3_later_runs.json) | `2df852698f590070c01da898c47a5c31bf354dabd6d2b74f4308865db8d77990` | `8161aeee8ae1a15a7e0397b8129def864ca1a5133722876e224e865ff92b8331` | 7 |  |
| [long_context_videos/video4_decode_data.md](long_context_videos/video4_decode_data.md) | `94be6d00ccadfa89cbf317d62ed0269f675af09941acdbcea794f1dcf2c867ca` | `7385f86209050023bc438382cee9c1189260c7e2c31f879fe54f3359540c755e` | 1 |  |
| [long_context_videos/video4_decode_data.json](long_context_videos/video4_decode_data.json) | `e5981b7756a09e00e98f920111e74570add299f485666f26408c9f0cc79012a8` | `13f51d7f003c4b2208fdcfd06a76a4f6a204915452da37bb2302ef59f1241451` | 3 |  |
| [four_v100_dense_run/showcase_data.md](four_v100_dense_run/showcase_data.md) | `acfa87739875887a92004ab91e14639e76e02badc934f32dcf1303068f333202` | `5aa587657f46f834c46a47c861eddeff6d55dc36ecf553227a8937c705d02349` | 10 |  |
| [four_v100_dense_run/showcase_data.json](four_v100_dense_run/showcase_data.json) | `6ed4cee88e8f8fe769295e3f4cf9f8f67578acc25fd933b838fbbdf35b771c89` | `930a0a279d71bc0257a562f991f8b35b4533f9a3b702c5fd1cd7a011fe4bb1c5` | 12 |  |
| [verified_ledger_safety/multimodal_safety_results_v2_3arm.json](verified_ledger_safety/multimodal_safety_results_v2_3arm.json) | `8f555632b062f303fbb07b906c052d7434b27c02167ca9e3480eb8bd5753bac8` | `14d89e5d9402990d0f46242b9b97c8c580b6e070c9b1d87ddb630a0974885771` | 3 | the reports cite the original, 14d89e5d9402 |
