# Decode kernel tests against FP64 host oracles (synthetic weights at the model's shapes, < 1 GB of GPU memory).
ingine_add_test(NAME kernels_dense SOURCES test_dense.cpp LIBS ingine_kernels_dense GPU ORACLE TIMEOUT 600)
ingine_add_test(NAME kernels_moe SOURCES test_moe.cpp LIBS ingine_kernels_moe GPU ORACLE TIMEOUT 600)
ingine_add_test(NAME kernels_attn SOURCES test_attn.cpp LIBS ingine_kernels_attn GPU ORACLE TIMEOUT 900)
ingine_add_test(NAME kernels_head SOURCES test_head.cpp LIBS ingine_kernels_head GPU ORACLE TIMEOUT 600)
ingine_add_test(NAME kernels_dflash2 SOURCES test_dflash2.cpp LIBS ingine_kernels_dense ingine_kernels_draft GPU ORACLE TIMEOUT 600)
ingine_add_test(NAME kernels_loopcd SOURCES test_loopcd.cpp LIBS ingine_kernels_dense ingine_kernels_prefill GPU ORACLE TIMEOUT 600)
# host-side check of the opt-in FP64 log-scaling form (exact, distinct positions past 2^24); no GPU
ingine_add_test(NAME kernels_log_scale_tau SOURCES test_log_scale_tau.cpp ORACLE)
# every output bit of the M-wide weight-streaming and sliding-attention kernels (~1 GB of GPU memory)
ingine_add_test(NAME kernels_bitlock SOURCES test_bitlock.cpp
  LIBS ingine_kernels_dense ingine_kernels_moe ingine_kernels_attn GPU TIMEOUT 600)
