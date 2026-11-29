ingine_add_test(
  NAME portable_model_parity
  SOURCES test_portable_model_parity.cpp
  LIBS ingine_portable
  ORACLE
)

ingine_add_test(
  NAME portable_thermal_dflash2_1034
  SOURCES test_portable_thermal_dflash2_1034.cpp
  LIBS ingine_portable
)

ingine_add_test(
  NAME portable_generator_cache
  SOURCES test_portable_generator_cache.cpp
  LIBS ingine_portable
)
