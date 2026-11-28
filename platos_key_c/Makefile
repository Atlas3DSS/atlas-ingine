# Zero-dependency pure-C11 Universal Plato's Key Loader Makefile
# Targets: all, linux, cli, test, parity, android-arm64, wasm32, size-check, clean

CC       ?= cc
CFLAGS   ?= -std=c11 -O2 -Wall -Wextra -Werror -Wpedantic -ffp-contract=off -fvisibility=hidden
INCLUDES  = -Iinclude
BUILD     = build
LDFLAGS_M = -lm

# Optional cross-compiler overrides (set ANDROID_NDK_HOME or ANDROID_NDK_BIN in env or command line)
ANDROID_NDK_HOST ?= linux-x86_64
ifdef ANDROID_NDK_HOME
ANDROID_NDK_BIN  ?= $(ANDROID_NDK_HOME)/toolchains/llvm/prebuilt/$(ANDROID_NDK_HOST)/bin
else
ANDROID_NDK_BIN  ?=
endif
_NDK_PREFIX      := $(if $(ANDROID_NDK_BIN),$(ANDROID_NDK_BIN)/,)
ANDROID_CC       ?= $(_NDK_PREFIX)aarch64-linux-android24-clang
WASM_CC          ?= $(_NDK_PREFIX)clang
WASM_LD          ?= $(_NDK_PREFIX)wasm-ld

.PHONY: all linux cli test parity android-arm64 android-jni-arm64 wasm32 size-check clean

all: $(BUILD)/libplatos_key.so $(BUILD)/libplatos_key.a $(BUILD)/platos-key

$(BUILD):
	mkdir -p $(BUILD)

$(BUILD)/libplatos_key.so: src/platos_key_lib.c include/platos_key.h | $(BUILD)
	$(CC) $(CFLAGS) -fPIC -shared -DPLATOS_KEY_BUILD_SHARED=1 $(INCLUDES) src/platos_key_lib.c -o $@ $(LDFLAGS_M)

$(BUILD)/libplatos_key.a: src/platos_key_lib.c include/platos_key.h | $(BUILD)
	$(CC) $(CFLAGS) -fPIC $(INCLUDES) -c src/platos_key_lib.c -o $(BUILD)/platos_key_lib.o
	$(AR) rcs $@ $(BUILD)/platos_key_lib.o

$(BUILD)/platos-key: src/platos_key_cli.c include/platos_key.h | $(BUILD)
	$(CC) $(CFLAGS) $(INCLUDES) src/platos_key_cli.c -o $@ $(LDFLAGS_M)

$(BUILD)/test_platos_key: tests/test_platos_key.c include/platos_key.h | $(BUILD)
	$(CC) $(CFLAGS) $(INCLUDES) tests/test_platos_key.c -o $@ $(LDFLAGS_M)

test: $(BUILD)/test_platos_key
	$(BUILD)/test_platos_key

parity: $(BUILD)/libplatos_key.so $(BUILD)/platos-key
	python3 tests/test_parity_reference.py --lib $(BUILD)/libplatos_key.so --cli $(BUILD)/platos-key

android-arm64: include/platos_key.h src/platos_key_lib.c src/platos_key_cli.c | $(BUILD)
	$(ANDROID_CC) -std=c11 -O2 -Wall -Wextra -Werror -Wpedantic -ffp-contract=off -fvisibility=hidden \
		-fPIC -shared -Wl,-soname,libplatos_key.so -DPLATOS_KEY_BUILD_SHARED=1 $(INCLUDES) src/platos_key_lib.c \
		-o $(BUILD)/libplatos_key_android_arm64.so -lm
	$(ANDROID_CC) -std=c11 -O2 -Wall -Wextra -Werror -Wpedantic -ffp-contract=off -fvisibility=hidden \
		$(INCLUDES) src/platos_key_cli.c -o $(BUILD)/platos-key-android-arm64 -lm

android-jni-arm64: include/platos_key.h bindings/kotlin/platos_key_jni.c | $(BUILD)
	$(ANDROID_CC) -std=c11 -O2 -Wall -Wextra -Werror -ffp-contract=off -fvisibility=hidden \
		-fPIC -shared -Wl,-soname,libplatos_key_jni.so $(INCLUDES) bindings/kotlin/platos_key_jni.c \
		-o $(BUILD)/libplatos_key_jni_android_arm64.so -lm

wasm32: include/platos_key.h src/platos_key_lib.c | $(BUILD)
	$(WASM_CC) --target=wasm32 -std=c11 -Oz -Wall -Wextra -Werror -Wpedantic -ffp-contract=off \
		-nostdlib -fno-builtin -DPLATOS_KEY_WASM_FREESTANDING=1 -DPLATOS_KEY_BUILD_SHARED=1 \
		$(INCLUDES) -c src/platos_key_lib.c -o $(BUILD)/platos_key_wasm32.o
	$(WASM_LD) --no-entry --export-dynamic --allow-undefined-file=/dev/null \
		$(BUILD)/platos_key_wasm32.o -o $(BUILD)/libplatos_key.wasm

size-check: $(BUILD)/libplatos_key.so $(BUILD)/platos-key
	strip --strip-unneeded -o $(BUILD)/libplatos_key.stripped.so $(BUILD)/libplatos_key.so
	strip --strip-all -o $(BUILD)/platos-key.stripped $(BUILD)/platos-key
	ls -lh $(BUILD)/libplatos_key.so $(BUILD)/libplatos_key.stripped.so $(BUILD)/platos-key $(BUILD)/platos-key.stripped

clean:
	rm -rf $(BUILD) build-cmake
