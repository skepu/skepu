# Paths of a built source tree (cmake --build build): the precompiler in the build, SkePU's headers in the sources. Included before
# skepu.mk by the Makefiles of the repository (examples/Makefile). Packages do not use it; their layout is the default of skepu.mk.
#
# Settings (in make/local.mk, which is read before these paths are used): SKEPU_SRC_PATH and LLVM_BUILD_REL_PATH, or SKEPU_TOOL and
# SKEPU_INCLUDE directly.

REPO_MK_DIR := $(patsubst %/,%,$(dir $(lastword $(MAKEFILE_LIST))))

SKEPU_SRC_PATH ?= $(REPO_MK_DIR)/..

LLVM_BUILD_REL_PATH ?= /build/
LLVM_BUILD_PATH = $(SKEPU_SRC_PATH)/$(LLVM_BUILD_REL_PATH)

SKEPU_INCLUDE ?= $(SKEPU_SRC_PATH)/skepu-headers/src
SKEPU_TOOL    ?= $(LLVM_BUILD_PATH)/llvm/bin/skepu-tool
