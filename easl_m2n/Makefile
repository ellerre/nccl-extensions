# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# See LICENSE.txt for more license information.

# Makefile for EASL M2N (SCATTER_ALLGATHER resharding as a standalone library).
#
# Usage:
#   make              - Build the shared library (default)
#   make lib          - Build build/lib/libeasl_m2n.so and build/include/easl_m2n.h
#   make bench        - Build build/bin/reshard_model_bench (needs MPI)
#   make install      - Install lib and header to PREFIX
#   make clean        - Remove all build artifacts
#   make bench-clean  - Remove only the bench binary
#   make help         - Show all targets and options
#
# Optional environment variables:
#   NCCL_HOME         - NCCL 2.30.5+ build or install (default: the vendored
#                       third_party/nccl/build, as for nccl_m2n)
#   CUDA_HOME         - CUDA installation (default: /usr/local/cuda)
#   MPI_HOME          - MPI installation (benchmarks only)
#   PREFIX            - Install prefix (default: /usr/local)
#   NVCC_GENCODE      - GPU arch flags (default: sm_80, sm_90, sm_100)
#   DEBUG             - 1=lineinfo, full=device debug
#   EASL_BUILDDIR     - Output directory (default: easl_m2n/build)

include Makefile.common

.PHONY: all build lib bench bench-clean clean install help

all: lib
build: lib

lib: $(EASL_LIBTARGET) $(EASL_HEADER_TARGET)

$(EASL_LIBTARGET): $(LIB_SRCS) $(LIB_OBJS) $(LIB_HDRS) $(EASL_VERSION_SCRIPT)
	@printf "Building $(EASL_LIBNAME)$(if $(NIXL_HOME), with NIXL from $(NIXL_HOME))...\n"
	@mkdir -p $(LIBDIR)
	$(NVCC) -shared -o $@ $(NVCUFLAGS) $(LIB_SRCS) $(LIB_OBJS) $(EASL_LIB_LDFLAGS)
	@printf "Done! Library at: $@\n"

# The view path's NIXL lane transport (only with NIXL_HOME; see Makefile.common).
$(OBJDIR)/reshard_sag_nixl_lanes.o: $(SRCDIR)/reshard_sag_nixl_lanes.cc $(LIB_HDRS)
	@mkdir -p $(OBJDIR)
	$(CXX) $(NIXL_CXXFLAGS) -c -o $@ $<

$(EASL_HEADER_TARGET): $(SRCDIR)/easl_m2n.h
	@mkdir -p $(INCDIR)
	cp $< $@

bench: lib
	@$(MAKE) --no-print-directory -C $(BENCHDIR) bench

bench-clean:
	@$(MAKE) --no-print-directory -C $(BENCHDIR) clean

PREFIX ?= /usr/local
install: lib
	@printf "Installing to $(PREFIX)...\n"
	@mkdir -p $(PREFIX)/lib $(PREFIX)/include
	cp $(EASL_LIBTARGET) $(PREFIX)/lib/
	cp $(EASL_HEADER_TARGET) $(PREFIX)/include/
	@printf "Done!\n"

clean: bench-clean
	rm -f $(EASL_LIBTARGET) $(EASL_HEADER_TARGET)
	rm -rf $(EASL_BUILDDIR)/obj

help:
	@echo "EASL M2N Makefile"
	@echo ""
	@echo "Targets:"
	@echo "  all (default) | lib   - Build libeasl_m2n.so and install easl_m2n.h into the build dir"
	@echo "  bench                 - Build reshard_model_bench (needs MPI)"
	@echo "  install               - Install to PREFIX (default: /usr/local)"
	@echo "  clean                 - Remove all build artifacts"
	@echo "  bench-clean           - Remove only the bench binary"
	@echo "  help                  - Show this help"
	@echo ""
	@echo "Optional:  NCCL_HOME, CUDA_HOME, MPI_HOME, PREFIX, NVCC_GENCODE, DEBUG,"
	@echo "           EASL_BUILDDIR (default: $(EASL_M2N_ROOT)/build)"
