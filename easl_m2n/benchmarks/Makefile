# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# See LICENSE.txt for more license information.

# Makefile for the EASL M2N benchmark: reshard_model_bench linked against
# libeasl_m2n. Builds standalone (`make` here) or from the parent (`make bench`).
#
# Usage:
#   make | make bench   - Build $(EASL_BUILDDIR)/bin/reshard_model_bench
#   make clean          - Remove the bench binary
#   make help           - Show this help

include ../Makefile.common

MODEL_BENCH_SRCS := $(BENCHDIR)/reshard_model_bench.cu $(BENCHDIR)/bench_common_kernels.cu
BENCH_HDRS := $(BENCHDIR)/bench_common.h $(BENCHDIR)/bench_common_kernels.h $(BENCHDIR)/view_isolation.h

.PHONY: all bench clean help

all: bench
bench: $(BINDIR)/reshard_model_bench

$(BINDIR)/reshard_model_bench: $(MODEL_BENCH_SRCS) $(BENCH_HDRS) $(EASL_LIBTARGET) $(LIB_HDRS)
	@printf "Building reshard_model_bench (EASL M2N)...\n"
	@mkdir -p $(BINDIR)
	$(NVCC) -o $@ $(NVCUFLAGS) $(MPI_CFLAGS) $(MODEL_BENCH_SRCS) $(EASL_CLIENT_LDFLAGS) $(BENCH_LDFLAGS)
	@printf "Done! Model benchmark binary at: $@\n"

$(EASL_LIBTARGET):
	@$(MAKE) --no-print-directory -C $(EASL_M2N_ROOT) lib

clean:
	rm -f $(BINDIR)/reshard_model_bench

help:
	@echo "benchmarks/Makefile — EASL M2N model benchmark"
	@echo "  bench (default)  - Build $(BINDIR)/reshard_model_bench"
	@echo "  clean            - Remove the bench binary"
