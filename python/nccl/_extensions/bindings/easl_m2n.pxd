# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Adapted from the cybind-generated nccl_m2n bindings (cybind output version
# 0.2.0) for libeasl_m2n: easl names, no window entry point.

from libc.stdint cimport intptr_t

from .cyeasl_m2n cimport *


###############################################################################
# Types
###############################################################################

ctypedef easlM2nHandle_t Handle

ctypedef ncclComm_t Comm
ctypedef cudaStream_t Stream


###############################################################################
# Functions
###############################################################################

cpdef intptr_t init(intptr_t config) except? 0
cpdef finalize(intptr_t handle)
cpdef group_start()
cpdef group_end()
cpdef group_abort()
cpdef reshard(intptr_t handle, intptr_t comm, intptr_t src, intptr_t dst, intptr_t stream)
