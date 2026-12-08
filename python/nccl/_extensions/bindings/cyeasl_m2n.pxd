# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Adapted from the cybind-generated nccl_m2n bindings (cybind output version
# 0.2.0) for libeasl_m2n: easl names, no window entry point.

from libc.stdint cimport uint64_t
from nccl.bindings.cynccl cimport ncclResult_t, ncclDataType_t, ncclComm_t, _NCCLRESULT_T_INTERNAL_LOADING_ERROR



###############################################################################
# Types and constants
###############################################################################

# The generated declarations encode the M2N ABI, including these public
# constants, so wheel builds do not require the header at build time.
cdef extern from *:
    """
    #include <limits.h>
    enum {
      EASL_RESHARD_MESH_NDIMS = 2,
      EASL_RESHARD_MAX_MESH_DIMS = 2,
      EASL_RESHARD_MAX_TENSOR_DIMS = 3,
      EASL_RESHARD_REPLICATE = -1,
      EASL_M2N_CONFIG_UNDEF_INT = INT_MIN,
      EASL_M2N_API_MAGIC = 0x4d324e32u,
      EASL_M2N_API_VERSION = 2u
    };
    """
    enum:
        EASL_RESHARD_MESH_NDIMS
        EASL_RESHARD_MAX_MESH_DIMS
        EASL_RESHARD_MAX_TENSOR_DIMS
        EASL_RESHARD_REPLICATE
        EASL_M2N_CONFIG_UNDEF_INT
        EASL_M2N_API_MAGIC
        EASL_M2N_API_VERSION

# enums


# types
cdef extern from *:
    """
    #include <driver_types.h>
    #include <library_types.h>
    #include <cuComplex.h>
    """
    ctypedef void* cudaStream_t 'cudaStream_t'
    ctypedef int cudaError_t 'cudaError_t'

ctypedef void* easlM2nHandle_t 'easlM2nHandle_t'

ctypedef struct easlMesh_t 'easlMesh_t':
    size_t size
    unsigned int version
    int ndims
    int* dims
    int startRank

ctypedef struct easlM2nConfig_t 'easlM2nConfig_t':
    size_t size
    unsigned int magic
    unsigned int version
    int maxCta

ctypedef struct easlDistTensor_t 'easlDistTensor_t':
    size_t size
    unsigned int version
    void* dataPtr
    size_t* localShape
    int ndims
    ncclDataType_t dtype
    const easlMesh_t* mesh
    int* placements

ctypedef void* easlMembership_t 'easlMembership_t'
ctypedef void* easlView_t 'easlView_t'

ctypedef struct easlMembershipConfig_t 'easlMembershipConfig_t':
    size_t size
    unsigned int magic
    unsigned int version
    const char* endpoints
    const char* keyPrefix
    const char* jobId
    const easlMesh_t* replicaMesh
    int sourceCount
    int leaseTtlSec
    int opTimeoutMs
    int syncTimeoutMs
    int stallTimeoutMs
    int isolationAxes

ctypedef struct easlMemberInfo_t 'easlMemberInfo_t':
    uint64_t replicaId
    int rankInReplica


###############################################################################
# Functions
###############################################################################

cdef ncclResult_t easlM2nInit(easlM2nHandle_t* handle, const easlM2nConfig_t* config) except?_NCCLRESULT_T_INTERNAL_LOADING_ERROR nogil
cdef ncclResult_t easlM2nFinalize(easlM2nHandle_t handle) except?_NCCLRESULT_T_INTERNAL_LOADING_ERROR nogil
cdef ncclResult_t easlM2nGroupStart() except?_NCCLRESULT_T_INTERNAL_LOADING_ERROR nogil
cdef ncclResult_t easlM2nGroupEnd() except?_NCCLRESULT_T_INTERNAL_LOADING_ERROR nogil
cdef ncclResult_t easlM2nGroupAbort() except?_NCCLRESULT_T_INTERNAL_LOADING_ERROR nogil
cdef ncclResult_t easlReshard(easlM2nHandle_t handle, ncclComm_t comm, const easlDistTensor_t* src, const easlDistTensor_t* dst, cudaStream_t stream) except?_NCCLRESULT_T_INTERNAL_LOADING_ERROR nogil

# Membership and views (the fault-tolerant path)
cdef ncclResult_t easlMembershipCreate(const easlMembershipConfig_t* config, easlMembership_t* out) except?_NCCLRESULT_T_INTERNAL_LOADING_ERROR nogil
cdef ncclResult_t easlMembershipDestroy(easlMembership_t membership) except?_NCCLRESULT_T_INTERNAL_LOADING_ERROR nogil
cdef ncclResult_t easlSourceJoin(easlMembership_t membership, int sourceRank) except?_NCCLRESULT_T_INTERNAL_LOADING_ERROR nogil
cdef ncclResult_t easlMemberJoin(easlMembership_t membership, uint64_t replicaId, int rankInReplica) except?_NCCLRESULT_T_INTERNAL_LOADING_ERROR nogil
cdef ncclResult_t easlMemberLeave(easlMembership_t membership) except?_NCCLRESULT_T_INTERNAL_LOADING_ERROR nogil
cdef ncclResult_t easlMemberList(easlMembership_t membership, easlMemberInfo_t* members, int capacity, int* count, uint64_t* revision) except?_NCCLRESULT_T_INTERNAL_LOADING_ERROR nogil
cdef ncclResult_t easlViewAcquire(easlMembership_t membership, uint64_t version, easlView_t* out) except?_NCCLRESULT_T_INTERNAL_LOADING_ERROR nogil
cdef ncclResult_t easlViewGetInfo(easlView_t view, uint64_t* version, int* numSources, int* numMembers, int* viewRank) except?_NCCLRESULT_T_INTERNAL_LOADING_ERROR nogil
cdef ncclResult_t easlViewComplete(easlView_t view) except?_NCCLRESULT_T_INTERNAL_LOADING_ERROR nogil
cdef ncclResult_t easlViewRecovered(easlView_t view, int* recovered) except?_NCCLRESULT_T_INTERNAL_LOADING_ERROR nogil
cdef ncclResult_t easlViewFence(easlView_t view, uint64_t* fence) except?_NCCLRESULT_T_INTERNAL_LOADING_ERROR nogil
cdef ncclResult_t easlViewFenceSettled(easlView_t view, uint64_t fence, int wait, int* settled) except?_NCCLRESULT_T_INTERNAL_LOADING_ERROR nogil
cdef ncclResult_t easlViewRelease(easlView_t view) except?_NCCLRESULT_T_INTERNAL_LOADING_ERROR nogil
cdef ncclResult_t easlReshardView(easlM2nHandle_t handle, easlView_t view, const easlDistTensor_t* src, const easlDistTensor_t* dst, cudaStream_t stream) except?_NCCLRESULT_T_INTERNAL_LOADING_ERROR nogil

# Keep the error-detail query on the original no-throw Cython contract.
cdef const char* easlM2nGetLastError() noexcept nogil
