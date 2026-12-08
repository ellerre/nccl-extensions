# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Adapted from the cybind-generated nccl_m2n bindings (cybind output version
# 0.2.0) for libeasl_m2n: easl names, no window entry point.

from ._internal cimport easl_m2n as _easl_m2n


###############################################################################
# Wrapper functions
###############################################################################

cdef ncclResult_t easlM2nInit(easlM2nHandle_t* handle, const easlM2nConfig_t* config) except?_NCCLRESULT_T_INTERNAL_LOADING_ERROR nogil:
    return _easl_m2n._easlM2nInit(handle, config)


cdef ncclResult_t easlM2nFinalize(easlM2nHandle_t handle) except?_NCCLRESULT_T_INTERNAL_LOADING_ERROR nogil:
    return _easl_m2n._easlM2nFinalize(handle)


cdef ncclResult_t easlM2nGroupStart() except?_NCCLRESULT_T_INTERNAL_LOADING_ERROR nogil:
    return _easl_m2n._easlM2nGroupStart()


cdef ncclResult_t easlM2nGroupEnd() except?_NCCLRESULT_T_INTERNAL_LOADING_ERROR nogil:
    return _easl_m2n._easlM2nGroupEnd()


cdef ncclResult_t easlM2nGroupAbort() except?_NCCLRESULT_T_INTERNAL_LOADING_ERROR nogil:
    return _easl_m2n._easlM2nGroupAbort()


cdef ncclResult_t easlReshard(easlM2nHandle_t handle, ncclComm_t comm, const easlDistTensor_t* src, const easlDistTensor_t* dst, cudaStream_t stream) except?_NCCLRESULT_T_INTERNAL_LOADING_ERROR nogil:
    return _easl_m2n._easlReshard(handle, comm, src, dst, stream)


cdef const char* easlM2nGetLastError() noexcept nogil:
    return _easl_m2n._easlM2nGetLastError()


cdef ncclResult_t easlMembershipCreate(const easlMembershipConfig_t* config, easlMembership_t* out) except?_NCCLRESULT_T_INTERNAL_LOADING_ERROR nogil:
    return _easl_m2n._easlMembershipCreate(config, out)

cdef ncclResult_t easlMembershipDestroy(easlMembership_t membership) except?_NCCLRESULT_T_INTERNAL_LOADING_ERROR nogil:
    return _easl_m2n._easlMembershipDestroy(membership)

cdef ncclResult_t easlSourceJoin(easlMembership_t membership, int sourceRank) except?_NCCLRESULT_T_INTERNAL_LOADING_ERROR nogil:
    return _easl_m2n._easlSourceJoin(membership, sourceRank)

cdef ncclResult_t easlMemberJoin(easlMembership_t membership, uint64_t replicaId, int rankInReplica) except?_NCCLRESULT_T_INTERNAL_LOADING_ERROR nogil:
    return _easl_m2n._easlMemberJoin(membership, replicaId, rankInReplica)

cdef ncclResult_t easlMemberLeave(easlMembership_t membership) except?_NCCLRESULT_T_INTERNAL_LOADING_ERROR nogil:
    return _easl_m2n._easlMemberLeave(membership)

cdef ncclResult_t easlMemberList(easlMembership_t membership, easlMemberInfo_t* members, int capacity, int* count, uint64_t* revision) except?_NCCLRESULT_T_INTERNAL_LOADING_ERROR nogil:
    return _easl_m2n._easlMemberList(membership, members, capacity, count, revision)

cdef ncclResult_t easlViewAcquire(easlMembership_t membership, uint64_t version, easlView_t* out) except?_NCCLRESULT_T_INTERNAL_LOADING_ERROR nogil:
    return _easl_m2n._easlViewAcquire(membership, version, out)

cdef ncclResult_t easlViewGetInfo(easlView_t view, uint64_t* version, int* numSources, int* numMembers, int* viewRank) except?_NCCLRESULT_T_INTERNAL_LOADING_ERROR nogil:
    return _easl_m2n._easlViewGetInfo(view, version, numSources, numMembers, viewRank)

cdef ncclResult_t easlViewComplete(easlView_t view) except?_NCCLRESULT_T_INTERNAL_LOADING_ERROR nogil:
    return _easl_m2n._easlViewComplete(view)

cdef ncclResult_t easlViewRecovered(easlView_t view, int* recovered) except?_NCCLRESULT_T_INTERNAL_LOADING_ERROR nogil:
    return _easl_m2n._easlViewRecovered(view, recovered)

cdef ncclResult_t easlViewFence(easlView_t view, uint64_t* fence) except?_NCCLRESULT_T_INTERNAL_LOADING_ERROR nogil:
    return _easl_m2n._easlViewFence(view, fence)

cdef ncclResult_t easlViewFenceSettled(easlView_t view, uint64_t fence, int wait, int* settled) except?_NCCLRESULT_T_INTERNAL_LOADING_ERROR nogil:
    return _easl_m2n._easlViewFenceSettled(view, fence, wait, settled)

cdef ncclResult_t easlViewRelease(easlView_t view) except?_NCCLRESULT_T_INTERNAL_LOADING_ERROR nogil:
    return _easl_m2n._easlViewRelease(view)

cdef ncclResult_t easlReshardView(easlM2nHandle_t handle, easlView_t view, const easlDistTensor_t* src, const easlDistTensor_t* dst, cudaStream_t stream) except?_NCCLRESULT_T_INTERNAL_LOADING_ERROR nogil:
    return _easl_m2n._easlReshardView(handle, view, src, dst, stream)
