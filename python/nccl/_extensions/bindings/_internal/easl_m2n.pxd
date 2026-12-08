# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# See LICENSE.txt for more license information.

from ..cyeasl_m2n cimport *


###############################################################################
# Wrapper functions
###############################################################################

cdef ncclResult_t _easlM2nInit(easlM2nHandle_t* handle, const easlM2nConfig_t* config) except?_NCCLRESULT_T_INTERNAL_LOADING_ERROR nogil
cdef ncclResult_t _easlM2nFinalize(easlM2nHandle_t handle) except?_NCCLRESULT_T_INTERNAL_LOADING_ERROR nogil
cdef ncclResult_t _easlM2nGroupStart() except?_NCCLRESULT_T_INTERNAL_LOADING_ERROR nogil
cdef ncclResult_t _easlM2nGroupEnd() except?_NCCLRESULT_T_INTERNAL_LOADING_ERROR nogil
cdef ncclResult_t _easlM2nGroupAbort() except?_NCCLRESULT_T_INTERNAL_LOADING_ERROR nogil
cdef const char* _easlM2nGetLastError() noexcept nogil
cdef ncclResult_t _easlReshard(easlM2nHandle_t handle, ncclComm_t comm, const easlDistTensor_t* src, const easlDistTensor_t* dst, cudaStream_t stream) except?_NCCLRESULT_T_INTERNAL_LOADING_ERROR nogil
cdef ncclResult_t _easlMembershipCreate(const easlMembershipConfig_t* config, easlMembership_t* out) except?_NCCLRESULT_T_INTERNAL_LOADING_ERROR nogil
cdef ncclResult_t _easlMembershipDestroy(easlMembership_t membership) except?_NCCLRESULT_T_INTERNAL_LOADING_ERROR nogil
cdef ncclResult_t _easlSourceJoin(easlMembership_t membership, int sourceRank) except?_NCCLRESULT_T_INTERNAL_LOADING_ERROR nogil
cdef ncclResult_t _easlMemberJoin(easlMembership_t membership, uint64_t replicaId, int rankInReplica) except?_NCCLRESULT_T_INTERNAL_LOADING_ERROR nogil
cdef ncclResult_t _easlMemberLeave(easlMembership_t membership) except?_NCCLRESULT_T_INTERNAL_LOADING_ERROR nogil
cdef ncclResult_t _easlMemberList(easlMembership_t membership, easlMemberInfo_t* members, int capacity, int* count, uint64_t* revision) except?_NCCLRESULT_T_INTERNAL_LOADING_ERROR nogil
cdef ncclResult_t _easlViewAcquire(easlMembership_t membership, uint64_t version, easlView_t* out) except?_NCCLRESULT_T_INTERNAL_LOADING_ERROR nogil
cdef ncclResult_t _easlViewGetInfo(easlView_t view, uint64_t* version, int* numSources, int* numMembers, int* viewRank) except?_NCCLRESULT_T_INTERNAL_LOADING_ERROR nogil
cdef ncclResult_t _easlViewComplete(easlView_t view) except?_NCCLRESULT_T_INTERNAL_LOADING_ERROR nogil
cdef ncclResult_t _easlViewRecovered(easlView_t view, int* recovered) except?_NCCLRESULT_T_INTERNAL_LOADING_ERROR nogil
cdef ncclResult_t _easlViewFence(easlView_t view, uint64_t* fence) except?_NCCLRESULT_T_INTERNAL_LOADING_ERROR nogil
cdef ncclResult_t _easlViewFenceSettled(easlView_t view, uint64_t fence, int wait, int* settled) except?_NCCLRESULT_T_INTERNAL_LOADING_ERROR nogil
cdef ncclResult_t _easlViewRelease(easlView_t view) except?_NCCLRESULT_T_INTERNAL_LOADING_ERROR nogil
cdef ncclResult_t _easlReshardView(easlM2nHandle_t handle, easlView_t view, const easlDistTensor_t* src, const easlDistTensor_t* dst, cudaStream_t stream) except?_NCCLRESULT_T_INTERNAL_LOADING_ERROR nogil
