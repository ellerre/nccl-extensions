# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# See LICENSE.txt for more license information.

from libc.stdint cimport intptr_t

import os
import threading

from cuda.pathfinder import load_nvidia_dynamic_lib
from .utils import FunctionNotFoundError


###############################################################################
# Extern
###############################################################################

cdef extern from "<dlfcn.h>" nogil:
    void* dlopen(const char*, int)
    char* dlerror()
    void* dlsym(void*, const char*)
    int dlclose(void*)

    enum:
        RTLD_NOW
        RTLD_GLOBAL

###############################################################################
# Library resolution
###############################################################################

def _candidate_library_paths() -> list[str]:
    explicit = os.environ.get("EASL_M2N_LIBRARY")
    if explicit:
        return [explicit]

    # With no explicit override, prefer the native library bundled with this
    # facade before environment and SONAME fallbacks.
    candidates = [os.path.normpath(os.path.join(
        os.path.dirname(__file__), "..", "..", "..", "easl_m2n", "lib", "libeasl_m2n.so"
    ))]

    home = os.environ.get("EASL_M2N_HOME")
    if home:
        candidates.append(os.path.join(home, "lib", "libeasl_m2n.so"))

    conda_prefix = os.environ.get("CONDA_PREFIX")
    if conda_prefix:
        for subdir in ("lib", "lib64"):
            candidates.append(os.path.join(conda_prefix, subdir, "libeasl_m2n.so"))

    for env_var in ("CUDA_HOME", "CUDA_PATH"):
        root = os.environ.get(env_var)
        if root:
            for subdir in ("lib", "lib64"):
                candidates.append(os.path.join(root, subdir, "libeasl_m2n.so"))

    candidates.append("libeasl_m2n.so")
    return candidates


cdef void* load_library() except* with gil:
    load_nvidia_dynamic_lib("nccl")

    cdef void* handle = NULL
    cdef bytes path_bytes
    cdef char* err_msg
    errors = []

    for path in _candidate_library_paths():
        if path != "libeasl_m2n.so" and not os.path.exists(path):
            errors.append(f"{path}: not found")
            continue
        path_bytes = path.encode()
        handle = dlopen(path_bytes, RTLD_NOW | RTLD_GLOBAL)
        if handle != NULL:
            return handle
        err_msg = dlerror()
        if err_msg != NULL:
            errors.append(f"{path}: {err_msg.decode()}")
        else:
            errors.append(f"{path}: dlopen failed")

    raise RuntimeError(
        "Failed to dlopen libeasl_m2n.so. Set EASL_M2N_LIBRARY to the "
        "shared library path or EASL_M2N_HOME to an install prefix. Tried: "
        + "; ".join(errors)
    )


###############################################################################
# Wrapper init
###############################################################################

cdef object __symbol_lock = threading.Lock()
cdef bint __py_easl_m2n_init = False
cdef void* __library_handle = NULL

cdef void* __easlM2nInit = NULL
cdef void* __easlM2nFinalize = NULL
cdef void* __easlM2nGroupStart = NULL
cdef void* __easlM2nGroupEnd = NULL
cdef void* __easlM2nGroupAbort = NULL
cdef void* __easlM2nGetLastError = NULL
cdef void* __easlReshard = NULL
cdef void* __easlMembershipCreate = NULL
cdef void* __easlMembershipDestroy = NULL
cdef void* __easlSourceJoin = NULL
cdef void* __easlMemberJoin = NULL
cdef void* __easlMemberLeave = NULL
cdef void* __easlMemberList = NULL
cdef void* __easlViewAcquire = NULL
cdef void* __easlViewGetInfo = NULL
cdef void* __easlViewComplete = NULL
cdef void* __easlViewRecovered = NULL
cdef void* __easlViewFence = NULL
cdef void* __easlViewFenceSettled = NULL
cdef void* __easlViewRelease = NULL
cdef void* __easlReshardView = NULL


cdef int _check_or_init_easl_m2n() except -1 nogil:
    global __py_easl_m2n_init
    if __py_easl_m2n_init:
        return 0

    cdef void* handle = NULL
    cdef void* init_fn = NULL
    cdef void* finalize_fn = NULL
    cdef void* group_start_fn = NULL
    cdef void* group_end_fn = NULL
    cdef void* group_abort_fn = NULL
    cdef void* get_last_error_fn = NULL
    cdef void* reshard_fn = NULL

    with gil, __symbol_lock:
        if __py_easl_m2n_init:
            return 0

        global __easlM2nInit
        global __easlM2nFinalize
        global __easlM2nGroupStart
        global __easlM2nGroupEnd
        global __easlM2nGroupAbort
        global __easlM2nGetLastError
        global __easlReshard
        global __easlMembershipCreate
        global __easlMembershipDestroy
        global __easlSourceJoin
        global __easlMemberJoin
        global __easlMemberLeave
        global __easlMemberList
        global __easlViewAcquire
        global __easlViewGetInfo
        global __easlViewComplete
        global __easlViewRecovered
        global __easlViewFence
        global __easlViewFenceSettled
        global __easlViewRelease
        global __easlReshardView

        handle = load_library()
        init_fn = dlsym(handle, 'easlM2nInit')
        finalize_fn = dlsym(handle, 'easlM2nFinalize')
        group_start_fn = dlsym(handle, 'easlM2nGroupStart')
        group_end_fn = dlsym(handle, 'easlM2nGroupEnd')
        group_abort_fn = dlsym(handle, 'easlM2nGroupAbort')
        get_last_error_fn = dlsym(handle, 'easlM2nGetLastError')
        reshard_fn = dlsym(handle, 'easlReshard')

        missing = []
        if init_fn == NULL:
            missing.append("easlM2nInit")
        if finalize_fn == NULL:
            missing.append("easlM2nFinalize")
        if group_start_fn == NULL:
            missing.append("easlM2nGroupStart")
        if group_end_fn == NULL:
            missing.append("easlM2nGroupEnd")
        if group_abort_fn == NULL:
            missing.append("easlM2nGroupAbort")
        if get_last_error_fn == NULL:
            missing.append("easlM2nGetLastError")
        if reshard_fn == NULL:
            missing.append("easlReshard")
        if missing:
            dlclose(handle)
            raise FunctionNotFoundError(
                "libeasl_m2n.so does not provide the complete EASL M2N API; "
                "missing: " + ", ".join(missing)
            )

        global __library_handle
        __library_handle = handle
        __easlM2nInit = init_fn
        __easlM2nFinalize = finalize_fn
        __easlM2nGroupStart = group_start_fn
        __easlM2nGroupEnd = group_end_fn
        __easlM2nGroupAbort = group_abort_fn
        __easlM2nGetLastError = get_last_error_fn
        __easlReshard = reshard_fn
        __easlMembershipCreate = dlsym(handle, 'easlMembershipCreate')
        __easlMembershipDestroy = dlsym(handle, 'easlMembershipDestroy')
        __easlSourceJoin = dlsym(handle, 'easlSourceJoin')
        __easlMemberJoin = dlsym(handle, 'easlMemberJoin')
        __easlMemberLeave = dlsym(handle, 'easlMemberLeave')
        __easlMemberList = dlsym(handle, 'easlMemberList')
        __easlViewAcquire = dlsym(handle, 'easlViewAcquire')
        __easlViewGetInfo = dlsym(handle, 'easlViewGetInfo')
        __easlViewComplete = dlsym(handle, 'easlViewComplete')
        __easlViewRecovered = dlsym(handle, 'easlViewRecovered')
        __easlViewFence = dlsym(handle, 'easlViewFence')
        __easlViewFenceSettled = dlsym(handle, 'easlViewFenceSettled')
        __easlViewRelease = dlsym(handle, 'easlViewRelease')
        __easlReshardView = dlsym(handle, 'easlReshardView')

        __py_easl_m2n_init = True
        return 0


cdef dict func_ptrs = None


cpdef dict _inspect_function_pointers():
    global func_ptrs
    if func_ptrs is not None:
        return func_ptrs

    _check_or_init_easl_m2n()
    cdef dict data = {}

    global __easlM2nInit
    data["__easlM2nInit"] = <intptr_t>__easlM2nInit

    global __easlM2nFinalize
    data["__easlM2nFinalize"] = <intptr_t>__easlM2nFinalize

    global __easlM2nGroupStart
    data["__easlM2nGroupStart"] = <intptr_t>__easlM2nGroupStart

    global __easlM2nGroupEnd
    data["__easlM2nGroupEnd"] = <intptr_t>__easlM2nGroupEnd

    global __easlM2nGroupAbort
    data["__easlM2nGroupAbort"] = <intptr_t>__easlM2nGroupAbort

    global __easlM2nGetLastError
    data["__easlM2nGetLastError"] = <intptr_t>__easlM2nGetLastError

    global __easlReshard
    data["__easlReshard"] = <intptr_t>__easlReshard

    global __easlMembershipCreate
    data["__easlMembershipCreate"] = <intptr_t>__easlMembershipCreate

    global __easlMembershipDestroy
    data["__easlMembershipDestroy"] = <intptr_t>__easlMembershipDestroy

    global __easlSourceJoin
    data["__easlSourceJoin"] = <intptr_t>__easlSourceJoin

    global __easlMemberJoin
    data["__easlMemberJoin"] = <intptr_t>__easlMemberJoin

    global __easlMemberLeave
    data["__easlMemberLeave"] = <intptr_t>__easlMemberLeave

    global __easlMemberList
    data["__easlMemberList"] = <intptr_t>__easlMemberList

    global __easlViewAcquire
    data["__easlViewAcquire"] = <intptr_t>__easlViewAcquire

    global __easlViewGetInfo
    data["__easlViewGetInfo"] = <intptr_t>__easlViewGetInfo

    global __easlViewComplete
    data["__easlViewComplete"] = <intptr_t>__easlViewComplete

    global __easlViewRecovered
    data["__easlViewRecovered"] = <intptr_t>__easlViewRecovered

    global __easlViewFence
    data["__easlViewFence"] = <intptr_t>__easlViewFence

    global __easlViewFenceSettled
    data["__easlViewFenceSettled"] = <intptr_t>__easlViewFenceSettled

    global __easlViewRelease
    data["__easlViewRelease"] = <intptr_t>__easlViewRelease

    global __easlReshardView
    data["__easlReshardView"] = <intptr_t>__easlReshardView

    func_ptrs = data
    return data


cpdef _inspect_function_pointer(str name):
    global func_ptrs
    if func_ptrs is None:
        func_ptrs = _inspect_function_pointers()
    return func_ptrs[name]


###############################################################################
# Wrapper functions
###############################################################################

cdef ncclResult_t _easlM2nInit(easlM2nHandle_t* handle, const easlM2nConfig_t* config) except?_NCCLRESULT_T_INTERNAL_LOADING_ERROR nogil:
    global __easlM2nInit
    _check_or_init_easl_m2n()
    if __easlM2nInit == NULL:
        with gil:
            raise FunctionNotFoundError("function easlM2nInit is not found")
    return (<ncclResult_t (*)(easlM2nHandle_t*, const easlM2nConfig_t*) noexcept nogil>__easlM2nInit)(handle, config)


cdef ncclResult_t _easlM2nFinalize(easlM2nHandle_t handle) except?_NCCLRESULT_T_INTERNAL_LOADING_ERROR nogil:
    global __easlM2nFinalize
    _check_or_init_easl_m2n()
    if __easlM2nFinalize == NULL:
        with gil:
            raise FunctionNotFoundError("function easlM2nFinalize is not found")
    return (<ncclResult_t (*)(easlM2nHandle_t) noexcept nogil>__easlM2nFinalize)(handle)


cdef ncclResult_t _easlM2nGroupStart() except?_NCCLRESULT_T_INTERNAL_LOADING_ERROR nogil:
    global __easlM2nGroupStart
    _check_or_init_easl_m2n()
    if __easlM2nGroupStart == NULL:
        with gil:
            raise FunctionNotFoundError("function easlM2nGroupStart is not found")
    return (<ncclResult_t (*)() noexcept nogil>__easlM2nGroupStart)()


cdef ncclResult_t _easlM2nGroupEnd() except?_NCCLRESULT_T_INTERNAL_LOADING_ERROR nogil:
    global __easlM2nGroupEnd
    _check_or_init_easl_m2n()
    if __easlM2nGroupEnd == NULL:
        with gil:
            raise FunctionNotFoundError("function easlM2nGroupEnd is not found")
    return (<ncclResult_t (*)() noexcept nogil>__easlM2nGroupEnd)()


cdef ncclResult_t _easlM2nGroupAbort() except?_NCCLRESULT_T_INTERNAL_LOADING_ERROR nogil:
    global __easlM2nGroupAbort
    _check_or_init_easl_m2n()
    if __easlM2nGroupAbort == NULL:
        with gil:
            raise FunctionNotFoundError("function easlM2nGroupAbort is not found")
    return (<ncclResult_t (*)() noexcept nogil>__easlM2nGroupAbort)()


cdef const char* _easlM2nGetLastError() noexcept nogil:
    global __easlM2nGetLastError
    _check_or_init_easl_m2n()
    if __easlM2nGetLastError == NULL:
        return NULL
    return (<const char* (*)() noexcept nogil>__easlM2nGetLastError)()


cdef ncclResult_t _easlReshard(easlM2nHandle_t handle, ncclComm_t comm, const easlDistTensor_t* src, const easlDistTensor_t* dst, cudaStream_t stream) except?_NCCLRESULT_T_INTERNAL_LOADING_ERROR nogil:
    global __easlReshard
    _check_or_init_easl_m2n()
    if __easlReshard == NULL:
        with gil:
            raise FunctionNotFoundError("function easlReshard is not found")
    return (<ncclResult_t (*)(easlM2nHandle_t, ncclComm_t, const easlDistTensor_t*, const easlDistTensor_t*, cudaStream_t) noexcept nogil>__easlReshard)(
        handle, comm, src, dst, stream)


cdef ncclResult_t _easlMembershipCreate(const easlMembershipConfig_t* config, easlMembership_t* out) except?_NCCLRESULT_T_INTERNAL_LOADING_ERROR nogil:
    global __easlMembershipCreate
    _check_or_init_easl_m2n()
    if __easlMembershipCreate == NULL:
        with gil:
            raise FunctionNotFoundError("function easlMembershipCreate is not found")
    return (<ncclResult_t (*)(const easlMembershipConfig_t*, easlMembership_t*) noexcept nogil>__easlMembershipCreate)(config, out)

cdef ncclResult_t _easlMembershipDestroy(easlMembership_t membership) except?_NCCLRESULT_T_INTERNAL_LOADING_ERROR nogil:
    global __easlMembershipDestroy
    _check_or_init_easl_m2n()
    if __easlMembershipDestroy == NULL:
        with gil:
            raise FunctionNotFoundError("function easlMembershipDestroy is not found")
    return (<ncclResult_t (*)(easlMembership_t) noexcept nogil>__easlMembershipDestroy)(membership)

cdef ncclResult_t _easlSourceJoin(easlMembership_t membership, int sourceRank) except?_NCCLRESULT_T_INTERNAL_LOADING_ERROR nogil:
    global __easlSourceJoin
    _check_or_init_easl_m2n()
    if __easlSourceJoin == NULL:
        with gil:
            raise FunctionNotFoundError("function easlSourceJoin is not found")
    return (<ncclResult_t (*)(easlMembership_t, int) noexcept nogil>__easlSourceJoin)(membership, sourceRank)

cdef ncclResult_t _easlMemberJoin(easlMembership_t membership, uint64_t replicaId, int rankInReplica) except?_NCCLRESULT_T_INTERNAL_LOADING_ERROR nogil:
    global __easlMemberJoin
    _check_or_init_easl_m2n()
    if __easlMemberJoin == NULL:
        with gil:
            raise FunctionNotFoundError("function easlMemberJoin is not found")
    return (<ncclResult_t (*)(easlMembership_t, uint64_t, int) noexcept nogil>__easlMemberJoin)(membership, replicaId, rankInReplica)

cdef ncclResult_t _easlMemberLeave(easlMembership_t membership) except?_NCCLRESULT_T_INTERNAL_LOADING_ERROR nogil:
    global __easlMemberLeave
    _check_or_init_easl_m2n()
    if __easlMemberLeave == NULL:
        with gil:
            raise FunctionNotFoundError("function easlMemberLeave is not found")
    return (<ncclResult_t (*)(easlMembership_t) noexcept nogil>__easlMemberLeave)(membership)

cdef ncclResult_t _easlMemberList(easlMembership_t membership, easlMemberInfo_t* members, int capacity, int* count, uint64_t* revision) except?_NCCLRESULT_T_INTERNAL_LOADING_ERROR nogil:
    global __easlMemberList
    _check_or_init_easl_m2n()
    if __easlMemberList == NULL:
        with gil:
            raise FunctionNotFoundError("function easlMemberList is not found")
    return (<ncclResult_t (*)(easlMembership_t, easlMemberInfo_t*, int, int*, uint64_t*) noexcept nogil>__easlMemberList)(membership, members, capacity, count, revision)

cdef ncclResult_t _easlViewAcquire(easlMembership_t membership, uint64_t version, easlView_t* out) except?_NCCLRESULT_T_INTERNAL_LOADING_ERROR nogil:
    global __easlViewAcquire
    _check_or_init_easl_m2n()
    if __easlViewAcquire == NULL:
        with gil:
            raise FunctionNotFoundError("function easlViewAcquire is not found")
    return (<ncclResult_t (*)(easlMembership_t, uint64_t, easlView_t*) noexcept nogil>__easlViewAcquire)(membership, version, out)

cdef ncclResult_t _easlViewGetInfo(easlView_t view, uint64_t* version, int* numSources, int* numMembers, int* viewRank) except?_NCCLRESULT_T_INTERNAL_LOADING_ERROR nogil:
    global __easlViewGetInfo
    _check_or_init_easl_m2n()
    if __easlViewGetInfo == NULL:
        with gil:
            raise FunctionNotFoundError("function easlViewGetInfo is not found")
    return (<ncclResult_t (*)(easlView_t, uint64_t*, int*, int*, int*) noexcept nogil>__easlViewGetInfo)(view, version, numSources, numMembers, viewRank)

cdef ncclResult_t _easlViewComplete(easlView_t view) except?_NCCLRESULT_T_INTERNAL_LOADING_ERROR nogil:
    global __easlViewComplete
    _check_or_init_easl_m2n()
    if __easlViewComplete == NULL:
        with gil:
            raise FunctionNotFoundError("function easlViewComplete is not found")
    return (<ncclResult_t (*)(easlView_t) noexcept nogil>__easlViewComplete)(view)

cdef ncclResult_t _easlViewRecovered(easlView_t view, int* recovered) except?_NCCLRESULT_T_INTERNAL_LOADING_ERROR nogil:
    global __easlViewRecovered
    _check_or_init_easl_m2n()
    if __easlViewRecovered == NULL:
        with gil:
            raise FunctionNotFoundError("function easlViewRecovered is not found")
    return (<ncclResult_t (*)(easlView_t, int*) noexcept nogil>__easlViewRecovered)(view, recovered)

cdef ncclResult_t _easlViewFence(easlView_t view, uint64_t* fence) except?_NCCLRESULT_T_INTERNAL_LOADING_ERROR nogil:
    global __easlViewFence
    _check_or_init_easl_m2n()
    if __easlViewFence == NULL:
        with gil:
            raise FunctionNotFoundError("function easlViewFence is not found")
    return (<ncclResult_t (*)(easlView_t, uint64_t*) noexcept nogil>__easlViewFence)(view, fence)

cdef ncclResult_t _easlViewFenceSettled(easlView_t view, uint64_t fence, int wait, int* settled) except?_NCCLRESULT_T_INTERNAL_LOADING_ERROR nogil:
    global __easlViewFenceSettled
    _check_or_init_easl_m2n()
    if __easlViewFenceSettled == NULL:
        with gil:
            raise FunctionNotFoundError("function easlViewFenceSettled is not found")
    return (<ncclResult_t (*)(easlView_t, uint64_t, int, int*) noexcept nogil>__easlViewFenceSettled)(view, fence, wait, settled)

cdef ncclResult_t _easlViewRelease(easlView_t view) except?_NCCLRESULT_T_INTERNAL_LOADING_ERROR nogil:
    global __easlViewRelease
    _check_or_init_easl_m2n()
    if __easlViewRelease == NULL:
        with gil:
            raise FunctionNotFoundError("function easlViewRelease is not found")
    return (<ncclResult_t (*)(easlView_t) noexcept nogil>__easlViewRelease)(view)

cdef ncclResult_t _easlReshardView(easlM2nHandle_t handle, easlView_t view, const easlDistTensor_t* src, const easlDistTensor_t* dst, cudaStream_t stream) except?_NCCLRESULT_T_INTERNAL_LOADING_ERROR nogil:
    global __easlReshardView
    _check_or_init_easl_m2n()
    if __easlReshardView == NULL:
        with gil:
            raise FunctionNotFoundError("function easlReshardView is not found")
    return (<ncclResult_t (*)(easlM2nHandle_t, easlView_t, const easlDistTensor_t*, const easlDistTensor_t*, cudaStream_t) noexcept nogil>__easlReshardView)(handle, view, src, dst, stream)
