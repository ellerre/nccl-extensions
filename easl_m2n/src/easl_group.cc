/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * See LICENSE.txt for more license information.
 ************************************************************************/

/*************************************************************************
 * Group submission: easlM2nGroupStart / End / Abort. Recording follows
 * nccl_m2n/src/m2n_group.cc; at easlM2nGroupEnd each context bucket is
 * replayed call by call (NCCL M2N's PACK fusion does not apply here).
 ************************************************************************/

#include <algorithm>
#include <cstdio>
#include <new>
#include <utility>
#include <vector>

#include "m2n_checks.h"
#include "easl_m2n.h"
#include "reshard_internal.h"

namespace {

struct M2nGroupEntry {
  size_t originalIndex = 0;
  easlM2nHandle_t handle = nullptr;
  ncclComm_t comm = nullptr;
  cudaStream_t stream = nullptr;
  bool hasSrc = false;
  bool hasDst = false;
  bool hasSrcMesh = false;
  bool hasDstMesh = false;
  bool hasSrcMeshDims = false;
  bool hasDstMeshDims = false;
  bool hasSrcLocalShape = false;
  bool hasDstLocalShape = false;
  bool hasSrcPlacements = false;
  bool hasDstPlacements = false;
  easlDistTensor_t src{};
  easlDistTensor_t dst{};
  easlMesh_t srcMesh{};
  easlMesh_t dstMesh{};
  size_t srcLocalShape[EASL_RESHARD_MAX_TENSOR_DIMS] = {};
  size_t dstLocalShape[EASL_RESHARD_MAX_TENSOR_DIMS] = {};
  int srcMeshDims[EASL_RESHARD_MAX_MESH_DIMS] = {};
  int dstMeshDims[EASL_RESHARD_MAX_MESH_DIMS] = {};
  int srcPlacements[EASL_RESHARD_MAX_MESH_DIMS] = {};
  int dstPlacements[EASL_RESHARD_MAX_MESH_DIMS] = {};
};

struct M2nGroupState {
  bool active = false;
  size_t depth = 0;
  ncclResult_t error = ncclSuccess;
  char errorDetail[M2N_LAST_ERROR_BYTES] = {};
  std::vector<M2nGroupEntry> entries;
};

thread_local M2nGroupState gM2nGroupState;

void clearGroupState(M2nGroupState* state) {
  state->active = false;
  state->depth = 0;
  state->error = ncclSuccess;
  state->errorDetail[0] = '\0';
  state->entries.clear();
}

ncclResult_t failGroup(ncclResult_t result, const char* detail) {
  gM2nGroupState.error = result;
  (void)snprintf(gM2nGroupState.errorDetail, sizeof(gM2nGroupState.errorDetail), "%s", detail);
  m2nSetLastError(gM2nGroupState.errorDetail);
  RESHARD_WARN(-1, "%s", gM2nGroupState.errorDetail);
  return result;
}

ncclResult_t validateGroupDescriptorHeader(const char* field, const easlDistTensor_t* tensor) {
  if (tensor->size < sizeof(easlDistTensor_t)) {
    char detail[M2N_LAST_ERROR_BYTES];
    (void)snprintf(detail, sizeof(detail), "easlM2n group %s tensor descriptor is too small", field);
    return failGroup(ncclInvalidArgument, detail);
  }
  if (tensor->version != EASL_M2N_API_VERSION) {
    char detail[M2N_LAST_ERROR_BYTES];
    (void)snprintf(detail, sizeof(detail), "easlM2n group %s tensor descriptor ABI version %u is unsupported", field,
                   tensor->version);
    return failGroup(ncclInvalidArgument, detail);
  }
  if (tensor->mesh != nullptr) {
    if (tensor->mesh->size < sizeof(easlMesh_t)) {
      char detail[M2N_LAST_ERROR_BYTES];
      (void)snprintf(detail, sizeof(detail), "easlM2n group %s mesh descriptor is too small", field);
      return failGroup(ncclInvalidArgument, detail);
    }
    if (tensor->mesh->version != EASL_M2N_API_VERSION) {
      char detail[M2N_LAST_ERROR_BYTES];
      (void)snprintf(detail, sizeof(detail), "easlM2n group %s mesh descriptor ABI version %u is unsupported", field,
                     tensor->mesh->version);
      return failGroup(ncclInvalidArgument, detail);
    }
  }
  return ncclSuccess;
}

cudaStream_t normalizeGroupStream(cudaStream_t stream) {
  return stream == nullptr || stream == cudaStreamLegacy ? nullptr : stream;
}

bool groupContextMatches(const M2nGroupEntry& first, const M2nGroupEntry& next) {
  return first.handle == next.handle && first.comm == next.comm &&
         normalizeGroupStream(first.stream) == normalizeGroupStream(next.stream);
}

ncclResult_t indexGroupError(ncclResult_t result, size_t originalIndex, size_t groupSize) {
  const char* detail = easlM2nGetLastError();
  char currentDetail[M2N_LAST_ERROR_BYTES];
  (void)snprintf(currentDetail, sizeof(currentDetail), "%s", detail != nullptr ? detail : "");
  char indexedDetail[M2N_LAST_ERROR_BYTES];
  const int prefixLength = snprintf(indexedDetail, sizeof(indexedDetail),
                                    "easlM2nGroupEnd: entry %zu of %zu failed: ", originalIndex, groupSize);
  size_t used = prefixLength > 0 ? static_cast<size_t>(prefixLength) : 0;
  used = std::min(used, sizeof(indexedDetail) - 1);
  const size_t remaining = sizeof(indexedDetail) - used;
  (void)snprintf(indexedDetail + used, remaining, "%.*s", static_cast<int>(remaining - 1), currentDetail);
  m2nSetLastError(indexedDetail);
  return result;
}

ncclResult_t partitionGroupEntries(std::vector<M2nGroupEntry>&& entries,
                                   std::vector<std::vector<M2nGroupEntry>>* buckets) {
  try {
    buckets->reserve(entries.size());
    for (M2nGroupEntry& entry : entries) {
      auto bucket = buckets->begin();
      // ponytail: linear lookup preserves first occurrence; add a context
      // index if large mixed groups become measurable.
      while (bucket != buckets->end() && !groupContextMatches(bucket->front(), entry)) {
        ++bucket;
      }
      if (bucket == buckets->end()) {
        buckets->emplace_back();
        bucket = buckets->end() - 1;
      }
      bucket->push_back(std::move(entry));
    }
  } catch (const std::bad_alloc&) {
    return failGroup(ncclSystemError, "easlM2n group failed to allocate context bucket storage");
  }
  return ncclSuccess;
}

ncclResult_t executeGroupBucket(std::vector<M2nGroupEntry>& entries, size_t groupSize) {
  for (M2nGroupEntry& entry : entries) {
    easlDistTensor_t src = entry.src;
    easlDistTensor_t dst = entry.dst;
    src.localShape = entry.hasSrcLocalShape ? entry.srcLocalShape : nullptr;
    dst.localShape = entry.hasDstLocalShape ? entry.dstLocalShape : nullptr;
    easlMesh_t srcMesh = entry.srcMesh;
    easlMesh_t dstMesh = entry.dstMesh;
    srcMesh.dims = entry.hasSrcMeshDims ? entry.srcMeshDims : nullptr;
    dstMesh.dims = entry.hasDstMeshDims ? entry.dstMeshDims : nullptr;
    src.placements = entry.hasSrcPlacements ? entry.srcPlacements : nullptr;
    dst.placements = entry.hasDstPlacements ? entry.dstPlacements : nullptr;
    src.mesh = entry.hasSrcMesh ? &srcMesh : nullptr;
    dst.mesh = entry.hasDstMesh ? &dstMesh : nullptr;
    const easlDistTensor_t* srcPtr = entry.hasSrc ? &src : nullptr;
    const easlDistTensor_t* dstPtr = entry.hasDst ? &dst : nullptr;
    ncclResult_t result = easlReshard(entry.handle, entry.comm, srcPtr, dstPtr, entry.stream);
    if (result != ncclSuccess) {
      return indexGroupError(result, entry.originalIndex, groupSize);
    }
  }
  return ncclSuccess;
}

} // namespace

bool m2nGroupIsActive() {
  return gM2nGroupState.active;
}

ncclResult_t m2nGroupEnqueueReshard(easlM2nHandle_t handle, ncclComm_t comm, const easlDistTensor_t* src,
                                    const easlDistTensor_t* dst, cudaStream_t stream) {
  m2nClearLastError();
  NCCL_M2N_CHECK_ARG(gM2nGroupState.active, -1, "m2nGroupEnqueueReshard: no group is active on this host thread");
  if (gM2nGroupState.error != ncclSuccess) {
    m2nSetLastError(gM2nGroupState.errorDetail);
    return gM2nGroupState.error;
  }

  M2nGroupEntry entry;
  entry.originalIndex = gM2nGroupState.entries.size();
  entry.handle = handle;
  entry.comm = comm;
  entry.stream = stream;
  entry.hasSrc = src != nullptr;
  entry.hasDst = dst != nullptr;

  if (entry.hasSrc) {
    NCCL_M2N_CHECK(validateGroupDescriptorHeader("source", src));
    entry.src = *src;
    entry.hasSrcLocalShape = src->localShape != nullptr;
    if (entry.hasSrcLocalShape && src->ndims >= 1 && src->ndims <= EASL_RESHARD_MAX_TENSOR_DIMS) {
      for (int d = 0; d < src->ndims; d++) {
        entry.srcLocalShape[d] = src->localShape[d];
      }
    }
    entry.hasSrcMesh = src->mesh != nullptr;
    entry.hasSrcPlacements = src->placements != nullptr;
    if (entry.hasSrcMesh) {
      entry.srcMesh = *src->mesh;
      entry.hasSrcMeshDims = src->mesh->dims != nullptr;
      if (src->mesh->ndims >= 1 && src->mesh->ndims <= EASL_RESHARD_MAX_MESH_DIMS) {
        for (int d = 0; d < src->mesh->ndims; d++) {
          if (entry.hasSrcMeshDims) {
            entry.srcMeshDims[d] = src->mesh->dims[d];
          }
          if (entry.hasSrcPlacements) {
            entry.srcPlacements[d] = src->placements[d];
          }
        }
      }
    }
  }
  if (entry.hasDst) {
    NCCL_M2N_CHECK(validateGroupDescriptorHeader("destination", dst));
    entry.dst = *dst;
    entry.hasDstLocalShape = dst->localShape != nullptr;
    if (entry.hasDstLocalShape && dst->ndims >= 1 && dst->ndims <= EASL_RESHARD_MAX_TENSOR_DIMS) {
      for (int d = 0; d < dst->ndims; d++) {
        entry.dstLocalShape[d] = dst->localShape[d];
      }
    }
    entry.hasDstMesh = dst->mesh != nullptr;
    entry.hasDstPlacements = dst->placements != nullptr;
    if (entry.hasDstMesh) {
      entry.dstMesh = *dst->mesh;
      entry.hasDstMeshDims = dst->mesh->dims != nullptr;
      if (dst->mesh->ndims >= 1 && dst->mesh->ndims <= EASL_RESHARD_MAX_MESH_DIMS) {
        for (int d = 0; d < dst->mesh->ndims; d++) {
          if (entry.hasDstMeshDims) {
            entry.dstMeshDims[d] = dst->mesh->dims[d];
          }
          if (entry.hasDstPlacements) {
            entry.dstPlacements[d] = dst->placements[d];
          }
        }
      }
    }
  }

  try {
    gM2nGroupState.entries.push_back(entry);
  } catch (const std::bad_alloc&) {
    return failGroup(ncclSystemError, "easlM2n group failed to allocate descriptor storage");
  }
  return ncclSuccess;
}

extern "C" ncclResult_t easlM2nGroupStart(void) {
  m2nClearLastError();
  if (gM2nGroupState.active) {
    gM2nGroupState.depth++;
    return ncclSuccess;
  }
  clearGroupState(&gM2nGroupState);
  gM2nGroupState.active = true;
  gM2nGroupState.depth = 1;
  return ncclSuccess;
}

extern "C" ncclResult_t easlM2nGroupEnd(void) {
  m2nClearLastError();
  if (!gM2nGroupState.active) {
    NCCL_M2N_FAIL(ncclInvalidUsage, -1, "easlM2nGroupEnd: no group is active on this host thread");
  }

  if (gM2nGroupState.depth > 1) {
    gM2nGroupState.depth--;
    return ncclSuccess;
  }

  if (gM2nGroupState.error != ncclSuccess) {
    const ncclResult_t result = gM2nGroupState.error;
    char detail[sizeof(gM2nGroupState.errorDetail)];
    (void)snprintf(detail, sizeof(detail), "%s", gM2nGroupState.errorDetail);
    clearGroupState(&gM2nGroupState);
    m2nSetLastError(detail);
    return result;
  }

  std::vector<M2nGroupEntry> entries;
  entries.swap(gM2nGroupState.entries);
  clearGroupState(&gM2nGroupState);

  const size_t groupSize = entries.size();
  std::vector<std::vector<M2nGroupEntry>> buckets;
  NCCL_M2N_CHECK(partitionGroupEntries(std::move(entries), &buckets));
  for (std::vector<M2nGroupEntry>& bucket : buckets) {
    NCCL_M2N_CHECK(executeGroupBucket(bucket, groupSize));
  }
  return ncclSuccess;
}

extern "C" ncclResult_t easlM2nGroupAbort(void) {
  m2nClearLastError();
  clearGroupState(&gM2nGroupState);
  std::vector<M2nGroupEntry>().swap(gM2nGroupState.entries);
  return ncclSuccess;
}
