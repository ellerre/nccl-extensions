/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * See LICENSE.txt for more license information.
 ************************************************************************/

/*************************************************************************
 * EASL M2N — internal declarations.
 *
 * The subset of nccl_m2n/src/reshard_internal.h that the SCATTER_ALLGATHER
 * path uses, plus the declarations of this library's own glue (stream pool,
 * group replay). Not part of the public C API.
 ************************************************************************/

#ifndef EASL_M2N_RESHARD_INTERNAL_H_
#define EASL_M2N_RESHARD_INTERNAL_H_

#include <cstdint>
#include <limits>
#include <memory>
#include <mutex>

#include "m2n_checked_math.h"
#include "m2n_checks.h"
#include "m2n_handle.h"
#include "m2n_log.h"
#include "reshard_sag_transport.h"
#include "reshard_types.h"

#include <vector>

/* ======================================================================
 * Public host-API serialization (easl_init.cc)
 *
 * Process-global host state (the handle table, the runtime epoch, the
 * SCATTER_ALLGATHER state cache and the stream pool) is serialized by one
 * process-wide mutex, held for the duration of each public entry point.
 *
 * Blocking NCCL calls must NOT run while the lock is held: collectives such as
 * ncclCommSplit only complete once every rank has entered them, so a process
 * hosting two ranks of one communicator would deadlock. Wrap each such call in
 * an M2nApiUnlock scope, which drops the lock and retakes it on scope exit.
 * ====================================================================== */

/* Takes the API lock for the duration of one public entry point and publishes
 * it so a nested M2nApiUnlock can find it. Not reentrant: one per call. */
class M2nApiLock {
 public:
  M2nApiLock();
  ~M2nApiLock();

  M2nApiLock(const M2nApiLock&) = delete;
  M2nApiLock& operator=(const M2nApiLock&) = delete;

 private:
  std::unique_lock<std::mutex> lock_;
};

/* Temporarily releases the API lock held by the enclosing M2nApiLock. A no-op
 * when no lock is held on this thread. */
class M2nApiUnlock {
 public:
  M2nApiUnlock();
  ~M2nApiUnlock();

  M2nApiUnlock(const M2nApiUnlock&) = delete;
  M2nApiUnlock& operator=(const M2nApiUnlock&) = delete;

 private:
  bool unlocked_ = false;
};

/* Validate an explicit handle token, or lazily create the internal default for
 * a NULL token. The returned state keeps its runtime alive for the call. */
ncclResult_t acquireM2nHandle(easlM2nHandle_t token, std::shared_ptr<ncclM2nHandleState>* handle);

/* ======================================================================
 * Group recording (easl_group.cc)
 * ====================================================================*/

bool m2nGroupIsActive();
ncclResult_t m2nGroupEnqueueReshard(easlM2nHandle_t handle, ncclComm_t comm, const easlDistTensor_t* src,
                                    const easlDistTensor_t* dst, cudaStream_t stream);

/* ======================================================================
 * Configuration (easl_config.cc)
 *
 * Initial values are the defaults; the first easlM2nInit of an
 * init/finalize epoch resets them and applies the environment.
 * ====================================================================*/

/* Bytes of any one rank's data moved per pipeline round
 * (NCCL_RESHARD_PIPE_BCAST_CHUNK_SIZE; the name is kept from NCCL M2N so
 * existing scripts work). Each (src shard, dst shard) overlap is cut into
 * chunks of this budget divided by the largest number of pairs any shard takes
 * part in, so every rank stages at most this much per round (times the slot
 * count below). */
inline constexpr size_t kPipeBcastDefaultChunkBytes = 512ULL * 1024ULL * 1024ULL;
inline size_t gReshardPipeBcastChunkBytes = kPipeBcastDefaultChunkBytes;
/* Staging slots per stage (NCCL_RESHARD_PIPE_SAG_SLOTS, 1..8): round m uses
 * slot m % slots, so with more slots the pack and send/recv of later rounds
 * can run ahead of a slow allgather or unpack. Staging grows linearly:
 * slots x (pack + gather) bytes per rank. */
inline constexpr int kPipeSagDefaultSlots = 4;
inline constexpr int kPipeSagMaxSlots = 8;
inline int gReshardPipeSagSlots = kPipeSagDefaultSlots;
/* Debugging. VERIFY checks every call's plan across all ranks (one AllReduce
 * plus a host sync per call). SERIALIZE runs the send/recv and allgather
 * stages on the work stream instead of side streams. */
inline bool gReshardPipeSagVerify = false;
inline bool gReshardPipeSagSerialize = false;
/* Staging from ncclMemAlloc, registered with the parent comm
 * (ncclCommRegister) so send/recv on it can skip NCCL's internal buffers.
 * Sources then pack contiguous pieces too, so both sides of every send/recv
 * are registered. NCCL_RESHARD_PIPE_SAG_REGISTER=0 falls back to
 * cudaMallocAsync staging and in-place sends of contiguous pieces. */
inline bool gReshardPipeSagRegister = true;
/* Pack/unpack copies as one cudaMemcpy3DBatchAsync hinted onto the copy
 * engines. NCCL_RESHARD_PIPE_SAG_COPY_ENGINE=0 issues each piece as a plain
 * cudaMemcpy{,2D,3D}Async instead, which the driver runs as SM copy kernels:
 * faster per copy, but competing with NCCL for SMs. */
inline bool gReshardPipeSagCopyEngine = true;
/* NCCL_RESHARD_USE_INTERNAL_STREAMS. When true (default) work runs on a
 * library-owned stream per (comm, device), ordered against the caller's
 * stream with events; false runs it on the caller's stream. */
inline bool gReshardUseInternalStreams = true;

inline size_t reshardGetPipeBcastChunkBytes() {
  return gReshardPipeBcastChunkBytes;
}
inline bool reshardGetPipeSagVerify() {
  return gReshardPipeSagVerify;
}
inline bool reshardGetPipeSagSerialize() {
  return gReshardPipeSagSerialize;
}
inline bool reshardGetPipeSagRegister() {
  return gReshardPipeSagRegister;
}
inline bool reshardGetPipeSagCopyEngine() {
  return gReshardPipeSagCopyEngine;
}
inline int reshardGetPipeSagSlots() {
  return gReshardPipeSagSlots;
}
inline bool reshardUseInternalStreams() {
  return gReshardUseInternalStreams;
}

void resetReshardRuntimeConfig();
ncclResult_t validateReshardConfigHeader(const easlM2nConfig_t* config);
void applyReshardEnv();

/* Element size of the dtypes accepted by easlReshard; 0 for unsupported. */
inline size_t getNcclDtSize(ncclDataType_t t) {
  switch (t) {
  case ncclInt8:
  case ncclUint8:
  case ncclFloat8e4m3:
  case ncclFloat8e5m2:
    return 1;
  case ncclFloat16:
  case ncclBfloat16:
    return 2;
  case ncclInt32:
  case ncclUint32:
  case ncclFloat32:
    return 4;
  case ncclInt64:
  case ncclUint64:
  case ncclFloat64:
    return 8;
  default:
    return 0;
  }
}

/* ======================================================================
 * Work-stream pool (easl_streams.cc)
 *
 * A library-owned (stream, ready event, done event) per (comm, device),
 * created on first use and reused by every later call.
 * ====================================================================*/

ncclResult_t streamPoolAcquire(ncclComm_t comm, int dev, cudaStream_t* outStream, cudaEvent_t* outReadyEvent,
                               cudaEvent_t* outDoneEvent);
void streamPoolFinalize();

/* ======================================================================
 * reshard_scatter_ag.cc — SCATTER_ALLGATHER. Collective over `comm`.
 * ====================================================================*/

ncclResult_t reshardCopyPipeScatterAllgather(ncclComm_t comm, const easlDistTensor_t* src,
                                             const easlDistTensor_t* dst, cudaStream_t workStream);
/* Destroys the cached replica-set comms, streams, events and staging. */
void reshardPipeScatterAllgatherFinalize();

/* Destroys every view-path state (easl_view.cc); called at runtime finalize. */
void viewStateFinalizeAll();

/* ======================================================================
 * reshard_mesh.cc — mesh analysis and transfer planning
 * ====================================================================*/

struct ReshardMeshInterval {
  int startRank;
  int endRank;
  int size;
};

ncclResult_t computeReshardMeshInterval(const easlMesh_t* mesh, int logRank, ReshardMeshInterval* interval);

ncclResult_t computeStridesChecked(const size_t dims[], int ndims, size_t strides[]);

ncclResult_t validateReshardMeshDims(const easlMesh_t* srcMesh, const easlMesh_t* dstMesh);
ncclResult_t validateReshardMeshBounds(const easlMesh_t* srcMesh, const easlMesh_t* dstMesh, int commSize,
                                      int logRank);

inline bool reshardRankInMesh(const easlMesh_t* mesh, int worldRank) {
  if (mesh == nullptr || mesh->dims == nullptr || mesh->ndims < 1 ||
      mesh->ndims > EASL_RESHARD_MAX_MESH_DIMS || mesh->startRank < 0 || worldRank < 0) {
    return false;
  }
  int64_t meshSize = 1;
  for (int d = 0; d < mesh->ndims; d++) {
    if (mesh->dims[d] <= 0 || meshSize > std::numeric_limits<int64_t>::max() / mesh->dims[d]) {
      return false;
    }
    meshSize *= mesh->dims[d];
  }
  const int64_t meshEnd = static_cast<int64_t>(mesh->startRank) + meshSize;
  return static_cast<int64_t>(worldRank) >= static_cast<int64_t>(mesh->startRank) &&
         static_cast<int64_t>(worldRank) < meshEnd;
}

ncclResult_t validateReshardPlacement(const easlDistTensor_t* tensor, const char* apiName, const char* fieldName);

void computeMeshGroupInfo(const easlDistTensor_t* tensor, int worldRank, ncclReshardMeshGroupInfo* info);

int getMeshRank(const easlDistTensor_t* tensor, const ncclReshardMeshGroupInfo* info, int shardIdx, int repIdx);

ncclResult_t computeTransferPlanChecked(const size_t srcDims[], const size_t srcStrides[], int srcShardDim,
                                        int srcShardIdx, const size_t dstDims[], const size_t dstStrides[],
                                        int dstShardDim, int dstShardIdx, int ndims, size_t elementsPerChunk,
                                        ncclReshardTransferPlan* plan);

#endif /* EASL_M2N_RESHARD_INTERNAL_H_ */
