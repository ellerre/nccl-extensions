/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * See LICENSE.txt for more license information.
 ************************************************************************/

/*************************************************************************
 * easlReshard: descriptor normalization and
 * validation, the work-stream fork/join, then SCATTER_ALLGATHER. The checks
 * are those NCCL M2N's easlReshard runs before its mode dispatch
 * (nccl_m2n/src/reshard_staging.cu, reshard_call_setup.{h,cc}).
 ************************************************************************/

#include "easl_m2n.h"
#include "easl_view_internal.h"
#include "m2n_checked_math.h"
#include "m2n_checks.h"
#include "m2n_nvtx.h"
#include "reshard_internal.h"
#include "reshard_types.h"

#include "cuda_runtime.h"
#include "nccl.h"

// Host-only TU: ncclCommQueryProperties comes from nccl_device.h. Scope the
// macro to this include so it doesn't leak to subsequent headers.
#define NCCL_HOSTLIB_ONLY
#include "nccl_device.h"
#undef NCCL_HOSTLIB_ONLY

namespace {

/* Owns the shape, mesh-dimension, and placement storage referenced by
 * srcTensor and dstTensor. Public 1-D/2-D descriptors are canonicalized to
 * private 2-D layouts here. Keep the setup alive for the whole call. */
struct ReshardTensorSetup {
  size_t srcLocalShape[EASL_RESHARD_MAX_TENSOR_DIMS] = {};
  size_t dstLocalShape[EASL_RESHARD_MAX_TENSOR_DIMS] = {};
  int srcMeshDims[EASL_RESHARD_MAX_MESH_DIMS] = {};
  int dstMeshDims[EASL_RESHARD_MAX_MESH_DIMS] = {};
  int srcPlacements[EASL_RESHARD_MAX_MESH_DIMS] = {};
  int dstPlacements[EASL_RESHARD_MAX_MESH_DIMS] = {};
  easlMesh_t srcMesh = EASL_M2N_MESH_INITIALIZER;
  easlMesh_t dstMesh = EASL_M2N_MESH_INITIALIZER;
  easlDistTensor_t srcTensor = EASL_M2N_DIST_TENSOR_INITIALIZER;
  easlDistTensor_t dstTensor = EASL_M2N_DIST_TENSOR_INITIALIZER;
  int ndims = 0;
  size_t elementSize = 0;
};

ncclResult_t validateDescriptorHeader(const char* apiName, const char* fieldName, size_t size, unsigned int version,
                                      size_t expectedSize) {
  NCCL_M2N_CHECK_ARG(size >= expectedSize, -1, "%s: %s descriptor size %zu is smaller than required size %zu", apiName,
                     fieldName, size, expectedSize);
  NCCL_M2N_CHECK_ARG(version == EASL_M2N_API_VERSION, -1,
                     "%s: %s descriptor ABI version %u does not match library version %u", apiName, fieldName, version,
                     EASL_M2N_API_VERSION);
  return ncclSuccess;
}

ncclResult_t copyPublicTensor(const char* apiName, const char* fieldName, const easlDistTensor_t* input,
                              size_t* localShape, easlMesh_t* mesh, int* meshDims, easlDistTensor_t* tensor,
                              int* placements) {
  NCCL_M2N_CHECK(validateDescriptorHeader(apiName, fieldName, input->size, input->version, sizeof(easlDistTensor_t)));
  NCCL_M2N_CHECK_ARG(input->ndims >= 1 && input->ndims <= EASL_RESHARD_MAX_TENSOR_DIMS, -1,
                     "%s: %s->ndims (%d) must be in [1, %d]", apiName, fieldName, input->ndims,
                     EASL_RESHARD_MAX_TENSOR_DIMS);
  NCCL_M2N_CHECK_ARG(input->localShape != nullptr, -1, "%s: %s->localShape must be non-null", apiName, fieldName);
  NCCL_M2N_CHECK_ARG(input->mesh != nullptr, -1, "%s: %s->mesh must be non-null on every rank", apiName, fieldName);
  NCCL_M2N_CHECK(validateDescriptorHeader(apiName, "mesh", input->mesh->size, input->mesh->version,
                                          sizeof(easlMesh_t)));
  NCCL_M2N_CHECK_ARG(input->mesh->ndims >= 1 && input->mesh->ndims <= EASL_RESHARD_MAX_MESH_DIMS, -1,
                     "%s: %s->mesh->ndims (%d) must be in [1, %d]", apiName, fieldName, input->mesh->ndims,
                     EASL_RESHARD_MAX_MESH_DIMS);
  NCCL_M2N_CHECK_ARG(input->mesh->dims != nullptr, -1, "%s: %s->mesh->dims must be non-null", apiName, fieldName);
  NCCL_M2N_CHECK_ARG(input->placements != nullptr, -1, "%s: %s->placements must be non-null", apiName, fieldName);

  *mesh = *input->mesh;
  mesh->ndims = EASL_RESHARD_MAX_MESH_DIMS;
  mesh->dims = meshDims;
  for (int d = 0; d < EASL_RESHARD_MAX_MESH_DIMS; d++) {
    meshDims[d] = (d < input->mesh->ndims) ? input->mesh->dims[d] : 1;
    placements[d] = (d < input->mesh->ndims) ? input->placements[d] : EASL_RESHARD_REPLICATE;
  }

  *tensor = *input;
  for (int d = 0; d < input->ndims; d++) {
    localShape[d] = input->localShape[d];
  }
  tensor->localShape = localShape;
  tensor->mesh = mesh;
  tensor->placements = placements;
  return ncclSuccess;
}

/* A fully replicated side becomes one shard on a [size, 1] mesh, so every
 * layout has exactly one SHARD placement. */
ncclResult_t fixFullyReplicated(easlMesh_t* mesh, int* placements) {
  if (placements[0] == EASL_RESHARD_REPLICATE && placements[1] == EASL_RESHARD_REPLICATE) {
    ReshardMeshInterval interval{};
    NCCL_M2N_CHECK(computeReshardMeshInterval(mesh, -1, &interval));
    mesh->dims[0] = interval.size;
    mesh->dims[1] = 1;
    placements[1] = EASL_RESHARD_SHARD(0);
  }
  return ncclSuccess;
}

ncclResult_t prepareTensorSetup(const char* apiName, const easlDistTensor_t* src, const easlDistTensor_t* dst,
                                ReshardTensorSetup* setup) {
  NCCL_M2N_CHECK(copyPublicTensor(apiName, "src", src, setup->srcLocalShape, &setup->srcMesh, setup->srcMeshDims,
                                  &setup->srcTensor, setup->srcPlacements));
  NCCL_M2N_CHECK(copyPublicTensor(apiName, "dst", dst, setup->dstLocalShape, &setup->dstMesh, setup->dstMeshDims,
                                  &setup->dstTensor, setup->dstPlacements));
  NCCL_M2N_CHECK(validateReshardMeshDims(&setup->srcMesh, &setup->dstMesh));
  NCCL_M2N_CHECK_ARG(setup->srcTensor.ndims == setup->dstTensor.ndims, -1,
                     "%s: src->ndims (%d) and dst->ndims (%d) must match", apiName, setup->srcTensor.ndims,
                     setup->dstTensor.ndims);
  NCCL_M2N_CHECK_ARG(setup->srcTensor.dtype == setup->dstTensor.dtype, -1,
                     "%s: src->dtype (%d) and dst->dtype (%d) must match", apiName, (int)setup->srcTensor.dtype,
                     (int)setup->dstTensor.dtype);
  setup->ndims = setup->srcTensor.ndims;
  setup->elementSize = getNcclDtSize(setup->srcTensor.dtype);
  NCCL_M2N_CHECK_ARG(setup->elementSize != 0, -1, "%s: unsupported data type %d", apiName, (int)src->dtype);

  NCCL_M2N_CHECK(fixFullyReplicated(&setup->srcMesh, setup->srcPlacements));
  NCCL_M2N_CHECK(fixFullyReplicated(&setup->dstMesh, setup->dstPlacements));
  NCCL_M2N_CHECK(validateReshardPlacement(&setup->srcTensor, apiName, "src"));
  NCCL_M2N_CHECK(validateReshardPlacement(&setup->dstTensor, apiName, "dst"));
  return ncclSuccess;
}

ncclResult_t validateActiveBuffers(const char* apiName, int worldRank, const easlDistTensor_t* src,
                                   const easlDistTensor_t* dst) {
  NCCL_M2N_CHECK_ARG(!reshardRankInMesh(src->mesh, worldRank) || src->dataPtr != nullptr, worldRank,
                     "%s: src->dataPtr must be non-null on active source rank %d", apiName, worldRank);
  NCCL_M2N_CHECK_ARG(!reshardRankInMesh(dst->mesh, worldRank) || dst->dataPtr != nullptr, worldRank,
                     "%s: dst->dataPtr must be non-null on active destination rank %d", apiName, worldRank);
  return ncclSuccess;
}

ncclResult_t checkShardGlobalSize(const char* side, const easlDistTensor_t* tensor, int worldRank) {
  ncclReshardMeshGroupInfo info;
  computeMeshGroupInfo(tensor, tensor->mesh->startRank, &info);
  if (info.shardTensorDim < 0) {
    return ncclSuccess;
  }
  size_t globalDim = 0;
  NCCL_M2N_CHECK_ARG(m2nCheckedMulSize(tensor->localShape[info.shardTensorDim], (size_t)info.shardCount, &globalDim),
                     worldRank, "easlReshard: %s shard dimension overflows global extent: dim=%d local=%zu shardCount=%d",
                     side, info.shardTensorDim, tensor->localShape[info.shardTensorDim], info.shardCount);
  return ncclSuccess;
}

ncclResult_t checkLocalBytes(const char* side, const easlDistTensor_t* tensor, size_t elementSize, int worldRank) {
  size_t total = elementSize;
  for (int d = 0; d < tensor->ndims; d++) {
    NCCL_M2N_CHECK_ARG(m2nCheckedMulSize(total, tensor->localShape[d], &total), worldRank,
                       "easlReshard: %s local byte size overflow at dim %d: current=%zu dim=%zu", side, d, total,
                       tensor->localShape[d]);
  }
  return ncclSuccess;
}

ncclResult_t rejectGraphCapture(const char* apiName, cudaStream_t stream) {
  cudaStreamCaptureStatus captureStatus = cudaStreamCaptureStatusNone;
  NCCL_M2N_CUDACHECK(cudaStreamIsCapturing(stream, &captureStatus));
  if (captureStatus != cudaStreamCaptureStatusNone) {
    NCCL_M2N_FAIL(ncclInvalidUsage, -1, "%s does not support CUDA graph capture", apiName);
  }
  return ncclSuccess;
}

/* The caller's stream, or a pooled work stream ordered after it on entry
 * (start) and before it on exit (complete). */
struct WorkStream {
  cudaStream_t callerStream = nullptr;
  cudaStream_t stream = nullptr;
  cudaEvent_t readyEvent = nullptr;
  cudaEvent_t doneEvent = nullptr;
  bool active = false;

  ncclResult_t start(ncclComm_t comm, cudaStream_t caller, int dev) {
    callerStream = caller;
    stream = caller;
    if (reshardUseInternalStreams()) {
      NCCL_M2N_CHECK(streamPoolAcquire(comm, dev, &stream, &readyEvent, &doneEvent));
      NCCL_M2N_CUDACHECK(cudaEventRecord(readyEvent, callerStream));
      NCCL_M2N_CUDACHECK(cudaStreamWaitEvent(stream, readyEvent, 0));
      active = true;
    }
    return ncclSuccess;
  }

  ncclResult_t complete() {
    if (!active) return ncclSuccess;
    active = false;
    NCCL_M2N_CUDACHECK(cudaEventRecord(doneEvent, stream));
    NCCL_M2N_CUDACHECK(cudaStreamWaitEvent(callerStream, doneEvent, 0));
    return ncclSuccess;
  }

  /* An early error return still orders the caller after whatever was enqueued. */
  ~WorkStream() {
    if (active) {
      NCCL_M2N_CUDACHECK_WARN(cudaEventRecord(doneEvent, stream));
      NCCL_M2N_CUDACHECK_WARN(cudaStreamWaitEvent(callerStream, doneEvent, 0));
    }
  }
};

} // namespace

extern "C" ncclResult_t easlReshard(easlM2nHandle_t handle, ncclComm_t comm, const easlDistTensor_t* src,
                                    const easlDistTensor_t* dst, cudaStream_t stream) {
  if (m2nGroupIsActive()) {
    return m2nGroupEnqueueReshard(handle, comm, src, dst, stream);
  }
  M2nApiLock apiLock;
  m2nClearLastError();
  NCCL_M2N_CHECK_ARG(comm != nullptr, -1, "easlReshard: comm must be non-null");
  NCCL_M2N_CHECK_ARG(src != nullptr && dst != nullptr, -1,
                     "easlReshard: src and dst tensor descriptors must both be non-null on every rank");
  ReshardTensorSetup setup;
  NCCL_M2N_CHECK(prepareTensorSetup("easlReshard", src, dst, &setup));
  std::shared_ptr<ncclM2nHandleState> handleState;
  NCCL_M2N_CHECK(acquireM2nHandle(handle, &handleState));
  /* A caller comm created with ncclConfig_t.blocking=0 may still be
   * initializing; drive it to readiness before the first communicator query.
   * Run under M2nApiUnlock so a peer rank in this process can progress it. */
  {
    M2nApiUnlock apiUnlock;
    NCCL_M2N_CHECK(m2nWaitCommReady(comm));
  }
  M2nNvtxRange callRange("easlReshard scatter_allgather", kM2nNvtxCall);

  int worldRank = 0;
  int worldSize = 0;
  NCCL_M2N_CHECK(ncclCommUserRank(comm, &worldRank));
  NCCL_M2N_CHECK(ncclCommCount(comm, &worldSize));
  NCCL_M2N_CHECK(validateReshardMeshBounds(&setup.srcMesh, &setup.dstMesh, worldSize, worldRank));
  NCCL_M2N_CHECK(validateActiveBuffers("easlReshard", worldRank, &setup.srcTensor, &setup.dstTensor));
  NCCL_M2N_CHECK(checkShardGlobalSize("source", &setup.srcTensor, worldRank));
  NCCL_M2N_CHECK(checkShardGlobalSize("destination", &setup.dstTensor, worldRank));
  NCCL_M2N_CHECK(checkLocalBytes("source", &setup.srcTensor, setup.elementSize, worldRank));
  NCCL_M2N_CHECK(checkLocalBytes("destination", &setup.dstTensor, setup.elementSize, worldRank));

  /* Run on the communicator's device. */
  int currentDev = 0;
  NCCL_M2N_CUDACHECK(cudaGetDevice(&currentDev));
  ncclCommProperties props = NCCL_COMM_PROPERTIES_INITIALIZER;
  const bool haveProps = ncclCommQueryProperties(comm, &props) == ncclSuccess;
  if (haveProps && props.cudaDev != currentDev) {
    NCCL_M2N_CUDACHECK(cudaSetDevice(props.cudaDev));
  }
  NCCL_M2N_CHECK(rejectGraphCapture("easlReshard", stream));

  WorkStream work;
  NCCL_M2N_CHECK(work.start(comm, stream, haveProps ? props.cudaDev : currentDev));
  NCCL_M2N_CHECK(reshardCopyPipeScatterAllgather(comm, &setup.srcTensor, &setup.dstTensor, work.stream));
  return work.complete();
}

extern "C" ncclResult_t easlReshardView(easlM2nHandle_t handle, easlView_t view, const easlDistTensor_t* src,
                                        const easlDistTensor_t* dst, cudaStream_t stream) {
  NCCL_M2N_CHECK_ARG(!m2nGroupIsActive(), -1, "easlReshardView is not supported inside easlM2nGroupStart/End");
  M2nApiLock apiLock;
  m2nClearLastError();
  NCCL_M2N_CHECK_ARG(viewIsLive(view), -1, "easlReshardView: unknown or released view");
  NCCL_M2N_CHECK_ARG(src != nullptr && dst != nullptr && src->mesh != nullptr && dst->mesh != nullptr, -1,
                     "easlReshardView: src and dst descriptors and their meshes must be non-null on every GPU");
  /* View ranks replace mesh start ranks: sources are view ranks [0, S), and
   * destinations are routed by the view, so both meshes start at 0. */
  easlMesh_t srcMesh = *src->mesh;
  easlMesh_t dstMesh = *dst->mesh;
  srcMesh.startRank = 0;
  dstMesh.startRank = 0;
  easlDistTensor_t srcIn = *src;
  easlDistTensor_t dstIn = *dst;
  srcIn.mesh = &srcMesh;
  dstIn.mesh = &dstMesh;
  ReshardTensorSetup setup;
  NCCL_M2N_CHECK(prepareTensorSetup("easlReshardView", &srcIn, &dstIn, &setup));
  std::shared_ptr<ncclM2nHandleState> handleState;
  NCCL_M2N_CHECK(acquireM2nHandle(handle, &handleState));
  M2nNvtxRange callRange("easlReshardView scatter_allgather", kM2nNvtxCall);

  const int me = viewRankOf(view);
  NCCL_M2N_CHECK(checkShardGlobalSize("source", &setup.srcTensor, me));
  NCCL_M2N_CHECK(checkShardGlobalSize("destination", &setup.dstTensor, me));
  NCCL_M2N_CHECK(checkLocalBytes("source", &setup.srcTensor, setup.elementSize, me));
  NCCL_M2N_CHECK(checkLocalBytes("destination", &setup.dstTensor, setup.elementSize, me));
  NCCL_M2N_CHECK(rejectGraphCapture("easlReshardView", stream));

  /* The call's lanes start after `stream` and run on the pipeline's own
   * streams; they are not joined back into `stream`, so one stalled replica
   * set never holds up later calls. easlViewComplete reports delivery. */
  return viewRunReshard(view, dst->mesh, &setup.srcTensor, &setup.dstTensor, stream);
}
