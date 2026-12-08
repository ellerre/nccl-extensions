/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * See LICENSE.txt for more license information.
 ************************************************************************/

/*************************************************************************
 * Host-side helpers of the collective-based PIPE net mode
 * (SCATTER_ALLGATHER in reshard_scatter_ag.cc), defined in reshard_copy_range.cc.
 * A pair's "packed stream" is its overlap's rows concatenated in row order.
 ************************************************************************/

#ifndef NCCL_M2N_RESHARD_COPY_RANGE_H_
#define NCCL_M2N_RESHARD_COPY_RANGE_H_

#include <cstddef>
#include <vector>

#include "cuda_runtime.h"
#include "nccl.h"
#include "reshard_types.h"

/* True when the plan's region on one side (outerSrcStrides or outerDstStrides)
 * is a single contiguous span starting at that side's base offset. */
bool reshardPlanSideContiguous(const ncclReshardTransferPlan& plan, const size_t* outerStrides);

/* Copies bytes [byteStart, byteStart + bytes) of the plan's packed stream
 * between the strided tensor region (tensor = user buffer + base offset,
 * strides = that side's outer strides) and a contiguous buffer holding exactly
 * that range, with CE copies on `stream`. toBuf: tensor -> buf, else the reverse. */
ncclResult_t reshardCopyStreamRange(char* tensor, const size_t* strides, char* buf,
                                    const ncclReshardTransferPlan& plan, size_t byteStart, size_t bytes, bool toBuf,
                                    cudaStream_t stream);

/* Batched form: with the copy engine on (NCCL_RESHARD_PIPE_SAG_COPY_ENGINE),
 * the copies are appended to `batch` instead of submitted, so several ranges
 * go out as one cudaMemcpy3DBatchAsync (reshardCopyBatchSubmit). With it off,
 * they are issued on `stream` at once, as reshardCopyStreamRange does. */
struct ReshardCopyBatch {
  std::vector<cudaMemcpy3DBatchOp> ops;
};
ncclResult_t reshardCopyStreamRangeBatched(char* tensor, const size_t* strides, char* buf,
                                           const ncclReshardTransferPlan& plan, size_t byteStart, size_t bytes,
                                           bool toBuf, cudaStream_t stream, ReshardCopyBatch* batch);
/* Submit and clear `batch` on `stream` (nothing when it is empty). */
ncclResult_t reshardCopyBatchSubmit(ReshardCopyBatch* batch, cudaStream_t stream);

/* One AllReduce over `comm`: fails on every rank unless all ranks passed the
 * same fingerprint. Used before collective sub-comm formation. */
ncclResult_t reshardCheckLayoutAgreement(ncclComm_t comm, cudaStream_t stream, int fingerprint, int logRank);

/* Staging a SAG state keeps across calls. Freeing it at the
 * end of every call would hand it back to the default memory pool, which
 * trims it at the next synchronize (ioctls after the GPU is done), and the
 * next call would pay to map it again before its first copy can start.
 * Calls through the same owner are ordered on the GPU by lastUse instead. */
struct ReshardPersistentStaging {
  char* buf = nullptr;
  size_t capacity = 0;
  cudaEvent_t lastUse = nullptr; /* recorded after the most recent call's last use of buf */
};

/* Orders `stream` after the previous call's last use of the staging and
 * returns a buffer of at least `bytes`, growing it stream-ordered on `stream`.
 * Every acquire must be paired with reshardStagingRelease. */
ncclResult_t reshardStagingAcquire(ReshardPersistentStaging* staging, size_t bytes, cudaStream_t stream, char** out,
                                   int logRank);

/* Marks the end of this call's use on `stream`; every side stream that touched
 * the buffer must already be joined into it. If the marker cannot be recorded
 * the buffer is freed instead, so no later call reuses it unordered. */
ncclResult_t reshardStagingRelease(ReshardPersistentStaging* staging, cudaStream_t stream);

/* Frees the buffer and event; the caller has fenced all GPU work. */
void reshardStagingDestroy(ReshardPersistentStaging* staging);

#endif /* NCCL_M2N_RESHARD_COPY_RANGE_H_ */
