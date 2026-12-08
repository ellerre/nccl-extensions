/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * See LICENSE.txt for more license information.
 ************************************************************************/

/*************************************************************************
 * reshard_copy_range.cc — host-side helpers of the collective-based PIPE
 * net mode (SCATTER_ALLGATHER, reshard_scatter_ag.cc): packed-stream CE
 * copies, the cross-rank layout check, and the persistent staging buffer.
 * Declared in reshard_copy_range.h.
 ************************************************************************/

#include "reshard_internal.h"
#include "reshard_types.h"
#include "m2n_log.h"
#include "m2n_checks.h"
#include "m2n_checked_math.h"
#include "m2n_nvtx.h"
#include "reshard_copy_range.h"

#include <algorithm>
#include <cstdint>
#include <vector>

#include "cuda_runtime.h"
#include "nccl.h"

/* Fails on every rank unless all parent ranks derived the same layout. */
ncclResult_t reshardCheckLayoutAgreement(ncclComm_t comm, cudaStream_t stream, int fingerprint, int logRank) {
  int* dev = nullptr;
  NCCL_M2N_CUDACHECK(cudaMalloc(&dev, 4 * sizeof(int)));
  int host[2] = {fingerprint, -fingerprint};
  ncclResult_t rc = ncclSuccess;
  cudaError_t cerr = cudaMemcpyAsync(dev, host, 2 * sizeof(int), cudaMemcpyHostToDevice, stream);
  if (cerr == cudaSuccess) {
    M2nApiUnlock apiUnlock;
    rc = ncclAllReduce(dev, dev + 2, 2, ncclInt, ncclMax, comm, stream);
    if (rc == ncclSuccess || rc == ncclInProgress) rc = m2nWaitCommReady(comm);
  }
  if (cerr == cudaSuccess && rc == ncclSuccess) {
    cerr = cudaMemcpyAsync(host, dev + 2, 2 * sizeof(int), cudaMemcpyDeviceToHost, stream);
  }
  if (cerr == cudaSuccess && rc == ncclSuccess) {
    cerr = cudaStreamSynchronize(stream);
  }
  NCCL_M2N_CUDACHECK_WARN(cudaFree(dev));
  if (rc != ncclSuccess) {
    NCCL_M2N_FAIL(rc, logRank, "pipe: layout agreement AllReduce failed: %s", ncclGetErrorString(rc));
  }
  if (cerr != cudaSuccess) {
    NCCL_M2N_FAIL(ncclSystemError, logRank, "pipe: layout agreement CUDA error: %s", cudaGetErrorString(cerr));
  }
  NCCL_M2N_CHECK_ARG(host[0] == fingerprint && -host[1] == fingerprint, logRank,
                     "pipe: ranks derived different layouts (local=%d max=%d min=%d); src/dst "
                     "localShape, mesh and placements must agree on every rank",
                     fingerprint, host[0], -host[1]);
  return ncclSuccess;
}

/* True when the region the plan touches on one side is one contiguous span
 * starting at that side's base offset. */
bool reshardPlanSideContiguous(const ncclReshardTransferPlan& plan, const size_t* outerStrides) {
  size_t expected = plan.innerSize;
  for (int k = plan.numOuterLoops - 1; k >= 0; k--) {
    if (plan.outerCounts[k] > 1 && outerStrides[k] != expected) return false;
    expected *= plan.outerCounts[k];
  }
  return true;
}

namespace {

/* Pointer operand of a batched copy; pitches in bytes (element size 1), 0 for
 * tightly packed. */
cudaMemcpy3DOperand pointerOperand(void* ptr, size_t rowPitch, size_t layerRows) {
  cudaMemcpy3DOperand o = {};
  o.type = cudaMemcpyOperandTypePointer;
  o.op.ptr.ptr = ptr;
  o.op.ptr.rowLength = rowPitch;
  o.op.ptr.layerHeight = layerRows;
  return o;
}

} // namespace

/* Copy bytes [byteStart, byteStart + bytes) of a pair's packed stream (its
 * rows concatenated in row order) between the strided tensor region and a
 * contiguous buffer holding exactly that range. `tensor` points at the
 * region's first row (user buffer + baseOffset) and `strides` are that side's
 * outer strides. toBuf: tensor -> buf (pack), else buf -> tensor (unpack).
 * Partial rows at either end become 1-D copies, whole rows along the last
 * outer dimension one 2-D copy, whole planes of the last two dimensions one
 * 3-D copy.
 *
 * Plain device-to-device memcpys within one GPU run as SM copy kernels, which
 * compete with the NCCL kernels the pipeline overlaps them with. By default
 * (NCCL_RESHARD_PIPE_SAG_COPY_ENGINE=1) the pieces go out as one
 * cudaMemcpy3DBatchAsync with cudaMemcpyFlagPreferOverlapWithCompute instead,
 * so the driver offloads them to the copy engines; with the knob off each
 * piece is issued on its own as a plain SM copy. The flag is a
 * hint: the driver may still use the SMs on platforms or for copies it does
 * not offload. The pieces touch disjoint bytes, so their order within the
 * batch does not matter; the batch as a whole is stream-ordered. The batch API
 * rejects the legacy NULL stream and graph capture, neither of which the
 * pipeline uses. */
ncclResult_t reshardCopyStreamRange(char* tensor, const size_t* strides, char* buf,
                                    const ncclReshardTransferPlan& plan, size_t byteStart, size_t bytes, bool toBuf,
                                    cudaStream_t stream) {
  ReshardCopyBatch batch;
  NCCL_M2N_CHECK(reshardCopyStreamRangeBatched(tensor, strides, buf, plan, byteStart, bytes, toBuf, stream, &batch));
  return reshardCopyBatchSubmit(&batch, stream);
}

ncclResult_t reshardCopyBatchSubmit(ReshardCopyBatch* batch, cudaStream_t stream) {
  if (batch->ops.empty()) return ncclSuccess;
  NCCL_M2N_CUDACHECK(cudaMemcpy3DBatchAsync(batch->ops.size(), batch->ops.data(), 0, stream));
  batch->ops.clear();
  return ncclSuccess;
}

ncclResult_t reshardCopyStreamRangeBatched(char* tensor, const size_t* strides, char* buf,
                                           const ncclReshardTransferPlan& plan, size_t byteStart, size_t bytes,
                                           bool toBuf, cudaStream_t stream, ReshardCopyBatch* batch) {
  const int L = plan.numOuterLoops;
  const size_t inner = plan.innerSize;
  const bool copyEngine = reshardGetPipeSagCopyEngine();
  std::vector<cudaMemcpy3DBatchOp>& ops = batch->ops;
  /* One width x height x depth copy between the tensor (pitch tPitch, layers
   * of tLayer rows) and the buffer (pitch bPitch, layers of bLayer rows). */
  auto addCopy = [&](char* tp, size_t tPitch, size_t tLayer, char* bp, size_t bPitch, size_t bLayer, size_t width,
                     size_t height, size_t depth) -> ncclResult_t {
    if (!copyEngine) {
      char* dp = toBuf ? bp : tp;
      char* sp = toBuf ? tp : bp;
      const size_t dPitch = toBuf ? bPitch : tPitch;
      const size_t sPitch = toBuf ? tPitch : bPitch;
      if (height == 1 && depth == 1) {
        NCCL_M2N_CUDACHECK(cudaMemcpyAsync(dp, sp, width, cudaMemcpyDeviceToDevice, stream));
      } else if (depth == 1) {
        NCCL_M2N_CUDACHECK(cudaMemcpy2DAsync(dp, dPitch, sp, sPitch, width, height, cudaMemcpyDeviceToDevice, stream));
      } else {
        cudaMemcpy3DParms p = {};
        p.srcPtr = make_cudaPitchedPtr(sp, sPitch, width, toBuf ? tLayer : bLayer);
        p.dstPtr = make_cudaPitchedPtr(dp, dPitch, width, toBuf ? bLayer : tLayer);
        p.extent = make_cudaExtent(width, height, depth);
        p.kind = cudaMemcpyDeviceToDevice;
        NCCL_M2N_CUDACHECK(cudaMemcpy3DAsync(&p, stream));
      }
      return ncclSuccess;
    }
    const cudaMemcpy3DOperand t = pointerOperand(tp, tPitch, tLayer);
    const cudaMemcpy3DOperand b = pointerOperand(bp, bPitch, bLayer);
    cudaMemcpy3DBatchOp op = {};
    op.src = toBuf ? t : b;
    op.dst = toBuf ? b : t;
    op.extent = make_cudaExtent(width, height, depth);
    op.srcAccessOrder = cudaMemcpySrcAccessOrderStream;
    op.flags = cudaMemcpyFlagPreferOverlapWithCompute;
    ops.push_back(op);
    return ncclSuccess;
  };
  size_t row = byteStart / inner;
  size_t off = byteStart % inner;
  size_t done = 0;
  while (done < bytes) {
    size_t idx[EASL_RESHARD_MAX_TENSOR_DIMS] = {0};
    size_t t = 0;
    size_t rem = row;
    for (int k = L - 1; k >= 0; k--) {
      idx[k] = rem % plan.outerCounts[k];
      rem /= plan.outerCounts[k];
      t += idx[k] * strides[k];
    }
    char* tp = tensor + t;
    char* bp = buf + done;
    const size_t left = bytes - done;

    if (L == 0 || off != 0 || left < inner) {
      const size_t n = std::min(inner - off, left);
      NCCL_M2N_CHECK(addCopy(tp + off, 0, 0, bp, 0, 0, n, 1, 1));
      done += n;
      off = 0;
      row++;
      continue;
    }

    const size_t rowsLeft = left / inner;
    const size_t lastCount = plan.outerCounts[L - 1];
    if (L >= 2 && idx[L - 1] == 0 && rowsLeft >= 2 * lastCount && strides[L - 2] % strides[L - 1] == 0) {
      const size_t planes = std::min(rowsLeft / lastCount, plan.outerCounts[L - 2] - idx[L - 2]);
      if (planes >= 2) {
        NCCL_M2N_CHECK(
          addCopy(tp, strides[L - 1], strides[L - 2] / strides[L - 1], bp, inner, lastCount, inner, lastCount, planes));
        done += planes * lastCount * inner;
        row += planes * lastCount;
        continue;
      }
    }

    const size_t run = std::min(rowsLeft, lastCount - idx[L - 1]);
    NCCL_M2N_CHECK(addCopy(tp, strides[L - 1], 0, bp, inner, 0, inner, run, 1));
    done += run * inner;
    row += run;
  }
  return ncclSuccess;
}

ncclResult_t reshardStagingAcquire(ReshardPersistentStaging* staging, size_t bytes, cudaStream_t stream, char** out,
                                   int logRank) {
  /* Growth granularity, so slowly increasing sizes do not regrow every call. */
  constexpr size_t kGrowAlign = 2u << 20;
  if (staging->lastUse == nullptr) {
    NCCL_M2N_CUDACHECK(cudaEventCreateWithFlags(&staging->lastUse, cudaEventDisableTiming));
  }
  /* A never-recorded event is already complete, so the first call does not wait. */
  NCCL_M2N_CUDACHECK(cudaStreamWaitEvent(stream, staging->lastUse, 0));
  if (bytes > staging->capacity) {
    M2nNvtxRange growRange("pipe staging: grow", kM2nNvtxSetup);
    size_t capacity = 0;
    NCCL_M2N_CHECK_ARG(m2nCheckedAddSize(bytes, kGrowAlign - 1, &capacity), logRank,
                       "pipe staging: size overflow (%zu bytes)", bytes);
    capacity = capacity / kGrowAlign * kGrowAlign;
    if (staging->buf != nullptr) {
      char* old = staging->buf;
      staging->buf = nullptr;
      staging->capacity = 0;
      NCCL_M2N_CUDACHECK(cudaFreeAsync(old, stream));
    }
    NCCL_M2N_CUDACHECK(cudaMallocAsync(reinterpret_cast<void**>(&staging->buf), capacity, stream));
    staging->capacity = capacity;
    RESHARD_DEBUG(logRank, "pipe staging: grown to %zu bytes for a %zu-byte call", capacity, bytes);
  }
  *out = staging->buf;
  return ncclSuccess;
}

ncclResult_t reshardStagingRelease(ReshardPersistentStaging* staging, cudaStream_t stream) {
  const cudaError_t cerr = cudaEventRecord(staging->lastUse, stream);
  if (cerr != cudaSuccess) {
    if (staging->buf != nullptr) NCCL_M2N_CUDACHECK_WARN(cudaFreeAsync(staging->buf, stream));
    staging->buf = nullptr;
    staging->capacity = 0;
    NCCL_M2N_FAIL(ncclUnhandledCudaError, -1, "pipe staging: recording last use failed: %s",
                  cudaGetErrorString(cerr));
  }
  return ncclSuccess;
}

void reshardStagingDestroy(ReshardPersistentStaging* staging) {
  if (staging->buf != nullptr) NCCL_M2N_CUDACHECK_WARN(cudaFree(staging->buf));
  if (staging->lastUse != nullptr) NCCL_M2N_CUDACHECK_WARN(cudaEventDestroy(staging->lastUse));
  staging->buf = nullptr;
  staging->capacity = 0;
  staging->lastUse = nullptr;
}
