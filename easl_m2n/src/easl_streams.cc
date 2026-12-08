/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * See LICENSE.txt for more license information.
 ************************************************************************/

/*************************************************************************
 * Work-stream pool: one library-owned non-blocking stream per (comm, device),
 * with a ready event (caller stream -> work stream) and a done event (work
 * stream -> caller stream) reused by every call. From the stream-pool part
 * of nccl_m2n/src/reshard_cache.cc. Protected by the API lock.
 ************************************************************************/

#include <vector>

#include "m2n_checks.h"
#include "m2n_nvtx.h"
#include "reshard_internal.h"

namespace {

struct StreamPoolEntry {
  ncclComm_t comm;
  int dev;
  cudaStream_t stream = nullptr;
  cudaEvent_t readyEvent = nullptr;
  cudaEvent_t doneEvent = nullptr;
};

std::vector<StreamPoolEntry> gStreamPool;

void destroyEntry(StreamPoolEntry* e) {
  if (e->doneEvent != nullptr) NCCL_M2N_CUDACHECK_WARN(cudaEventDestroy(e->doneEvent));
  if (e->readyEvent != nullptr) NCCL_M2N_CUDACHECK_WARN(cudaEventDestroy(e->readyEvent));
  if (e->stream != nullptr) NCCL_M2N_CUDACHECK_WARN(cudaStreamDestroy(e->stream));
  e->doneEvent = e->readyEvent = nullptr;
  e->stream = nullptr;
}

} // namespace

ncclResult_t streamPoolAcquire(ncclComm_t comm, int dev, cudaStream_t* outStream, cudaEvent_t* outReadyEvent,
                               cudaEvent_t* outDoneEvent) {
  NCCL_M2N_CHECK_ARG(outStream != nullptr && outReadyEvent != nullptr && outDoneEvent != nullptr, -1,
                     "streamPoolAcquire: output stream and events must be non-null");

  for (StreamPoolEntry& e : gStreamPool) {
    if (e.comm == comm && e.dev == dev) {
      *outStream = e.stream;
      *outReadyEvent = e.readyEvent;
      *outDoneEvent = e.doneEvent;
      return ncclSuccess;
    }
  }
  StreamPoolEntry fresh;
  fresh.comm = comm;
  fresh.dev = dev;
  if (cudaStreamCreateWithFlags(&fresh.stream, cudaStreamNonBlocking) != cudaSuccess ||
      cudaEventCreateWithFlags(&fresh.readyEvent, cudaEventDisableTiming) != cudaSuccess ||
      cudaEventCreateWithFlags(&fresh.doneEvent, cudaEventDisableTiming) != cudaSuccess) {
    destroyEntry(&fresh);
    NCCL_M2N_FAIL(ncclSystemError, -1, "Failed to create CUDA stream-pool resources for device %d", dev);
  }
  try {
    gStreamPool.push_back(fresh);
  } catch (...) {
    destroyEntry(&fresh);
    NCCL_M2N_FAIL(ncclSystemError, -1, "Failed to allocate stream-pool entry for device %d", dev);
  }
  m2nNvtxNameStream(fresh.stream, "m2n work dev%d", dev);
  *outStream = fresh.stream;
  *outReadyEvent = fresh.readyEvent;
  *outDoneEvent = fresh.doneEvent;
  return ncclSuccess;
}

void streamPoolFinalize() {
  for (StreamPoolEntry& e : gStreamPool) destroyEntry(&e);
  gStreamPool.clear();
}
