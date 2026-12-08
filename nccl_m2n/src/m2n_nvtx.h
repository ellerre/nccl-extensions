/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * See LICENSE.txt for more license information.
 ************************************************************************/

/*************************************************************************
 * NVTX annotations for Nsight Systems timelines.
 *
 * Host ranges live in the "nccl_m2n" NVTX domain and are colored by stage so
 * the PIPE modes (DEVICE, HOST_RMA) can be compared side by side:
 *   setup  (grey)   plan, descriptor, DevComm, window, sub-comm formation
 *   pack   (blue)   source-side gather into staging
 *   net    (orange) network transfer enqueue (kernel launch, PutSignal, Send/Recv)
 *   unpack (teal)   destination-side scatter
 *   sync   (violet) waits, credits, per-round scheduling
 * Library-owned CUDA streams are named so their GPU rows read as stages.
 *
 * NVTX3 is header-only and ships with the CUDA toolkit. Without an attached
 * tool every call is a cheap no-op. Define NCCL_M2N_DISABLE_NVTX to compile
 * the annotations out entirely.
 ************************************************************************/

#ifndef NCCL_M2N_NVTX_H_
#define NCCL_M2N_NVTX_H_

#include <cstdarg>
#include <cstdint>
#include <cstdio>

#include "cuda_runtime.h"

#if !defined(NCCL_M2N_DISABLE_NVTX) && defined(__has_include)
#if __has_include(<nvtx3/nvToolsExt.h>) && __has_include(<nvtx3/nvToolsExtCudaRt.h>)
#define NCCL_M2N_HAVE_NVTX 1
#include <nvtx3/nvToolsExt.h>
#include <nvtx3/nvToolsExtCudaRt.h>
#endif
#endif

enum M2nNvtxColor : uint32_t {
  kM2nNvtxCall = 0xFF3A4150,
  kM2nNvtxSetup = 0xFF8C96A3,
  kM2nNvtxPack = 0xFF4C8BF5,
  kM2nNvtxNet = 0xFFE07A2F,
  kM2nNvtxUnpack = 0xFF2FB39A,
  kM2nNvtxSync = 0xFF8E6BE0,
};

#ifdef NCCL_M2N_HAVE_NVTX
inline nvtxDomainHandle_t m2nNvtxDomain() {
  static nvtxDomainHandle_t domain = nvtxDomainCreateA("nccl_m2n");
  return domain;
}

inline void m2nNvtxPush(const char* message, uint32_t color) {
  nvtxEventAttributes_t attr = {};
  attr.version = NVTX_VERSION;
  attr.size = NVTX_EVENT_ATTRIB_STRUCT_SIZE;
  attr.colorType = NVTX_COLOR_ARGB;
  attr.color = color;
  attr.messageType = NVTX_MESSAGE_TYPE_ASCII;
  attr.message.ascii = message;
  nvtxDomainRangePushEx(m2nNvtxDomain(), &attr);
}

inline void m2nNvtxPop() {
  nvtxDomainRangePop(m2nNvtxDomain());
}

/* Names a CUDA stream in the timeline ("m2n hostrma PACK", "m2n work dev0"). */
inline void m2nNvtxNameStream(cudaStream_t stream, const char* fmt, ...) {
  if (stream == nullptr) return;
  char name[96];
  va_list args;
  va_start(args, fmt);
  vsnprintf(name, sizeof(name), fmt, args);
  va_end(args);
  nvtxNameCudaStreamA(stream, name);
}
#else
inline void m2nNvtxPush(const char*, uint32_t) {}
inline void m2nNvtxPop() {}
inline void m2nNvtxNameStream(cudaStream_t, const char*, ...) {}
#endif

/* Scoped range with a fixed label. */
class M2nNvtxRange {
public:
  M2nNvtxRange(const char* message, uint32_t color) {
    m2nNvtxPush(message, color);
  }
  ~M2nNvtxRange() {
    m2nNvtxPop();
  }
  M2nNvtxRange(const M2nNvtxRange&) = delete;
  M2nNvtxRange& operator=(const M2nNvtxRange&) = delete;
};

/* Scoped range with a printf-style label. Formatting costs a vsnprintf, so
 * keep these to per-call or per-round granularity, never per chunk-edge. */
class M2nNvtxRangeF {
public:
  M2nNvtxRangeF(uint32_t color, const char* fmt, ...) {
#ifdef NCCL_M2N_HAVE_NVTX
    char message[128];
    va_list args;
    va_start(args, fmt);
    vsnprintf(message, sizeof(message), fmt, args);
    va_end(args);
    m2nNvtxPush(message, color);
#else
    (void)color;
    (void)fmt;
#endif
  }
  ~M2nNvtxRangeF() {
    m2nNvtxPop();
  }
  M2nNvtxRangeF(const M2nNvtxRangeF&) = delete;
  M2nNvtxRangeF& operator=(const M2nNvtxRangeF&) = delete;
};

#endif /* NCCL_M2N_NVTX_H_ */
