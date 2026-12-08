/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * See LICENSE.txt for more license information.
 ************************************************************************/

/*************************************************************************
 * reshard_sag_nccl.cc — X(m) by ncclSend / ncclRecv on the parent comm.
 *
 * The original SCATTER_ALLGATHER transport, moved out of
 * reshard_scatter_ag.cc unchanged: a receiver posts its receives into gather
 * slot b only after U(m - numSlots) freed it, so NCCL's rendezvous is the
 * flow control. Staging is optionally ncclMemAlloc'd and registered with the
 * parent comm (NCCL_RESHARD_PIPE_SAG_REGISTER).
 ************************************************************************/

#include "reshard_sag_transport.h"

#include "m2n_checks.h"
#include "m2n_log.h"
#include "m2n_nvtx.h"
#include "reshard_copy_range.h"
#include "reshard_internal.h"

namespace {

class SagNcclTransport final : public SagTransport {
 public:
  explicit SagNcclTransport(const SagTransportInit& init) : init_(init) {}
  ~SagNcclTransport() override {
    releaseRegisteredStaging(); /* before the lastUse event goes away */
    reshardStagingDestroy(&staging_);
  }

  /* Registered staging is only used when both sides of every send/recv are
   * registered: NCCL splits a network send/recv into messages by each side's
   * own registration, so a pair registered on the receiver only never
   * completes. Sources then pack contiguous pieces too. */
  bool allowInPlaceSends() const override { return !reshardGetPipeSagRegister(); }

  ncclResult_t prepareStaging(size_t myBytes, cudaStream_t workStream, char** out) override {
    *out = nullptr;
    if (myBytes == 0) return ncclSuccess;
    if (!reshardGetPipeSagRegister()) {
      NCCL_M2N_CHECK(reshardStagingAcquire(&staging_, myBytes, workStream, out, init_.worldRank));
      acquired_ = true;
      return ncclSuccess;
    }
    NCCL_M2N_CHECK(acquireRegistered(myBytes, workStream, out));
    acquired_ = true;
    return ncclSuccess;
  }

  ncclResult_t releaseStaging(cudaStream_t workStream) override {
    if (!acquired_) return ncclSuccess;
    acquired_ = false;
    return reshardStagingRelease(&staging_, workStream);
  }

  ncclResult_t beginCall(const SagCallInfo& /*info*/, cudaStream_t /*workStream*/) override { return ncclSuccess; }
  ncclResult_t afterPack(const SagRound& /*round*/, cudaStream_t /*workStream*/) override { return ncclSuccess; }
  ncclResult_t afterUnpack(const SagRound& /*round*/, cudaStream_t /*workStream*/) override { return ncclSuccess; }
  ncclResult_t endCall(cudaStream_t /*workStream*/) override { return ncclSuccess; }

  /* X(m): a receiver's gather slot b is free once U(m - numSlots) has
   * unpacked it. Which destination replicas receive changes from round to
   * round. */
  ncclResult_t postRound(const SagRound& round, cudaStream_t xferStream) override {
    const auto& sends = *round.sends;
    const auto& recvs = *round.recvs;
    if (round.isSrc) NCCL_M2N_CUDACHECK(cudaStreamWaitEvent(xferStream, round.packDone, 0));
    if (!recvs.empty() && round.slotFree != nullptr) {
      NCCL_M2N_CUDACHECK(cudaStreamWaitEvent(xferStream, round.slotFree, 0));
    }
    if (sends.empty() && recvs.empty()) return ncclSuccess;
    M2nNvtxRangeF xferRange(kM2nNvtxNet, "sag: %zu sends, %zu recvs", sends.size(), recvs.size());
    M2nApiUnlock apiUnlock;
    ncclComm_t comm = init_.parent;
    ncclResult_t rc = ncclGroupStart();
    for (size_t i = 0; i < sends.size() && (rc == ncclSuccess || rc == ncclInProgress); i++) {
      rc = ncclSend(sends[i].buf, sends[i].len, ncclUint8, sends[i].peer, comm, xferStream);
    }
    for (size_t i = 0; i < recvs.size() && (rc == ncclSuccess || rc == ncclInProgress); i++) {
      rc = ncclRecv(recvs[i].buf, recvs[i].len, ncclUint8, recvs[i].peer, comm, xferStream);
    }
    const ncclResult_t endRc = ncclGroupEnd();
    if (rc == ncclSuccess || rc == ncclInProgress) rc = endRc;
    if (rc == ncclSuccess || rc == ncclInProgress) rc = m2nWaitCommReady(comm);
    NCCL_M2N_CHECK(rc);
    return ncclSuccess;
  }

 private:
  /* Not stream-ordered (ncclMemFree is synchronous), so waits for the last
   * call that used the buffer. */
  void releaseRegisteredStaging() {
    if (regBuf_ == nullptr) return;
    if (staging_.lastUse != nullptr) NCCL_M2N_CUDACHECK_WARN(cudaEventSynchronize(staging_.lastUse));
    if (regHandle_ != nullptr) NCCL_M2N_CHECK_WARN(ncclCommDeregister(init_.parent, regHandle_));
    NCCL_M2N_CHECK_WARN(ncclMemFree(regBuf_));
    regBuf_ = nullptr;
    regCapacity_ = 0;
    regHandle_ = nullptr;
  }

  /* Like reshardStagingAcquire, from ncclMemAlloc and registered with the
   * parent comm. `staging_` then only supplies the lastUse event; its buf
   * stays null. ncclCommRegister only records the range locally (the NIC
   * registration happens lazily at the first send/recv), so ranks may grow
   * independently. */
  ncclResult_t acquireRegistered(size_t bytes, cudaStream_t stream, char** out) {
    constexpr size_t kGrowAlign = 2u << 20;
    if (staging_.lastUse == nullptr) {
      NCCL_M2N_CUDACHECK(cudaEventCreateWithFlags(&staging_.lastUse, cudaEventDisableTiming));
    }
    NCCL_M2N_CUDACHECK(cudaStreamWaitEvent(stream, staging_.lastUse, 0));
    if (bytes > regCapacity_) {
      M2nNvtxRange growRange("sag staging: grow + register", kM2nNvtxSetup);
      releaseRegisteredStaging();
      size_t capacity = 0;
      NCCL_M2N_CHECK_ARG(m2nCheckedAddSize(bytes, kGrowAlign - 1, &capacity), init_.worldRank,
                         "scatter-allgather: staging size overflow (%zu bytes)", bytes);
      capacity = capacity / kGrowAlign * kGrowAlign;
      void* buf = nullptr;
      NCCL_M2N_CHECK(ncclMemAlloc(&buf, capacity));
      regBuf_ = static_cast<char*>(buf);
      regCapacity_ = capacity;
      const ncclResult_t regRc = ncclCommRegister(init_.parent, buf, capacity, &regHandle_);
      if (regRc != ncclSuccess) {
        regHandle_ = nullptr;
        RESHARD_WARN(init_.worldRank,
                     "scatter-allgather: ncclCommRegister of %zu-byte staging failed (%s); using it unregistered",
                     capacity, ncclGetErrorString(regRc));
      } else {
        RESHARD_DEBUG(init_.worldRank, "scatter-allgather: staging grown to %zu bytes and registered", capacity);
      }
    }
    *out = regBuf_;
    return ncclSuccess;
  }

  SagTransportInit init_;
  ReshardPersistentStaging staging_;
  bool acquired_ = false;
  char* regBuf_ = nullptr;
  size_t regCapacity_ = 0;
  void* regHandle_ = nullptr; /* null if registration failed: plain ncclMemAlloc */
};

} // namespace

ncclResult_t createSagNcclTransport(const SagTransportInit& init, std::unique_ptr<SagTransport>* out) {
  out->reset(new SagNcclTransport(init));
  return ncclSuccess;
}

