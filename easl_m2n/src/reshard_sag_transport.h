/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * See LICENSE.txt for more license information.
 ************************************************************************/

/*************************************************************************
 * reshard_sag_transport.h — the X(m) stage of SCATTER_ALLGATHER behind an
 * interface; pieces move by NCCL send/recv (reshard_sag_nccl.cc).
 *
 * The pipeline in reshard_scatter_ag.cc keeps P(m) (pack), A(m) (replica-set
 * broadcast) and U(m) (unpack); a transport owns the staging buffer and moves
 * round m's pieces from source replicas into the receivers' gather slots. It
 * sees the round through four hooks, in this order per round:
 *
 *   afterPack(m)    workStream, after P(m) was enqueued (sources)
 *   postRound(m)    xferStream: everything after it on xferStream must see
 *                   round m's data delivered (receivers) / read (senders)
 *   afterUnpack(m)  workStream, after U(m) was enqueued (destinations)
 *
 * plus prepareStaging / beginCall before the first round and endCall after
 * the last. Ordering between the stages stays with the pipeline's events, so
 * a transport only has to make xferStream wait for its own completion.
 *
 * The view path has its own lane transport (reshard_sag_lanes.h) and uses
 * only SagExchangeFn from here.
 ************************************************************************/

#ifndef EASL_M2N_RESHARD_SAG_TRANSPORT_H_
#define EASL_M2N_RESHARD_SAG_TRANSPORT_H_

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "cuda_runtime.h"
#include "nccl.h"

/* One piece from this rank to a receiver. */
struct SagXferSend {
  int peer;            /* parent-comm rank of the receiver */
  const char* buf;     /* local source: pack slot, or the user buffer (in place) */
  size_t len;
};

/* One piece into this rank's gather slot. */
struct SagXferRecv {
  int peer; /* parent-comm rank of the sender */
  char* buf;
  size_t len;
};

struct SagRound {
  uint64_t callSeq; /* per SagState, identical on every rank of the parent comm */
  size_t m;         /* round index within the call */
  int slot;         /* this rank's slot, m % numSlots */
  bool isSrc;
  bool isDst;
  const std::vector<SagXferSend>* sends;
  const std::vector<SagXferRecv>* recvs;
  cudaEvent_t packDone; /* recorded on workStream after P(m); null when not a source */
  cudaEvent_t slotFree; /* recorded after U(m - numSlots); null when m < numSlots */
};

struct SagCallInfo {
  uint64_t callSeq;
  size_t rounds; /* this rank's rounds (0: no round runs) */
  int numSlots;
  bool isSrc;
  bool isDst;
  /* Rounds before this one are skipped (a call resumed after a failure). */
  size_t firstRound = 0;
};

/* Allgather of one opaque blob per rank of a world, used by the view path's
 * lane transport to exchange connection metadata. Collective: every rank of
 * the world calls it. */
using SagExchangeFn =
    std::function<ncclResult_t(const std::string& mine, cudaStream_t stream, std::vector<std::string>* all)>;

struct SagTransportInit {
  ncclComm_t parent;
  int worldRank;
  int worldSize;
  int cudaDev;
  int stateId; /* distinguishes the SAG states of one process */
};

class SagTransport {
 public:
  virtual ~SagTransport() = default;

  /* Contiguous source pieces may be sent straight from the user buffer. */
  virtual bool allowInPlaceSends() const = 0;

  /* Make `myBytes` of staging available to this call, stream-ordered on
   * workStream after the previous call's last use. */
  virtual ncclResult_t prepareStaging(size_t myBytes, cudaStream_t workStream, char** out) = 0;
  /* Marks the end of this call's staging use (stream-ordered). */
  virtual ncclResult_t releaseStaging(cudaStream_t workStream) = 0;

  virtual ncclResult_t beginCall(const SagCallInfo& info, cudaStream_t workStream) = 0;
  virtual ncclResult_t afterPack(const SagRound& round, cudaStream_t workStream) = 0;
  virtual ncclResult_t postRound(const SagRound& round, cudaStream_t xferStream) = 0;
  virtual ncclResult_t afterUnpack(const SagRound& round, cudaStream_t workStream) = 0;
  virtual ncclResult_t endCall(cudaStream_t workStream) = 0;
};

ncclResult_t createSagNcclTransport(const SagTransportInit& init, std::unique_ptr<SagTransport>* out);

#endif /* EASL_M2N_RESHARD_SAG_TRANSPORT_H_ */
