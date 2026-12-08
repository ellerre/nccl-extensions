/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * See LICENSE.txt for more license information.
 ************************************************************************/

/*************************************************************************
 * reshard_sag_lanes.h — the X(m) transport of the view path, split into
 * independent lanes.
 *
 * A lane is one flow with its own round tokens, its own in-order round
 * completion and its own staging, so a lane that stalls (e.g. its receivers
 * include a dead GPU) never holds up another:
 *   - a source has one lane per destination replica set it feeds (keyed by
 *     the set's lineage), with its own pack staging;
 *   - a destination has one lane per replica-mesh axis a tensor can be
 *     sharded on, with its own gather staging, visible to the sources.
 * Credits are kept per (peer, call), so a destination working on two calls
 * of different lanes at once never lends one call's credit to the other.
 *
 * Staging is fixed for an epoch: gather regions are registered and
 * exchanged once in bind(), pack regions are allocated once per lane. A
 * running version therefore never grows, drains or synchronizes anything.
 ************************************************************************/

#ifndef EASL_M2N_RESHARD_SAG_LANES_H_
#define EASL_M2N_RESHARD_SAG_LANES_H_

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "cuda_runtime.h"
#include "nccl.h"
#include "reshard_sag_transport.h" /* SagExchangeFn */

constexpr int kSagMaxLanes = 64;
/* Gather regions (and destination lanes), one per class of tensor: sharded on
 * replica-mesh axis 0, on axis 1, or replicated (kSagReplicatedClass). A class
 * has its own in-order lane, so a stall in one never holds up another. */
constexpr int kSagGatherAxes = 3;
constexpr int kSagReplicatedClass = 2;

/* One piece from this source to a receiver's gather region. The receiver
 * picks the gather slot (see slotOf) and names it in its credits, so the
 * address is resolved when the piece is posted:
 *   remoteBase + slot * slotStride + inSlotOffset. */
struct LaneSend {
  int peer;              /* world rank of the receiver */
  const char* buf;       /* in this lane's pack staging */
  size_t len;
  uint64_t remoteBase;   /* the receiver's gather region for the axis */
  uint64_t slotStride;   /* bytes per gather slot */
  uint64_t inSlotOffset; /* offset inside the slot */
};

struct LaneCallInfo {
  int lane = -1;
  uint64_t callSeq = 0;   /* identical on every rank of the world, increasing */
  size_t rounds = 0;      /* rounds of this call on this lane */
  size_t firstRound = 0;  /* rounds before it were delivered earlier */
  int numSlots = 0;
  bool isDst = false;
  std::vector<int> creditPeers; /* destinations: senders writing into this rank */
};

class SagLaneTransport {
 public:
  virtual ~SagLaneTransport() = default;

  /* Upper bound on the bytes one sender puts on the wire per round, or 0 for
   * none; the caller divides it by the sender's fan-out to get the per-pair
   * chunk. Identical on every rank. */
  virtual size_t maxSenderRoundBytes() const = 0;

  /* Enter a new world: forget all peers, register `gatherBytes` per axis of
   * gather staging (0 on sources), and exchange metadata. Collective over the
   * world. Call it with no work outstanding.
   *
   * `worldSig` identifies the world (every rank's identity, in rank order);
   * it is identical on every rank of the world. When it equals the world this
   * transport is bound to and the gather staging need not grow, the peers'
   * metadata is still valid and bind skips the exchange. Every rank of such a
   * world was bound to it too (a rank that was not is a different identity),
   * so all ranks take the same branch. Empty forces a full bind. */
  virtual ncclResult_t bind(int worldRank, int worldSize, size_t gatherBytes, const std::string& worldSig,
                            SagExchangeFn exchange, int64_t deadlineMs) = 0;
  virtual char* gatherRegion(int axis) const = 0;
  virtual uint64_t peerGatherBase(int peer, int axis) const = 0;

  /* The lane for `key`, created on first use. */
  virtual ncclResult_t lane(const std::string& key, int* out) = 0;
  /* A source lane's pack staging, allocated and registered once. */
  virtual ncclResult_t packRegion(int lane, size_t bytes, char** out) = 0;

  /* One call on one lane: beginCall, then postRound per round m (in order,
   * from firstRound), then endCall. A round's GPU work is issued later, by a
   * host thread, with the explicit-token hooks below. */
  virtual ncclResult_t beginCall(const LaneCallInfo& info) = 0;
  /* Hand round m to the progress thread. A destination passes the number of
   * senders it expects. */
  virtual ncclResult_t postRound(int lane, size_t m, std::vector<LaneSend> sends, int expectedSenders) = 0;
  /* `s` waits until the lane's round with `token` completed (any call of the
   * lane; see roundToken). */
  virtual ncclResult_t waitToken(int lane, uint32_t token, cudaStream_t s) = 0;
  /* Destinations: the gather slot round m of the lane's current call uses.
   * Slots run on across the calls of a lane instead of restarting at 0, so
   * a call's first rounds take the slots its predecessor finished with
   * first; each slot is granted again once its previous occupant -- of any
   * call -- is unpacked. The slot is sent to the senders with the credits. */
  virtual size_t slotOf(int lane, size_t m) const = 0;
  virtual ncclResult_t endCall(int lane) = 0;
  /* All lanes of this call have been submitted; credits may be reclaimed
   * once both the active and incoming round queues no longer reference it. */
  virtual void finishSubmission(uint64_t callSeq) = 0;

  /* --- host-gated work ---------------------------------------------------
   * A source takes its slot-reuse wait on the host, and a destination bounds
   * how far ahead its rounds are queued.
   * roundToken: the token round m of the lane's current call carries -- read
   * it before endCall, which moves the lane's token base. roundCompleted: the
   * host's view of "the lane's xfer flag reached `token`". markPacked: round
   * `token`'s pieces are packed (stream-ordered on s). */
  virtual uint32_t roundToken(int lane, size_t m) const = 0;
  virtual bool roundCompleted(int lane, uint32_t token) const = 0;
  virtual ncclResult_t markPacked(int lane, uint32_t token, cudaStream_t s) = 0;
  /* Destinations, the same for the unpack side: roundUnpacked is the host's
   * view of "the lane's unpack flag reached `token`". markUnpacked: round
   * `token` is unpacked (stream-ordered on s). markFree: this GPU's landing
   * part of its slot is no longer read, so its senders may write the round
   * numSlots later; no later than markUnpacked of the same round. Credits
   * follow it. */
  virtual bool roundUnpacked(int lane, uint32_t token) const = 0;
  virtual ncclResult_t markFree(int lane, uint32_t token, cudaStream_t s) = 0;
  virtual ncclResult_t markUnpacked(int lane, uint32_t token, cudaStream_t s) = 0;
  /* --- end host-gated work --- */

  /* --- BEGIN source fences (easlViewFenceSettled on a source) -----------
   * postAck (destinations): once each (lane, token) is unpacked here, send
   * `key` to `peers`. An abort drops it unsent. takeAcks (sources): true, and
   * the count forgotten, once `expected` acks for `key` arrived. */
  virtual ncclResult_t postAck(uint64_t key, std::vector<std::pair<int, uint32_t>> lanes, std::vector<int> peers) = 0;
  virtual bool takeAcks(uint64_t key, int expected) = 0;
  /* --- END source fences --- */

  /* --- failure handling --------------------------------------------------
   * laneProgress changes whenever a round of the lane moves; laneError is set
   * when a write of the lane failed (the round then never completes, so only
   * this lane stalls). */
  virtual uint64_t laneProgress(int lane) const = 0;
  virtual bool laneError(int lane) const = 0;
  virtual bool failed() const = 0; /* a transport-wide error */
  /* Destinations: rounds of call `callSeq` already unpacked, or -1 when the
   * call is complete here (or never had rounds here). */
  virtual int64_t completedRounds(uint64_t callSeq) const = 0;
  /* Stop every lane: give posted writes time to land, drop all work and
   * release every stream wait, so enqueued GPU work drains. */
  virtual ncclResult_t abortAll() = 0;
  /* After the streams went idle: clear errors and start fresh tokens. */
  virtual ncclResult_t resetAfterAbort(int64_t deadlineMs) = 0;

  /* --- BEGIN domain-local recovery (NCCL_RESHARD_VIEW_DOMAIN_RECOVERY) ---
   * Stop and restart only the lanes in `laneMask` (bit = lane id) while the
   * others keep running. abortLanes releases their stream waits, lets their
   * posted writes land (bounded), drops their queued rounds and credit work,
   * and forgets the credits received from `peers` (the receivers only these
   * lanes write to); it returns once the progress thread has done so.
   * resetLanes, after their streams went idle: fresh tokens and slots. */
  virtual ncclResult_t abortLanes(uint64_t laneMask, const std::vector<int>& peers, int64_t deadlineMs) = 0;
  virtual ncclResult_t resetLanes(uint64_t laneMask) = 0;
  /* --- END domain-local recovery --- */
};

/* Fails with ncclInvalidUsage when the library was built without NIXL. */
ncclResult_t createSagNixlLaneTransport(int cudaDev, int id, std::unique_ptr<SagLaneTransport>* out);

#endif /* EASL_M2N_RESHARD_SAG_LANES_H_ */
