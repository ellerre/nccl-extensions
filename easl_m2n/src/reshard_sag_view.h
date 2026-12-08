/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * See LICENSE.txt for more license information.
 ************************************************************************/

/*************************************************************************
 * reshard_sag_view.h — SCATTER_ALLGATHER for the view path (easl_view.cc),
 * with independent lanes so a failed destination GPU only stalls the flows
 * into its own replica set.
 ************************************************************************/

#ifndef EASL_M2N_RESHARD_SAG_VIEW_H_
#define EASL_M2N_RESHARD_SAG_VIEW_H_

#include <atomic>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "cuda_runtime.h"
#include "easl_m2n.h"
#include "nccl.h"
#include "reshard_sag_lanes.h"

/* One membership handle's pipeline: the lane transport and every lane's
 * streams, events and staging. */
struct SagViewExec;

ncclResult_t sagViewExecCreate(SagViewExec** out); /* on the current device */
void sagViewExecDestroy(SagViewExec* ex);

/* Enter a new world (an epoch); collective over it. `worldSig` as in
 * SagLaneTransport::bind: an unchanged world skips the metadata exchange. */
ncclResult_t sagViewExecBind(SagViewExec* ex, int worldRank, int worldSize, int numSources, bool isDst,
                             const std::string& worldSig, SagExchangeFn exchange, int64_t deadlineMs);

/* A call's lanes start after this event. Record it on the caller's stream
 * before sagViewRunCall; sagViewStartNow records it on an idle stream (for
 * replays, whose source data is long ready). */
cudaEvent_t sagViewStartEvent(SagViewExec* ex);
ncclResult_t sagViewStartNow(SagViewExec* ex);

/* A call is delivered as a list of deliveries: one destination shard to one
 * set of replicas that share it among themselves (scatter + broadcast) and
 * nothing else. A shard may have several deliveries -- one per isolation
 * domain its replicas span -- each fed by the sources independently, so a
 * failed GPU only holds up the deliveries it belongs to. Deliveries of one
 * shard hold the same data; the plan and chunking are per shard. */
struct SagViewCall {
  int worldRank = 0;
  int worldSize = 0;
  const easlDistTensor_t* src = nullptr; /* canonical; mesh ranks = world ranks */
  const easlDistTensor_t* dst = nullptr; /* canonical; gives the shard dim, count and axis */
  const std::vector<int>* deliveryShard = nullptr;         /* [delivery] -> destination shard */
  const std::vector<std::vector<int>>* dstRanks = nullptr; /* [delivery][replica] -> world rank */
  const std::vector<std::string>* setKeys = nullptr;       /* [delivery] -> replica set key (source lanes) */
  int myDelivery = -1; /* this destination's delivery, -1 when not a destination */
  int myDstRep = -1;   /* its replica index in that delivery */
  ncclComm_t replicaComm = nullptr; /* this rank's delivery comm; null when not needed */
  uint64_t callSeq = 0;
  const std::vector<int64_t>* shardStart = nullptr; /* [delivery] -> first round, -1 = skip */
};

/* Where a lane ends a call: done once sagViewTailDone(ex, lane, token, unpack)
 * -- a source lane's last round sent (unpack == false), or a destination
 * lane's last round unpacked (unpack == true; its work is issued by a host
 * thread after the call returns, so no stream point marks the end yet).
 * Nothing on the GPU waits for a tail. */
struct SagViewTail {
  int lane;
  uint32_t token = 0;
  bool unpack = false;
};

ncclResult_t sagViewRunCall(SagViewExec* ex, const SagViewCall& c, std::vector<SagViewTail>* tails);

/* A tail's completion (see SagViewTail). */
bool sagViewTailDone(const SagViewExec* ex, int lane, uint32_t token, bool unpack);

/* Failure handling; see SagLaneTransport. */
uint64_t sagViewLaneProgress(const SagViewExec* ex, int lane);
bool sagViewLaneError(const SagViewExec* ex, int lane);
bool sagViewFailed(const SagViewExec* ex);
int64_t sagViewCompletedRounds(const SagViewExec* ex, uint64_t callSeq);
/* The lane a destination uses for tensors sharded on `axis`. */
ncclResult_t sagViewDstLane(SagViewExec* ex, int axis, int* lane);
ncclResult_t sagViewAbort(SagViewExec* ex);
/* After sagViewAbort: wait until the host issuer (host-gated work) has
 * dropped everything and is not inside a CUDA or NCCL call, so the caller
 * may revoke replica comms without racing it. A no-op without the gate. */
ncclResult_t sagViewStopIssuing(SagViewExec* ex, int64_t deadlineMs);
ncclResult_t sagViewWaitIdle(SagViewExec* ex, int64_t deadlineMs);
ncclResult_t sagViewReset(SagViewExec* ex, int64_t deadlineMs);

/* --- BEGIN view fences (easlViewFence) ------------------------------------
 * A fence on one destination lane and its replica comm: once every round
 * queued so far on the lane is unpacked on this GPU, every member broadcasts a
 * 1 over `comm` (one broadcast per root, grouped -- the ring the data broadcasts
 * already connected; an all-reduce could need new connections, a handshake that
 * blocks the shared issuer thread) and the received bytes are copied to host
 * memory. It holds once that copy has landed and every byte is 1: every member
 * had then unpacked its earlier rounds on `comm`, so no recovery replays them. It is ordered with the
 * lane's broadcasts (an issuer job), so
 * every member issues it at the same point of the comm's work. A dropped or
 * revoked fence never holds. */
struct SagViewFence {
  int lane = -1;
  int members = 0;                        /* the comm's member count */
  volatile uint8_t* got = nullptr;        /* pinned, one byte per root; written by the GPU copy */
  cudaEvent_t done = nullptr;             /* recorded after the copy */
  std::atomic<bool> issued{false};        /* the GPU work is queued */
  ~SagViewFence();
};
/* `members`: the comm's size (a nonblocking comm may not answer ncclCommCount yet). */
ncclResult_t sagViewFence(SagViewExec* ex, int lane, ncclComm_t comm, int members,
                          const std::shared_ptr<SagViewFence>& f);
/* done: the fence's GPU work has finished; holds: done and every member contributed. */
ncclResult_t sagViewFenceState(const SagViewFence& f, bool* done, bool* holds);
/* Source fences: a destination acks `key` to `peers` once every round queued so far on each of its
 * lanes is unpacked here (an abort drops the ack); a source has them all once `expected` arrived. */
ncclResult_t sagViewFenceAck(SagViewExec* ex, uint64_t key, std::vector<int> peers);
bool sagViewFenceAcked(SagViewExec* ex, uint64_t key, int expected);
/* --- END view fences --- */

/* --- BEGIN domain-local recovery (NCCL_RESHARD_VIEW_DOMAIN_RECOVERY) -------
 * Stop and restart only some lanes (mask: bit = lane) while the rest run on.
 * AbortLanes: drop their host-gated work, then their
 * transport work (credits from `peers` are forgotten). The caller then
 * revokes the replica comms those lanes broadcast on, and ResetLanes waits
 * for their streams to drain and gives them fresh tokens. */
ncclResult_t sagViewSrcLane(SagViewExec* ex, const std::string& setKey, int* lane); /* a source lane by set key */
ncclResult_t sagViewAbortLanes(SagViewExec* ex, uint64_t laneMask, const std::vector<int>& peers, int64_t deadlineMs);
ncclResult_t sagViewResetLanes(SagViewExec* ex, uint64_t laneMask, int64_t deadlineMs);
/* --- END domain-local recovery --- */

#endif /* EASL_M2N_RESHARD_SAG_VIEW_H_ */
