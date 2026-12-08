/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * See LICENSE.txt for more license information.
 ************************************************************************/

/*************************************************************************
 * reshard_sag_view.cc — SCATTER_ALLGATHER for the view path, in lanes.
 *
 * Same planning, chunking and piece routing as reshard_scatter_ag.cc
 * (reshard_sag_plan.h), but nothing is shared between destination replica
 * sets:
 *
 *   Source lane = (this source, one destination replica set). It has its own
 *   stream, pack staging and round tokens. Per round m: wait until round
 *   m - S of the lane landed (slot reuse), pack this source's piece of the
 *   pair, hand the writes to the transport. A lane's call ends when its last
 *   round landed. A source has one pair per destination shard, so one lane
 *   per shard it overlaps.
 *
 *   Destination lane = (this destination, one replica-mesh axis). Streams:
 *   xfer (waits for round m's writes), gather (replica-set broadcasts) and
 *   unpack. Its gather slots live in a region registered once per epoch.
 *
 * Lanes start after the caller's start event but are never joined back into
 * a shared stream: completion is tracked per lane (SagViewTail) by
 * easlViewComplete. A lane whose receivers include a dead GPU stalls, and
 * every other lane runs to the end.
 *
 * Chunks are sized exactly as on the easlReshard path: from the sender's
 * fan-out, against NCCL_RESHARD_PIPE_BCAST_CHUNK_SIZE and the transport's
 * per-sender-round cap. The gather slot is registered once per epoch, so it
 * is sized at bind for the worst round of any tensor the transfer can carry:
 * every source shard contributing one full piece, (sources) x min(budget, cap)
 * plus alignment slack. Everything it depends on is the same on every rank,
 * which matters -- a source addresses a destination's slot b as
 * base + b * slot. NCCL_RESHARD_VIEW_ROUND_BYTES overrides the slot (to save
 * memory); the chunk is then also clamped so a round still fits. A source
 * sends at most one piece of a pair per round, and a lane carries one pair
 * per call, so a lane's pack slot needs only one piece plus slack. Gather
 * slots pack the replicas' contributions back to back (16-byte aligned), so
 * their size does not grow with the replica count.
 ************************************************************************/

#include "reshard_sag_view.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <deque>
#include <functional>
#include <mutex>
#include <string>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <new>
#include <thread>
#include <vector>

#include "m2n_checked_math.h"
#include "m2n_checks.h"
#include "m2n_log.h"
#include "m2n_nvtx.h"
#include "reshard_copy_range.h"
#include "reshard_internal.h"
#include "reshard_sag_plan.h"

using namespace sagplan;

namespace {

constexpr size_t kChunkAlign = 4096;
constexpr size_t kPackAlign = 256;
constexpr size_t kContribAlign = 16;
constexpr size_t kGatherSlack = 64u << 10; /* replica alignment padding in a gather slot */
constexpr size_t kDefaultRoundBytes = 8u << 20;
constexpr size_t kMinRoundBytes = 1u << 20;
/* shortcut: fences receive into a ring of this many bytes (one per member), so a fence must settle or be
 * abandoned before the ring wraps onto it; grow it if a caller keeps that many fences outstanding. */
constexpr uint32_t kFenceSlots = 4096;

int gViewExecIds = 0;

struct LaneRes {
  bool isDst = false;
  cudaStream_t pack = nullptr;   /* sources */
  cudaStream_t xfer = nullptr;   /* destinations */
  cudaStream_t gather = nullptr; /* destinations */
  cudaStream_t unpack = nullptr; /* destinations */
  cudaEvent_t xferDone[kPipeSagMaxSlots] = {};
  cudaEvent_t gatherDone[kPipeSagMaxSlots] = {};
  cudaEvent_t unpackDone[kPipeSagMaxSlots] = {};
  cudaEvent_t ownUnpackDone[kPipeSagMaxSlots] = {}; /* this replica's own pieces of the slot unpacked */
};

/* One destination shard's round m: each replica's contribution (bytes and
 * place in the gather slot) and each piece's offset inside its replica's
 * contribution. */
struct DstRound {
  std::vector<size_t> sizes;       /* [replica] */
  std::vector<size_t> base;        /* [replica] offset in the slot */
  std::vector<size_t> offsets;     /* [dstOrdinal * k + r] within its replica's contribution */
  size_t total = 0;
};

struct ShardLayout {
  std::vector<const SagPair*> pairs; /* the shard's pairs, in global pair order */
  size_t rounds = 0;
};

void computeDstRound(const ShardLayout& L, size_t chunkBytes, size_t m, int k, int Rd, DstRound* out) {
  out->sizes.assign((size_t)Rd, 0);
  out->base.assign((size_t)Rd, 0);
  out->offsets.assign(L.pairs.size() * (size_t)k, 0);
  for (const SagPair* p : L.pairs) {
    for (int r = 0; r < k; r++) {
      const size_t len = pieceRange(*p, chunkBytes, m, r, k).len;
      const int q = receiverRep(*p, r, k, Rd);
      out->offsets[p->dstOrdinal * (size_t)k + (size_t)r] = out->sizes[(size_t)q];
      out->sizes[(size_t)q] += len;
    }
  }
  size_t off = 0;
  for (int q = 0; q < Rd; q++) {
    out->base[(size_t)q] = off;
    off += alignUp(out->sizes[(size_t)q], kContribAlign);
  }
  out->total = off;
}

/* ===== host-gated work ======================================================
 * Enqueuing a call's rounds straight on the lane streams, behind GPU waits for
 * the network, fills their command queues; the next "asynchronous" CUDA call
 * then blocks the application thread until the network delivers, and if a GPU
 * dies it never returns to easlViewComplete to recover. So the application
 * thread only sets rounds up and hands each round's GPU work to this issuer, a
 * host thread that submits it once the round's gate is open:
 *   - sources: round m once round m - S of the lane was sent (its pack slot is
 *     free), so nothing a pack stream holds waits for the network;
 *   - destinations: round m once round m - (S + 1) of the lane is unpacked.
 *     The round's own waits (its data, the broadcast) stay on the GPU so a
 *     round still starts the moment its data lands, but at most S + 1 rounds
 *     per lane are queued, so no command queue ever fills and neither this
 *     thread nor the application thread blocks in CUDA.
 * The end of a call on a lane is a host check as well (a host SagViewTail).
 * (On a source, an earlier version kept that one wait on a per-lane tail
 * stream; with more streams than CUDA_DEVICE_MAX_CONNECTIONS hardware queues
 * it could share a queue with another lane's pack stream, and on EP8 -> TP8
 * the packs queued behind it deadlocked the transfer.) A stuck lane just stops
 * getting work; recovery cancels the issuer's nonblocking NCCL wait, then
 * revokes the comms to interrupt NCCL's worker (including connection setup). */
class HostIssuer {
 public:
  struct Job {
    int lane = -1;
    uint32_t gateToken = 0;
    bool gateOnUnpack = false; /* destinations: the lane's unpack flag; sources: its xfer flag */
    std::function<ncclResult_t()> run;
  };

  HostIssuer(int dev, SagLaneTransport* tp) : dev_(dev), tp_(tp) { thread_ = std::thread([this] { loop(); }); }
  ~HostIssuer() {
    {
      std::lock_guard<std::mutex> lk(mu_);
      stop_ = true;
    }
    cv_.notify_all();
    thread_.join();
  }
  void push(Job&& j) {
    {
      std::lock_guard<std::mutex> lk(mu_);
      incoming_.push_back(std::move(j));
      pending_.fetch_add(1, std::memory_order_acq_rel);
    }
    cv_.notify_all();
  }
  /* Abort: forget every job not yet issued (the one being issued finishes). */
  void dropAll() {
    std::lock_guard<std::mutex> lk(mu_);
    incoming_.clear();
    drop_.store(true, std::memory_order_release);
  }
  /* BEGIN domain-local recovery: forget the jobs of the lanes in `mask` (bit =
   * lane) and interrupt one of them that waits in NCCL; the other lanes keep
   * issuing. lanesDropped: done, and no job of those lanes is being issued. */
  void dropLanes(uint64_t mask) {
    std::lock_guard<std::mutex> lk(mu_);
    const size_t before = incoming_.size();
    incoming_.erase(std::remove_if(incoming_.begin(), incoming_.end(),
                                   [&](const Job& j) { return mask >> j.lane & 1; }),
                    incoming_.end());
    pending_.fetch_sub((int)(before - incoming_.size()), std::memory_order_acq_rel);
    dropMask_.fetch_or(mask, std::memory_order_acq_rel);
  }
  bool lanesDropped(uint64_t mask) const {
    const int cur = issuing_.load(std::memory_order_acquire);
    return (dropMask_.load(std::memory_order_acquire) & mask) == 0 && (cur < 0 || !(mask >> cur & 1));
  }
  /* END domain-local recovery */
  /* Nothing queued and nothing being issued. */
  bool idle() const { return pending_.load(std::memory_order_acquire) == 0; }
  bool failed() const { return failed_.load(std::memory_order_acquire); }
  void resetFailure() { failed_.store(false, std::memory_order_release); }
  /* Nonblocking NCCL leaves its worker running; recovery revokes it after
   * this thread leaves NCCL, avoiding concurrent access to groupJob. */
  ncclResult_t waitComm(ncclComm_t comm, int lane) const {
    ncclResult_t state = ncclInProgress;
    while (state == ncclInProgress) {
      if (dropped(lane)) return ncclRemoteError;
      const ncclResult_t rc = ncclCommGetAsyncError(comm, &state);
      if (rc != ncclSuccess) return rc;
      if (state == ncclInProgress) std::this_thread::yield();
    }
    return state;
  }

 private:
  void loop() {
    (void)cudaSetDevice(dev_);
    std::map<int, std::deque<Job>> lanes;
    for (;;) {
      {
        std::unique_lock<std::mutex> lk(mu_);
        if (incoming_.empty() && pending_.load(std::memory_order_acquire) == 0 && !stop_ &&
            !drop_.load(std::memory_order_acquire)) {
          cv_.wait_for(lk, std::chrono::milliseconds(5));
        }
        if (stop_) return;
        if (drop_.load(std::memory_order_acquire)) {
          lanes.clear();
          drop_.store(false, std::memory_order_release);
          pending_.store((int)incoming_.size(), std::memory_order_release);
        }
        if (const uint64_t mask = dropMask_.load(std::memory_order_acquire)) { /* domain-local recovery */
          for (auto& [lane, q] : lanes) {
            if (!(mask >> lane & 1)) continue;
            pending_.fetch_sub((int)q.size(), std::memory_order_acq_rel);
            q.clear();
          }
          dropMask_.fetch_and(~mask, std::memory_order_acq_rel);
        }
        for (Job& j : incoming_) lanes[j.lane].push_back(std::move(j));
        incoming_.clear();
      }
      /* Each lane in order; a lane whose gate is closed does not hold up the
       * others. A drop request stops issuing at once. */
      for (auto& [lane, q] : lanes) {
        while (!q.empty() && !dropped(lane) && gateOpen(q.front())) {
          issuing_.store(lane, std::memory_order_release);
          issue(q.front());
          issuing_.store(-1, std::memory_order_release);
          q.pop_front();
          pending_.fetch_sub(1, std::memory_order_acq_rel);
        }
      }
      std::this_thread::yield();
    }
  }
  bool dropped(int lane) const {
    return drop_.load(std::memory_order_acquire) || (dropMask_.load(std::memory_order_acquire) >> lane & 1);
  }
  bool gateOpen(const Job& j) const {
    return j.gateOnUnpack ? tp_->roundUnpacked(j.lane, j.gateToken) : tp_->roundCompleted(j.lane, j.gateToken);
  }
  void issue(const Job& j) {
    if (failed()) return;
    const ncclResult_t rc = j.run();
    if (rc != ncclSuccess) {
      if (!dropped(j.lane)) {
        RESHARD_WARN(-1, "view: host-gated work of lane %d failed (%s)", j.lane, ncclGetErrorString(rc));
        failed_.store(true, std::memory_order_release);
      }
    }
  }

  int dev_;
  SagLaneTransport* tp_;
  std::thread thread_;
  std::mutex mu_;
  std::condition_variable cv_;
  std::vector<Job> incoming_;
  bool stop_ = false;
  std::atomic<bool> drop_{false};
  std::atomic<uint64_t> dropMask_{0}; /* domain-local recovery: lanes being dropped */
  std::atomic<int> issuing_{-1};      /* lane of the job being issued, -1 = none */
  std::atomic<int> pending_{0};
  std::atomic<bool> failed_{false};
};

/* The token a lane's round must wait for before reusing a slot that round
 * `back` rounds earlier used: that round's token, tok - back. But a call can
 * start at round `first` > 0 (a replay after a recovery), and the tokens of
 * its skipped rounds 0..first-1 never appear on the lane, so for the call's
 * first `back` rounds the wait is capped at the lane's base -- the last token
 * before this call, i.e. "everything earlier on the lane is done". */
uint32_t reuseToken(SagLaneTransport* tp, int lane, size_t first, size_t m, uint32_t back) {
  const uint32_t tok = tp->roundToken(lane, m);
  if (m - first >= back) return tok - back;
  const uint32_t base = tp->roundToken(lane, 0) - 1u;
  return (int32_t)(base - (tok - back)) >= 0 ? tok - back : base; /* wrap-safe min */
}

}  // namespace

struct SagViewExec {
  int dev = -1;
  size_t roundBytes = kDefaultRoundBytes; /* gather slot; set at bind unless overridden */
  size_t packSlotBytes = kDefaultRoundBytes; /* a lane's pack slot */
  bool roundFromEnv = false;               /* NCCL_RESHARD_VIEW_ROUND_BYTES given */
  std::unique_ptr<HostIssuer> issuer;      /* issues every round's GPU work */
  int numSlots = 1;
  std::unique_ptr<SagLaneTransport> tp;
  std::map<int, LaneRes> lanes;
  cudaStream_t control = nullptr;
  cudaEvent_t start = nullptr;
  int dstLane[kSagGatherAxes] = {-1, -1, -1};
  /* view fences: a device 1 to all-reduce, device sums and their pinned host copies */
  uint8_t* fenceOne = nullptr;
  uint8_t* fenceDev = nullptr;
  uint8_t* fenceHost = nullptr;
  uint32_t fenceNext = 0;
};

namespace {

void destroyLane(LaneRes* l) {
  cudaStream_t* streams[] = {&l->pack, &l->xfer, &l->gather, &l->unpack};
  for (cudaStream_t* s : streams) {
    if (*s != nullptr) NCCL_M2N_CUDACHECK_WARN(cudaStreamDestroy(*s));
    *s = nullptr;
  }
  cudaEvent_t* sets[] = {l->xferDone, l->gatherDone, l->unpackDone, l->ownUnpackDone};
  for (cudaEvent_t* set : sets) {
    for (int b = 0; b < kPipeSagMaxSlots; b++) {
      if (set[b] != nullptr) NCCL_M2N_CUDACHECK_WARN(cudaEventDestroy(set[b]));
      set[b] = nullptr;
    }
  }
}

ncclResult_t getLane(SagViewExec* ex, int lane, bool isDst, LaneRes** out) {
  auto it = ex->lanes.find(lane);
  if (it != ex->lanes.end()) {
    *out = &it->second;
    return ncclSuccess;
  }
  LaneRes l;
  l.isDst = isDst;
  cudaError_t e = cudaSuccess;
  if (!isDst) {
    e = cudaStreamCreateWithFlags(&l.pack, cudaStreamNonBlocking);
  } else {
    cudaStream_t* streams[] = {&l.xfer, &l.gather, &l.unpack};
    for (cudaStream_t* s : streams) {
      if (e == cudaSuccess) e = cudaStreamCreateWithFlags(s, cudaStreamNonBlocking);
    }
    cudaEvent_t* sets[] = {l.xferDone, l.gatherDone, l.unpackDone, l.ownUnpackDone};
    for (cudaEvent_t* set : sets) {
      for (int b = 0; b < ex->numSlots && e == cudaSuccess; b++) {
        e = cudaEventCreateWithFlags(&set[b], cudaEventDisableTiming);
      }
    }
  }
  if (e != cudaSuccess) {
    destroyLane(&l);
    NCCL_M2N_FAIL(ncclUnhandledCudaError, -1, "view: lane stream/event creation failed: %s", cudaGetErrorString(e));
  }
  m2nNvtxNameStream(isDst ? l.unpack : l.pack, "m2n view lane %d", lane);
  *out = &(ex->lanes[lane] = l);
  return ncclSuccess;
}

}  // namespace

ncclResult_t sagViewExecCreate(SagViewExec** out) {
  *out = nullptr;
  std::unique_ptr<SagViewExec> ex(new (std::nothrow) SagViewExec());
  NCCL_M2N_CHECK_ARG(ex != nullptr, -1, "view: allocation failed");
  NCCL_M2N_CUDACHECK(cudaGetDevice(&ex->dev));
  // NOLINTNEXTLINE(concurrency-mt-unsafe): getenv, as in applyReshardEnv.
  if (const char* v = getenv("NCCL_RESHARD_VIEW_ROUND_BYTES")) {
    const long long b = atoll(v);
    NCCL_M2N_CHECK_ARG(b >= (long long)kMinRoundBytes, -1, "view: NCCL_RESHARD_VIEW_ROUND_BYTES=%s is below %zu", v,
                       kMinRoundBytes);
    ex->roundBytes = (size_t)b / kChunkAlign * kChunkAlign;
    ex->roundFromEnv = true;
  }
  ex->numSlots = std::max(1, std::min(reshardGetPipeSagSlots(), kPipeSagMaxSlots));
  NCCL_M2N_CUDACHECK(cudaStreamCreateWithFlags(&ex->control, cudaStreamNonBlocking));
  NCCL_M2N_CUDACHECK(cudaEventCreateWithFlags(&ex->start, cudaEventDisableTiming));
  /* view fences: allocated here, not per fence -- cudaFree would synchronize the device. */
  NCCL_M2N_CUDACHECK(cudaMalloc(&ex->fenceOne, 1 + kFenceSlots));
  ex->fenceDev = ex->fenceOne + 1;
  NCCL_M2N_CUDACHECK(cudaMemset(ex->fenceOne, 1, 1));
  NCCL_M2N_CUDACHECK(cudaHostAlloc(&ex->fenceHost, kFenceSlots, cudaHostAllocDefault));
  ncclResult_t rc = createSagNixlLaneTransport(ex->dev, gViewExecIds++, &ex->tp);
  if (rc != ncclSuccess) {
    sagViewExecDestroy(ex.release());
    return rc;
  }
  ex->issuer.reset(new HostIssuer(ex->dev, ex->tp.get()));
  *out = ex.release();
  return ncclSuccess;
}

void sagViewExecDestroy(SagViewExec* ex) {
  if (ex == nullptr) return;
  int savedDev = -1;
  const bool haveSavedDev = cudaGetDevice(&savedDev) == cudaSuccess;
  if (ex->dev >= 0) NCCL_M2N_CUDACHECK_WARN(cudaSetDevice(ex->dev));
  ex->issuer.reset(); /* stop issuing before the streams go */
  for (auto& [id, l] : ex->lanes) {
    cudaStream_t streams[] = {l.pack, l.xfer, l.gather, l.unpack};
    for (cudaStream_t s : streams) {
      if (s != nullptr) NCCL_M2N_CUDACHECK_WARN(cudaStreamSynchronize(s));
    }
  }
  ex->tp.reset(); /* stops the thread, deregisters and frees staging */
  for (auto& [id, l] : ex->lanes) destroyLane(&l);
  ex->lanes.clear();
  if (ex->start != nullptr) NCCL_M2N_CUDACHECK_WARN(cudaEventDestroy(ex->start));
  if (ex->fenceOne != nullptr) NCCL_M2N_CUDACHECK_WARN(cudaFree(ex->fenceOne));
  if (ex->fenceHost != nullptr) NCCL_M2N_CUDACHECK_WARN(cudaFreeHost(ex->fenceHost));
  if (ex->control != nullptr) NCCL_M2N_CUDACHECK_WARN(cudaStreamDestroy(ex->control));
  delete ex;
  if (haveSavedDev && savedDev >= 0) NCCL_M2N_CUDACHECK_WARN(cudaSetDevice(savedDev));
}

ncclResult_t sagViewExecBind(SagViewExec* ex, int worldRank, int worldSize, int numSources, bool isDst,
                             const std::string& worldSig, SagExchangeFn exchange, int64_t deadlineMs) {
  /* The largest piece any pair can be cut to (see the chunk rule in
   * sagViewRunCall: it never exceeds the budget, nor the cap). */
  size_t piece = reshardGetPipeBcastChunkBytes();
  if (const size_t cap = ex->tp->maxSenderRoundBytes()) piece = std::min(piece, cap);
  piece = std::max(kChunkAlign, piece);
  if (!ex->roundFromEnv) ex->roundBytes = alignUp((size_t)std::max(1, numSources) * piece + kGatherSlack, kChunkAlign);
  ex->packSlotBytes = alignUp(std::min(piece, ex->roundBytes - kGatherSlack) + kGatherSlack, kChunkAlign);
  const size_t gatherBytes = isDst ? (size_t)ex->numSlots * ex->roundBytes : 0;
  return ex->tp->bind(worldRank, worldSize, gatherBytes, worldSig, std::move(exchange), deadlineMs);
}

cudaEvent_t sagViewStartEvent(SagViewExec* ex) {
  return ex->start;
}

ncclResult_t sagViewStartNow(SagViewExec* ex) {
  NCCL_M2N_CUDACHECK(cudaEventRecord(ex->start, ex->control));
  return ncclSuccess;
}

ncclResult_t sagViewDstLane(SagViewExec* ex, int axis, int* lane) {
  if (ex->dstLane[axis] < 0) NCCL_M2N_CHECK(ex->tp->lane("dst/a" + std::to_string(axis), &ex->dstLane[axis]));
  *lane = ex->dstLane[axis];
  return ncclSuccess;
}

ncclResult_t sagViewRunCall(SagViewExec* ex, const SagViewCall& c, std::vector<SagViewTail>* tails) {
  SagLaneTransport* tp = ex->tp.get();
  struct FinishSubmission {
    SagLaneTransport* tp;
    uint64_t callSeq;
    ~FinishSubmission() { tp->finishSubmission(callSeq); }
  } finishSubmission{tp, c.callSeq};
  const int worldRank = c.worldRank;
  const easlDistTensor_t* src = c.src;
  const easlDistTensor_t* dst = c.dst;
  const std::vector<std::vector<int>>& dstRanks = *c.dstRanks; /* per delivery */
  const std::vector<int64_t>& shardStart = *c.shardStart;      /* per delivery */
  const std::vector<int>& deliveryShard = *c.deliveryShard;
  const int ndims = src->ndims;
  const size_t elementSize = getNcclDtSize(src->dtype);
  const int S = ex->numSlots;
  tails->clear();

  ReshardMeshInterval srcInterval{};
  NCCL_M2N_CHECK(computeReshardMeshInterval(src->mesh, worldRank, &srcInterval));
  const bool isSrc = worldRank >= srcInterval.startRank && worldRank < srcInterval.endRank;
  const bool isDst = c.myDelivery >= 0;
  ncclReshardMeshGroupInfo srcInfo{};
  ncclReshardMeshGroupInfo dstInfo{};
  ncclReshardMeshGroupInfo mySrc{};
  computeMeshGroupInfo(src, src->mesh->startRank, &srcInfo);
  computeMeshGroupInfo(dst, dst->mesh->startRank, &dstInfo);
  if (isSrc) computeMeshGroupInfo(src, worldRank, &mySrc);
  const int Rs = std::max(1, srcInfo.repCount);
  const int dstShardCount = dstInfo.shardCount;
  const int numDeliveries = (int)dstRanks.size();
  /* Gather class: a replicated tensor is canonicalized to one 1-way shard (fixFullyReplicated). */
  const int axis = dstInfo.shardCount > 1 ? dstInfo.shardMeshDim : kSagReplicatedClass;
  NCCL_M2N_CHECK_ARG((int)deliveryShard.size() == numDeliveries && (int)shardStart.size() == numDeliveries &&
                         (int)c.setKeys->size() == numDeliveries && axis < kSagGatherAxes &&
                         c.myDelivery < numDeliveries,
                     worldRank, "view: inconsistent routing (%d deliveries, %d shards)", numDeliveries, dstShardCount);
  /* Replicas of delivery v, and pieces per chunk of its pairs. */
  auto RdOf = [&](int v) { return (int)dstRanks[(size_t)v].size(); };
  auto kOf = [&](int v) { return std::min(Rs, RdOf(v)); };
  std::vector<std::vector<int>> deliveriesOf((size_t)dstShardCount); /* shard -> its deliveries */
  for (int v = 0; v < numDeliveries; v++) {
    const int d = deliveryShard[(size_t)v];
    NCCL_M2N_CHECK_ARG(d >= 0 && d < dstShardCount, worldRank, "view: delivery %d names shard %d of %d", v, d,
                       dstShardCount);
    NCCL_M2N_CHECK_ARG(RdOf(v) > 0 && (size_t)RdOf(v) * kContribAlign <= kGatherSlack, worldRank,
                       "view: delivery %d of shard %d has %d replicas (supported: 1 to %zu)", v, d, RdOf(v),
                       kGatherSlack / kContribAlign);
    deliveriesOf[(size_t)d].push_back(v);
  }

  /* Byte-granular local dims, global-shape agreement, strides. */
  size_t srcDims[EASL_RESHARD_MAX_TENSOR_DIMS] = {0};
  size_t dstDims[EASL_RESHARD_MAX_TENSOR_DIMS] = {0};
  size_t srcStrides[EASL_RESHARD_MAX_TENSOR_DIMS] = {0};
  size_t dstStrides[EASL_RESHARD_MAX_TENSOR_DIMS] = {0};
  for (int d = 0; d < ndims; d++) {
    srcDims[d] = src->localShape[d];
    dstDims[d] = dst->localShape[d];
  }
  NCCL_M2N_CHECK_ARG(m2nCheckedMulSize(srcDims[ndims - 1], elementSize, &srcDims[ndims - 1]) &&
                         m2nCheckedMulSize(dstDims[ndims - 1], elementSize, &dstDims[ndims - 1]),
                     worldRank, "view: last dimension byte size overflow");
  for (int d = 0; d < ndims; d++) {
    size_t srcGlobal = 0;
    size_t dstGlobal = 0;
    NCCL_M2N_CHECK_ARG(
        m2nCheckedMulSize(srcDims[d], d == srcInfo.shardTensorDim ? (size_t)srcInfo.shardCount : 1, &srcGlobal) &&
            m2nCheckedMulSize(dstDims[d], d == dstInfo.shardTensorDim ? (size_t)dstShardCount : 1, &dstGlobal),
        worldRank, "view: global dim %d overflow", d);
    NCCL_M2N_CHECK_ARG(srcGlobal == dstGlobal, worldRank,
                       "view: src and dst local shapes disagree on global dim %d (%zu vs %zu bytes)", d, srcGlobal,
                       dstGlobal);
  }
  NCCL_M2N_CHECK(computeStridesChecked(srcDims, ndims, srcStrides));
  NCCL_M2N_CHECK(computeStridesChecked(dstDims, ndims, dstStrides));

  SagShardPlanKey planKey{};
  planKey.ndims = ndims;
  for (int d = 0; d < ndims; d++) {
    planKey.srcDims[d] = srcDims[d];
    planKey.dstDims[d] = dstDims[d];
  }
  planKey.srcShardDim = srcInfo.shardTensorDim;
  planKey.dstShardDim = dstInfo.shardTensorDim;
  planKey.srcShardCount = srcInfo.shardCount;
  planKey.dstShardCount = dstShardCount;
  const SagShardPlan* shardPlan = nullptr;
  NCCL_M2N_CHECK(getOrBuildShardPlan(planKey, srcStrides, dstStrides, worldRank, &shardPlan));
  std::vector<SagPair> pairs = shardPlan->pairs;

  /* Chunk: the easlReshard rule, from the sender's fan-out -- shrink a pair
   * only when the sender's round would exceed the budget, then apply the
   * transport's per-sender-round cap. The gather slot was sized at bind to
   * hold any such round; the last clamp only bites when
   * NCCL_RESHARD_VIEW_ROUND_BYTES has shrunk it below that. */
  const size_t fanOut = std::max<size_t>(1, shardPlan->maxPairsPerSrc);
  const size_t budget = reshardGetPipeBcastChunkBytes();
  size_t chunkBytes = shardPlan->maxPairBytes;
  if (chunkBytes > 0 && fanOut > budget / chunkBytes) chunkBytes = budget / fanOut;
  if (const size_t cap = tp->maxSenderRoundBytes()) chunkBytes = std::min(chunkBytes, std::max(kChunkAlign, cap / fanOut));
  chunkBytes = std::min(chunkBytes, (ex->roundBytes - kGatherSlack) / shardPlan->maxPairsPerShard);
  chunkBytes = std::max(kChunkAlign, chunkBytes / kChunkAlign * kChunkAlign);
  for (SagPair& p : pairs) p.chunks = (p.bytes + chunkBytes - 1) / chunkBytes;
  std::vector<ShardLayout> layouts((size_t)dstShardCount);
  for (const SagPair& p : pairs) {
    ShardLayout& L = layouts[(size_t)p.dstShard];
    L.pairs.push_back(&p);
    L.rounds = std::max(L.rounds, p.chunks);
  }
  const cudaEvent_t start = ex->start;

  /* ---- Source: one lane per delivery (destination replica set) this
   * source feeds; a shard with several deliveries is sent to each. ---- */
  if (isSrc) {
    char* srcBuffer = static_cast<char*>(src->dataPtr);
    /* The issuer runs after this returns, so its pieces point into a copy of
     * the pair list that the jobs keep alive. */
    NCCL_M2N_CHECK_ARG(!ex->issuer->failed(), worldRank, "view: earlier host-gated work failed");
    const auto held = std::make_shared<const std::vector<SagPair>>(pairs);
    for (const SagPair& p : *held) {
      if (p.srcShard != mySrc.shardIdx) continue;
      const int d = p.dstShard;
      for (const int v : deliveriesOf[(size_t)d]) {
      const int64_t first = shardStart[(size_t)v];
      if (first < 0 || (size_t)first >= p.chunks) continue;
      const int k = kOf(v);
      const int Rd = RdOf(v);
      int lane = -1;
      NCCL_M2N_CHECK(tp->lane("src/" + (*c.setKeys)[(size_t)v], &lane));
      LaneRes* lr = nullptr;
      NCCL_M2N_CHECK(getLane(ex, lane, false, &lr));
      char* pack = nullptr;
      NCCL_M2N_CHECK(tp->packRegion(lane, (size_t)S * ex->packSlotBytes, &pack));
      cudaStream_t ps = lr->pack;
      NCCL_M2N_CUDACHECK(cudaStreamWaitEvent(ps, start, 0));

      LaneCallInfo info;
      info.lane = lane;
      info.callSeq = c.callSeq;
      info.rounds = p.chunks;
      info.firstRound = (size_t)first;
      info.numSlots = S;
      NCCL_M2N_CHECK(tp->beginCall(info));
      /* Pack slots run on across the lane's calls: round m packs into slot
       * (token - 1) % S and may do so once the lane's round S tokens earlier
       * -- this call's or the previous one's -- has been sent. Nothing waits
       * for the previous call as a whole, so a call's first rounds pack while
       * its predecessor's last ones are still on the wire. (Wrap-safe: before
       * the lane's first S rounds the token is already reached.) */
      DstRound dr;
      for (size_t m = (size_t)first; m < p.chunks; m++) {
        const uint32_t tok = tp->roundToken(lane, m);
        const uint32_t reuseTok = reuseToken(tp, lane, (size_t)first, m, (uint32_t)S);
        const int b = (int)((tok - 1u) % (uint32_t)S);
        struct PackPiece {
          const SagPair* pair;
          size_t start;
          size_t len;
          char* buf;
        };
        std::vector<PackPiece> packPieces;
        computeDstRound(layouts[(size_t)d], chunkBytes, m, k, Rd, &dr);
        std::vector<LaneSend> sends;
        size_t cursor = 0;
        for (int r = 0; r < k; r++) {
          const PieceRange pr = pieceRange(p, chunkBytes, m, r, k);
          if (pr.len == 0 || senderRep(p, r, m, k, Rs) != mySrc.repIdx) continue;
          const int q = receiverRep(p, r, k, Rd);
          char* buf = pack + (size_t)b * ex->packSlotBytes + cursor;
          cursor += alignUp(pr.len, kPackAlign);
          NCCL_M2N_CHECK_ARG(cursor <= ex->packSlotBytes, worldRank, "view: pack slot overflow");
          packPieces.push_back({&p, pr.start, pr.len, buf});
          const int peer = dstRanks[(size_t)v][(size_t)q];
          /* The receiver picks the slot (its credits say which), so only the
           * offset inside the slot is known here. */
          sends.push_back({peer, buf, pr.len, tp->peerGatherBase(peer, axis), (uint64_t)ex->roundBytes,
                           (uint64_t)(dr.base[(size_t)q] + dr.offsets[p.dstOrdinal * (size_t)k + (size_t)r])});
        }
        HostIssuer::Job job;
        job.lane = lane;
        job.gateToken = reuseTok;
        job.run = [tp, lane, tok, ps, srcBuffer, held, packPieces]() -> ncclResult_t {
          for (const PackPiece& pc : packPieces) {
            NCCL_M2N_CHECK(reshardCopyStreamRange(srcBuffer + pc.pair->plan.srcBaseOffset,
                                                  pc.pair->plan.outerSrcStrides, pc.buf, pc.pair->plan, pc.start,
                                                  pc.len, /*toBuf=*/true, ps));
          }
          return tp->markPacked(lane, tok, ps);
        };
        ex->issuer->push(std::move(job));
        NCCL_M2N_CHECK(tp->postRound(lane, m, std::move(sends), 0));
      }
      /* The end of the call on a source lane is a host check: a stream wait
       * for the last round would hold the next call's packs behind it, and
       * could share a hardware queue (CUDA_DEVICE_MAX_CONNECTIONS) with another
       * lane's pack stream and deadlock (EP8 -> TP8). The token is read before
       * endCall moves the lane's token base. */
      SagViewTail t{lane};
      t.token = tp->roundToken(lane, p.chunks - 1);
      NCCL_M2N_CHECK(tp->endCall(lane));
      tails->push_back(t);
      } /* deliveries of shard d */
    }
    return ncclSuccess;
  }

  /* ---- Destination: this delivery's lane for the tensor's axis. ---- */
  if (!isDst) return ncclSuccess;
  const int v = c.myDelivery;
  const int d = deliveryShard[(size_t)v];
  const ShardLayout& L = layouts[(size_t)d];
  const int64_t first = shardStart[(size_t)v];
  if (first < 0 || (size_t)first >= L.rounds) return ncclSuccess;
  const int k = kOf(v);
  const int Rd = RdOf(v);
  const int me = c.myDstRep;
  NCCL_M2N_CHECK_ARG(me >= 0 && me < Rd && dstRanks[(size_t)v][(size_t)me] == worldRank, worldRank,
                     "view: rank %d is not replica %d of delivery %d (shard %d)", worldRank, me, v, d);
  NCCL_M2N_CHECK_ARG(Rd == 1 || c.replicaComm != nullptr, worldRank, "view: no replica comm for shard %d", d);
  int lane = -1;
  NCCL_M2N_CHECK(sagViewDstLane(ex, axis, &lane));
  LaneRes* lr = nullptr;
  NCCL_M2N_CHECK(getLane(ex, lane, true, &lr));
  char* region = tp->gatherRegion(axis);
  NCCL_M2N_CHECK_ARG(region != nullptr, worldRank, "view: no gather staging bound");
  char* dstBuffer = static_cast<char*>(dst->dataPtr);
  cudaStream_t xs = lr->xfer;
  cudaStream_t gs = lr->gather;
  cudaStream_t us = lr->unpack;
  NCCL_M2N_CUDACHECK(cudaStreamWaitEvent(xs, start, 0));
  NCCL_M2N_CUDACHECK(cudaStreamWaitEvent(gs, start, 0));
  NCCL_M2N_CUDACHECK(cudaStreamWaitEvent(us, start, 0));

  LaneCallInfo info;
  info.lane = lane;
  info.callSeq = c.callSeq;
  info.rounds = L.rounds;
  info.firstRound = (size_t)first;
  info.numSlots = S;
  info.isDst = true;
  for (const SagPair* p : L.pairs) {
    for (size_t m = (size_t)first; m < p->chunks; m++) {
      for (int r = 0; r < k; r++) {
        if (receiverRep(*p, r, k, Rd) != me || pieceRange(*p, chunkBytes, m, r, k).len == 0) continue;
        info.creditPeers.push_back(getMeshRank(src, &srcInfo, p->srcShard, senderRep(*p, r, m, k, Rs)));
      }
    }
  }
  std::sort(info.creditPeers.begin(), info.creditPeers.end());
  info.creditPeers.erase(std::unique(info.creditPeers.begin(), info.creditPeers.end()), info.creditPeers.end());
  NCCL_M2N_CHECK(tp->beginCall(info));

  /* The issuer runs this call's rounds after it returns, so its unpacks point
   * into a copy of the pair list that the jobs keep alive. */
  NCCL_M2N_CHECK_ARG(!ex->issuer->failed(), worldRank, "view: earlier host-gated work failed");
  const auto heldDst = std::make_shared<const std::vector<SagPair>>(pairs);
  DstRound dr;
  DstRound drNext; /* round m + S, to decide whether slot b's landing part frees early */
  struct Unpack {
    const SagPair* pair;
    PieceRange range;
    size_t slotOffset;
    bool own; /* landed in this replica's part (written by the NIC) */
  };
  for (size_t m = (size_t)first; m < L.rounds; m++) {
    M2nNvtxRangeF roundRange(kM2nNvtxSync, "view round %zu/%zu", m, L.rounds);
    const int b = (int)tp->slotOf(lane, m); /* runs on across the lane's calls */
    char* slot = region + (size_t)b * ex->roundBytes;
    computeDstRound(L, chunkBytes, m, k, Rd, &dr);
    NCCL_M2N_CHECK_ARG(dr.total <= ex->roundBytes, worldRank, "view: gather slot overflow (%zu > %zu)", dr.total,
                       ex->roundBytes);
    std::vector<int> senders;
    std::vector<Unpack> unpacks;
    for (const SagPair* p : L.pairs) {
      for (int r = 0; r < k; r++) {
        const PieceRange pr = pieceRange(*p, chunkBytes, m, r, k);
        if (pr.len == 0) continue;
        const int q = receiverRep(*p, r, k, Rd);
        if (q == me) senders.push_back(getMeshRank(src, &srcInfo, p->srcShard, senderRep(*p, r, m, k, Rs)));
        unpacks.push_back({p, pr, dr.base[(size_t)q] + dr.offsets[p->dstOrdinal * (size_t)k + (size_t)r], q == me});
      }
    }
    std::sort(senders.begin(), senders.end());
    const int expected = (int)(std::unique(senders.begin(), senders.end()) - senders.begin());

    /* Hand the round to the transport, and its GPU work to the issuer (see
     * HostIssuer). The senders may write this replica's part of slot b again
     * as soon as nothing reads it: its own unpack and the broadcast of it. The
     * other replicas' parts are only written by A(m + S), which waits for the
     * whole U(m), so the credit (kFree) need not wait for that -- but only if
     * round m + S's part lies inside round m's: parts are packed back to back
     * by size, so when sizes change (a shorter last chunk, unequal pairs) round
     * m + S's part can cover bytes of other replicas that U(m) has yet to
     * read. Then the credit waits for the whole U(m). (No round m + S in this
     * call: the next call's first rounds that reuse this slot are credited
     * only after the full unpack, kUnpack.) */
    NCCL_M2N_CHECK(tp->postRound(lane, m, {}, expected));
    bool earlyFree = true; /* only meaningful with replicas */
    if (Rd > 1 && m + (size_t)S < L.rounds) {
      computeDstRound(L, chunkBytes, m + (size_t)S, k, Rd, &drNext);
      const size_t a0 = dr.base[(size_t)me], a1 = a0 + dr.sizes[(size_t)me];
      const size_t b0 = drNext.base[(size_t)me], b1 = b0 + drNext.sizes[(size_t)me];
      earlyFree = drNext.sizes[(size_t)me] == 0 || (b0 >= a0 && b1 <= a1);
    }
    struct DstUnpack {
      const SagPair* pair; /* into heldDst */
      size_t start;
      size_t len;
      size_t slotOffset;
    };
    std::vector<DstUnpack> own, rest;
    for (const Unpack& u : unpacks) {
      const DstUnpack du{&(*heldDst)[(size_t)(u.pair - pairs.data())], u.range.start, u.range.len, u.slotOffset};
      (Rd == 1 || u.own ? own : rest).push_back(du);
    }
    std::vector<std::pair<size_t, size_t>> bcasts; /* per root replica: (offset in slot, bytes) */
    for (int q = 0; q < Rd; q++) bcasts.push_back({dr.base[(size_t)q], dr.sizes[(size_t)q]});
    const uint32_t tok = tp->roundToken(lane, m);
    const cudaEvent_t xferDone = lr->xferDone[b], gatherDone = lr->gatherDone[b];
    const cudaEvent_t unpackDone = lr->unpackDone[b], ownUnpackDone = lr->ownUnpackDone[b];
    const ncclComm_t comm = c.replicaComm;
    HostIssuer::Job job;
    job.lane = lane;
    job.gateToken = reuseToken(tp, lane, (size_t)first, m, (uint32_t)(S + 1)); /* at most S + 1 rounds queued */
    job.gateOnUnpack = true;
    job.run = [=]() -> ncclResult_t {
      auto unpackList = [&](const std::vector<DstUnpack>& list) -> ncclResult_t {
        ReshardCopyBatch batch;
        for (const DstUnpack& u : list) {
          NCCL_M2N_CHECK(reshardCopyStreamRangeBatched(dstBuffer + u.pair->plan.dstBaseOffset,
                                                       u.pair->plan.outerDstStrides, slot + u.slotOffset,
                                                       u.pair->plan, u.start, u.len, /*toBuf=*/false, us, &batch));
        }
        return reshardCopyBatchSubmit(&batch, us);
      };
      (void)heldDst; /* keeps the pairs the unpacks point into alive */
      /* X(m): the round's data, waited for on the GPU. */
      NCCL_M2N_CHECK(tp->waitToken(lane, tok, xs));
      NCCL_M2N_CUDACHECK(cudaEventRecord(xferDone, xs));
      NCCL_M2N_CUDACHECK(cudaStreamWaitEvent(us, xferDone, 0));
      NCCL_M2N_CHECK(unpackList(own));
      if (Rd == 1) {
        NCCL_M2N_CUDACHECK(cudaEventRecord(unpackDone, us));
        NCCL_M2N_CHECK(tp->markFree(lane, tok, us));
        return tp->markUnpacked(lane, tok, us);
      }
      NCCL_M2N_CUDACHECK(cudaEventRecord(ownUnpackDone, us));
      /* A(m), on the gather stream after the slot's last unpack. */
      NCCL_M2N_CUDACHECK(cudaStreamWaitEvent(gs, xferDone, 0));
      NCCL_M2N_CUDACHECK(cudaStreamWaitEvent(gs, unpackDone, 0));
      {
        ncclResult_t rc = ncclGroupStart();
        for (int q = 0; q < Rd && (rc == ncclSuccess || rc == ncclInProgress); q++) {
          if (bcasts[(size_t)q].second == 0) continue;
          char* buf = slot + bcasts[(size_t)q].first;
          rc = ncclBroadcast(buf, buf, bcasts[(size_t)q].second, ncclUint8, q, comm, gs);
        }
        const ncclResult_t endRc = ncclGroupEnd();
        if (rc == ncclSuccess || rc == ncclInProgress) rc = endRc;
        if (rc == ncclSuccess || rc == ncclInProgress) rc = ex->issuer->waitComm(comm, lane);
        NCCL_M2N_CHECK(rc);
      }
      NCCL_M2N_CUDACHECK(cudaEventRecord(gatherDone, gs));
      if (earlyFree) {
        NCCL_M2N_CUDACHECK(cudaStreamWaitEvent(gs, ownUnpackDone, 0));
        NCCL_M2N_CHECK(tp->markFree(lane, tok, gs));
      }
      /* U-rest(m). */
      NCCL_M2N_CUDACHECK(cudaStreamWaitEvent(us, gatherDone, 0));
      NCCL_M2N_CHECK(unpackList(rest));
      NCCL_M2N_CUDACHECK(cudaEventRecord(unpackDone, us));
      NCCL_M2N_CHECK(tp->markUnpacked(lane, tok, us));
      if (!earlyFree) {
        NCCL_M2N_CUDACHECK(cudaStreamWaitEvent(gs, unpackDone, 0));
        NCCL_M2N_CHECK(tp->markFree(lane, tok, gs));
      }
      return ncclSuccess;
    };
    ex->issuer->push(std::move(job));
  }
  /* The call's GPU work is still being issued, so its end is "the last round
   * unpacked", checked on the host. The token is read before endCall moves the
   * lane's token base. */
  SagViewTail t{lane};
  t.unpack = true;
  t.token = tp->roundToken(lane, L.rounds - 1);
  NCCL_M2N_CHECK(tp->endCall(lane));
  tails->push_back(t);
  return ncclSuccess;
}

uint64_t sagViewLaneProgress(const SagViewExec* ex, int lane) {
  return ex->tp->laneProgress(lane);
}

bool sagViewLaneError(const SagViewExec* ex, int lane) {
  return ex->tp->laneError(lane);
}

bool sagViewFailed(const SagViewExec* ex) {
  return ex->tp->failed() || ex->issuer->failed();
}

/* ===== BEGIN view fences ================================================ */
SagViewFence::~SagViewFence() {
  if (done != nullptr) NCCL_M2N_CUDACHECK_WARN(cudaEventDestroy(done));
}

ncclResult_t sagViewFence(SagViewExec* ex, int lane, ncclComm_t comm, int members,
                          const std::shared_ptr<SagViewFence>& f) {
  LaneRes* lr = nullptr;
  NCCL_M2N_CHECK(getLane(ex, lane, true, &lr));
  NCCL_M2N_CHECK_ARG(members > 0 && (uint32_t)members <= kFenceSlots, -1, "view: fence over %d members", members);
  if (ex->fenceNext + (uint32_t)members > kFenceSlots) ex->fenceNext = 0;
  const uint32_t slot = ex->fenceNext;
  ex->fenceNext += (uint32_t)members;
  f->lane = lane;
  f->members = members;
  f->got = ex->fenceHost + slot;
  for (int q = 0; q < members; q++) f->got[q] = 0;
  NCCL_M2N_CUDACHECK(cudaEventCreateWithFlags(&f->done, cudaEventDisableTiming));
  const uint8_t* one = ex->fenceOne;
  uint8_t* dev = ex->fenceDev + slot;
  const cudaStream_t gs = lr->gather;
  /* Issued once every round queued so far on the lane is unpacked here (the job's gate). */
  auto issue = [=]() -> ncclResult_t {
    /* A stale 1 from an earlier fence in these bytes must not stand in for a broadcast that never ran. */
    NCCL_M2N_CUDACHECK(cudaMemsetAsync(dev, 0, (size_t)members, gs));
    ncclResult_t rc = ncclGroupStart();
    for (int q = 0; q < members && (rc == ncclSuccess || rc == ncclInProgress); q++) {
      rc = ncclBroadcast(one, dev + q, 1, ncclUint8, q, comm, gs);
    }
    const ncclResult_t endRc = ncclGroupEnd();
    if (rc == ncclSuccess || rc == ncclInProgress) rc = endRc;
    if (rc == ncclSuccess || rc == ncclInProgress) rc = ex->issuer->waitComm(comm, lane);
    NCCL_M2N_CHECK(rc);
    NCCL_M2N_CUDACHECK(cudaMemcpyAsync((void*)f->got, dev, (size_t)members, cudaMemcpyDeviceToHost, gs));
    NCCL_M2N_CUDACHECK(cudaEventRecord(f->done, gs));
    f->issued.store(true, std::memory_order_release);
    return ncclSuccess;
  };
  HostIssuer::Job job;
  job.lane = lane;
  job.gateToken = ex->tp->roundToken(lane, 0) - 1u; /* the lane's last round so far, unpacked here */
  job.gateOnUnpack = true;
  job.run = issue;
  ex->issuer->push(std::move(job));
  return ncclSuccess;
}

ncclResult_t sagViewFenceState(const SagViewFence& f, bool* done, bool* holds) {
  *done = *holds = false;
  if (!f.issued.load(std::memory_order_acquire)) return ncclSuccess;
  const cudaError_t st = cudaEventQuery(f.done);
  if (st == cudaErrorNotReady) return ncclSuccess;
  NCCL_M2N_CUDACHECK(st);
  *done = true;
  *holds = true;
  for (int q = 0; q < f.members; q++) *holds = *holds && f.got[q] == 1;
  return ncclSuccess;
}
ncclResult_t sagViewFenceAck(SagViewExec* ex, uint64_t key, std::vector<int> peers) {
  std::vector<std::pair<int, uint32_t>> lanes;
  for (int lane : ex->dstLane) {
    if (lane >= 0) lanes.emplace_back(lane, ex->tp->roundToken(lane, 0) - 1u); /* its last round so far */
  }
  return ex->tp->postAck(key, std::move(lanes), std::move(peers));
}

bool sagViewFenceAcked(SagViewExec* ex, uint64_t key, int expected) { return ex->tp->takeAcks(key, expected); }
/* ===== END view fences ================================================== */

bool sagViewTailDone(const SagViewExec* ex, int lane, uint32_t token, bool unpack) {
  return unpack ? ex->tp->roundUnpacked(lane, token) : ex->tp->roundCompleted(lane, token);
}

int64_t sagViewCompletedRounds(const SagViewExec* ex, uint64_t callSeq) {
  return ex->tp->completedRounds(callSeq);
}

ncclResult_t sagViewAbort(SagViewExec* ex) {
  ex->issuer->dropAll();
  return ex->tp->abortAll();
}

ncclResult_t sagViewStopIssuing(SagViewExec* ex, int64_t deadlineMs) {
  ex->issuer->dropAll();
  /* Nonblocking replica comms let waitComm observe dropAll without waiting
   * for NCCL's worker. The caller then revokes that worker's communicator. */
  while (!ex->issuer->idle()) {
    const int64_t now = std::chrono::duration_cast<std::chrono::milliseconds>(
                            std::chrono::steady_clock::now().time_since_epoch())
                            .count();
    NCCL_M2N_CHECK_ARG(now < deadlineMs, -1, "view: host-gated work did not stop for the recovery");
    M2nApiUnlock apiUnlock;
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
  return ncclSuccess;
}

ncclResult_t sagViewWaitIdle(SagViewExec* ex, int64_t deadlineMs) {
  /* What the issuer still holds would land after the streams look idle. */
  while (!ex->issuer->idle()) {
    const int64_t now = std::chrono::duration_cast<std::chrono::milliseconds>(
                            std::chrono::steady_clock::now().time_since_epoch())
                            .count();
    NCCL_M2N_CHECK_ARG(now < deadlineMs, -1, "view: host-gated packs did not drain after the abort");
    M2nApiUnlock apiUnlock;
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
  std::vector<cudaStream_t> streams{ex->control};
  for (const auto& [id, l] : ex->lanes) {
    for (cudaStream_t s : {l.pack, l.xfer, l.gather, l.unpack}) {
      if (s != nullptr) streams.push_back(s);
    }
  }
  for (cudaStream_t s : streams) {
    for (;;) {
      const cudaError_t e = cudaStreamQuery(s);
      if (e == cudaSuccess) break;
      if (e != cudaErrorNotReady) NCCL_M2N_CUDACHECK(e);
      const int64_t now = std::chrono::duration_cast<std::chrono::milliseconds>(
                              std::chrono::steady_clock::now().time_since_epoch())
                              .count();
      NCCL_M2N_CHECK_ARG(now < deadlineMs, -1, "view: lane streams did not drain after the abort");
      M2nApiUnlock apiUnlock;
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
  }
  return ncclSuccess;
}

ncclResult_t sagViewReset(SagViewExec* ex, int64_t deadlineMs) {
  NCCL_M2N_CHECK(ex->tp->resetAfterAbort(deadlineMs));
  ex->issuer->resetFailure(); /* old-epoch errors do not poison replay */
  return ncclSuccess;
}

/* BEGIN domain-local recovery */
namespace {
int64_t viewNowMs() {
  return std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now().time_since_epoch())
      .count();
}
}  // namespace

ncclResult_t sagViewSrcLane(SagViewExec* ex, const std::string& setKey, int* lane) {
  return ex->tp->lane("src/" + setKey, lane);
}

ncclResult_t sagViewAbortLanes(SagViewExec* ex, uint64_t laneMask, const std::vector<int>& peers, int64_t deadlineMs) {
  ex->issuer->dropLanes(laneMask);
  while (!ex->issuer->lanesDropped(laneMask)) {
    NCCL_M2N_CHECK_ARG(viewNowMs() < deadlineMs, -1, "view: host-gated work of the aborted lanes did not stop");
    M2nApiUnlock apiUnlock;
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
  M2nApiUnlock apiUnlock;
  return ex->tp->abortLanes(laneMask, peers, deadlineMs);
}

ncclResult_t sagViewResetLanes(SagViewExec* ex, uint64_t laneMask, int64_t deadlineMs) {
  for (const auto& [id, l] : ex->lanes) {
    if (id >= kSagMaxLanes || !(laneMask >> id & 1)) continue;
    for (cudaStream_t s : {l.pack, l.xfer, l.gather, l.unpack}) {
      if (s == nullptr) continue;
      for (;;) {
        const cudaError_t e = cudaStreamQuery(s);
        if (e == cudaSuccess) break;
        if (e != cudaErrorNotReady) NCCL_M2N_CUDACHECK(e);
        NCCL_M2N_CHECK_ARG(viewNowMs() < deadlineMs, -1, "view: aborted lane %d did not drain", id);
        M2nApiUnlock apiUnlock;
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
      }
    }
  }
  return ex->tp->resetLanes(laneMask);
}
/* END domain-local recovery */

#ifndef EASL_WITH_NIXL
ncclResult_t createSagNixlLaneTransport(int /*cudaDev*/, int /*id*/, std::unique_ptr<SagLaneTransport>* /*out*/) {
  NCCL_M2N_FAIL(ncclInvalidUsage, -1,
                "easlReshardView needs the NIXL transport: rebuild EASL M2N with NIXL_HOME set");
}
#endif
