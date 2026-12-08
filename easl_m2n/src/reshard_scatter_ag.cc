/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * See LICENSE.txt for more license information.
 ************************************************************************/

/*************************************************************************
 * reshard_scatter_ag.cc — SCATTER_ALLGATHER, the only reshard mode of EASL
 * M2N. Copied from nccl_m2n/src/reshard_scatter_ag.cc, where it is the PIPE
 * net mode NCCL_RESHARD_PIPE_NET_MODE=SCATTER_ALLGATHER.
 *
 * A broadcast of every (src shard s, dst shard d) overlap to all Rd replicas
 * of d, done as scatter + allgather:
 *
 *   * Each pair's packed stream is cut into chunks; each chunk into
 *     k = min(Rs, Rd, L) pieces, L the parent comm's LSA team size. Piece r
 *     goes to replica (r + k * i) mod Rd of d, where i is the pair's index
 *     among the pairs of its destination shard, and is sent by source replica
 *     (r + k * (j + chunk * n_s)) mod Rs, where j is the pair's index among
 *     the n_s pairs of its source shard. Consecutive (pair, chunk) steps of a
 *     source take consecutive windows of k source replicas, and consecutive
 *     pairs of a destination consecutive windows of k destination replicas,
 *     so every replica's NIC is used on both sides even when k is small
 *     (e.g. Rs == 1 spreads the sources over all Rd replicas instead of
 *     replica 0).
 *   * Each receiving replica collects its pieces of all pairs into one
 *     contribution. The replica set of d then shares contributions with one
 *     grouped ncclBroadcast per receiving replica. Capping k at L keeps the
 *     number of pieces per chunk within what one LSA team can hold.
 *   * Every replica unpacks all pieces into its destination shard.
 *
 * Communicators: one per destination replica set, from a single
 * ncclCommSplit (color = dst shard, key = replica index), cached per (parent
 * comm, dst mesh geometry). With Rd == 1 there is no split and no allgather.
 *
 * Pipelining. Per chunk round m:
 *     P(m) pack      sources, work stream (CE)       skipped where contiguous,
 *                                                    unless the transport
 *                                                    needs packed pieces
 *     X(m) transfer  xfer stream, SagTransport       (reshard_sag_transport.h)
 *     A(m) allgather allgather stream, replica comm
 *     U(m) unpack    destinations, work stream (CE)
 * with S buffers per stage (NCCL_RESHARD_PIPE_SAG_SLOTS, default 4): round m
 * uses slot m % S, so P(m+1), X(m), A(m-1) and U(m-2) can run at once and
 * the faster stages may run up to S - 1 rounds ahead of a stalled one before
 * they wait for its slot. Sources never unpack and destinations never pack
 * (disjoint meshes), so a rank's work stream only carries one kind of copy.
 *
 * X(m) moves pieces by ncclSend / ncclRecv on the parent comm.
 *
 * Chunk size: NCCL_RESHARD_PIPE_BCAST_CHUNK_SIZE (default 512 MiB) divided by
 * the largest number of pairs any shard takes part in, so every rank moves
 * at most about that budget per round. All ranks derive the same chunks.
 ************************************************************************/

#include "reshard_internal.h"
#include "reshard_types.h"
#include "m2n_log.h"
#include "m2n_checks.h"
#include "m2n_checked_math.h"
#include "m2n_nvtx.h"
#include "reshard_copy_range.h"
#include "reshard_sag_plan.h"
#include "reshard_sag_transport.h"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <memory>
#include <new>
#include <vector>

#include "cuda_runtime.h"
#include "nccl.h"

// Host-only TU: ncclCommQueryProperties comes from nccl_device.h. Scope the
// macro to this include so it doesn't leak to subsequent headers.
#define NCCL_HOSTLIB_ONLY
#include "nccl_device.h"
#undef NCCL_HOSTLIB_ONLY

namespace {

constexpr size_t kSagChunkAlign = 4096;
constexpr size_t kSagStagingAlign = 256;
constexpr size_t kSagContribAlign = 16;

/* Bumped whenever chunking or piece routing changes, so ranks running
 * different library builds fail the agreement check instead of exchanging
 * mismatched messages. 6: the NIXL X(m) transport was removed. */
constexpr uint32_t kSagProtocolVersion = 6;

enum SagEvent { kPackDone = 0, kXferDone, kGatherDone, kUnpackDone, kSagEventCount };

/* FNV-1a over 32-bit words; ranks compare the result with
 * reshardCheckLayoutAgreement. */
struct SagFingerprint {
  uint32_t h = 2166136261u;
  void mix(uint32_t v) {
    h ^= v;
    h *= 16777619u;
  }
  void mix64(uint64_t v) {
    mix((uint32_t)v);
    mix((uint32_t)(v >> 32));
  }
  int value() const { return (int)(h & 0x7fffffffu); }
};

/* Per (parent comm, destination mesh) state: the replica-set comm, the X(m)
 * transport (which owns the staging) and the streams and events the pipeline
 * reuses across calls. */
struct SagState {
  ncclComm_t parent = nullptr;
  int dstStart = 0;
  int dstDims[EASL_RESHARD_MESH_NDIMS] = {0, 0};
  int dstPlacements[EASL_RESHARD_MESH_NDIMS] = {0, 0};
  int cudaDev = -1;
  int lsaSize = 1; /* LSA team size of the parent comm */
  ncclComm_t replicaComm = nullptr; /* null when not a destination rank or Rd == 1 */
  cudaStream_t p2pStream = nullptr;
  cudaStream_t agStream = nullptr;
  cudaEvent_t forkEvent = nullptr;
  cudaEvent_t joinP2p = nullptr;
  cudaEvent_t joinAg = nullptr;
  cudaEvent_t events[kSagEventCount][kPipeSagMaxSlots] = {};
  std::unique_ptr<SagTransport> transport;
  uint64_t callSeq = 0; /* calls made on this state; the same on every rank */
};

/* Protected by the M2N API lock; heap entries keep pointers stable while the
 * lock is released around NCCL calls. */
std::vector<std::unique_ptr<SagState>> gSagStates;
int gSagStateIds = 0;

void destroySagState(SagState* st) {
  /* The transport fences its own staging use, so it goes before the streams. */
  st->transport.reset();
  if (st->p2pStream != nullptr) NCCL_M2N_CUDACHECK_WARN(cudaStreamDestroy(st->p2pStream));
  if (st->agStream != nullptr) NCCL_M2N_CUDACHECK_WARN(cudaStreamDestroy(st->agStream));
  cudaEvent_t* singles[] = {&st->forkEvent, &st->joinP2p, &st->joinAg};
  for (cudaEvent_t* e : singles) {
    if (*e != nullptr) NCCL_M2N_CUDACHECK_WARN(cudaEventDestroy(*e));
    *e = nullptr;
  }
  for (auto& pair : st->events) {
    for (cudaEvent_t& e : pair) {
      if (e != nullptr) NCCL_M2N_CUDACHECK_WARN(cudaEventDestroy(e));
      e = nullptr;
    }
  }
  if (st->replicaComm != nullptr) NCCL_M2N_CHECK_WARN(ncclCommDestroy(st->replicaComm));
  st->p2pStream = st->agStream = nullptr;
  st->replicaComm = nullptr;
}

SagState* findSagState(ncclComm_t parent, const easlMesh_t* dstMesh, const easlDistTensor_t* dst) {
  for (const auto& st : gSagStates) {
    if (st->parent == parent && st->dstStart == dstMesh->startRank && st->dstDims[0] == dstMesh->dims[0] &&
        st->dstDims[1] == dstMesh->dims[1] && st->dstPlacements[0] == dst->placements[0] &&
        st->dstPlacements[1] == dst->placements[1]) {
      return st.get();
    }
  }
  return nullptr;
}

ncclResult_t createSagStreams(SagState* st, int worldRank) {
  cudaError_t cerr = cudaStreamCreateWithFlags(&st->p2pStream, cudaStreamNonBlocking);
  if (cerr == cudaSuccess) cerr = cudaStreamCreateWithFlags(&st->agStream, cudaStreamNonBlocking);
  cudaEvent_t* singles[] = {&st->forkEvent, &st->joinP2p, &st->joinAg};
  for (cudaEvent_t* e : singles) {
    if (cerr == cudaSuccess) cerr = cudaEventCreateWithFlags(e, cudaEventDisableTiming);
  }
  for (auto& pair : st->events) {
    for (cudaEvent_t& e : pair) {
      if (cerr == cudaSuccess) cerr = cudaEventCreateWithFlags(&e, cudaEventDisableTiming);
    }
  }
  NCCL_M2N_CHECK_ARG(cerr == cudaSuccess, worldRank, "scatter-allgather: stream/event creation failed: %s",
                     cudaGetErrorString(cerr));
  m2nNvtxNameStream(st->p2pStream, "m2n sag transfer");
  m2nNvtxNameStream(st->agStream, "m2n sag allgather");
  return ncclSuccess;
}

/* Collective over `comm` on a cache miss: every rank calls it with the same
 * destination mesh, so hit/miss agrees everywhere. */
ncclResult_t getOrCreateSagState(ncclComm_t comm, const easlDistTensor_t* dst, const ncclReshardMeshGroupInfo& dstInfo,
                                 bool isDst, int myDstShard, int myDstRep, int worldRank, int worldSize,
                                 cudaStream_t workStream, SagState** out) {
  const easlMesh_t* dstMesh = dst->mesh;
  SagState* hit = findSagState(comm, dstMesh, dst);
  if (hit != nullptr) {
    *out = hit;
    return ncclSuccess;
  }
  M2nNvtxRange formRange("sag: form replica comms", kM2nNvtxSetup);
  std::unique_ptr<SagState> st(new SagState());
  st->parent = comm;
  st->dstStart = dstMesh->startRank;
  for (int i = 0; i < EASL_RESHARD_MESH_NDIMS; i++) {
    st->dstDims[i] = dstMesh->dims[i];
    st->dstPlacements[i] = dst->placements[i];
  }
  NCCL_M2N_CUDACHECK(cudaGetDevice(&st->cudaDev));

  /* NCCL derives nLsaTeams as nRanks / lsaSize, with the same lsaSize on
   * every rank, so this gives the team size without a DevComm. */
  ncclCommProperties props = NCCL_COMM_PROPERTIES_INITIALIZER;
  {
    M2nApiUnlock apiUnlock;
    NCCL_M2N_CHECK(ncclCommQueryProperties(comm, &props));
  }
  NCCL_M2N_CHECK_ARG(props.nLsaTeams > 0 && props.nRanks % props.nLsaTeams == 0, worldRank,
                     "scatter-allgather: unexpected LSA teams (%d ranks, %d teams)", props.nRanks, props.nLsaTeams);
  st->lsaSize = props.nRanks / props.nLsaTeams;

  /* Also catches ranks with a different chunk budget or library build, which
   * would otherwise exchange mismatched messages. */
  SagFingerprint fp;
  fp.mix(kSagProtocolVersion);
  fp.mix64(reshardGetPipeBcastChunkBytes());
  const int key[] = {st->dstStart, st->dstDims[0], st->dstDims[1], st->dstPlacements[0], st->dstPlacements[1]};
  for (int v : key) fp.mix((uint32_t)v);
  NCCL_M2N_CHECK(reshardCheckLayoutAgreement(comm, workStream, fp.value(), worldRank));

  if (dstInfo.repCount > 1) {
    const int color = isDst ? myDstShard : NCCL_SPLIT_NOCOLOR;
    ncclComm_t sub = nullptr;
    ncclResult_t rc = ncclSuccess;
    {
      M2nApiUnlock apiUnlock;
      rc = ncclCommSplit(comm, color, isDst ? myDstRep : 0, &sub, nullptr);
      if (rc == ncclSuccess || rc == ncclInProgress) rc = m2nWaitCommReady(comm);
      if (rc == ncclSuccess && sub != nullptr) rc = m2nWaitCommReady(sub);
    }
    if (rc != ncclSuccess || (isDst && sub == nullptr)) {
      if (sub != nullptr) NCCL_M2N_CHECK_WARN(ncclCommDestroy(sub));
      NCCL_M2N_FAIL(rc != ncclSuccess ? rc : ncclInternalError, worldRank,
                    "scatter-allgather: replica-set ncclCommSplit failed: %s", ncclGetErrorString(rc));
    }
    st->replicaComm = sub;
    if (sub != nullptr) {
      int subRank = -1;
      int subSize = 0;
      NCCL_M2N_CHECK(ncclCommUserRank(sub, &subRank));
      NCCL_M2N_CHECK(ncclCommCount(sub, &subSize));
      if (subRank != myDstRep || subSize != dstInfo.repCount) {
        destroySagState(st.get());
        NCCL_M2N_FAIL(ncclInternalError, worldRank,
                      "scatter-allgather: replica comm has rank %d/%d, expected replica %d of %d", subRank, subSize,
                      myDstRep, dstInfo.repCount);
      }
    }
  }
  ncclResult_t rc = createSagStreams(st.get(), worldRank);
  if (rc == ncclSuccess) {
    const SagTransportInit init{comm, worldRank, worldSize, st->cudaDev, gSagStateIds++};
    rc = createSagNcclTransport(init, &st->transport);
  }
  if (rc != ncclSuccess) {
    destroySagState(st.get());
    return rc;
  }
  RESHARD_INFO(worldRank, "scatter-allgather: %s replica comm for %d dst shards x %d replicas",
               st->replicaComm != nullptr ? "formed" : "no", dstInfo.shardCount, dstInfo.repCount);
  *out = st.get();
  gSagStates.push_back(std::move(st));
  return ncclSuccess;
}

} // namespace

namespace sagplan {




/* A model has a few dozen distinct geometries; least recently used entries go
 * beyond this. Protected by the M2N API lock, like gSagStates. */
constexpr size_t kSagShardPlanCacheEntries = 256;
std::vector<std::unique_ptr<SagShardPlan>> gSagShardPlans;
uint64_t gSagShardPlanClock = 0;

ncclResult_t buildShardPlan(const SagShardPlanKey& key, const size_t* srcStrides, const size_t* dstStrides,
                            int worldRank, SagShardPlan* out) {
  M2nNvtxRange planRange("sag: plan", kM2nNvtxSetup);
  out->key = key;
  out->pairs.clear();
  std::vector<size_t> pairsPerSrc((size_t)key.srcShardCount, 0);
  std::vector<size_t> pairsPerDst((size_t)key.dstShardCount, 0);
  for (int s = 0; s < key.srcShardCount; s++) {
    for (int d = 0; d < key.dstShardCount; d++) {
      SagPair p{};
      p.srcShard = s;
      p.dstShard = d;
      NCCL_M2N_CHECK(computeTransferPlanChecked(key.srcDims, srcStrides, key.srcShardDim, s, key.dstDims, dstStrides,
                                                key.dstShardDim, d, key.ndims, 1, &p.plan));
      if (p.plan.totalInnerTransfers == 0 || p.plan.innerSize == 0) continue;
      NCCL_M2N_CHECK_ARG(m2nCheckedMulSize(p.plan.totalInnerTransfers, p.plan.innerSize, &p.bytes), worldRank,
                         "scatter-allgather: pair (%d,%d) byte count overflow", s, d);
      p.srcOrdinal = pairsPerSrc[(size_t)s]++;
      p.dstOrdinal = pairsPerDst[(size_t)d]++;
      out->pairs.push_back(p);
    }
  }
  for (SagPair& p : out->pairs) p.srcPairCount = pairsPerSrc[(size_t)p.srcShard];
  out->maxPairsPerShard = 1;
  for (size_t c : pairsPerSrc) out->maxPairsPerShard = std::max(out->maxPairsPerShard, c);
  for (size_t c : pairsPerDst) out->maxPairsPerShard = std::max(out->maxPairsPerShard, c);
  out->maxPairsPerSrc = 1;
  for (size_t c : pairsPerSrc) out->maxPairsPerSrc = std::max(out->maxPairsPerSrc, c);
  out->maxPairBytes = 0;
  for (const SagPair& p : out->pairs) out->maxPairBytes = std::max(out->maxPairBytes, p.bytes);
  return ncclSuccess;
}

/* The returned entry stays valid until the next lookup (which may evict it)
 * or finalize; callers copy what they need right away. */
ncclResult_t getOrBuildShardPlan(const SagShardPlanKey& key, const size_t* srcStrides, const size_t* dstStrides,
                                 int worldRank, const SagShardPlan** out) {
  for (const auto& e : gSagShardPlans) {
    if (e->key == key) {
      e->lastUse = ++gSagShardPlanClock;
      *out = e.get();
      return ncclSuccess;
    }
  }
  std::unique_ptr<SagShardPlan> fresh(new (std::nothrow) SagShardPlan());
  NCCL_M2N_CHECK_ARG(fresh != nullptr, worldRank, "scatter-allgather: failed to allocate a shard plan");
  NCCL_M2N_CHECK(buildShardPlan(key, srcStrides, dstStrides, worldRank, fresh.get()));
  fresh->lastUse = ++gSagShardPlanClock;
  if (gSagShardPlans.size() >= kSagShardPlanCacheEntries) {
    auto victim = std::min_element(gSagShardPlans.begin(), gSagShardPlans.end(),
                                   [](const auto& a, const auto& b) { return a->lastUse < b->lastUse; });
    *victim = std::move(fresh);
    *out = victim->get();
  } else {
    gSagShardPlans.push_back(std::move(fresh));
    *out = gSagShardPlans.back().get();
  }
  RESHARD_DEBUG(worldRank, "scatter-allgather: shard plan cached (%d x %d shards, %zu pairs, %zu entries)",
                key.srcShardCount, key.dstShardCount, (*out)->pairs.size(), gSagShardPlans.size());
  return ncclSuccess;
}


PieceRange pieceRange(const SagPair& p, size_t chunkBytes, size_t m, int r, int k) {
  if (m >= p.chunks) return {0, 0};
  const size_t chunkStart = m * chunkBytes;
  const size_t chunkLen = std::min(chunkBytes, p.bytes - chunkStart);
  const size_t a = chunkLen * (size_t)r / (size_t)k;
  const size_t b = chunkLen * (size_t)(r + 1) / (size_t)k;
  return {chunkStart + a, b - a};
}

/* Source replica that sends piece r of chunk m of pair p. Rotates over the
 * source shard's (pair, chunk) sequence rather than over destination shard
 * ids, which may be sparse. */
int senderRep(const SagPair& p, int r, size_t m, int k, int srcReps) {
  const size_t step = p.srcOrdinal + m * p.srcPairCount;
  return (int)(((size_t)r + (size_t)k * (step % (size_t)srcReps)) % (size_t)srcReps);
}

/* Destination replica that receives piece r of pair p, the same for every
 * chunk. Consecutive pairs of a destination shard take consecutive windows
 * of k replicas, so pieces spread over all Rd replicas rather than only the
 * first k. */
int receiverRep(const SagPair& p, int r, int k, int dstReps) {
  return (int)(((size_t)r + (size_t)k * (size_t)p.dstOrdinal) % (size_t)dstReps);
}

size_t alignUp(size_t v, size_t a) {
  return (v + a - 1) / a * a;
}

} // namespace sagplan

using namespace sagplan;

namespace {


/* Gather-slot layout of every rank of one destination shard. All its replicas
 * share it, and any rank can derive it from the global pair list: the
 * receivers use it for their own staging and, for one-sided transports, the
 * senders use it to address the receivers' slots. A receiver's staging is
 * numSlots gather slots of gatherSlotBytes; in round m, slot m % numSlots
 * holds replica q's contribution at q * contribBytes(m), and within it the
 * pieces of the shard's pairs in pair order. */
struct SagDstLayout {
  std::vector<const SagPair*> pairs; /* the shard's pairs, in global pair order */
  size_t rounds = 0;
  int numSlots = 0;
  size_t gatherSlotBytes = 0;
  bool sized = false;
};

struct SagDstRound {
  std::vector<size_t> sizes;   /* contribution bytes per replica */
  size_t contribBytes = 0;     /* aligned stride between replicas' contributions */
  std::vector<size_t> offsets; /* piece offset in its replica's contribution, [dstOrdinal * k + r] */
};

void computeDstRound(const SagDstLayout& L, size_t chunkBytes, size_t m, int k, int Rd, SagDstRound* out) {
  out->sizes.assign((size_t)Rd, 0);
  out->offsets.assign(L.pairs.size() * (size_t)k, 0);
  for (const SagPair* p : L.pairs) {
    for (int r = 0; r < k; r++) {
      const size_t len = pieceRange(*p, chunkBytes, m, r, k).len;
      const int q = receiverRep(*p, r, k, Rd);
      out->offsets[p->dstOrdinal * (size_t)k + (size_t)r] = out->sizes[(size_t)q];
      out->sizes[(size_t)q] += len;
    }
  }
  out->contribBytes = alignUp(*std::max_element(out->sizes.begin(), out->sizes.end()), kSagContribAlign);
}

void sizeDstLayout(SagDstLayout* L, size_t chunkBytes, int k, int Rd) {
  if (L->sized) return;
  L->sized = true;
  L->numSlots = (int)std::min<size_t>(L->rounds, (size_t)reshardGetPipeSagSlots());
  SagDstRound dr;
  size_t gather = 0;
  for (size_t m = 0; m < L->rounds; m++) {
    computeDstRound(*L, chunkBytes, m, k, Rd, &dr);
    gather = std::max(gather, dr.contribBytes * (size_t)Rd);
  }
  L->gatherSlotBytes = alignUp(gather, kSagStagingAlign);
}

/* Pack-side bookkeeping of one piece this rank sends. */
struct PackOp {
  const SagPair* pair;
  PieceRange range;
  char* buf; /* in-place user pointer, or the pack buffer slot */
  bool packed;
};

struct UnpackOp {
  const SagPair* pair;
  PieceRange range;
  size_t gatherOffset; /* q * contribBytes + offset within replica q's contribution */
};

/* Joins the side streams into the work stream, closes the transport's call
 * and marks the end of the call's staging use, stream-ordered; the destructor
 * covers early error returns. */
struct SagCallGuard {
  cudaStream_t workStream = nullptr;
  SagState* st = nullptr;
  bool forked = false;
  bool finished = false;
  bool callBegun = false;
  bool stagingAcquired = false;

  ncclResult_t finish() {
    finished = true;
    if (forked) {
      forked = false;
      NCCL_M2N_CUDACHECK(cudaEventRecord(st->joinP2p, st->p2pStream));
      NCCL_M2N_CUDACHECK(cudaEventRecord(st->joinAg, st->agStream));
      NCCL_M2N_CUDACHECK(cudaStreamWaitEvent(workStream, st->joinP2p, 0));
      NCCL_M2N_CUDACHECK(cudaStreamWaitEvent(workStream, st->joinAg, 0));
    }
    if (callBegun) {
      callBegun = false;
      NCCL_M2N_CHECK(st->transport->endCall(workStream));
    }
    if (stagingAcquired) {
      stagingAcquired = false;
      NCCL_M2N_CHECK(st->transport->releaseStaging(workStream));
    }
    return ncclSuccess;
  }

  ~SagCallGuard() {
    if (finished) return;
    if (forked) {
      NCCL_M2N_CUDACHECK_WARN(cudaEventRecord(st->joinP2p, st->p2pStream));
      NCCL_M2N_CUDACHECK_WARN(cudaEventRecord(st->joinAg, st->agStream));
      NCCL_M2N_CUDACHECK_WARN(cudaStreamWaitEvent(workStream, st->joinP2p, 0));
      NCCL_M2N_CUDACHECK_WARN(cudaStreamWaitEvent(workStream, st->joinAg, 0));
    }
    if (callBegun) NCCL_M2N_CHECK_WARN(st->transport->endCall(workStream));
    if (stagingAcquired) NCCL_M2N_CHECK_WARN(st->transport->releaseStaging(workStream));
  }
};

} // namespace

ncclResult_t reshardCopyPipeScatterAllgather(ncclComm_t comm, const easlDistTensor_t* src,
                                             const easlDistTensor_t* dst, cudaStream_t workStream) {
  int worldRank = 0;
  int worldSize = 0;
  NCCL_M2N_CHECK(ncclCommUserRank(comm, &worldRank));
  NCCL_M2N_CHECK(ncclCommCount(comm, &worldSize));
  const int ndims = src->ndims;
  const size_t elementSize = getNcclDtSize(src->dtype);

  ReshardMeshInterval srcInterval{};
  ReshardMeshInterval dstInterval{};
  NCCL_M2N_CHECK(computeReshardMeshInterval(src->mesh, worldRank, &srcInterval));
  NCCL_M2N_CHECK(computeReshardMeshInterval(dst->mesh, worldRank, &dstInterval));
  NCCL_M2N_CHECK_ARG(srcInterval.endRank <= dstInterval.startRank || dstInterval.endRank <= srcInterval.startRank,
                     worldRank,
                     "scatter-allgather: source and destination meshes must be disjoint (src=[%d,%d), dst=[%d,%d))",
                     srcInterval.startRank, srcInterval.endRank, dstInterval.startRank, dstInterval.endRank);
  const bool isSrc = worldRank >= srcInterval.startRank && worldRank < srcInterval.endRank;
  const bool isDst = worldRank >= dstInterval.startRank && worldRank < dstInterval.endRank;

  ncclReshardMeshGroupInfo srcInfo{};
  ncclReshardMeshGroupInfo dstInfo{};
  computeMeshGroupInfo(src, src->mesh->startRank, &srcInfo);
  computeMeshGroupInfo(dst, dst->mesh->startRank, &dstInfo);
  ncclReshardMeshGroupInfo mySrc{};
  ncclReshardMeshGroupInfo myDst{};
  if (isSrc) computeMeshGroupInfo(src, worldRank, &mySrc);
  if (isDst) computeMeshGroupInfo(dst, worldRank, &myDst);
  const int Rs = std::max(1, srcInfo.repCount);
  const int Rd = std::max(1, dstInfo.repCount);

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
                     worldRank, "scatter-allgather: last dimension byte size overflow");
  for (int d = 0; d < ndims; d++) {
    size_t srcGlobal = 0;
    size_t dstGlobal = 0;
    NCCL_M2N_CHECK_ARG(
      m2nCheckedMulSize(srcDims[d], d == srcInfo.shardTensorDim ? (size_t)srcInfo.shardCount : 1, &srcGlobal) &&
        m2nCheckedMulSize(dstDims[d], d == dstInfo.shardTensorDim ? (size_t)dstInfo.shardCount : 1, &dstGlobal),
      worldRank, "scatter-allgather: global dim %d overflow", d);
    NCCL_M2N_CHECK_ARG(srcGlobal == dstGlobal, worldRank,
                       "scatter-allgather: src and dst local shapes disagree on global dim %d (%zu vs %zu bytes)", d,
                       srcGlobal, dstGlobal);
  }
  NCCL_M2N_CHECK(computeStridesChecked(srcDims, ndims, srcStrides));
  NCCL_M2N_CHECK(computeStridesChecked(dstDims, ndims, dstStrides));

  /* All overlapping pairs, in (src shard, dst shard) order, from the shard
   * plan cache. Every rank derives the same list, so chunking and piece
   * routing agree everywhere. The copy is this call's: chunks and the
   * layouts' pair pointers are per call. */
  SagShardPlanKey planKey{};
  planKey.ndims = ndims;
  for (int d = 0; d < ndims; d++) {
    planKey.srcDims[d] = srcDims[d];
    planKey.dstDims[d] = dstDims[d];
  }
  planKey.srcShardDim = srcInfo.shardTensorDim;
  planKey.dstShardDim = dstInfo.shardTensorDim;
  planKey.srcShardCount = srcInfo.shardCount;
  planKey.dstShardCount = dstInfo.shardCount;
  const SagShardPlan* shardPlan = nullptr;
  NCCL_M2N_CHECK(getOrBuildShardPlan(planKey, srcStrides, dstStrides, worldRank, &shardPlan));
  std::vector<SagPair> pairs = shardPlan->pairs;
  /* Size a round from the SENDER's fan-out, and let the budget bound it only
   * when the sender would actually exceed it.
   *
   * The divisor used to be max(pairsPerSrc, pairsPerDst), which folded the
   * receiver's fan-in into the sender's piece size. On EP8 -> DP8 that costs a
   * factor of 8: a sender has one pair, while the single replicated
   * destination shard pairs with all eight EP sources, so the sender was
   * handed budget/8 though its own round is one piece. Measured on 16 GPUs:
   * 492 GB/s at the resulting 2 MiB piece against 710 at 15.3 MiB. EP8 -> TP8
   * is unaffected, both sides having eight pairs there. */
  const size_t maxPairsPerSrc = shardPlan->maxPairsPerSrc;
  const size_t roundBudget = reshardGetPipeBcastChunkBytes();
  size_t chunkBytes = shardPlan->maxPairBytes;
  if (chunkBytes > 0 && maxPairsPerSrc > roundBudget / chunkBytes) {
    chunkBytes = roundBudget / maxPairsPerSrc; /* the sender's round would overflow */
  }
  chunkBytes = std::max(kSagChunkAlign, chunkBytes / kSagChunkAlign * kSagChunkAlign);

  SagState* st = nullptr;
  NCCL_M2N_CHECK(getOrCreateSagState(comm, dst, dstInfo, isDst, myDst.shardIdx, myDst.repIdx, worldRank, worldSize,
                                     workStream, &st));
  SagTransport* tp = st->transport.get();
  for (SagPair& p : pairs) p.chunks = (p.bytes + chunkBytes - 1) / chunkBytes;
  /* Every rank of the parent comm makes every call, so this agrees everywhere. */
  const uint64_t callSeq = st->callSeq++;
  const int k = std::min({Rs, Rd, st->lsaSize});
  if (reshardGetPipeSagVerify()) {
    SagFingerprint fp;
    fp.mix(kSagProtocolVersion);
    fp.mix64(chunkBytes);
    fp.mix((uint32_t)Rs);
    fp.mix((uint32_t)Rd);
    fp.mix((uint32_t)k);
    for (const SagPair& p : pairs) {
      fp.mix((uint32_t)p.srcShard);
      fp.mix((uint32_t)p.dstShard);
      fp.mix64(p.bytes);
      fp.mix64(p.chunks);
    }
    NCCL_M2N_CHECK(reshardCheckLayoutAgreement(comm, workStream, fp.value(), worldRank));
  }

  /* Destination-shard layouts, sized on demand. */
  std::vector<SagDstLayout> dstLayouts((size_t)dstInfo.shardCount);
  for (const SagPair& p : pairs) {
    SagDstLayout& L = dstLayouts[(size_t)p.dstShard];
    L.pairs.push_back(&p);
    L.rounds = std::max(L.rounds, p.chunks);
  }
  auto dstLayout = [&](int d) -> SagDstLayout& {
    SagDstLayout& L = dstLayouts[(size_t)d];
    sizeDstLayout(&L, chunkBytes, k, Rd);
    return L;
  };

  SagCallGuard guard;
  guard.workStream = workStream;
  guard.st = st;
  if (!isSrc && !isDst) return guard.finish();

  /* This rank's pairs and rounds. */
  std::vector<const SagPair*> myPairs;
  size_t rounds = 0;
  for (const SagPair& p : pairs) {
    const bool mine = (isSrc && p.srcShard == mySrc.shardIdx) || (isDst && p.dstShard == myDst.shardIdx);
    if (!mine) continue;
    myPairs.push_back(&p);
    rounds = std::max(rounds, p.chunks);
  }
  const bool doGather = isDst && Rd > 1;
  char* srcBuffer = static_cast<char*>(src->dataPtr);
  char* dstBuffer = static_cast<char*>(dst->dataPtr);

  /* Contiguous pieces are sent in place unless the transport needs every
   * piece in its staging (registered NCCL buffers). */
  const bool inPlaceAllowed = tp->allowInPlaceSends();
  auto sendsInPlace = [&](const SagPair* p) {
    return inPlaceAllowed && reshardPlanSideContiguous(p->plan, p->plan.outerSrcStrides);
  };
  if (isSrc && reshardGetLogLevel() >= RESHARD_LOG_DEBUG) {
    size_t inPlace = 0;
    size_t packed = 0;
    for (const SagPair* p : myPairs) {
      if (p->srcShard != mySrc.shardIdx) continue;
      if (sendsInPlace(p)) {
        inPlace++;
      } else {
        packed++;
      }
    }
    RESHARD_DEBUG(worldRank, "scatter-allgather: source pairs: %zu sent in place, %zu packed (in place %s)", inPlace,
                  packed, inPlaceAllowed ? "allowed" : "disabled by transport");
  }

  /* Size the per-slot staging: the largest per-round pack buffer (sources)
   * and this destination shard's gather slot (destinations). */
  const int numSlots = rounds == 0 ? 0 : (int)std::min<size_t>(rounds, (size_t)reshardGetPipeSagSlots());
  size_t packSlotBytes = 0;
  size_t gatherSlotBytes = 0;
  if (isSrc) {
    for (size_t m = 0; m < rounds; m++) {
      size_t sum = 0;
      for (const SagPair* p : myPairs) {
        if (sendsInPlace(p)) continue;
        for (int r = 0; r < k; r++) {
          if (senderRep(*p, r, m, k, Rs) != mySrc.repIdx) continue;
          sum += alignUp(pieceRange(*p, chunkBytes, m, r, k).len, kSagStagingAlign);
        }
      }
      packSlotBytes = std::max(packSlotBytes, sum);
    }
    packSlotBytes = alignUp(packSlotBytes, kSagStagingAlign);
  }
  if (isDst) gatherSlotBytes = dstLayout(myDst.shardIdx).gatherSlotBytes;
  const size_t stagingBytes = (packSlotBytes + gatherSlotBytes) * (size_t)numSlots;

  char* staging = nullptr;
  if (stagingBytes > 0) {
    NCCL_M2N_CHECK(tp->prepareStaging(stagingBytes, workStream, &staging));
    guard.stagingAcquired = true;
  }
  if (rounds == 0) {
    return guard.finish();
  }
  char* packSlot[kPipeSagMaxSlots] = {};
  char* gatherSlot[kPipeSagMaxSlots] = {};
  for (int b = 0; b < numSlots; b++) {
    packSlot[b] = staging + (size_t)b * packSlotBytes;
    gatherSlot[b] = staging + (size_t)numSlots * packSlotBytes + (size_t)b * gatherSlotBytes;
  }

  SagCallInfo info{callSeq, rounds, numSlots, isSrc, isDst};
  NCCL_M2N_CHECK(tp->beginCall(info, workStream));
  guard.callBegun = true;

  /* SERIALIZE (debug): every stage on the work stream, in program order. */
  const bool serialize = reshardGetPipeSagSerialize();
  cudaStream_t xferStream = serialize ? workStream : st->p2pStream;
  cudaStream_t gatherStream = serialize ? workStream : st->agStream;
  if (!serialize) {
    NCCL_M2N_CUDACHECK(cudaEventRecord(st->forkEvent, workStream));
    NCCL_M2N_CUDACHECK(cudaStreamWaitEvent(st->p2pStream, st->forkEvent, 0));
    NCCL_M2N_CUDACHECK(cudaStreamWaitEvent(st->agStream, st->forkEvent, 0));
    guard.forked = true;
  }

  RESHARD_DEBUG(worldRank,
                "scatter-allgather: k=%d (Rs=%d Rd=%d lsa=%d) rounds=%zu chunk=%zu staging=%zu%s", k, Rs, Rd,
                st->lsaSize, rounds, chunkBytes, stagingBytes, serialize ? " (serialized)" : "");

  SagDstRound myRound;
  for (size_t m = 0; m < rounds; m++) {
    M2nNvtxRangeF roundRange(kM2nNvtxSync, "sag round %zu/%zu", m, rounds);
    const int b = (int)(m % (size_t)numSlots);
    cudaEvent_t* ev[kSagEventCount] = {st->events[kPackDone], st->events[kXferDone], st->events[kGatherDone],
                                       st->events[kUnpackDone]};

    /* Build this round's sends, receives and unpacks. */
    std::vector<PackOp> packs;
    std::vector<SagXferSend> sends;
    std::vector<SagXferRecv> recvs;
    std::vector<UnpackOp> unpacks;
    size_t packCursor = 0;
    size_t contribBytes = 0;
    if (isDst) {
      computeDstRound(dstLayout(myDst.shardIdx), chunkBytes, m, k, Rd, &myRound);
      contribBytes = myRound.contribBytes;
    }
    char* myContrib = isDst ? gatherSlot[b] + (size_t)myDst.repIdx * contribBytes : nullptr;
    for (const SagPair* p : myPairs) {
      for (int r = 0; r < k; r++) {
        const PieceRange pr = pieceRange(*p, chunkBytes, m, r, k);
        if (pr.len == 0) continue;
        const int sRep = senderRep(*p, r, m, k, Rs);
        const int dRep = receiverRep(*p, r, k, Rd);
        if (isSrc && p->srcShard == mySrc.shardIdx && sRep == mySrc.repIdx) {
          PackOp op{p, pr, nullptr, false};
          if (sendsInPlace(p)) {
            op.buf = srcBuffer + p->plan.srcBaseOffset + pr.start;
          } else {
            op.buf = packSlot[b] + packCursor;
            op.packed = true;
            packCursor += alignUp(pr.len, kSagStagingAlign);
          }
          packs.push_back(op);
          sends.push_back({getMeshRank(dst, &dstInfo, p->dstShard, dRep), op.buf, pr.len});
        }
        if (isDst && p->dstShard == myDst.shardIdx) {
          const size_t off = myRound.offsets[p->dstOrdinal * (size_t)k + (size_t)r];
          if (dRep == myDst.repIdx) {
            recvs.push_back({getMeshRank(src, &srcInfo, p->srcShard, sRep), myContrib + off, pr.len});
          }
          unpacks.push_back({p, pr, (size_t)dRep * contribBytes + off});
        }
      }
    }
    SagRound round{callSeq,
                   m,
                   b,
                   isSrc,
                   isDst,
                   &sends,
                   &recvs,
                   isSrc ? ev[kPackDone][b] : nullptr,
                   (isDst && m >= (size_t)numSlots) ? ev[kUnpackDone][b] : nullptr};

    /* P(m): pack strided pieces. Slot b was last read by X(m - numSlots). */
    if (isSrc) {
      M2nNvtxRange packRange("sag: pack", kM2nNvtxPack);
      if (m >= (size_t)numSlots) NCCL_M2N_CUDACHECK(cudaStreamWaitEvent(workStream, ev[kXferDone][b], 0));
      for (const PackOp& op : packs) {
        if (!op.packed) continue;
        NCCL_M2N_CHECK(reshardCopyStreamRange(srcBuffer + op.pair->plan.srcBaseOffset, op.pair->plan.outerSrcStrides,
                                              op.buf, op.pair->plan, op.range.start, op.range.len, /*toBuf=*/true,
                                              workStream));
      }
      NCCL_M2N_CUDACHECK(cudaEventRecord(ev[kPackDone][b], workStream));
      NCCL_M2N_CHECK(tp->afterPack(round, workStream));
    }

    /* X(m): pieces from sources to receivers. */
    const bool isReceiver = !recvs.empty();
    NCCL_M2N_CHECK(tp->postRound(round, xferStream));
    NCCL_M2N_CUDACHECK(cudaEventRecord(ev[kXferDone][b], xferStream));

    /* A(m): share contributions inside the replica set. */
    if (doGather && contribBytes > 0) {
      if (isReceiver) NCCL_M2N_CUDACHECK(cudaStreamWaitEvent(gatherStream, ev[kXferDone][b], 0));
      if (m >= (size_t)numSlots) NCCL_M2N_CUDACHECK(cudaStreamWaitEvent(gatherStream, ev[kUnpackDone][b], 0));
      M2nNvtxRangeF gatherRange(kM2nNvtxNet, "sag: %s %zu B", "broadcasts", contribBytes);
      M2nApiUnlock apiUnlock;
      ncclResult_t rc = ncclGroupStart();
      for (int q = 0; q < Rd && (rc == ncclSuccess || rc == ncclInProgress); q++) {
        if (myRound.sizes[(size_t)q] == 0) continue;
        char* buf = gatherSlot[b] + (size_t)q * contribBytes;
        rc = ncclBroadcast(buf, buf, myRound.sizes[(size_t)q], ncclUint8, q, st->replicaComm, gatherStream);
      }
      const ncclResult_t endRc = ncclGroupEnd();
      if (rc == ncclSuccess || rc == ncclInProgress) rc = endRc;
      if (rc == ncclSuccess || rc == ncclInProgress) rc = m2nWaitCommReady(st->replicaComm);
      NCCL_M2N_CHECK(rc);
    }
    if (doGather) NCCL_M2N_CUDACHECK(cudaEventRecord(ev[kGatherDone][b], gatherStream));

    /* U(m): every replica unpacks all pieces of its destination shard. */
    if (isDst) {
      M2nNvtxRange unpackRange("sag: unpack", kM2nNvtxUnpack);
      NCCL_M2N_CUDACHECK(cudaStreamWaitEvent(workStream, doGather ? ev[kGatherDone][b] : ev[kXferDone][b], 0));
      for (const UnpackOp& op : unpacks) {
        NCCL_M2N_CHECK(reshardCopyStreamRange(dstBuffer + op.pair->plan.dstBaseOffset, op.pair->plan.outerDstStrides,
                                              gatherSlot[b] + op.gatherOffset, op.pair->plan, op.range.start,
                                              op.range.len, /*toBuf=*/false, workStream));
      }
      NCCL_M2N_CUDACHECK(cudaEventRecord(ev[kUnpackDone][b], workStream));
      NCCL_M2N_CHECK(tp->afterUnpack(round, workStream));
    }
  }

  return guard.finish();
}

void reshardPipeScatterAllgatherFinalize() {
  int savedDev = -1;
  const bool haveSavedDev = cudaGetDevice(&savedDev) == cudaSuccess;
  for (auto& entry : gSagStates) {
    if (entry->cudaDev >= 0) NCCL_M2N_CUDACHECK_WARN(cudaSetDevice(entry->cudaDev));
    destroySagState(entry.get());
  }
  gSagStates.clear();
  gSagShardPlans.clear();
  gSagShardPlanClock = 0;
  if (haveSavedDev && savedDev >= 0) NCCL_M2N_CUDACHECK_WARN(cudaSetDevice(savedDev));
}
