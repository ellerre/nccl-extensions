/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * See LICENSE.txt for more license information.
 ************************************************************************/

/*************************************************************************
 * reshard_sag_nixl_lanes.cc — the view path's X(m) by NIXL one-sided
 * writes, with independent lanes (see reshard_sag_lanes.h).
 *
 * Compiled with -std=c++20 (nixl.h) and only when EASL_WITH_NIXL is defined.
 *
 * Protocol, per lane: a source writes each
 * piece straight into the receiver's gather slot, one request per (round,
 * receiver) carrying the notification D(callSeq, m); receivers grant rounds
 * with credits C(callSeq, v) = "rounds < v of call callSeq may be written".
 * Per lane there are three counters in mapped host memory, written by stream
 * memory operations and the progress thread:
 *     pack    sources, after P(m)          -> thread may post round m
 *     unpack  destinations, after U(m)     -> thread may credit m + S
 *     xfer    thread, round m complete     -> streams wait (GEQ)
 * and the lane's rounds complete in order. Nothing is shared between lanes
 * except the thread and the NIXL agent, so a lane whose writes cannot land
 * (a dead receiver) or whose credits never come only stops itself.
 ************************************************************************/

#ifdef EASL_WITH_NIXL

#include "reshard_sag_nixl_common.h"
#include "reshard_sag_lanes.h"

#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstring>
#include <deque>
#include <map>
#include <mutex>
#include <set>
#include <string>
#include <thread>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

#include <cuda.h>
#include <nixl.h>

#include "m2n_checks.h"
#include "m2n_log.h"
#include "m2n_nvtx.h"
#include "reshard_internal.h"

namespace {

constexpr size_t kRegionAlign = 2u << 20;
constexpr double kSettleUs = 10e6; /* how long aborted writes may take to land */

/* tokenGeq, nowUs and the notification codec: reshard_sag_nixl_common.h */
using easlnixl::decodeNotif;
using easlnixl::encodeNotif;
using easlnixl::kNotifAck;
using easlnixl::kNotifCredit;
using easlnixl::kNotifData;
using easlnixl::nowUs;
using easlnixl::tokenGeq;

struct PeerHeader {
  int32_t rank;
  int32_t dev;
  uint64_t base[kSagGatherAxes];
  uint64_t mdLen;
};

/* kFree: this destination's landing part of round m's gather slot may be
 * written again (its own pieces are unpacked and the replica broadcast has
 * read them). Credits follow kFree; kUnpack (every piece of the round
 * unpacked) stays what recovery resumes from. */
enum Counter { kPack = 0, kUnpack = 1, kXfer = 2, kFree = 3, kCounters = 4 };

int64_t nowMs() {
  return std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now().time_since_epoch())
      .count();
}

size_t roundUp(size_t v, size_t a) {
  return (v + a - 1) / a * a;
}

class SagNixlLaneTransport final : public SagLaneTransport {
 public:
  SagNixlLaneTransport(int cudaDev, int id) : cudaDev_(cudaDev), id_(id) {}

  ~SagNixlLaneTransport() override {
    stopThread();
    for (auto& lane : active_) {
      for (auto& w : lane) {
        for (auto& x : w.xfers) {
          if (x.req != nullptr) agent_->releaseXferReq(x.req);
        }
      }
    }
    if (agent_) {
      deregister(gather_, gatherCap_);
      for (LaneState& l : lanes_) deregister(l.pack, l.packBytes);
    }
    if (gather_ != nullptr) NCCL_M2N_CUDACHECK_WARN(cudaFree(gather_));
    for (LaneState& l : lanes_) {
      if (l.pack != nullptr) NCCL_M2N_CUDACHECK_WARN(cudaFree(l.pack));
    }
    if (hostFlags_ != nullptr) NCCL_M2N_CUDACHECK_WARN(cudaFreeHost(hostFlags_));
    agent_.reset();
  }

  ncclResult_t init() {
    char host[64] = {0};
    (void)gethostname(host, sizeof(host) - 1);
    name_ = "easl-m2n-view-" + std::string(host) + "-p" + std::to_string(getpid()) + "-v" + std::to_string(id_);
    const char* backendEnv = getenv("NCCL_RESHARD_PIPE_SAG_NIXL_BACKEND");
    backendType_ = backendEnv != nullptr && backendEnv[0] != '\0' ? backendEnv : "LIBFABRIC";
    /* Same bound as the easlReshard NIXL transport, and per sender round for
     * the same reason: applied per pair it clamps hardest where a sender has
     * fewest pieces to overlap, which cost 26% on a replicated destination.
     * 16 MiB reproduces the old 2 MiB per-pair value at the eight pairs it was
     * calibrated with. MAX_ROUND sets it; MAX_CHUNK is the older per-pair
     * spelling, scaled by those eight pairs. 0 disables. */
    maxRound_ = backendType_ == "LIBFABRIC" ? (16u << 20) : 0;
    if (const char* v = getenv("NCCL_RESHARD_PIPE_SAG_NIXL_MAX_ROUND")) maxRound_ = (size_t)std::max(0L, atol(v));
    if (const char* v = getenv("NCCL_RESHARD_PIPE_SAG_NIXL_MAX_CHUNK")) {
      const size_t perPair = (size_t)std::max(0L, atol(v));
      maxRound_ = perPair == 0 ? 0 : perPair * 8;
    }
    if (const char* v = getenv("NCCL_RESHARD_VIEW_STALL_MS")) stallDumpUs_ = 1000.0 * std::max(0L, atol(v));
    bool nixlProgThread = false;
    if (const char* v = getenv("NCCL_RESHARD_PIPE_SAG_NIXL_PROGRESS_THREAD")) nixlProgThread = atoi(v) != 0;
    nixlAgentConfig cfg(nixlProgThread, /*use_listen_thread=*/false, default_comm_port,
                        nixl_thread_sync_t::NIXL_THREAD_SYNC_STRICT);
    agent_ = std::make_unique<nixlAgent>(name_, cfg);
    nixl_mem_list_t mems;
    nixl_b_params_t params;
    nixl_status_t ns = agent_->getPluginParams(backendType_, mems, params);
    if (ns != NIXL_SUCCESS) {
      NCCL_M2N_FAIL(ncclSystemError, -1, "view/nixl: NIXL plugin %s not found (status %d); set NIXL_PLUGIN_DIR",
                    backendType_.c_str(), (int)ns);
    }
    ns = agent_->createBackend(backendType_, params, backend_);
    if (ns != NIXL_SUCCESS || backend_ == nullptr) {
      NCCL_M2N_FAIL(ncclSystemError, -1, "view/nixl: createBackend(%s) failed (status %d)", backendType_.c_str(),
                    (int)ns);
    }
    const size_t flagBytes = (size_t)kCounters * kSagMaxLanes * 64;
    NCCL_M2N_CUDACHECK(cudaHostAlloc(&hostFlags_, flagBytes, cudaHostAllocMapped));
    memset(hostFlags_, 0, flagBytes);
    void* dev = nullptr;
    NCCL_M2N_CUDACHECK(cudaHostGetDevicePointer(&dev, hostFlags_, 0));
    devFlags_ = reinterpret_cast<CUdeviceptr>(dev);
    for (auto& a : laneErr_) a.store(false);
    for (auto& a : laneTicks_) a.store(0);
    thread_ = std::thread([this] { progressLoop(); });
    RESHARD_INFO(-1, "view/nixl: agent %s, backend %s", name_.c_str(), backendType_.c_str());
    return ncclSuccess;
  }

  size_t maxSenderRoundBytes() const override { return maxRound_; }

  ncclResult_t bind(int worldRank, int worldSize, size_t gatherBytes, const std::string& worldSig,
                    SagExchangeFn exchange, int64_t deadlineMs) override {
    M2nNvtxRange range("view/nixl: bind", kM2nNvtxSetup);
    while (pending_.load(std::memory_order_acquire) != 0) {
      NCCL_M2N_CHECK_ARG(nowMs() < deadlineMs, worldRank, "view/nixl: %d transfers still outstanding at rebind",
                         pending_.load());
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    NCCL_M2N_CHECK(checkFailed(worldRank));
    /* Same world as the bound one: every peer's agent metadata and gather
     * base are unchanged (staging only grows, and not here), so the loaded
     * remote metadata stays valid. Reloading it costs ~3.5 ms per peer plus
     * an etcd allgather, on every version. */
    const size_t needed = roundUp(gatherBytes, kRegionAlign) * kSagGatherAxes;
    if (!worldSig.empty() && worldSig == boundSig_ && worldRank == rank() && worldSize == worldSize_ &&
        needed <= gatherCap_) {
      callTokens_.clear(); /* the previous epoch's calls are all complete */
      RESHARD_DEBUG(worldRank, "view/nixl: world unchanged, metadata kept");
      return ncclSuccess;
    }
    const double tBind = nowUs();
    boundSig_.clear(); /* set again once this bind has fully succeeded */
    for (const std::string& name : names_) {
      if (!name.empty()) (void)agent_->invalidateRemoteMD(name);
    }
    const double tInvalidated = nowUs();
    /* Gather staging, one region per axis; the GPU is idle between epochs. */
    const size_t need = roundUp(gatherBytes, kRegionAlign) * kSagGatherAxes;
    if (need > gatherCap_) {
      deregister(gather_, gatherCap_);
      if (gather_ != nullptr) NCCL_M2N_CUDACHECK(cudaFree(gather_));
      gather_ = nullptr;
      gatherCap_ = 0;
      NCCL_M2N_CUDACHECK(cudaMalloc(reinterpret_cast<void**>(&gather_), need));
      gatherCap_ = need;
      NCCL_M2N_CHECK(registerVram(gather_, gatherCap_, worldRank));
    }
    gatherAxisBytes_ = gatherCap_ / kSagGatherAxes;
    callTokens_.clear(); /* the previous epoch's calls are all complete */
    rank_.store(worldRank, std::memory_order_relaxed);
    worldSize_ = worldSize;
    names_.assign((size_t)worldSize, std::string());
    base_.assign((size_t)worldSize * kSagGatherAxes, 0);
    devs_.assign((size_t)worldSize, 0);

    nixl_blob_t md;
    nixl_status_t ns = agent_->getLocalMD(md);
    NCCL_M2N_CHECK_ARG(ns == NIXL_SUCCESS, worldRank, "view/nixl: getLocalMD failed (%d)", (int)ns);
    PeerHeader h{};
    h.rank = worldRank;
    h.dev = cudaDev_;
    for (int a = 0; a < kSagGatherAxes; a++) {
      h.base[a] = gather_ == nullptr ? 0 : reinterpret_cast<uint64_t>(gather_) + (uint64_t)a * gatherAxisBytes_;
    }
    h.mdLen = md.size();
    std::string mine(sizeof(h), '\0');
    memcpy(mine.data(), &h, sizeof(h));
    mine += md;
    std::vector<std::string> all;
    const double tExchange = nowUs();
    NCCL_M2N_CHECK(exchange(mine, nullptr, &all));
    const double tLoadedStart = nowUs();
    NCCL_M2N_CHECK_ARG(all.size() == (size_t)worldSize, worldRank, "view/nixl: exchange returned %zu of %d blobs",
                       all.size(), worldSize);
    for (int r = 0; r < worldSize; r++) {
      if (r == worldRank) continue;
      const std::string& blob = all[(size_t)r];
      PeerHeader ph{};
      NCCL_M2N_CHECK_ARG(blob.size() >= sizeof(ph), worldRank, "view/nixl: short metadata from rank %d", r);
      memcpy(&ph, blob.data(), sizeof(ph));
      NCCL_M2N_CHECK_ARG(ph.rank == r && blob.size() == sizeof(ph) + ph.mdLen, worldRank,
                         "view/nixl: malformed metadata from rank %d", r);
      std::string name;
      ns = agent_->loadRemoteMD(blob.substr(sizeof(ph)), name);
      NCCL_M2N_CHECK_ARG(ns == NIXL_SUCCESS, worldRank, "view/nixl: loadRemoteMD of rank %d failed (%d)", r, (int)ns);
      names_[(size_t)r] = name;
      for (int a = 0; a < kSagGatherAxes; a++) base_[(size_t)r * kSagGatherAxes + (size_t)a] = ph.base[a];
      devs_[(size_t)r] = ph.dev;
    }
    RESHARD_DEBUG(worldRank, "view/nixl: bound to %d ranks (%zu-byte gather regions)", worldSize, gatherAxisBytes_);
    boundSig_ = worldSig;
    RESHARD_INFO(worldRank, "VIEW-BIND: invalidate=%.3f ms local-prep=%.3f ms exchange=%.3f ms load-peers=%.3f ms total=%.3f ms",
                 (tInvalidated - tBind) / 1e3, (tExchange - tInvalidated) / 1e3,
                 (tLoadedStart - tExchange) / 1e3, (nowUs() - tLoadedStart) / 1e3, (nowUs() - tBind) / 1e3);
    return ncclSuccess;
  }

  char* gatherRegion(int axis) const override {
    return gather_ == nullptr ? nullptr : gather_ + (size_t)axis * gatherAxisBytes_;
  }

  uint64_t peerGatherBase(int peer, int axis) const override {
    return base_[(size_t)peer * kSagGatherAxes + (size_t)axis];
  }

  ncclResult_t lane(const std::string& key, int* out) override {
    auto it = laneByKey_.find(key);
    if (it != laneByKey_.end()) {
      *out = it->second;
      return ncclSuccess;
    }
    NCCL_M2N_CHECK_ARG(numLanes_ < kSagMaxLanes, rank(), "view/nixl: more than %d lanes", kSagMaxLanes);
    *out = numLanes_++;
    laneByKey_[key] = *out;
    lanes_[*out].key = key;
    return ncclSuccess;
  }

  ncclResult_t packRegion(int lane, size_t bytes, char** out) override {
    LaneState& l = lanes_[lane];
    if (l.pack == nullptr) {
      l.packBytes = roundUp(std::max<size_t>(bytes, 1), kRegionAlign);
      NCCL_M2N_CUDACHECK(cudaMalloc(reinterpret_cast<void**>(&l.pack), l.packBytes));
      NCCL_M2N_CHECK(registerVram(l.pack, l.packBytes, rank()));
    }
    NCCL_M2N_CHECK_ARG(bytes <= l.packBytes, rank(), "view/nixl: lane %s needs %zu bytes of pack staging, has %zu",
                       l.key.c_str(), bytes, l.packBytes);
    *out = l.pack;
    return ncclSuccess;
  }

  ncclResult_t beginCall(const LaneCallInfo& info) override {
    NCCL_M2N_CHECK(checkFailed(rank()));
    LaneState& l = lanes_[info.lane];
    l.call = info;
    {
      /* The thread may not drop the call's credits while a lane still has
       * rounds to come: between two lanes of one call this thread can see no
       * active round at all, and the first packRegion of a lane (a cudaMalloc
       * and a NIXL registration) holds the main thread for milliseconds. */
      std::lock_guard<std::mutex> lk(mu_);
      openCalls_[info.callSeq]++;
    }
    if (info.isDst && info.rounds > 0) {
      std::vector<CallTokens>& cts = callTokens_[info.callSeq];
      cts.erase(std::remove_if(cts.begin(), cts.end(), [&](const CallTokens& c) { return c.lane == info.lane; }),
                cts.end());
      cts.push_back(CallTokens{info.lane, l.tokenBase, (uint32_t)info.rounds, (uint32_t)info.firstRound});
    }
    if (info.isDst) {
      NCCL_M2N_CHECK_ARG(info.numSlots >= 1 && info.numSlots <= kPipeSagMaxSlots, rank(),
                         "view/nixl: %d gather slots (1..%d)", info.numSlots, kPipeSagMaxSlots);
      NCCL_M2N_CHECK_ARG(info.rounds <= easlnixl::kCreditRoundsMask, rank(), "view/nixl: %zu rounds in one call",
                         info.rounds);
      /* Slots run on across calls: this call starts on the slot after the
       * last one its predecessor on the lane used. */
      const uint32_t S = (uint32_t)info.numSlots;
      l.callPhase = (uint32_t)(l.slotCursor % S);
      std::vector<uint32_t> prevTok;
      const size_t lead = std::min((size_t)S, info.rounds > info.firstRound ? info.rounds - info.firstRound : 0);
      for (size_t i = 0; i < lead; i++) prevTok.push_back(l.slotLastTok[(l.callPhase + info.firstRound + i) % S]);
      for (size_t m = info.firstRound; m < info.rounds; m++) l.slotLastTok[(l.callPhase + m) % S] = token(info.lane, m);
      if (info.rounds > info.firstRound && !info.creditPeers.empty()) {
        CreditWork cw;
        cw.lane = info.lane;
        cw.callSeq = info.callSeq;
        cw.firstRound = (uint32_t)info.firstRound;
        cw.firstToken = token(info.lane, info.firstRound);
        cw.rounds = (uint32_t)info.rounds;
        cw.numSlots = S;
        cw.phase = l.callPhase;
        cw.prevTok = std::move(prevTok);
        cw.peers = info.creditPeers;
        enqueue(nullptr, &cw);
      }
    }
    return ncclSuccess;
  }

  ncclResult_t waitToken(int lane, uint32_t tok, cudaStream_t s) override {
    const CUresult cr = cuStreamWaitValue32(reinterpret_cast<CUstream>(s), flagDev(kXfer, lane), tok,
                                            CU_STREAM_WAIT_VALUE_GEQ);
    NCCL_M2N_CHECK_ARG(cr == CUDA_SUCCESS, rank(), "view/nixl: cuStreamWaitValue32 failed (%d)", (int)cr);
    return ncclSuccess;
  }

  size_t slotOf(int lane, size_t m) const override {
    const LaneState& l = lanes_[lane];
    return (l.callPhase + m) % (size_t)std::max(1, l.call.numSlots);
  }

  ncclResult_t postRound(int lane, size_t m, std::vector<LaneSend> sends, int expectedSenders) override {
    const LaneState& l = lanes_[lane];
    RoundWork w;
    w.lane = lane;
    w.callSeq = l.call.callSeq;
    w.m = (uint32_t)m;
    w.token = token(lane, m);
    w.numSlots = (uint32_t)std::max(1, l.call.numSlots);
    w.last = m + 1 == l.call.rounds;
    w.hasSends = !sends.empty();
    for (LaneSend& s : sends) {
      PeerXfer* px = nullptr;
      for (auto& x : w.xfers) {
        if (x.peer == s.peer) px = &x;
      }
      if (px == nullptr) {
        w.xfers.push_back(PeerXfer{});
        px = &w.xfers.back();
        px->peer = s.peer;
      }
      px->pieces.push_back(s);
    }
    std::sort(w.xfers.begin(), w.xfers.end(), [](const PeerXfer& a, const PeerXfer& b) { return a.peer < b.peer; });
    w.expectedSenders = expectedSenders;
    w.recvDone = expectedSenders == 0;
    enqueue(&w, nullptr);
    return ncclSuccess;
  }

  ncclResult_t endCall(int lane) override {
    LaneState& l = lanes_[lane];
    {
      std::lock_guard<std::mutex> lk(mu_);
      const auto it = openCalls_.find(l.call.callSeq);
      if (it != openCalls_.end() && --it->second <= 0) openCalls_.erase(it);
    }
    l.tokenBase += (uint32_t)l.call.rounds;
    if (l.call.isDst) l.slotCursor += l.call.rounds;
    l.call = LaneCallInfo{};
    return checkFailed(rank());
  }

  void finishSubmission(uint64_t callSeq) override {
    std::lock_guard<std::mutex> lk(mu_);
    submittedThrough_ = std::max(submittedThrough_, callSeq);
  }

  /* host-gated work (see SagLaneTransport) */
  uint32_t roundToken(int lane, size_t m) const override { return token(lane, m); }
  bool roundCompleted(int lane, uint32_t tok) const override {
    return easlnixl::tokenGeq(__atomic_load_n(flagHost(kXfer, lane), __ATOMIC_ACQUIRE), tok);
  }
  ncclResult_t markPacked(int lane, uint32_t tok, cudaStream_t s) override { return writeValue(s, kPack, lane, tok); }
  bool roundUnpacked(int lane, uint32_t tok) const override {
    return easlnixl::tokenGeq(__atomic_load_n(flagHost(kUnpack, lane), __ATOMIC_ACQUIRE), tok);
  }
  ncclResult_t markFree(int lane, uint32_t tok, cudaStream_t s) override { return writeValue(s, kFree, lane, tok); }
  ncclResult_t markUnpacked(int lane, uint32_t tok, cudaStream_t s) override {
    return writeValue(s, kUnpack, lane, tok);
  }


  uint64_t laneProgress(int lane) const override {
    uint64_t v = laneTicks_[lane].load(std::memory_order_relaxed);
    for (int c = 0; c < kCounters; c++) v += __atomic_load_n(flagHost(c, lane), __ATOMIC_ACQUIRE);
    return v;
  }

  bool laneError(int lane) const override { return laneErr_[lane].load(std::memory_order_acquire); }

  bool failed() const override { return failed_.load(std::memory_order_acquire); }

  int64_t completedRounds(uint64_t callSeq) const override {
    const auto it = callTokens_.find(callSeq);
    if (it == callTokens_.end() || it->second.empty()) return -1;
    bool complete = true;
    uint32_t slowest = UINT32_MAX;
    for (const CallTokens& ct : it->second) {
      const uint32_t u = __atomic_load_n(flagHost(kUnpack, ct.lane), __ATOMIC_ACQUIRE);
      /* Round m's unpack writes token base + m + 1. */
      uint32_t done = ct.firstRound;
      if (tokenGeq(u, ct.base + ct.firstRound + 1)) done = std::min(ct.rounds, u - ct.base);
      complete = complete && done >= ct.rounds;
      slowest = std::min(slowest, done);
    }
    return complete ? -1 : (int64_t)slowest;
  }

  ncclResult_t abortAll() override {
    abortAtUs_.store(nowUs(), std::memory_order_release);
    aborting_.store(true, std::memory_order_release);
    cv_.notify_one();
    /* Release every stream wait; the work they guarded drains on garbage. */
    releaseAllWaits();
    RESHARD_WARN(rank(), "view/nixl: aborting all transfers for recovery");
    return ncclSuccess;
  }

  ncclResult_t resetAfterAbort(int64_t deadlineMs) override {
    while (pending_.load(std::memory_order_acquire) != 0) {
      NCCL_M2N_CHECK_ARG(nowMs() < deadlineMs, rank(), "view/nixl: aborted transfers did not settle (%d pending)",
                         pending_.load());
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    /* The caller saw every stream go idle, so no GPU wait depends on the
     * counters any more. New tokens start well clear of the old ones. */
    for (int l = 0; l < numLanes_; l++) {
      LaneState& ls = lanes_[l];
      ls.tokenBase += 1u << 20;
      ls.slotLastTok.fill(ls.tokenBase);
      ls.call = LaneCallInfo{};
      for (int c = 0; c < kCounters; c++) __atomic_store_n(flagHost(c, l), ls.tokenBase, __ATOMIC_RELEASE);
      laneErr_[l].store(false, std::memory_order_release);
    }
    callTokens_.clear();
    {
      std::lock_guard<std::mutex> lk(mu_);
      openCalls_.clear();
      submittedThrough_ = 0;
    }
    boundSig_.clear(); /* the next bind after a recovery is always a full one */
    {
      std::lock_guard<std::mutex> lk(mu_);
      errMsg_.clear();
    }
    failed_.store(false, std::memory_order_release);
    aborting_.store(false, std::memory_order_release);
    RESHARD_INFO(rank(), "view/nixl: transport reset after abort");
    return ncclSuccess;
  }

  /* BEGIN source fences (see SagLaneTransport) */
  ncclResult_t postAck(uint64_t key, std::vector<std::pair<int, uint32_t>> lanes, std::vector<int> peers) override {
    {
      std::lock_guard<std::mutex> lk(mu_);
      incomingAcks_.push_back(AckWork{key, std::move(lanes), std::move(peers)});
      pending_.fetch_add(1, std::memory_order_acq_rel);
    }
    cv_.notify_one();
    return checkFailed(rank());
  }
  bool takeAcks(uint64_t key, int expected) override {
    std::lock_guard<std::mutex> lk(mu_);
    const auto it = ackIn_.find(key);
    if (it == ackIn_.end() || it->second < expected) return false;
    ackIn_.erase(it);
    return true;
  }
  /* END source fences */

  /* BEGIN domain-local recovery (see SagLaneTransport) */
  ncclResult_t abortLanes(uint64_t laneMask, const std::vector<int>& peers, int64_t deadlineMs) override {
    if (laneMask == 0) return ncclSuccess;
    {
      std::lock_guard<std::mutex> lk(mu_);
      laneAbortPeers_ = std::set<int>(peers.begin(), peers.end());
      laneAbortAtUs_ = nowUs();
      laneAbortReleased_ = false;
      laneAbortMask_.store(laneMask, std::memory_order_release);
    }
    cv_.notify_one();
    while (laneAbortMask_.load(std::memory_order_acquire) != 0) {
      NCCL_M2N_CHECK_ARG(nowMs() < deadlineMs, rank(), "view/nixl: aborted lanes did not settle");
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    RESHARD_WARN(rank(), "view/nixl: lanes 0x%llx aborted for a domain recovery", (unsigned long long)laneMask);
    return ncclSuccess;
  }

  ncclResult_t resetLanes(uint64_t laneMask) override {
    for (int l = 0; l < numLanes_; l++) {
      if (!(laneMask >> l & 1)) continue;
      LaneState& ls = lanes_[l];
      ls.tokenBase += 1u << 20; /* well clear of the released waits */
      ls.slotLastTok.fill(ls.tokenBase);
      ls.call = LaneCallInfo{};
      for (int c = 0; c < kCounters; c++) __atomic_store_n(flagHost(c, l), ls.tokenBase, __ATOMIC_RELEASE);
      laneErr_[l].store(false, std::memory_order_release);
    }
    for (auto it = callTokens_.begin(); it != callTokens_.end();) {
      auto& cts = it->second;
      cts.erase(std::remove_if(cts.begin(), cts.end(), [&](const CallTokens& c) { return laneMask >> c.lane & 1; }),
                cts.end());
      it = cts.empty() ? callTokens_.erase(it) : std::next(it);
    }
    return ncclSuccess;
  }
  /* END domain-local recovery */

 private:
  struct LaneState {
    std::string key;
    uint32_t tokenBase = 0;
    /* Destinations: gather slots run on across calls. Round m of the current
     * call uses slot (callPhase + m) % numSlots; slotLastTok[b] is the token
     * of the last round given slot b (the base: free). */
    uint64_t slotCursor = 0;
    uint32_t callPhase = 0;
    std::array<uint32_t, kPipeSagMaxSlots> slotLastTok{};
    LaneCallInfo call;
    char* pack = nullptr;
    size_t packBytes = 0;
  };

  /* One per lane the call runs on: a destination with a lane per gather axis
   * has several, and the call has progressed only as far as its slowest. */
  struct CallTokens {
    int lane;
    uint32_t base;
    uint32_t rounds;
    uint32_t firstRound;
  };

  struct PeerXfer {
    int peer = -1;
    std::vector<LaneSend> pieces;
    nixlXferReqH* req = nullptr;
    bool posted = false;
    bool done = false;
    bool failed = false;
  };

  struct RoundWork {
    int lane = 0;
    uint64_t callSeq = 0;
    uint32_t m = 0;
    uint32_t token = 0;
    uint32_t numSlots = 1; /* sources: gather slots per receiver, for the address */
    bool hasSends = false;
    bool last = false;
    std::vector<PeerXfer> xfers;
    int expectedSenders = 0;
    bool recvDone = true;
  };

  double stallDumpUs_ = 15e6; /* NCCL_RESHARD_VIEW_STALL_MS */
  double lastRetireUs_ = 0;   /* progress thread */
  double lastDumpUs_ = 0;
  int inflight_ = 0;       /* writes outstanding across all lanes */

  struct CreditWork {
    int lane = 0;
    uint64_t callSeq = 0;
    uint32_t firstRound = 0;
    uint32_t firstToken = 0;
    uint32_t rounds = 0;
    uint32_t numSlots = 0;
    uint32_t phase = 0;            /* gather slot of round 0, sent with every credit */
    std::vector<uint32_t> prevTok; /* first rounds: token of their slot's previous occupant */
    std::vector<int> peers;
    bool started = false;
    uint32_t sentV = 0;
  };

  struct AckWork {
    uint64_t key = 0;
    std::vector<std::pair<int, uint32_t>> lanes; /* (lane, token) to be unpacked first */
    std::vector<int> peers;
  };

  int rank() const { return rank_.load(std::memory_order_relaxed); }
  uint32_t token(int lane, size_t m) const { return lanes_[lane].tokenBase + (uint32_t)m + 1; }
  uint32_t* flagHost(int counter, int lane) const {
    return reinterpret_cast<uint32_t*>(static_cast<char*>(hostFlags_) +
                                       ((size_t)counter * kSagMaxLanes + (size_t)lane) * 64);
  }
  CUdeviceptr flagDev(int counter, int lane) const {
    return devFlags_ + ((size_t)counter * kSagMaxLanes + (size_t)lane) * 64;
  }

  ncclResult_t writeValue(cudaStream_t s, int counter, int lane, uint32_t v) {
    const CUresult cr = cuStreamWriteValue32(reinterpret_cast<CUstream>(s), flagDev(counter, lane), v, 0);
    NCCL_M2N_CHECK_ARG(cr == CUDA_SUCCESS, rank(), "view/nixl: cuStreamWriteValue32 failed (%d)", (int)cr);
    return ncclSuccess;
  }

  ncclResult_t registerVram(char* ptr, size_t bytes, int logRank) {
    nixl_reg_dlist_t regs(VRAM_SEG);
    regs.addDesc(nixlBlobDesc(reinterpret_cast<uintptr_t>(ptr), bytes, (uint64_t)cudaDev_, ""));
    nixl_opt_args_t args;
    args.backends.push_back(backend_);
    const nixl_status_t ns = agent_->registerMem(regs, &args);
    NCCL_M2N_CHECK_ARG(ns == NIXL_SUCCESS, logRank, "view/nixl: registerMem of %zu bytes failed (%d)", bytes,
                       (int)ns);
    return ncclSuccess;
  }

  void deregister(char* ptr, size_t bytes) {
    if (ptr == nullptr || bytes == 0) return;
    nixl_reg_dlist_t regs(VRAM_SEG);
    regs.addDesc(nixlBlobDesc(reinterpret_cast<uintptr_t>(ptr), bytes, (uint64_t)cudaDev_, ""));
    nixl_opt_args_t args;
    args.backends.push_back(backend_);
    (void)agent_->deregisterMem(regs, &args);
  }

  ncclResult_t checkFailed(int logRank) {
    if (!failed_.load(std::memory_order_acquire)) return ncclSuccess;
    std::lock_guard<std::mutex> lk(mu_);
    NCCL_M2N_FAIL(ncclSystemError, logRank, "view/nixl: %s", errMsg_.c_str());
  }

  void enqueue(RoundWork* w, CreditWork* c) {
    {
      std::lock_guard<std::mutex> lk(mu_);
      if (w != nullptr) incomingRounds_.push_back(std::move(*w));
      if (c != nullptr) incomingCredits_.push_back(std::move(*c));
      pending_.fetch_add(1, std::memory_order_acq_rel);
    }
    cv_.notify_one();
  }

  /* Transport-wide failure: nothing can progress any more. Waits are not
   * released here (that would let healthy lanes run on garbage); the lanes
   * stall and easlViewComplete aborts them together. */
  void fail(const std::string& msg) {
    {
      std::lock_guard<std::mutex> lk(mu_);
      if (errMsg_.empty()) errMsg_ = msg;
    }
    RESHARD_WARN(rank(), "view/nixl: %s", msg.c_str());
    failed_.store(true, std::memory_order_release);
  }

  void laneFail(int lane, const std::string& msg) {
    if (!laneErr_[lane].exchange(true)) RESHARD_WARN(rank(), "view/nixl: lane %d: %s", lane, msg.c_str());
  }

  void stopThread() {
    if (!thread_.joinable()) return;
    {
      std::lock_guard<std::mutex> lk(mu_);
      stop_ = true;
    }
    cv_.notify_one();
    thread_.join();
  }

  /* --- progress thread ------------------------------------------------- */

  void pollNotifs() {
    nixl_notifs_t notifs;
    const nixl_status_t ns = agent_->getNotifs(notifs);
    if (ns != NIXL_SUCCESS && ns != NIXL_IN_PROG) {
      fail("getNotifs failed (status " + std::to_string((int)ns) + ")");
      return;
    }
    for (auto& [agentName, msgs] : notifs) {
      for (const std::string& msg : msgs) {
        char type;
        uint64_t callSeq;
        uint32_t value;
        int32_t from;
        if (!decodeNotif(msg, &type, &callSeq, &value, &from)) continue;
        if (type == kNotifData) {
          dataIn_[{callSeq, value}]++;
        } else if (type == kNotifAck) {
          std::lock_guard<std::mutex> lk(mu_);
          ackIn_[callSeq]++;
        } else if (type == kNotifCredit) {
          uint32_t& c = creditIn_[{from, callSeq}];
          c = std::max(c, easlnixl::laneCreditRounds(value));
          creditPhase_[{from, callSeq}] = easlnixl::laneCreditPhase(value);
        }
      }
    }
  }

  bool sendCredit(const CreditWork& cw, uint32_t v) {
    const std::string msg = encodeNotif(kNotifCredit, cw.callSeq, easlnixl::packLaneCredit(v, cw.phase), rank());
    nixl_opt_args_t args;
    args.backends.push_back(backend_);
    bool ok = true;
    for (int peer : cw.peers) {
      if (agent_->genNotif(names_[(size_t)peer], msg, &args) != NIXL_SUCCESS) ok = false;
    }
    if (!ok) laneFail(cw.lane, "a credit could not be sent");
    return ok;
  }

  /* Returns true when the ack is sent (or could not be: its source then keeps its data until the commit). */
  bool progressAck(const AckWork& a) {
    for (const auto& [lane, tok] : a.lanes) {
      if (!tokenGeq(__atomic_load_n(flagHost(kUnpack, lane), __ATOMIC_ACQUIRE), tok)) return false;
    }
    /* abortAll stores aborting_ before releasing the waits, so a flag that garbage drained past shows it. */
    if (aborting_.load(std::memory_order_acquire)) return false;
    const std::string msg = encodeNotif(kNotifAck, a.key, 0, rank());
    nixl_opt_args_t args;
    args.backends.push_back(backend_);
    for (int peer : a.peers) {
      if (agent_->genNotif(names_[(size_t)peer], msg, &args) != NIXL_SUCCESS) {
        RESHARD_WARN(rank(), "view/nixl: a fence ack to rank %d could not be sent", peer);
      }
    }
    return true;
  }

  /* Returns true when the credit work is finished. */
  bool progressCredit(CreditWork& cw) {
    /* A call's first rounds reuse slots whose previous occupant may belong to
     * the lane's previous call; each waits for that round's full unpack
     * (kUnpack: slot layouts differ between calls, so its landing part being
     * free is not enough). Later rounds reuse this call's own slots and only
     * need the landing part free (kFree, written no later than kUnpack). The
     * credit is cumulative, so it covers the leading run of grantable rounds.
     * Nothing waits for the previous call as a whole, so this call's first
     * rounds go out while that call's last ones are still in flight. */
    const uint32_t unpackedAll = __atomic_load_n(flagHost(kUnpack, cw.lane), __ATOMIC_ACQUIRE);
    const uint32_t unpacked = __atomic_load_n(flagHost(kFree, cw.lane), __ATOMIC_ACQUIRE);
    size_t lead = 0;
    while (lead < cw.prevTok.size() && tokenGeq(unpackedAll, cw.prevTok[lead])) lead++;
    if (!cw.started) {
      if (lead == 0) return false;
      cw.started = true;
      cw.sentV = cw.firstRound;
    }
    uint32_t done = cw.firstRound;
    if (tokenGeq(unpacked, cw.firstToken)) done = std::min(cw.rounds, cw.firstRound + (unpacked - cw.firstToken + 1));
    uint32_t v = cw.firstRound + (uint32_t)lead;
    if (lead == cw.prevTok.size()) v = std::max(v, std::min(cw.rounds, done + cw.numSlots));
    if (v > cw.sentV) {
      cw.sentV = v;
      sendCredit(cw, v);
    }
    return cw.sentV >= cw.rounds;
  }

  void postXfer(const RoundWork& w, PeerXfer& x) {
    /* The receiver named its gather slot phase with the credit this post
     * waited for: round m goes to slot (phase + m) % numSlots. */
    const auto ph = creditPhase_.find({x.peer, w.callSeq});
    const uint64_t slot = ((ph == creditPhase_.end() ? 0u : ph->second) + w.m) % w.numSlots;
    nixl_xfer_dlist_t local(VRAM_SEG);
    nixl_xfer_dlist_t remote(VRAM_SEG);
    for (const LaneSend& s : x.pieces) {
      local.addDesc(nixlBasicDesc(reinterpret_cast<uintptr_t>(s.buf), s.len, (uint64_t)cudaDev_));
      remote.addDesc(nixlBasicDesc((uintptr_t)(s.remoteBase + slot * s.slotStride + s.inSlotOffset), s.len,
                                   (uint64_t)devs_[(size_t)x.peer]));
    }
    nixl_opt_args_t args;
    args.backends.push_back(backend_);
    args.notif = encodeNotif(kNotifData, w.callSeq, w.m, rank());
    x.posted = true;
    inflight_++;
    nixl_status_t ns = agent_->createXferReq(NIXL_WRITE, local, remote, names_[(size_t)x.peer], x.req, &args);
    if (ns == NIXL_SUCCESS) ns = agent_->postXferReq(x.req);
    if (ns == NIXL_SUCCESS) {
      agent_->releaseXferReq(x.req);
      x.req = nullptr;
      x.done = true;
      inflight_--;
    } else if (ns != NIXL_IN_PROG) {
      if (x.req != nullptr) agent_->releaseXferReq(x.req);
      x.req = nullptr;
      x.failed = true;
      inflight_--;
      laneFail(w.lane, "write to rank " + std::to_string(x.peer) + " failed (status " + std::to_string((int)ns) + ")");
    }
  }

  /* Abort: let posted writes land (bounded), then drop every lane's work. */
  bool settleAndDrop(std::deque<CreditWork>& credits) {
    const bool giveUp = nowUs() - abortAtUs_.load(std::memory_order_acquire) > kSettleUs;
    bool settled = true;
    for (auto& lane : active_) {
      for (auto& w : lane) {
        for (auto& x : w.xfers) {
          if (x.req == nullptr) continue;
          if (!giveUp && agent_->getXferStatus(x.req) == NIXL_IN_PROG) {
            settled = false;
            continue;
          }
          agent_->releaseXferReq(x.req);
          x.req = nullptr;
        }
      }
    }
    if (!settled) return false;
    inflight_ = 0; /* dropped work is never reaped, so the counter would drift */
    size_t n = credits.size();
    for (auto& lane : active_) {
      n += lane.size();
      lane.clear();
    }
    credits.clear();
    n += acks_.size();
    acks_.clear();
    {
      std::lock_guard<std::mutex> lk(mu_);
      ackIn_.clear();
    }
    creditIn_.clear();
    creditPhase_.clear();
    creditGc_.clear();
    dataIn_.clear();
    if (n > 0) pending_.fetch_sub((int)n, std::memory_order_acq_rel);
    return true;
  }

  /* BEGIN domain-local recovery: settleAndDrop for the masked lanes only. Their
   * waits are released once, first, so their GPU work drains; from then on
   * this thread no longer advances them, and the other lanes run on. */
  bool settleAndDropLanes(uint64_t mask, std::deque<CreditWork>& credits) {
    if (!laneAbortReleased_) {
      for (int l = 0; l < kSagMaxLanes; l++) {
        if (!(mask >> l & 1)) continue;
        uint32_t* f = flagHost(kXfer, l);
        __atomic_store_n(f, __atomic_load_n(f, __ATOMIC_ACQUIRE) + (1u << 30), __ATOMIC_RELEASE);
      }
      laneAbortReleased_ = true;
    }
    const bool giveUp = nowUs() - laneAbortAtUs_ > kSettleUs;
    bool settled = true;
    for (int l = 0; l < kSagMaxLanes; l++) {
      if (!(mask >> l & 1)) continue;
      for (auto& w : active_[l]) {
        for (auto& x : w.xfers) {
          if (x.req == nullptr) continue;
          if (!giveUp && agent_->getXferStatus(x.req) == NIXL_IN_PROG) {
            settled = false;
            continue;
          }
          agent_->releaseXferReq(x.req);
          x.req = nullptr;
          inflight_--;
        }
      }
    }
    if (!settled) return false;
    std::set<uint64_t> rxCalls; /* calls whose data notifications are moot now */
    std::set<uint64_t> txCalls; /* calls whose credits from `peers` are moot now */
    size_t n = 0;
    for (int l = 0; l < kSagMaxLanes; l++) {
      if (!(mask >> l & 1)) continue;
      for (const auto& w : active_[l]) {
        if (w.expectedSenders > 0) rxCalls.insert(w.callSeq);
        if (w.hasSends) txCalls.insert(w.callSeq);
      }
      n += active_[l].size();
      active_[l].clear();
    }
    for (auto it = credits.begin(); it != credits.end();) {
      if (!(mask >> it->lane & 1)) {
        ++it;
        continue;
      }
      rxCalls.insert(it->callSeq);
      it = credits.erase(it);
      n++;
    }
    for (auto it = acks_.begin(); it != acks_.end();) {
      bool masked = false;
      for (const auto& lt : it->lanes) masked = masked || (mask >> lt.first & 1);
      if (!masked) {
        ++it;
        continue;
      }
      it = acks_.erase(it); /* its lanes restart with fresh tokens: the old ones would pass at once */
      n++;
    }
    std::set<int> peers;
    {
      std::lock_guard<std::mutex> lk(mu_);
      peers = laneAbortPeers_;
    }
    /* Only the dropped calls' credits: a peer of an aborted lane (every replica,
     * for a replicated tensor) may still owe or hold credits for a healthy lane's call. */
    auto moot = [&](const std::pair<int, uint64_t>& k) { return peers.count(k.first) && txCalls.count(k.second); };
    for (auto c = creditIn_.begin(); c != creditIn_.end();) c = moot(c->first) ? creditIn_.erase(c) : std::next(c);
    for (auto c = creditPhase_.begin(); c != creditPhase_.end();) c = moot(c->first) ? creditPhase_.erase(c) : std::next(c);
    for (auto d = dataIn_.begin(); d != dataIn_.end();) d = rxCalls.count(d->first.first) ? dataIn_.erase(d) : std::next(d);
    if (n > 0) pending_.fetch_sub((int)n, std::memory_order_acq_rel);
    return true;
  }
  /* END domain-local recovery */

  void releaseAllWaits() {
    for (int l = 0; l < kSagMaxLanes; l++) {
      uint32_t* f = flagHost(kXfer, l);
      __atomic_store_n(f, __atomic_load_n(f, __ATOMIC_ACQUIRE) + (1u << 30), __ATOMIC_RELEASE);
    }
  }

  /* NCCL_RESHARD_VIEW_STALL_MS (default 15000, 0 disables): when nothing has
   * retired for that long while work is queued, say what every lane waits on.
   * The view path's own stall watchdog cannot cover this -- the main thread
   * blocks in a CUDA launch long before it reaches waitLocal, so without this
   * a deadlock here is completely silent. */
  void dumpStall(const std::deque<CreditWork>& credits) {
    const int me = rank();
    RESHARD_WARN(me, "view/nixl: nothing retired for %.1f s, inflight %d -- lane state follows",
                 (nowUs() - lastRetireUs_) / 1e6, inflight_);
    {
      std::lock_guard<std::mutex> lk(mu_);
      std::string s;
      for (const auto& [cs, n] : openCalls_) s += " 0x" + std::to_string(cs) + ":" + std::to_string(n);
      RESHARD_WARN(me, "view/nixl:   lanes with the call still open (callSeq:lanes)%s", s.empty() ? " none" : s.c_str());
    }
    for (int l = 0; l < kSagMaxLanes; l++) {
      const auto& lane = active_[(size_t)l];
      if (lane.empty()) continue;
      const uint32_t packed = __atomic_load_n(flagHost(kPack, l), __ATOMIC_ACQUIRE);
      RESHARD_WARN(me, "view/nixl:   lane %d '%s': %zu queued, pack=%u xfer=%u unpack=%u free=%u", l,
                   lanes_[l].key.c_str(), lane.size(), packed,
                   __atomic_load_n(flagHost(kXfer, l), __ATOMIC_ACQUIRE),
                   __atomic_load_n(flagHost(kUnpack, l), __ATOMIC_ACQUIRE),
                   __atomic_load_n(flagHost(kFree, l), __ATOMIC_ACQUIRE));
      int shown = 0;
      for (const RoundWork& w : lane) {
        if (shown++ >= 2) break;
        const auto d = dataIn_.find({w.callSeq, w.m});
        RESHARD_WARN(me,
                     "view/nixl:     call %llu round %u tok %u: sends=%d packed=%d expect=%d have=%d recvDone=%d",
                     (unsigned long long)w.callSeq, w.m, w.token, (int)w.hasSends, (int)tokenGeq(packed, w.token),
                     w.expectedSenders, d == dataIn_.end() ? 0 : d->second, (int)w.recvDone);
        for (const PeerXfer& x : w.xfers) {
          const auto c = creditIn_.find({x.peer, w.callSeq});
          const std::string cr = c == creditIn_.end() ? std::string("none") : std::to_string(c->second);
          RESHARD_WARN(me, "view/nixl:       peer %d: posted=%d done=%d failed=%d credit=%s", x.peer, (int)x.posted,
                       (int)x.done, (int)x.failed, cr.c_str());
        }
      }
    }
    for (const CreditWork& cw : credits) {
      RESHARD_WARN(me, "view/nixl:   credit lane %d call %llu: first=%u rounds=%u sentV=%u started=%d prevTok=%u",
                   cw.lane, (unsigned long long)cw.callSeq, cw.firstRound, cw.rounds, cw.sentV, (int)cw.started,
                   cw.prevTok.empty() ? 0u : cw.prevTok[0]);
    }
    fflush(stdout);
  }

  void progressLoop() {
    std::deque<CreditWork> credits;
    bool released = false;
    while (true) {
      bool idle = credits.empty() && acks_.empty();
      for (const auto& lane : active_) idle = idle && lane.empty();
      {
        std::unique_lock<std::mutex> lk(mu_);
        if (idle && incomingRounds_.empty() && incomingCredits_.empty() && incomingAcks_.empty() && !stop_) {
          cv_.wait_for(lk, std::chrono::milliseconds(10));
        }
        if (stop_) return;
        if (!incomingRounds_.empty() || !incomingCredits_.empty()) lastRetireUs_ = nowUs();
        for (auto& w : incomingRounds_) active_[(size_t)w.lane].push_back(std::move(w));
        incomingRounds_.clear();
        for (auto& c : incomingCredits_) credits.push_back(std::move(c));
        incomingCredits_.clear();
        for (auto& a : incomingAcks_) acks_.push_back(std::move(a));
        incomingAcks_.clear();
      }
      /* domain-local recovery: the masked lanes stop advancing; the rest run on. */
      const uint64_t laneAbort = laneAbortMask_.load(std::memory_order_acquire);
      if (laneAbort != 0 && settleAndDropLanes(laneAbort, credits)) {
        laneAbortMask_.store(0, std::memory_order_release);
      }
      if (aborting_.load(std::memory_order_acquire)) {
        /* abortAll() released the waits, but this thread may have stored an
         * older token since; once it sees the abort it stores none, so
         * releasing once more here is final. */
        if (!released) {
          releaseAllWaits();
          released = true;
        }
        pollNotifs();
        if (!settleAndDrop(credits)) std::this_thread::yield();
        continue;
      }
      released = false;
      if (failed_.load(std::memory_order_acquire)) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
        continue;
      }
      pollNotifs();

      for (auto it = credits.begin(); it != credits.end();) {
        if (laneAbort >> it->lane & 1) {
          ++it;
          continue;
        }
        if (progressCredit(*it)) {
          it = credits.erase(it);
          pending_.fetch_sub(1, std::memory_order_acq_rel);
        } else {
          ++it;
        }
      }

      for (auto it = acks_.begin(); it != acks_.end();) {
        bool masked = false;
        for (const auto& lt : it->lanes) masked = masked || (laneAbort >> lt.first & 1);
        if (!masked && progressAck(*it)) {
          it = acks_.erase(it);
          pending_.fetch_sub(1, std::memory_order_acq_rel);
        } else {
          ++it;
        }
      }

      for (int l = 0; l < kSagMaxLanes; l++) {
        auto& lane = active_[(size_t)l];
        if (lane.empty() || (laneAbort >> l & 1)) continue;
        const uint32_t packed = __atomic_load_n(flagHost(kPack, l), __ATOMIC_ACQUIRE);
        for (RoundWork& w : lane) {
          if (w.hasSends && tokenGeq(packed, w.token)) {
            for (PeerXfer& x : w.xfers) {
              if (x.posted) continue;
              const auto c = creditIn_.find({x.peer, w.callSeq});
              if (c == creditIn_.end() || c->second <= w.m) continue;
              postXfer(w, x);
            }
          }
          for (PeerXfer& x : w.xfers) {
            if (!x.posted || x.done || x.failed || x.req == nullptr) continue;
            const nixl_status_t ns = agent_->getXferStatus(x.req);
            if (ns == NIXL_SUCCESS) {
              agent_->releaseXferReq(x.req);
              x.req = nullptr;
              x.done = true;
              inflight_--;
            } else if (ns != NIXL_IN_PROG) {
              agent_->releaseXferReq(x.req);
              x.req = nullptr;
              x.failed = true;
              inflight_--;
              laneFail(l, "transfer to rank " + std::to_string(x.peer) + " failed (status " +
                              std::to_string((int)ns) + ")");
            }
          }
          if (!w.recvDone) {
            const auto d = dataIn_.find({w.callSeq, w.m});
            if (d != dataIn_.end() && d->second >= w.expectedSenders) {
              dataIn_.erase(d);
              w.recvDone = true;
            }
          }
        }
        /* The lane's rounds complete in order; a failed write keeps its round
         * (and so only this lane) waiting until the abort. */
        while (!lane.empty()) {
          RoundWork& w = lane.front();
          bool sent = true;
          for (const PeerXfer& x : w.xfers) sent = sent && x.done;
          if (!sent || !w.recvDone) break;
          __atomic_store_n(flagHost(kXfer, l), w.token, __ATOMIC_RELEASE);
          if (w.last) creditGc_.insert(w.callSeq);
          laneTicks_[l].fetch_add(1, std::memory_order_relaxed);
          lastRetireUs_ = nowUs();
          lane.pop_front();
          pending_.fetch_sub(1, std::memory_order_acq_rel);
        }
      }
      /* A call's credits are shared by every lane that writes to one of its
       * peers, so a lane finishing the call cannot drop them: a source with one
       * lane per destination shard (what a TP-sharded destination gives) would
       * lose the credits its other lanes are still waiting on, and -- the
       * destination having already granted its last round -- never get them
       * again. Drop them once no lane has a round of the call left. */
      for (auto g = creditGc_.begin(); g != creditGc_.end();) {
        bool busy = false;
        {
          std::lock_guard<std::mutex> lk(mu_);
          busy = *g > submittedThrough_ || openCalls_.count(*g) != 0;
          for (const RoundWork& w : incomingRounds_) {
            if (w.callSeq == *g) { busy = true; break; }
          }
        }
        for (const auto& lane : active_) {
          if (busy) break;
          for (const RoundWork& w : lane) {
            if (w.callSeq == *g) { busy = true; break; }
          }
          if (busy) break;
        }
        if (busy) { ++g; continue; }
        for (auto c = creditIn_.begin(); c != creditIn_.end();) {
          c = c->first.second == *g ? creditIn_.erase(c) : std::next(c);
        }
        for (auto c = creditPhase_.begin(); c != creditPhase_.end();) {
          c = c->first.second == *g ? creditPhase_.erase(c) : std::next(c);
        }
        g = creditGc_.erase(g);
      }
      if (!idle && stallDumpUs_ > 0) {
        const double now = nowUs();
        if (lastRetireUs_ <= 0) lastRetireUs_ = now;
        if (now - lastRetireUs_ > stallDumpUs_ && now - lastDumpUs_ > stallDumpUs_) {
          lastDumpUs_ = now;
          dumpStall(credits);
        }
      }
      std::this_thread::yield();
    }
  }

  int cudaDev_;
  int id_;
  std::string name_;
  std::string backendType_;
  size_t maxRound_ = 0;
  std::unique_ptr<nixlAgent> agent_;
  nixlBackendH* backend_ = nullptr;

  /* Main thread only (the thread reads peer tables only while posting, and
   * they change only in bind(), with nothing outstanding). */
  LaneState lanes_[kSagMaxLanes];
  int numLanes_ = 0;
  std::map<std::string, int> laneByKey_;
  std::unordered_map<uint64_t, std::vector<CallTokens>> callTokens_;
  char* gather_ = nullptr;
  size_t gatherCap_ = 0;
  size_t gatherAxisBytes_ = 0;
  int worldSize_ = 0;
  std::string boundSig_; /* world of the last full bind; empty = none */
  std::vector<std::string> names_;
  std::vector<uint64_t> base_;
  std::vector<int> devs_;
  std::atomic<int> rank_{-1};

  void* hostFlags_ = nullptr;
  CUdeviceptr devFlags_ = 0;

  /* Shared with the progress thread. */
  std::mutex mu_;
  std::condition_variable cv_;
  bool stop_ = false;
  std::vector<RoundWork> incomingRounds_;
  std::vector<CreditWork> incomingCredits_;
  std::vector<AckWork> incomingAcks_;
  /* fence key -> acks received (sources). shortcut: keys a source never takes (abandoned fences) stay until
   * the next global abort, a few per lost fence; evict by epoch if that ever matters. */
  std::map<uint64_t, int> ackIn_;
  std::atomic<int> pending_{0};
  std::atomic<bool> failed_{false};
  std::atomic<bool> aborting_{false};
  std::atomic<double> abortAtUs_{0};
  std::atomic<bool> laneErr_[kSagMaxLanes];
  std::atomic<uint64_t> laneTicks_[kSagMaxLanes];
  std::string errMsg_;
  std::thread thread_;
  /* domain-local recovery: set by abortLanes (under mu_, before the mask),
   * cleared by the thread once the masked lanes are dropped. */
  std::atomic<uint64_t> laneAbortMask_{0};
  std::set<int> laneAbortPeers_;
  double laneAbortAtUs_ = 0;
  bool laneAbortReleased_ = false; /* progress thread */

  /* Progress thread only. */
  std::map<uint64_t, int> openCalls_; /* callSeq -> lanes between beginCall and endCall (mu_) */
  std::deque<RoundWork> active_[kSagMaxLanes];
  std::deque<AckWork> acks_;
  uint64_t submittedThrough_ = 0; /* mu_: protects gaps between lanes and incoming rounds */
  std::map<std::pair<int, uint64_t>, uint32_t> creditIn_;   /* (peer, callSeq) -> rounds granted */
  std::map<std::pair<int, uint64_t>, uint32_t> creditPhase_; /* (peer, callSeq) -> receiver's slot phase */
  std::set<uint64_t> creditGc_;                            /* calls whose credits may go once idle */
  /* (callSeq, m) -> senders done. No lane in the key, and none needed: a
   * notification names only the call and the round, and a call's axis fixes
   * one destination lane, so a rank's lanes never share a callSeq here. */
  std::map<std::pair<uint64_t, uint32_t>, int> dataIn_;
};

}  // namespace

ncclResult_t createSagNixlLaneTransport(int cudaDev, int id, std::unique_ptr<SagLaneTransport>* out) {
  std::unique_ptr<SagNixlLaneTransport> t(new SagNixlLaneTransport(cudaDev, id));
  NCCL_M2N_CHECK(t->init());
  *out = std::move(t);
  return ncclSuccess;
}

#endif /* EASL_WITH_NIXL */
