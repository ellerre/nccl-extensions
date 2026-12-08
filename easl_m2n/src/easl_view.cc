/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * See LICENSE.txt for more license information.
 ************************************************************************/

/*************************************************************************
 * Per-version views and the view path of SCATTER_ALLGATHER:
 * easlViewAcquire / GetInfo / Complete / Release, and the routing, replica
 * comms, metadata exchange and failure recovery behind easlReshardView.
 *
 * View. Source rank 0 waits for all sources, snapshots the members and
 * publishes views/<epoch>; everyone else waits for that key. The view world
 * is the sources (ranks [0, S)) followed by the members sorted by
 * (replicaId, rankInReplica), each identified by (replicaId, rankInReplica,
 * lease) so a restarted process is a new member. An epoch is a version plus
 * a recovery generation: (version << 8) | generation.
 *
 * Transport. One lane pipeline (SagViewExec, reshard_sag_view.cc) per
 * membership handle, bound to each epoch's world; its NIXL metadata goes
 * through etcd (x/<epoch>/<seq>/<rank>) instead of a parent comm. Each
 * destination replica set is fed by its own lanes, so a failed GPU stalls
 * only the flows into its set while everything else runs to the end. Call
 * sequence numbers are (epoch << 20) | call index, so they agree across the
 * view and keep increasing.
 *
 * Replica comms. A replica set is identified by its lineage: the axis of
 * the replica mesh that shards the tensor, how many shards it has, and the
 * shard index on it -- the count included so that tensors sharded different
 * ways over one mesh never share a lineage (see lineageOf). Its
 * replicas are ordered like the view, which is also their comm rank. When
 * a lineage's member set changes, every member reads the record of the set
 * it was last formed for (comms/<lineage>/rec/<epoch>) and they agree on:
 *   - shrink (ncclCommShrink) by the survivors, when members left;
 *   - grow (ncclCommGrow), when members joined and sort after the survivors;
 *   - a new comm (ncclCommInitRank) otherwise.
 * Shrink keeps the survivors' order and grow appends, so the comm rank stays
 * equal to the view order. The ncclUniqueId for grow or a new comm goes
 * through comms/<lineage>/uid/<epoch>.
 *
 * Failures (easlViewComplete). Every call of a version is recorded. Each
 * GPU waits until each of its lanes has finished or stalled (no progress for
 * stallTimeoutMs, a write error, or an error of its replica comm), so the
 * healthy flows complete before anything is reported. It then reports
 * rep/<epoch>/<rank>: per call, the rounds it had fully unpacked if that
 * call is unfinished here. Source rank 0 collects the reports of all GPUs
 * whose lease is still alive and publishes dec/<epoch>:
 *   commit   every surviving GPU has everything;
 *   recover  for each (call, shard) whose replica set lost a GPU and is
 *            unfinished: resume at the first round a survivor lacks;
 *   abort    a source died, a shard lost its last replica, or a stall that
 *            no failure explains.
 * To recover, every GPU aborts what is still in flight (only the stalled
 * lanes), revokes the replica comms that contain a dead GPU, waits for its
 * streams to drain, resets the transport, binds the next epoch and replays
 * just those (call, shard) pairs; the affected comms are shrunk on the way.
 * The barrier then repeats for the new epoch.
 ************************************************************************/

#include <algorithm>
#include <array>
#include <chrono>
#include <climits>
#include <cstring>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <new>
#include <set>
#include <string>
#include <thread>
#include <unordered_set>
#include <vector>

#include <nlohmann/json.hpp>

#include "easl_m2n.h"
#include "easl_membership_internal.h"
#include "easl_view_internal.h"
#include "m2n_checks.h"
#include "m2n_etcd.h"
#include "m2n_log.h"
#include "m2n_nvtx.h"
#include "reshard_internal.h"
#include "reshard_sag_view.h"

using json = nlohmann::json;

namespace {

constexpr int kEpochChars = 20;
constexpr int kSeqChars = 8;
constexpr int kGenerationBits = 8;    /* recovery generations per version */
constexpr int kCallIndexBits = 20;    /* calls per epoch */
constexpr uint64_t kKeepVersions = 4; /* versions whose keys stay in etcd */
constexpr uint64_t kMaxVersion = (1ULL << (64 - kCallIndexBits - kGenerationBits)) - 1;

uint64_t epochOf(uint64_t version, uint64_t generation) {
  return (version << kGenerationBits) | generation;
}

struct MemberId {
  uint64_t replicaId = 0;
  int rankInReplica = 0;
  int64_t lease = 0;
  bool operator==(const MemberId& o) const {
    return replicaId == o.replicaId && rankInReplica == o.rankInReplica && lease == o.lease;
  }
  bool operator<(const MemberId& o) const {
    if (replicaId != o.replicaId) return replicaId < o.replicaId;
    if (rankInReplica != o.rankInReplica) return rankInReplica < o.rankInReplica;
    return lease < o.lease;
  }
};

json memberJson(const MemberId& id) {
  return json::array({id.replicaId, id.rankInReplica, id.lease});
}

bool parseMemberJson(const json& j, MemberId* id) {
  if (!j.is_array() || j.size() != 3 || (!j[0].is_number_unsigned() && !j[0].is_number_integer())) return false;
  id->replicaId = j[0].get<uint64_t>();
  id->rankInReplica = j[1].get<int>();
  id->lease = j[2].get<int64_t>();
  return true;
}

ncclResult_t parseMembers(const json& arr, std::vector<MemberId>* out) {
  out->clear();
  if (!arr.is_array()) return ncclRemoteError;
  for (const json& e : arr) {
    MemberId id;
    if (!parseMemberJson(e, &id)) return ncclRemoteError;
    out->push_back(id);
  }
  return ncclSuccess;
}

int64_t nowMs() {
  return membershipNowMs();
}

/* Sleep with the M2N API lock released. */
void sleepUnlocked(int ms) {
  M2nApiUnlock apiUnlock;
  std::this_thread::sleep_for(std::chrono::milliseconds(ms));
}

}  // namespace

struct easlView {
  easlMembership* m = nullptr;
  uint64_t version = 0;
  uint64_t generation = 0;           /* recoveries so far */
  std::vector<int64_t> sourceLeases; /* by source rank */
  std::vector<MemberId> members;     /* sorted by (replicaId, rankInReplica) */
  int viewRank = -1;
  int isolationAxes = 0; /* the version's isolation domains (mask over the replica mesh), from the view */
  uint64_t deathsBase = 0; /* liveness deaths already seen when this epoch began */
  uint64_t epoch() const { return epochOf(version, generation); }
};

namespace {

/* Live views, so a stale or foreign pointer is rejected. */
std::mutex gViewsMu;
std::unordered_set<easlView*> gViews;

/* ---------------------------------------------------------------- keys */

std::string jobKey(const easlMembership* m, const char* dir) {
  return m->jobRoot + "/" + dir + "/";
}

std::string epochKey(const easlMembership* m, const char* dir, uint64_t epoch) {
  return jobKey(m, dir) + membershipNum(epoch, kEpochChars);
}

/* ---------------------------------------------------------------- views */

ncclResult_t parseView(easlMembership* m, uint64_t version, const std::string& text, easlView* v) {
  json j = json::parse(text, nullptr, false);
  NCCL_M2N_CHECK_ARG(j.is_object() && j.contains("sources") && j.contains("members"), -1,
                     "easlViewAcquire: malformed view %llu: %.200s", (unsigned long long)version, text.c_str());
  v->m = m;
  v->version = version;
  v->generation = 0;
  v->sourceLeases.clear();
  for (const json& l : j["sources"]) v->sourceLeases.push_back(l.get<int64_t>());
  NCCL_M2N_CHECK_ARG(parseMembers(j["members"], &v->members) == ncclSuccess, -1,
                     "easlViewAcquire: malformed members in view %llu", (unsigned long long)version);
  NCCL_M2N_CHECK_ARG((int)v->sourceLeases.size() == m->sourceCount, -1,
                     "easlViewAcquire: view %llu lists %zu sources, the job has %d", (unsigned long long)version,
                     v->sourceLeases.size(), m->sourceCount);
  v->isolationAxes = j.value("isolationAxes", 0);
  NCCL_M2N_CHECK_ARG(v->isolationAxes == m->isolationAxes, -1,
                     "easlViewAcquire: view isolation axes differ from the fixed membership configuration");
  NCCL_M2N_CHECK_ARG(v->isolationAxes >= 0 && v->isolationAxes < (1 << (int)m->replicaDims.size()), -1,
                     "easlViewAcquire: view %llu has isolation axes 0x%x", (unsigned long long)version,
                     v->isolationAxes);
  return ncclSuccess;
}

/* Live sources (lease by rank, 0 when absent) and members. */
ncclResult_t readLive(easlMembership* m, std::vector<int64_t>* sources, std::vector<MemberId>* members,
                      int64_t* revision) {
  const std::string sourcesPrefix = jobKey(m, "sources");
  std::vector<m2n_etcd::KeyValue> kvs;
  NCCL_M2N_CHECK(m->etcd->getPrefix(sourcesPrefix, &kvs, nullptr));
  sources->assign((size_t)m->sourceCount, 0);
  for (const auto& kv : kvs) {
    const long r = strtol(kv.key.c_str() + sourcesPrefix.size(), nullptr, 10);
    if (r >= 0 && r < m->sourceCount) (*sources)[(size_t)r] = kv.lease;
  }
  NCCL_M2N_CHECK(m->etcd->getPrefix(jobKey(m, "members"), &kvs, revision));
  members->clear();
  for (const auto& kv : kvs) {
    easlMemberInfo_t info;
    if (membershipParseMemberKey(m, kv.key, &info)) {
      members->push_back(MemberId{info.replicaId, info.rankInReplica, kv.lease});
    }
  }
  return ncclSuccess;
}

/* Source rank 0: wait for every source, snapshot, publish. Returns the view
 * text (the existing one if the version was already published). */
ncclResult_t publishView(easlMembership* m, uint64_t version, const std::string& key,
                         std::string* text) {
  const int64_t deadline = membershipDeadline(m);
  int sleepMs = 2;
  for (;;) {
    int64_t n = 0;
    NCCL_M2N_CHECK(m->etcd->countPrefix(jobKey(m, "sources"), &n));
    if (n >= m->sourceCount) break;
    if (nowMs() >= deadline) {
      NCCL_M2N_FAIL(ncclRemoteError, -1, "easlViewAcquire: only %lld of %d sources joined within %d ms", (long long)n,
                    m->sourceCount, m->syncTimeoutMs);
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(sleepMs));
    sleepMs = std::min(sleepMs * 2, kEtcdPollMaxMs);
  }
  std::vector<int64_t> sources;
  std::vector<MemberId> members;
  int64_t rev = 0;
  NCCL_M2N_CHECK(readLive(m, &sources, &members, &rev));
  json mj = json::array();
  for (const MemberId& x : members) mj.push_back(memberJson(x));
  const std::string mine =
      json{{"v", 1}, {"version", version}, {"revision", rev}, {"sources", sources}, {"members", mj},
           {"isolationAxes", m->isolationAxes}}.dump();
  bool created = false;
  NCCL_M2N_CHECK(m->etcd->putIfAbsent(key, mine, /*lease=*/0, &created, text));
  if (created) {
    *text = mine;
    RESHARD_INFO(-1, "view %llu: %d sources, %zu destination GPUs (etcd revision %lld)", (unsigned long long)version,
                 m->sourceCount, members.size(), (long long)rev);
    /* Keep the keys of the last few versions. */
    if (version >= kKeepVersions) {
      const std::string keepFrom = membershipNum(epochOf(version - kKeepVersions + 1, 0), kEpochChars);
      for (const char* dir : {"views", "x", "rep", "dec", "drec"}) {
        (void)m->etcd->delRange(jobKey(m, dir), jobKey(m, dir) + keepFrom);
      }
      m2nClearLastError();
    }
  }
  return ncclSuccess;
}

int findViewRank(const easlMembership* m, const easlView* v) {
  if (m->role == MembershipRole::kSource) {
    return m->sourceRank >= 0 && m->sourceRank < (int)v->sourceLeases.size() &&
                   v->sourceLeases[(size_t)m->sourceRank] == m->leaseId
               ? m->sourceRank
               : -1;
  }
  if (m->role == MembershipRole::kMember) {
    const MemberId me{m->replicaId, m->rankInReplica, m->leaseId};
    for (size_t i = 0; i < v->members.size(); i++) {
      if (v->members[i] == me) return (int)v->sourceLeases.size() + (int)i;
    }
  }
  return -1;
}

/* ----------------------------------------------------- per-handle state */

struct CommEntry {
  std::vector<MemberId> members; /* comm rank order */
  ncclComm_t comm = nullptr;     /* null for a single member */
  bool revoked = false;          /* revoked by a recovery: rebuilt before reuse, even with the same members */
  bool initialized = true;       /* false when membership loss interrupted initialization */
  bool revokeIssued = false;     /* ncclCommRevoke was called on `comm` (never twice) */
};

/* One easlReshardView call of the current version, kept so it can be
 * replayed: canonical descriptors (pointing into the record itself) and,
 * per lane it used in its last run, an event marking its end there. */
struct CallRecord {
  size_t srcShape[EASL_RESHARD_MAX_TENSOR_DIMS] = {};
  size_t dstShape[EASL_RESHARD_MAX_TENSOR_DIMS] = {};
  int srcDims[EASL_RESHARD_MAX_MESH_DIMS] = {};
  int dstDims[EASL_RESHARD_MAX_MESH_DIMS] = {};
  int srcPl[EASL_RESHARD_MAX_MESH_DIMS] = {};
  int dstPl[EASL_RESHARD_MAX_MESH_DIMS] = {};
  easlMesh_t srcMesh = EASL_M2N_MESH_INITIALIZER;
  easlMesh_t dstMesh = EASL_M2N_MESH_INITIALIZER;
  easlDistTensor_t src = EASL_M2N_DIST_TENSOR_INITIALIZER;
  easlDistTensor_t dst = EASL_M2N_DIST_TENSOR_INITIALIZER;
  /* Where the last run ended on each lane: a lane token checked on the host
   * (sagViewTailDone), or a fence. */
  struct Tail {
    int lane = -1;
    uint32_t token = 0;
    bool unpack = false;         /* on the unpack flag (destinations) */
    std::shared_ptr<SagViewFence> fence; /* a view fence's all-reduce (waitLocal only) */
  };
  std::vector<Tail> tails;
  uint64_t callSeq = 0;                           /* of the last run */
  bool isDst = false;                             /* this GPU received in the last run */
  bool deferred = false;                          /* recorded but not issued: replay from round zero */
};

struct ViewState {
  easlMembership* m = nullptr;
  SagViewExec* ex = nullptr;
  int dev = -1;
  bool bound = false;
  uint64_t boundEpoch = 0;
  uint64_t callIndex = 0;
  std::map<std::string, CommEntry> comms; /* by lineage */
  uint64_t recordsVersion = 0;
  bool haveRecords = false;
  std::vector<std::unique_ptr<CallRecord>> records;
  /* Recovery timeline of the current easlViewComplete (printed if it
   * recovered): (step, steady-clock ms). */
  std::vector<std::pair<std::string, double>> timeline;
  double commFormMs = 0.0; /* replica-comm formation time since the last mark */
  /* domain-local recovery (NCCL_RESHARD_VIEW_DOMAIN_RECOVERY=1, host gate on) */
  bool domainMode = false;
  bool domainGlobal = false;   /* this version handed its failure to the global path */
  /* The epoch whose bind found a GPU of the view already gone (it left or died after the view
   * was published): its calls are recorded, not issued, and recovery replays them. */
  uint64_t bindGoneEpoch = UINT64_MAX;
  uint64_t domainRounds = 0;   /* domain recovery decisions of the current version seen here */
  uint64_t replayIndex = 0;    /* call index within the current domain replay */
  std::set<size_t> handledDead;    /* coordinator: dead members whose domain was recovered */
  std::map<int, std::vector<size_t>> laneMembers; /* lane -> members of the delivery it carries (fixed per lane) */
  std::map<int, std::array<int, 3>> laneKey;      /* lane -> its delivery: (class, shard, domain) */
  /* Replaced replica comms, destroyed once this GPU's lanes are idle: ncclCommDestroy frees device
   * memory (cudaFree synchronizes the device), which would wait on another lane's broadcast. */
  std::vector<ncclComm_t> retired;
  /* --- view fences (easlViewFence), per version: calls [from, to) and one all-reduce per comm --- */
  struct FenceRec {
    size_t from = 0, to = 0;
    uint64_t recoveries = 0; /* vs->recoveries when issued: complete() waits for it only until a recovery */
    bool abandoned = false;  /* not issued (a death or deferred call): never settles */
    std::vector<std::shared_ptr<SagViewFence>> slots;
    uint64_t key = 0;        /* source fences: the range's last callSeq, acked by every destination */
    int expected = 0;        /* acks a source waits for: the version's members */
    bool acked = false;      /* a source has them all */
  };
  std::vector<FenceRec> fences;
  struct FenceComm {
    ncclComm_t comm = nullptr;
    int lane = -1;
    int members = 0;
  };
  std::map<std::string, FenceComm> fenceComms; /* by lineage: the comms received on since the last fence */
  uint64_t recoveries = 0; /* recover() / domainRound() entries */
};

double steadyMs() {
  return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

void mark(ViewState* vs, const std::string& step) {
  vs->timeline.push_back({step, steadyMs()});
}

/* Protected by the M2N API lock. */
std::vector<std::unique_ptr<ViewState>> gViewStates;

void clearTails(CallRecord* r) { r->tails.clear(); }

void clearRecords(ViewState* vs) {
  for (auto& r : vs->records) clearTails(r.get());
  vs->records.clear();
  vs->haveRecords = false;
  vs->fences.clear();
  vs->fenceComms.clear();
}

void destroyViewState(ViewState* vs) {
  int savedDev = -1;
  const bool haveSavedDev = cudaGetDevice(&savedDev) == cudaSuccess;
  if (vs->dev >= 0) NCCL_M2N_CUDACHECK_WARN(cudaSetDevice(vs->dev));
  clearRecords(vs);
  /* Abort, not destroy: a comm may still hold a dead member, and ncclCommDestroy's intra-node
   * bootstrap barrier waits for it forever. Every live member discards the same comms. */
  for (ncclComm_t c : vs->retired) NCCL_M2N_CHECK_WARN(ncclCommAbort(c));
  vs->retired.clear();
  for (auto& [lineage, e] : vs->comms) {
    if (e.comm != nullptr) NCCL_M2N_CHECK_WARN(ncclCommAbort(e.comm));
    e.comm = nullptr;
  }
  vs->comms.clear();
  sagViewExecDestroy(vs->ex);
  vs->ex = nullptr;
  if (haveSavedDev && savedDev >= 0) NCCL_M2N_CUDACHECK_WARN(cudaSetDevice(savedDev));
}

ViewState* findViewState(easlMembership* m) {
  for (auto& vs : gViewStates) {
    if (vs->m == m) return vs.get();
  }
  return nullptr;
}

ncclResult_t getViewState(easlMembership* m, ViewState** out) {
  ViewState* vs = findViewState(m);
  if (vs == nullptr) {
    std::unique_ptr<ViewState> fresh(new (std::nothrow) ViewState());
    NCCL_M2N_CHECK_ARG(fresh != nullptr, -1, "easlReshardView: allocation failed");
    fresh->m = m;
    NCCL_M2N_CUDACHECK(cudaGetDevice(&fresh->dev));
    vs = fresh.get();
    gViewStates.push_back(std::move(fresh));
  }
  *out = vs;
  return ncclSuccess;
}

/* Allgather through etcd for the NIXL metadata of one epoch. */
SagExchangeFn makeExchange(easlMembership* m, uint64_t epoch, int worldRank, int worldSize,
                           std::function<bool()> viewGone = nullptr, std::shared_ptr<bool> gone = nullptr) {
  auto seq = std::make_shared<uint32_t>(0);
  return [m, epoch, worldRank, worldSize, seq, viewGone, gone](const std::string& mine, cudaStream_t /*stream*/,
                                                                std::vector<std::string>* all) -> ncclResult_t {
    M2nNvtxRange range("view: metadata exchange", kM2nNvtxSetup);
    const std::string prefix = epochKey(m, "x", epoch) + "/" + membershipNum((*seq)++, kSeqChars) + "/";
    NCCL_M2N_CHECK(m->etcd->put(prefix + membershipNum((uint64_t)worldRank, kSeqChars), mine, /*lease=*/0));
    const int64_t deadline = membershipDeadline(m);
    int sleepMs = 1;
    for (;;) {
      int64_t n = 0;
      NCCL_M2N_CHECK(m->etcd->countPrefix(prefix, &n));
      if (n >= worldSize) break;
      /* A GPU that left or died after the view was published never posts: stop waiting
       * for it (checked once the poll has backed off, to spare etcd). */
      if (viewGone && sleepMs >= kEtcdPollMaxMs && viewGone()) {
        *gone = true;
        NCCL_M2N_FAIL(ncclRemoteError, worldRank, "epoch %llu: a GPU of the view is gone before the bind",
                      (unsigned long long)epoch);
      }
      if (nowMs() >= deadline) {
        NCCL_M2N_FAIL(ncclRemoteError, worldRank, "epoch %llu: metadata exchange got %lld of %d ranks within %d ms",
                      (unsigned long long)epoch, (long long)n, worldSize, m->syncTimeoutMs);
      }
      sleepUnlocked(sleepMs);
      sleepMs = std::min(sleepMs * 2, kEtcdPollMaxMs);
    }
    std::vector<m2n_etcd::KeyValue> kvs;
    NCCL_M2N_CHECK(m->etcd->getPrefix(prefix, &kvs, nullptr));
    all->assign((size_t)worldSize, std::string());
    std::vector<char> seen((size_t)worldSize, 0);
    for (auto& kv : kvs) {
      const long r = strtol(kv.key.c_str() + prefix.size(), nullptr, 10);
      if (r < 0 || r >= worldSize) continue;
      (*all)[(size_t)r] = std::move(kv.value);
      seen[(size_t)r] = 1;
    }
    for (int r = 0; r < worldSize; r++) {
      NCCL_M2N_CHECK_ARG(seen[(size_t)r], worldRank, "epoch %llu: no metadata from rank %d",
                         (unsigned long long)epoch, r);
    }
    return ncclSuccess;
  };
}

/* ------------------------------------------------------- replica comms */

std::string commKey(const easlMembership* m, const std::string& lineage, const char* kind, uint64_t epoch) {
  return m->jobRoot + "/comms/" + lineage + "/" + kind + "/" + membershipNum(epoch, kEpochChars);
}

ncclResult_t waitComm(ncclComm_t comm, const char* what) {
  ncclResult_t rc = m2nWaitCommReady(comm);
  if (rc != ncclSuccess) {
    NCCL_M2N_FAIL(rc, -1, "replica comm: %s failed: %s", what, ncclGetErrorString(rc));
  }
  return ncclSuccess;
}

ncclResult_t putUniqueId(easlMembership* m, const std::string& key, const ncclUniqueId& id) {
  return m->etcd->put(key, std::string(reinterpret_cast<const char*>(&id), sizeof(id)), /*lease=*/0);
}

ncclResult_t waitUniqueId(easlMembership* m, const std::string& key, ncclUniqueId* id) {
  std::string blob;
  NCCL_M2N_CHECK(membershipWaitKey(m, key, membershipDeadline(m), &blob, "the replica comm's unique id"));
  NCCL_M2N_CHECK_ARG(blob.size() == sizeof(*id), -1, "replica comm: unique id under %s has %zu bytes", key.c_str(),
                     blob.size());
  memcpy(id, blob.data(), sizeof(*id));
  return ncclSuccess;
}

void retireComm(ViewState* vs, ncclComm_t comm) {
  if (comm != nullptr) vs->retired.push_back(comm);
}

void destroyRetired(ViewState* vs) {
  M2nApiUnlock apiUnlock;
  /* Abort: a retired comm may hold a member that died; see destroyViewState. */
  for (ncclComm_t c : vs->retired) NCCL_M2N_CHECK_WARN(ncclCommAbort(c));
  vs->retired.clear();
}

/* Bring this rank's comm for `lineage` to the member set N (view order),
 * collectively with the other members of N. See the file comment. */
ncclResult_t formReplicaComm(ViewState* vs, uint64_t epoch, const std::string& lineage,
                             const std::vector<MemberId>& N, int myIdx, uint64_t deathsBase, ncclComm_t* out) {
  easlMembership* m = vs->m;
  CommEntry& e = vs->comms[lineage];
  *out = nullptr;
  if (e.initialized && e.members == N && (N.size() == 1 || e.comm != nullptr) && !e.revoked) {
    *out = e.comm;
    return ncclSuccess;
  }
  const bool wasRevoked = e.revoked;
  M2nNvtxRange range("view: form replica comm", kM2nNvtxSetup);
  const double formStart = steadyMs();
  struct AddFormTime {
    ViewState* vs;
    double t0;
    ~AddFormTime() { vs->commFormMs += steadyMs() - t0; }
  } addFormTime{vs, formStart};

  /* The set this lineage was last formed for, before this epoch. */
  const std::string recPrefix = m->jobRoot + "/comms/" + lineage + "/rec/";
  std::vector<m2n_etcd::KeyValue> kvs;
  NCCL_M2N_CHECK(m->etcd->getRange(recPrefix, commKey(m, lineage, "rec", epoch), 1, /*descending=*/true, &kvs));
  std::vector<MemberId> P;
  if (!kvs.empty()) {
    json j = json::parse(kvs[0].value, nullptr, false);
    if (j.is_object() && j.contains("members")) (void)parseMembers(j["members"], &P);
  }
  /* An interrupted init never established P: do not shrink/split that handle. */
  if (!e.initialized) {
    if (e.comm != nullptr) {
      M2nApiUnlock apiUnlock;
      retireComm(vs, e.comm);
    }
    e.comm = nullptr;
    e.members.clear();
    P.clear();
  }
  const MemberId& me = N[(size_t)myIdx];
  const bool inP = std::find(P.begin(), P.end(), me) != P.end();
  if (inP && P.size() >= 2 && !(e.comm != nullptr && e.members == P)) {
    NCCL_M2N_FAIL(ncclInternalError, -1,
                  "replica comm %s: etcd says this GPU formed it for %zu members, but it holds no such comm (was "
                  "easlM2nFinalize called? re-create the membership handle)",
                  lineage.c_str(), P.size());
  }

  std::vector<MemberId> survivors;
  std::vector<int> excluded; /* P ranks that left, ascending */
  for (size_t i = 0; i < P.size(); i++) {
    if (std::find(N.begin(), N.end(), P[i]) != N.end()) {
      survivors.push_back(P[i]);
    } else {
      excluded.push_back((int)i);
    }
  }
  std::vector<MemberId> added;
  for (const MemberId& x : N) {
    if (std::find(P.begin(), P.end(), x) == P.end()) added.push_back(x);
  }
  std::vector<MemberId> incrementalOrder = survivors;
  incrementalOrder.insert(incrementalOrder.end(), added.begin(), added.end());
  const bool incremental = N.size() >= 2 && P.size() >= 2 && !survivors.empty() && incrementalOrder == N;

  /* Record the set before forming it. Forming is collective, so no member
   * finishes before the first one has written this; a member that moves on
   * to the next epoch therefore always finds this record. */
  if (myIdx == 0) {
    json members = json::array();
    for (const MemberId& x : N) members.push_back(memberJson(x));
    bool created = false;
    NCCL_M2N_CHECK(
        m->etcd->putIfAbsent(commKey(m, lineage, "rec", epoch), json{{"members", members}}.dump(), 0, &created));
  }

  if (!inP && e.comm != nullptr && e.revokeIssued) {
    /* domain-local recovery: a replica that was already complete sat out the
     * replay that re-formed this set; its old handle, revoked at the commit,
     * has no place in the new set. */
    M2nApiUnlock apiUnlock;
    retireComm(vs, e.comm);
    e.comm = nullptr;
  }
  ncclComm_t comm = inP ? e.comm : nullptr;
  e.comm = nullptr; /* owned by `comm` until the end */
  e.members.clear();
  e.revoked = false;
  const std::string uidKey = commKey(m, lineage, "uid", epoch);
  const int total = (int)N.size();
  ncclResult_t rc = ncclSuccess;
  const char* how = "kept";
  {
    M2nApiUnlock apiUnlock;
    if (N.size() == 1) {
      if (comm != nullptr) retireComm(vs, comm);
      comm = nullptr;
      how = "single replica";
    } else if (incremental) {
      if (inP && !excluded.empty()) {
        /* After a failure the comm was revoked first (see recover()). */
        ncclComm_t shrunk = nullptr;
        rc = ncclCommShrink(comm, excluded.data(), (int)excluded.size(), &shrunk, nullptr, NCCL_SHRINK_DEFAULT);
        if (rc == ncclSuccess || rc == ncclInProgress) rc = waitComm(comm, "ncclCommShrink parent");
        if (rc == ncclSuccess || rc == ncclInProgress) rc = waitComm(shrunk, "ncclCommShrink");
        if (rc == ncclSuccess) {
          retireComm(vs, comm);
          comm = shrunk;
        } else if (shrunk != nullptr) {
          retireComm(vs, shrunk);
        }
        how = "shrunk";
      } else if (inP && wasRevoked && comm != nullptr) {
        /* Same members, but a recovery revoked it (its queued broadcasts may
         * not match between members): a fresh comm, by split. */
        ncclComm_t fresh = nullptr;
        rc = ncclCommSplit(comm, 0, myIdx, &fresh, nullptr);
        if (rc == ncclSuccess || rc == ncclInProgress) rc = waitComm(comm, "ncclCommSplit parent");
        if (rc == ncclSuccess || rc == ncclInProgress) rc = waitComm(fresh, "ncclCommSplit");
        if (rc == ncclSuccess) {
          retireComm(vs, comm);
          comm = fresh;
        } else if (fresh != nullptr) {
          retireComm(vs, fresh);
        }
        how = "rebuilt after a recovery";
      }
      if (rc == ncclSuccess && !added.empty()) {
        ncclComm_t grown = nullptr;
        if (inP) {
          if (myIdx == 0) {
            ncclUniqueId id;
            rc = ncclCommGetUniqueId(comm, &id);
            if (rc == ncclSuccess) rc = putUniqueId(m, uidKey, id);
            if (rc == ncclSuccess) rc = ncclCommGrow(comm, total, &id, -1, &grown, nullptr);
          } else {
            rc = ncclCommGrow(comm, total, nullptr, -1, &grown, nullptr);
          }
        } else {
          ncclUniqueId id;
          rc = waitUniqueId(m, uidKey, &id);
          if (rc == ncclSuccess) rc = ncclCommGrow(nullptr, total, &id, myIdx, &grown, nullptr);
        }
        if ((rc == ncclSuccess || rc == ncclInProgress) && comm != nullptr) rc = waitComm(comm, "ncclCommGrow parent");
        if (rc == ncclSuccess || rc == ncclInProgress) rc = waitComm(grown, "ncclCommGrow");
        if (rc == ncclSuccess) {
          if (comm != nullptr) retireComm(vs, comm);
          comm = grown;
        } else if (grown != nullptr) {
          retireComm(vs, grown);
        }
        how = excluded.empty() ? "grown" : "shrunk and grown";
      }
    } else {
      if (comm != nullptr) retireComm(vs, comm);
      comm = nullptr;
      ncclUniqueId id;
      if (myIdx == 0) {
        rc = ncclGetUniqueId(&id);
        if (rc == ncclSuccess) rc = putUniqueId(m, uidKey, id);
      } else {
        rc = waitUniqueId(m, uidKey, &id);
      }
      if (rc == ncclSuccess) {
        ncclConfig_t config = NCCL_CONFIG_INITIALIZER;
        config.blocking = 0;
        rc = ncclCommInitRankConfig(&comm, total, id, myIdx, &config);
      }
      const int64_t initDeadline = membershipDeadline(m);
      while (rc == ncclInProgress) {
        if (m->liveness && m->liveness->deaths() != deathsBase) {
          /* Keep the handle for recovery to revoke; no user work uses it. */
          e.comm = comm;
          e.members = N;
          e.initialized = false;
          RESHARD_INFO(-1, "replica comm %s: initialization deferred after membership loss", lineage.c_str());
          return ncclInProgress;
        }
        if (nowMs() >= initDeadline) {
          if (comm != nullptr) {
            (void)ncclCommRevoke(comm, NCCL_REVOKE_DEFAULT);
            (void)m2nWaitCommReady(comm);
          }
          rc = ncclRemoteError;
          break;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
        const ncclResult_t query = ncclCommGetAsyncError(comm, &rc);
        if (query != ncclSuccess) rc = query;
      }
      how = "created";
    }
  }
  if (rc != ncclSuccess) {
    if (comm != nullptr) retireComm(vs, comm);
    e.initialized = false; /* nothing was formed: the next attempt starts from scratch */
    if (easlM2nGetLastError()[0] == '\0') {
      NCCL_M2N_SET_ERROR("replica comm %s for epoch %llu: %s", lineage.c_str(), (unsigned long long)epoch,
                         ncclGetErrorString(rc));
    }
    return rc;
  }
  if (comm != nullptr) {
    int rank = -1;
    int count = 0;
    NCCL_M2N_CHECK(ncclCommUserRank(comm, &rank));
    NCCL_M2N_CHECK(ncclCommCount(comm, &count));
    if (rank != myIdx || count != total) {
      retireComm(vs, comm);
      NCCL_M2N_FAIL(ncclInternalError, -1, "replica comm %s: rank %d of %d, expected %d of %d", lineage.c_str(), rank,
                    count, myIdx, total);
    }
  }
  e.members = N;
  e.comm = comm;
  e.initialized = true;
  e.revokeIssued = false;
  *out = comm;
  RESHARD_INFO(-1, "epoch %llu: replica comm %s %s (%d replicas, this GPU replica %d)", (unsigned long long)epoch,
               lineage.c_str(), how, total, myIdx);
  return ncclSuccess;
}

/* ------------------------------------------------------------- one call */

/* One destination shard's replicas inside one isolation domain: the unit
 * that shares data (scatter + broadcast), has its own comm and source lanes,
 * and is replayed by a recovery. A shard has one delivery per domain its
 * replicas span; with no isolation (one domain) that is its replica set. */
struct Delivery {
  int shard = 0;
  int domain = 0;
  std::vector<size_t> members; /* indices into the member list, view order */
};

/* (shard, domain) -> first round to deliver; absent = skip. */
using ResumeMap = std::map<std::pair<int, int>, int64_t>;

/* A call's deliveries over `members`, ordered by (shard, domain). `dead`
 * (domain-local recovery; may be null) leaves those members out. */
void callDeliveries(const easlMembership* m, int axes, const CallRecord& rec, const std::vector<MemberId>& members,
                    ncclReshardMeshGroupInfo* dstInfo, std::vector<Delivery>* out,
                    const std::vector<char>* dead = nullptr) {
  computeMeshGroupInfo(&rec.dst, 0, dstInfo);
  const int d1 = rec.dst.mesh->dims[1];
  std::map<std::pair<int, int>, std::vector<size_t>> by;
  for (size_t i = 0; i < members.size(); i++) {
    if (dead != nullptr && (*dead)[i]) continue;
    const int r = members[i].rankInReplica;
    const int pos[2] = {r / d1, r % d1};
    const int shard = dstInfo->shardMeshDim >= 0 ? pos[dstInfo->shardMeshDim] : 0;
    if (shard < 0 || shard >= dstInfo->shardCount) continue;
    by[{shard, membershipDomainOf(m, axes, r)}].push_back(i);
  }
  out->clear();
  for (auto& [key, idx] : by) out->push_back(Delivery{key.first, key.second, std::move(idx)});
}

/* A replica set's lineage. The shard count belongs in the name: without it
 * "shard 0 of 1" (a replicated destination, where every GPU is a replica of
 * the one shard) and "shard 0 of 8" (a TP-sharded one, a single replica per
 * shard) are the same string, although they name different member sets. The
 * GPU that is shard 0 in both layouts then takes the N.size() == 1 branch for
 * the sharded tensor, destroying the eight-replica comm that the replicated
 * tensors share -- and only on that one GPU, so the next replicated call finds
 * the others cached and that GPU alone re-forming, waiting in bootstrap for
 * peers that never come. */
std::string lineageOf(const ncclReshardMeshGroupInfo& dstInfo, int shard) {
  return "a" + std::to_string(dstInfo.shardMeshDim) + "_n" + std::to_string(dstInfo.shardCount) + "_s" +
         std::to_string(shard);
}

/* A delivery's lineage. One that covers its whole domain (every TP-sharded
 * shard and every replicated tensor in the usual TP x DP layout) is named
 * after the domain alone, so all such tensors share one comm per domain;
 * a delivery that covers part of a domain keeps the shard's name too. */
std::string deliveryLineage(const ncclReshardMeshGroupInfo& dstInfo, const Delivery& dl, size_t domainSize,
                            int axes) {
  /* The isolation axes are part of the name: domain 0 under one choice of
   * axes is not domain 0 under another, so a new choice forms new comms. */
  const std::string iso = "m" + std::to_string(axes);
  if (dl.members.size() == domainSize) return iso + "_dom" + std::to_string(dl.domain);
  return lineageOf(dstInfo, dl.shard) + "_" + iso + "_g" + std::to_string(dl.domain);
}

/* Bind this GPU's pipeline to v's epoch (collective over the epoch's world:
 * every GPU of the view reaches it at the same call). */
ncclResult_t bindEpoch(easlView* v, ViewState* vs, bool* goneOut = nullptr) {
  const uint64_t epoch = v->epoch();
  NCCL_M2N_CHECK_ARG(v->isolationAxes == v->m->isolationAxes, v->viewRank,
                     "view isolation axes changed during transfer or recovery");
  if (vs->bound && vs->boundEpoch == epoch) return ncclSuccess;
  int domains = 1;
  for (size_t a = 0; a < v->m->replicaDims.size(); a++) {
    if (v->isolationAxes & (1 << a)) domains *= v->m->replicaDims[a];
  }
  RESHARD_INFO(v->viewRank, "VIEW-LAYOUT: version=%llu generation=%llu axes=0x%x domains=%d",
               (unsigned long long)v->version, (unsigned long long)v->generation, v->isolationAxes, domains);
  M2nNvtxRange bindRange("view: bind epoch", kM2nNvtxSetup);
  NCCL_M2N_CHECK_ARG(!vs->bound || epoch > vs->boundEpoch, v->viewRank,
                     "easlReshardView: view %llu is older than one this GPU already used",
                     (unsigned long long)v->version);
  const int S = (int)v->sourceLeases.size();
  const int W = S + (int)v->members.size();
  if (vs->ex == nullptr) NCCL_M2N_CHECK(sagViewExecCreate(&vs->ex));
  { /* domain-local recovery: opt-in */
    // NOLINTNEXTLINE(concurrency-mt-unsafe): getenv, as in applyReshardEnv.
    const char* e = getenv("NCCL_RESHARD_VIEW_DOMAIN_RECOVERY");
    vs->domainMode = e != nullptr && atoi(e) != 0;
  }
  /* The world's identity, from the published view and so the same on every
   * rank: sources by lease, members by (replica, rank, lease), in view order.
   * A restarted or re-joined process has a new lease, so it changes this. */
  std::string sig = "S" + std::to_string(S);
  for (int64_t lease : v->sourceLeases) sig += ":" + std::to_string(lease);
  for (const MemberId& id : v->members) {
    sig += "|" + std::to_string(id.replicaId) + "/" + std::to_string(id.rankInReplica) + "/" + std::to_string(id.lease);
  }
  auto gone = std::make_shared<bool>(false);
  std::function<bool()> viewGone;
  if (goneOut != nullptr) {
    viewGone = [v]() {
      std::vector<int64_t> liveSources;
      std::vector<MemberId> liveMembers;
      if (readLive(v->m, &liveSources, &liveMembers, nullptr) != ncclSuccess) return false;
      const std::set<MemberId> live(liveMembers.begin(), liveMembers.end());
      for (size_t s = 0; s < v->sourceLeases.size(); s++) {
        if (liveSources[s] != v->sourceLeases[s]) return true;
      }
      for (const MemberId& x : v->members) {
        if (live.count(x) == 0) return true;
      }
      return false;
    };
  }
  const ncclResult_t rc = sagViewExecBind(vs->ex, v->viewRank, W, S, v->viewRank >= S, sig,
                                          makeExchange(v->m, epoch, v->viewRank, W, viewGone, gone),
                                          membershipDeadline(v->m));
  if (goneOut != nullptr) *goneOut = *gone;
  NCCL_M2N_CHECK(rc);
  vs->bound = true;
  vs->boundEpoch = epoch;
  vs->callIndex = 0;
  return ncclSuccess;
}

/* A destination lane's class: the replica-mesh axis a tensor is sharded on, or replicated. */
int laneClass(const ncclReshardMeshGroupInfo& dstInfo) {
  return dstInfo.shardCount > 1 ? dstInfo.shardMeshDim : kSagReplicatedClass;
}

/* domain-local recovery: a replay in the version's unchanged world (no
 * rebind), under its own epoch for call sequences and comm records, with the
 * dead members left out of every delivery. */
struct DomainReplay {
  uint64_t epoch = 0;
  const std::vector<char>* dead = nullptr; /* by member index */
};

/* Run one recorded call in view v's epoch: every delivery from its resume
 * round (`resume`, by (shard, domain); null = everything from round 0). A
 * first run starts after `caller`; a replay (caller unused) starts at once.
 * `dr` (domain-local recovery) adds the new run's tails to the record's
 * instead of replacing them: the record's other lanes are still running. */
ncclResult_t runCall(easlView* v, ViewState* vs, CallRecord* rec, const ResumeMap* resume, bool replay,
                     cudaStream_t caller, const DomainReplay* dr = nullptr) {
  const int S = (int)v->sourceLeases.size();
  const int W = S + (int)v->members.size();
  const int me = v->viewRank;
  const uint64_t epoch = dr != nullptr ? dr->epoch : v->epoch();
  const std::vector<char>* dead = dr != nullptr ? dr->dead : nullptr;

  ncclReshardMeshGroupInfo dstInfo{};
  std::vector<Delivery> dels;
  callDeliveries(v->m, v->isolationAxes, *rec, v->members, &dstInfo, &dels, dead);
  std::map<int, size_t> domainSize;
  for (size_t i = 0; i < v->members.size(); i++) {
    if (dead == nullptr || !(*dead)[i]) domainSize[membershipDomainOf(v->m, v->isolationAxes, v->members[i].rankInReplica)]++;
  }
  if (resume == nullptr) {
    std::vector<char> held((size_t)dstInfo.shardCount, 0);
    for (const Delivery& dl : dels) held[(size_t)dl.shard] = 1;
    for (int d = 0; d < dstInfo.shardCount; d++) {
      if (!held[(size_t)d]) {
        NCCL_M2N_FAIL(ncclInvalidUsage, me,
                      "easlReshardView: destination shard %d has no live replica in view %llu (%zu destination GPUs)",
                      d, (unsigned long long)v->version, v->members.size());
      }
    }
  }
  std::vector<int> deliveryShard(dels.size());
  std::vector<std::vector<int>> ranks(dels.size());
  std::vector<std::string> setKeys(dels.size());
  std::vector<int64_t> starts(dels.size(), -1);
  int myDelivery = -1;
  int myRep = -1;
  for (size_t dv = 0; dv < dels.size(); dv++) {
    const Delivery& dl = dels[dv];
    deliveryShard[dv] = dl.shard;
    setKeys[dv] = deliveryLineage(dstInfo, dl, domainSize[dl.domain], v->isolationAxes);
    if (resume == nullptr) {
      starts[dv] = 0;
    } else {
      const auto it = resume->find({dl.shard, dl.domain});
      if (it != resume->end()) starts[dv] = it->second;
    }
    for (size_t q = 0; q < dl.members.size(); q++) {
      const int rank = S + (int)dl.members[q];
      if (rank == me) {
        myDelivery = (int)dv;
        myRep = (int)q;
      }
      ranks[dv].push_back(rank);
    }
  }
  if (me < 0) return ncclSuccess; /* joined after the snapshot: next version */

  int dev = -1;
  NCCL_M2N_CUDACHECK(cudaGetDevice(&dev));
  NCCL_M2N_CHECK_ARG(dev == vs->dev, me,
                     "easlReshardView: called on device %d, this membership's pipeline lives on device %d", dev,
                     vs->dev);
  uint64_t& callIndex = dr != nullptr ? vs->replayIndex : vs->callIndex;
  if (dr == nullptr && vs->bindGoneEpoch != epoch) {
    bool gone = false;
    const ncclResult_t brc = bindEpoch(v, vs, &gone);
    if (brc != ncclSuccess && gone) {
      m2nClearLastError();
      vs->bindGoneEpoch = epoch;
      RESHARD_WARN(me, "view %llu: a GPU of the view left before the bind; its calls wait for the recovery",
                   (unsigned long long)v->version);
    } else {
      NCCL_M2N_CHECK(brc);
    }
  }
  NCCL_M2N_CHECK_ARG(callIndex < (1ULL << kCallIndexBits), me, "easlReshardView: more than %llu calls in one view",
                     1ULL << kCallIndexBits);
  const uint64_t callSeq = (epoch << kCallIndexBits) | callIndex++; /* drawn on every GPU, so they agree */
  const bool runsHere = myDelivery >= 0 && starts[(size_t)myDelivery] >= 0; /* this GPU receives in this run */
  /* A destination keeps the call it received in when a domain replay leaves it out: its
   * completed rounds are counted on that call. */
  if (dr == nullptr || runsHere || me < S) rec->callSeq = callSeq;
  rec->isDst = runsHere || (dr != nullptr && rec->isDst); /* a domain replay keeps an earlier run's role */
  rec->deferred = false;
  if (vs->bindGoneEpoch == epoch) { /* never bound: the global recovery binds without the gone GPU */
    rec->deferred = true;
    return ncclSuccess;
  }
  /* domain-local recovery issues the version's calls even after a death: only
   * the failed domain's deliveries are replayed, so a healthy one may not
   * skip any. (An interrupted comm init still defers, below.) */
  if (!replay && !vs->domainMode && v->m->liveness && v->m->liveness->deaths() != v->deathsBase) {
    rec->deferred = true;
    return ncclSuccess;
  }

  /* This GPU's delivery comm, formed with the rest of its delivery. */
  ncclComm_t replicaComm = nullptr;
  if (runsHere && dr != nullptr && v->m->liveness && v->m->liveness->deaths() != v->deathsBase) {
    rec->deferred = true; /* domain-local recovery: a further death; the next round replays this */
    return ncclSuccess;
  }
  if (runsHere) {
    std::vector<MemberId> N;
    for (size_t i : dels[(size_t)myDelivery].members) N.push_back(v->members[i]);
    const std::string lineage = setKeys[(size_t)myDelivery];
    const ncclResult_t formRc = formReplicaComm(vs, epoch, lineage, N, myRep, v->deathsBase, &replicaComm);
    /* Deferred, to be replayed from round 0: an init a death interrupted, or (domain-local
     * recovery) a replay's re-formation that a further death made fail. */
    if (formRc == ncclInProgress ||
        (formRc != ncclSuccess && dr != nullptr && v->m->liveness && v->m->liveness->deaths() != v->deathsBase)) {
      if (formRc != ncclInProgress) m2nClearLastError();
      rec->deferred = true;
      return ncclSuccess;
    }
    NCCL_M2N_CHECK(formRc);
    int lane = -1;
    NCCL_M2N_CHECK(sagViewDstLane(vs->ex, dstInfo.shardCount > 1 ? dstInfo.shardMeshDim : kSagReplicatedClass, &lane));
    if (!replay && dr == nullptr && replicaComm != nullptr) vs->fenceComms[lineage] = {replicaComm, lane, (int)N.size()};
    if (vs->domainMode) { /* domain-local recovery */
      vs->laneMembers[lane] = dels[(size_t)myDelivery].members;
      vs->laneKey[lane] = {laneClass(dstInfo), dels[(size_t)myDelivery].shard, dels[(size_t)myDelivery].domain};
    }
  }

  if (vs->domainMode && me < S) { /* domain-local recovery: which deliveries each source lane carries */
    for (size_t dv = 0; dv < dels.size(); dv++) {
      int lane = -1;
      NCCL_M2N_CHECK(sagViewSrcLane(vs->ex, setKeys[dv], &lane));
      vs->laneMembers[lane] = dels[dv].members;
      vs->laneKey[lane] = {laneClass(dstInfo), dels[dv].shard, dels[dv].domain};
    }
  }
  if (replay) {
    NCCL_M2N_CHECK(sagViewStartNow(vs->ex));
  } else {
    NCCL_M2N_CUDACHECK(cudaEventRecord(sagViewStartEvent(vs->ex), caller));
  }
  SagViewCall call;
  call.worldRank = me;
  call.worldSize = W;
  call.src = &rec->src;
  call.dst = &rec->dst;
  call.deliveryShard = &deliveryShard;
  call.dstRanks = &ranks;
  call.setKeys = &setKeys;
  call.myDelivery = myDelivery;
  call.myDstRep = myRep;
  call.replicaComm = replicaComm;
  call.callSeq = callSeq;
  call.shardStart = &starts;
  std::vector<SagViewTail> tails;
  NCCL_M2N_CHECK(sagViewRunCall(vs->ex, call, &tails));
  if (dr == nullptr) clearTails(rec);
  for (const SagViewTail& t : tails) {
    CallRecord::Tail rt;
    rt.lane = t.lane;
    rt.token = t.token;
    rt.unpack = t.unpack;
    rec->tails.push_back(rt);
  }
  return ncclSuccess;
}

/* -------------------------------------------------------- liveness ring */

/* Point this GPU's liveness ring (easl_liveness.h) at v's destinations:
 * ordered by isolation domain, then view order, each destination watches the
 * next two, so a GPU's watchers are first the GPUs its failure blocks. The
 * ring covers everyone, single-GPU domains included. Best effort: on an etcd
 * error the old ring stays and leases remain the fallback. */
void updateLivenessRing(easlView* v) {
  easlMembership* m = v->m;
  Liveness* lv = m->liveness.get();
  const int S = (int)v->sourceLeases.size();
  if (lv == nullptr || !lv->ringEnabled()) return;
  if (v->viewRank < S) {
    if (!lv->sameRing("")) lv->setTargets("", {});
    return;
  }
  std::vector<size_t> order(v->members.size());
  for (size_t i = 0; i < order.size(); i++) order[i] = i;
  std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) {
    return membershipDomainOf(m, v->isolationAxes, v->members[a].rankInReplica) <
           membershipDomainOf(m, v->isolationAxes, v->members[b].rankInReplica);
  });
  const size_t me = (size_t)(v->viewRank - S);
  const size_t pos = (size_t)(std::find(order.begin(), order.end(), me) - order.begin());
  const size_t D = order.size();
  const size_t k = std::min<size_t>(2, D > 0 ? D - 1 : 0);
  std::vector<MemberId> watch;
  std::string sig = "a" + std::to_string(v->isolationAxes);
  for (size_t j = 1; j <= k; j++) {
    const MemberId& id = v->members[order[(pos + j) % D]];
    watch.push_back(id);
    sig += "|" + std::to_string(id.replicaId) + "/" + std::to_string(id.rankInReplica) + "/" + std::to_string(id.lease);
  }
  if (lv->sameRing(sig)) return;
  /* Their liveness addresses, from their member keys. */
  std::vector<m2n_etcd::KeyValue> kvs;
  if (m->etcd->getPrefix(jobKey(m, "members"), &kvs, nullptr) != ncclSuccess) {
    RESHARD_WARN(v->viewRank, "liveness: cannot read member addresses (%s); keeping the old ring",
                 easlM2nGetLastError());
    m2nClearLastError();
    return;
  }
  std::vector<LivenessPeer> peers;
  for (const MemberId& id : watch) {
    for (const auto& kv : kvs) {
      easlMemberInfo_t info;
      if (kv.lease != id.lease || !membershipParseMemberKey(m, kv.key, &info)) continue;
      const json j = json::parse(kv.value, nullptr, false);
      if (!j.is_object() || !j.contains("live") || !j["live"].is_string()) break; /* no ring there */
      peers.push_back({id.replicaId, id.rankInReplica, id.lease, j["live"].get<std::string>()});
      break;
    }
  }
  lv->setTargets(sig, std::move(peers));
  RESHARD_DEBUG(v->viewRank, "liveness: ring updated (%s)", sig.c_str());
}

/* --------------------------------------------------- completion barrier */

struct LocalOutcome {
  bool done = false;
  std::string why;             /* when stalled */
  std::vector<int64_t> rounds; /* per call: rounds unpacked here, -1 = complete or not a destination */
  std::vector<size_t> deferred; /* calls recorded here but never issued (replay them from round 0) */
};

/* Wait until every lane of this GPU has finished or stalled. A lane stalls
 * when it makes no progress for stallTimeoutMs, or at once on a write error
 * or an error of the replica comm it broadcasts on. Lanes that are healthy
 * run to the end first, so a report never cuts a healthy flow short. */
ncclResult_t tailDone(const ViewState* vs, const CallRecord::Tail& t, bool* done) {
  if (t.fence != nullptr) {
    bool holds = false;
    return sagViewFenceState(*t.fence, done, &holds);
  }
  *done = sagViewTailDone(vs->ex, t.lane, t.token, t.unpack);
  return ncclSuccess;
}

/* `exitOnDeath` (domain-local recovery): once a death is known, a source
 * returns at once and a destination as soon as one of its lanes stalled; the
 * other lanes keep running meanwhile. */
ncclResult_t waitLocal(easlView* v, ViewState* vs, LocalOutcome* out, bool exitOnDeath = false) {
  easlMembership* m = v->m;
  /* Once a GPU is known dead (liveness: a fence here or a member key gone in
   * etcd), a lane that is blocked on it makes no progress at all, while a
   * healthy one moves every few milliseconds, so the stall timeout drops to
   * EASL_DEATH_STALL_MS (default 250 ms) instead of stallTimeoutMs. */
  Liveness* live = m->liveness.get();
  int64_t deathStallMs = 250;
  // NOLINTNEXTLINE(concurrency-mt-unsafe): getenv, as in applyReshardEnv.
  if (const char* e = getenv("EASL_DEATH_STALL_MS")) deathStallMs = std::max(1, atoi(e));
  bool deathKnown = false;
  struct LaneWatch {
    std::vector<CallRecord::Tail> ends;
    uint64_t progress = 0;
    int64_t lastChange = 0;
    bool done = false;
    std::string stalled;
  };
  std::map<int, LaneWatch> lanes;
  const int64_t t0 = nowMs();
  for (const auto& rec : vs->records) {
    for (const auto& t : rec->tails) lanes[t.lane].ends.push_back(t);
  }
  /* A fence is lane work every member issued: wait for it like a broadcast, so a healthy comm is never
   * left with an all-reduce some members dropped. After a recovery it is done or on a revoked comm. */
  for (const auto& f : vs->fences) {
    if (f.recoveries != vs->recoveries) continue;
    for (const auto& s : f.slots) {
      CallRecord::Tail t;
      t.lane = s->lane;
      t.fence = s;
      lanes[t.lane].ends.push_back(t);
    }
  }
  for (auto& [lane, w] : lanes) {
    w.progress = sagViewLaneProgress(vs->ex, lane);
    w.lastChange = t0;
  }
  int sleepMs = 1;
  for (;;) {
    const bool transportFailed = vs->ex != nullptr && sagViewFailed(vs->ex);
    if (!deathKnown && live != nullptr && live->deaths() != v->deathsBase) {
      deathKnown = true;
      mark(vs, "liveness: a GPU died (" + live->lastDeath() + ")");
    }
    const int64_t stallMs = deathKnown ? std::min<int64_t>(m->stallTimeoutMs, deathStallMs) : m->stallTimeoutMs;
    if (exitOnDeath && deathKnown && v->viewRank < (int)v->sourceLeases.size()) break;
    bool active = false;
    bool anyStalled = false;
    for (auto& [lane, w] : lanes) {
      if (w.done) continue;
      bool finished = true;
      for (const auto& t : w.ends) {
        bool done = false;
        NCCL_M2N_CHECK(tailDone(vs, t, &done));
        if (!done) {
          finished = false;
          break;
        }
      }
      if (finished) {
        w.done = true;
        w.stalled.clear();
        continue;
      }
      const uint64_t p = sagViewLaneProgress(vs->ex, lane);
      if (p != w.progress) {
        w.progress = p;
        w.lastChange = nowMs();
        w.stalled.clear();
      }
      if (sagViewLaneError(vs->ex, lane)) {
        w.stalled = "write error";
      } else if (transportFailed) {
        w.stalled = "transport error";
      } else if (nowMs() - w.lastChange >= stallMs) {
        w.stalled = "no progress for " + std::to_string(stallMs) + " ms" +
                    (deathKnown ? " after a GPU died (" + live->lastDeath() + ")" : std::string());
      }
      if (w.stalled.empty()) active = true;
      else anyStalled = true;
    }
    if (!active || (exitOnDeath && deathKnown && anyStalled)) break;
    /* Local checks only (CUDA events, comm errors, lane counters), so poll
     * finely: the last lane's end is otherwise noticed up to 20 ms late. */
    sleepUnlocked(sleepMs);
    sleepMs = std::min(sleepMs * 2, 1);
  }
  out->done = true;
  out->why.clear();
  for (const auto& [lane, w] : lanes) {
    if (!w.done) {
      out->done = false;
      out->why += (out->why.empty() ? "" : "; ") + ("lane " + std::to_string(lane) + ": " + w.stalled);
    }
  }
  out->rounds.assign(vs->records.size(), -1);
  for (size_t i = 0; i < vs->records.size(); i++) {
    const CallRecord& rec = *vs->records[i];
    if (rec.deferred) {
      out->deferred.push_back(i);
      out->done = false;
      if (out->why.empty()) out->why = "submission deferred after membership loss";
      if (rec.isDst) out->rounds[i] = 0;
      continue;
    }
    if (!rec.isDst) continue;
    bool finished = true;
    for (const auto& t : rec.tails) {
      bool done = false;
      if (finished && lanes[t.lane].done) NCCL_M2N_CHECK(tailDone(vs, t, &done));
      finished = finished && done;
    }
    if (!finished) out->rounds[i] = sagViewCompletedRounds(vs->ex, rec.callSeq);
  }
  if (!out->done) {
    size_t complete = 0, partial = 0, zero = 0;
    uint64_t retainedBytes = 0;
    for (size_t i = 0; i < vs->records.size(); i++) {
      const CallRecord& rec = *vs->records[i];
      if (!rec.isDst) continue;
      if (out->rounds[i] < 0) {
        complete++;
        uint64_t bytes = getNcclDtSize(rec.dst.dtype);
        for (int d = 0; d < rec.dst.ndims; d++) bytes *= rec.dst.localShape[d];
        retainedBytes += bytes;
      } else if (out->rounds[i] > 0) partial++;
      else zero++;
    }
    RESHARD_INFO(v->viewRank, "VIEW-PRESERVE: complete=%zu partial=%zu zero=%zu fully-complete-bytes=%llu",
                 complete, partial, zero, (unsigned long long)retainedBytes);
    for (size_t i = 0; i < std::min<size_t>(3, vs->records.size()); i++) {
      if (vs->records[i]->isDst) RESHARD_INFO(v->viewRank, "VIEW-RESUME: call=%zu completed-rounds=%lld",
                                             i, (long long)out->rounds[i]);
    }
  }
  return ncclSuccess;
}

/* The epoch's completion reports, by view rank. */
std::map<int, json> parseReports(const std::vector<m2n_etcd::KeyValue>& kvs, const std::string& repPrefix, int W) {
  std::map<int, json> reports;
  for (const auto& kv : kvs) {
    const long r = strtol(kv.key.c_str() + repPrefix.size(), nullptr, 10);
    json j = json::parse(kv.value, nullptr, false);
    if (r >= 0 && r < W && j.is_object()) reports[(int)r] = std::move(j);
  }
  return reports;
}

/* Every GPU of the epoch finished its part: all data is delivered, so the
 * epoch commits whatever else happens now. Any rank that sees this may write
 * the commit decision (put-if-absent: the first decision written wins). */
bool allReportsDone(const std::map<int, json>& reports, int W) {
  if ((int)reports.size() != W) return false;
  for (const auto& [r, j] : reports) {
    if (j.value("state", std::string()) != "done") return false;
  }
  return true;
}

/* Source rank 0: decide commit / recover / abort for the epoch. Only the
 * (call, shard) pairs whose replica set lost a GPU are replayed. */
ncclResult_t decide(easlView* v, ViewState* vs, std::string* decision, bool* domainNeeded) {
  *domainNeeded = false;
  easlMembership* m = v->m;
  const uint64_t epoch = v->epoch();
  const int S = (int)v->sourceLeases.size();
  const int W = S + (int)v->members.size();
  const std::string repPrefix = epochKey(m, "rep", epoch) + "/";
  /* A GPU that died may still look alive until its lease expires. */
  const int64_t leaseMs = m->leaseTtlSec * 1000;
  const int64_t deadline = nowMs() + (int64_t)m->stallTimeoutMs + m->syncTimeoutMs + 3 * leaseMs;
  int64_t unexplainedSince = -1;
  bool accountedMarked = false;
  auto abortWith = [&](const std::string& why) {
    *decision = json{{"action", "abort"}, {"reason", why}}.dump();
    return ncclSuccess;
  };
  for (;;) {
    std::vector<m2n_etcd::KeyValue> kvs;
    int64_t repRev = 0;
    NCCL_M2N_CHECK(m->etcd->getPrefix(repPrefix, &kvs, &repRev));
    std::map<int, json> reports = parseReports(kvs, repPrefix, W);
    if (allReportsDone(reports, W)) {
      *decision = json{{"action", "commit"}}.dump();
      return ncclSuccess;
    }
    std::vector<int64_t> liveSources;
    std::vector<MemberId> liveMembers;
    NCCL_M2N_CHECK(readLive(m, &liveSources, &liveMembers, nullptr));
    std::set<MemberId> live(liveMembers.begin(), liveMembers.end());
    for (int s = 0; s < S; s++) {
      if (liveSources[(size_t)s] != v->sourceLeases[(size_t)s]) return abortWith("source rank " + std::to_string(s) + " failed");
    }
    std::vector<MemberId> survivors;
    std::vector<char> dead(v->members.size(), 0);
    for (size_t i = 0; i < v->members.size(); i++) {
      if (live.count(v->members[i])) {
        survivors.push_back(v->members[i]);
      } else {
        dead[i] = 1;
      }
    }
    /* domain-local recovery: a death in a domain not yet recovered is handled
     * there, without waiting for the healthy domains to report. */
    if (vs->domainMode && !vs->domainGlobal) {
      for (size_t i = 0; i < dead.size(); i++) {
        if (dead[i] && vs->handledDead.count(i) == 0) {
          *domainNeeded = true;
          return ncclSuccess;
        }
      }
    }
    int missing = 0;
    for (int r = 0; r < W; r++) {
      if (r >= S && dead[(size_t)(r - S)]) continue;
      if (!reports.count(r)) missing++;
    }
    if (missing == 0 && !accountedMarked) {
      accountedMarked = true;
      mark(vs, "coordinator: every GPU reported or lost its lease");
    }
    if (missing > 0) {
      if (nowMs() >= deadline) return abortWith(std::to_string(missing) + " GPU(s) neither reported nor failed");
      /* Wake on the next report; the slice bounds how late a lease expiry
       * (a GPU that died without reporting) is noticed. */
      std::vector<m2n_etcd::KeyValue> puts;
      bool watched;
      {
        M2nApiUnlock apiUnlock;
        watched = membershipWatchFrom(m, repPrefix, m2n_etcd::prefixEnd(repPrefix), repRev + 1,
                                      (int)std::min<int64_t>(kEtcdWatchSliceMs, std::max<int64_t>(1, deadline - nowMs())), &puts);
      }
      if (!watched) sleepUnlocked(kEtcdPollMaxMs);
      continue;
    }

    /* Per call and delivery (shard, domain): the first round some surviving
     * replica of the delivery lacks. Deliveries are independent, so a failed
     * GPU only leaves its own deliveries unfinished. */
    bool anyDead = false;
    for (char x : dead) anyDead = anyDead || x;
    json resume = json::array();
    bool any = false;
    std::string unexplained;
    for (size_t i = 0; i < vs->records.size(); i++) {
      ncclReshardMeshGroupInfo dstInfo{};
      std::vector<Delivery> dels;
      callDeliveries(m, v->isolationAxes, *vs->records[i], v->members, &dstInfo, &dels);
      json entries = json::array();
      for (const Delivery& dl : dels) {
        bool lost = false;
        int64_t from = -1;
        size_t alive = 0;
        for (size_t idx : dl.members) {
          if (dead[idx]) {
            lost = true;
            continue;
          }
          alive++;
          const json& rep = reports[S + (int)idx];
          if (!rep.contains("rounds") || !rep["rounds"].is_array() || rep["rounds"].size() <= i) continue;
          const int64_t done = rep["rounds"][i].get<int64_t>();
          if (done >= 0 && (from < 0 || done < from)) from = done;
        }
        /* Nothing to replay when every surviving replica of the delivery has
         * it, or none survives (then no one is left to need it). */
        if (from < 0 || alive == 0) continue;
        if (!lost && !anyDead) {
          unexplained = "call " + std::to_string(i) + " shard " + std::to_string(dl.shard) + " domain " +
                        std::to_string(dl.domain);
          continue;
        }
        /* Unfinished although its own delivery is whole, once a GPU died
         * elsewhere: something still couples it to the failure. Replayed as
         * collateral rather than failing the version. */
        entries.push_back(json::array({(int64_t)dl.shard, (int64_t)dl.domain, from}));
        any = true;
      }
      resume.push_back(entries);
    }
    if (!unexplained.empty()) {
      /* Stalled without a failed GPU in its set: maybe a lease has not
       * expired yet. */
      if (unexplainedSince < 0) unexplainedSince = nowMs();
      if (nowMs() - unexplainedSince > 2 * leaseMs + 1000) {
        return abortWith("transfer stalled without a GPU failure (" + unexplained + ")");
      }
      sleepUnlocked(20);
      continue;
    }
    if (!any) {
      *decision = json{{"action", "commit"}}.dump(); /* only failed GPUs, if any, missed data */
      return ncclSuccess;
    }
    /* Domain rounds changed per-GPU state (tails, call numbers, deferred calls) that the global
     * recovery does not account for; it once committed corrupt data. Fail instead. */
    if (vs->domainRounds > 0) return abortWith("a failure the domain-local recovery could not handle");
    const uint64_t nextGen = v->generation + vs->domainRounds + 1; /* past any domain replay epoch */
    if (nextGen >= (1ULL << kGenerationBits)) return abortWith("too many recoveries");
    json mj = json::array();
    for (const MemberId& x : survivors) mj.push_back(memberJson(x));
    *decision = json{{"action", "recover"}, {"members", mj}, {"resume", resume}, {"generation", nextGen}}.dump();
    RESHARD_WARN(-1, "view %llu: destination GPU(s) failed; replaying their replica sets as generation %llu%s",
                 (unsigned long long)v->version, (unsigned long long)v->generation + 1, anyDead ? "" : " (?)");
    return ncclSuccess;
  }
}

/* Revoke the replica comms `which` selects, every one before polling any, so
 * proxy-thread shutdowns on different comms overlap. A revoked set that keeps
 * all its members (`keep`) is rebuilt before reuse; one that lost a member is
 * shrunk for its next use (formReplicaComm). Whole sets are revoked too: each
 * member's queued broadcasts were dropped at a different point. */
ncclResult_t revokeComms(ViewState* vs, const std::function<bool(const CommEntry&)>& which,
                         const std::set<MemberId>& keep, int64_t deadline, const std::string& tag) {
  std::vector<std::pair<std::string, CommEntry*>> hit;
  for (auto& [lineage, e] : vs->comms) {
    if (e.comm == nullptr || e.revokeIssued || !which(e)) continue;
    bool lost = false;
    for (const MemberId& x : e.members) lost = lost || keep.count(x) == 0;
    e.revoked = !lost;
    e.revokeIssued = true;
    {
      M2nApiUnlock apiUnlock;
      const ncclResult_t revokeRc = ncclCommRevoke(e.comm, NCCL_REVOKE_DEFAULT);
      NCCL_M2N_CHECK(revokeRc == ncclInProgress ? ncclSuccess : revokeRc);
    }
    hit.push_back({lineage, &e});
  }
  mark(vs, tag + "all replica revokes issued");
  for (auto& [lineage, e] : hit) {
    for (;;) {
      ncclResult_t state = ncclInProgress;
      NCCL_M2N_CHECK(ncclCommGetAsyncError(e->comm, &state));
      if (state != ncclInProgress) {
        NCCL_M2N_CHECK(state);
        break;
      }
      NCCL_M2N_CHECK_ARG(nowMs() < deadline, -1, "easlViewComplete: replica comm %s did not quiesce after revoke",
                         lineage.c_str());
      sleepUnlocked(1);
    }
  }
  mark(vs, tag + std::to_string(hit.size()) + " replica comm(s) revoked and quiet");
  return ncclSuccess;
}

/* Stop everything in flight and move to the recovery epoch. */
ncclResult_t recover(easlView* v, ViewState* vs, const json& dec) {
  easlMembership* m = v->m;
  vs->recoveries++;
  M2nNvtxRange range("view: recover", kM2nNvtxSetup);
  std::vector<MemberId> survivors;
  NCCL_M2N_CHECK_ARG(dec.contains("members") && parseMembers(dec["members"], &survivors) == ncclSuccess, -1,
                     "easlViewComplete: malformed recovery decision");
  std::set<MemberId> keep(survivors.begin(), survivors.end());
  const int64_t deadline = membershipDeadline(m);

  if (vs->ex != nullptr) {
    /* 1. Release every stream wait. Healthy lanes finished before the
     *    report, so only the stalled ones have anything left. */
    NCCL_M2N_CHECK(sagViewAbort(vs->ex));
    mark(vs, "recover: transfers aborted, stream waits released");
    /* Stop host submissions, not NCCL's worker: its nonblocking wait is
     * cancellable. Revoke below aborts the worker before waiting for it. */
    NCCL_M2N_CHECK(sagViewStopIssuing(vs->ex, deadline));
    mark(vs, "recover: host issuer stopped");
    /* 2. Stop every replica set's broadcasts (see revokeComms). */
    NCCL_M2N_CHECK(revokeComms(vs, [](const CommEntry&) { return true; }, keep, deadline, "recover: "));

    /* 3. Let everything enqueued drain; 4. fresh round tokens. */
    NCCL_M2N_CHECK(sagViewWaitIdle(vs->ex, deadline));
    mark(vs, "recover: lane streams drained");
    NCCL_M2N_CHECK(sagViewReset(vs->ex, deadline));
    mark(vs, "recover: transport reset");
  }
  /* 5. The recovery epoch, bound by every survivor together. Its generation
   * comes with the decision: domain-local recoveries before it used some. */
  v->members = survivors;
  v->generation = dec.value("generation", v->generation + 1);
  {
    std::lock_guard<std::mutex> lock(m->mu);
    v->viewRank = findViewRank(m, v);
  }
  NCCL_M2N_CHECK_ARG(v->viewRank >= 0, -1,
                     "easlViewComplete: this GPU was declared failed (its lease expired); re-create the membership "
                     "handle and join again");
  if (m->liveness) v->deathsBase = m->deathsHandled = m->liveness->deaths(); /* handled by this recovery */
  updateLivenessRing(v);
  NCCL_M2N_CHECK(bindEpoch(v, vs));
  mark(vs, "recover: recovery epoch bound (full NIXL bind and metadata exchange)");
  vs->commFormMs = 0.0;
  return ncclSuccess;
}

/* ===== BEGIN domain-local recovery (NCCL_RESHARD_VIEW_DOMAIN_RECOVERY=1) =====
 * recover() above waits until every healthy flow has finished, then stops
 * every GPU, rebinds the world and replays. A failed GPU only blocks the lanes
 * whose delivery holds it (a lane carries one fixed set of replicas: one
 * shard, or all replicas of the replicated tensors), so this recovers just
 * those while every other lane keeps transferring. Round r of a version:
 *   1. the live members of those deliveries report once a lane stalled
 *      (drec/<E>/<r>/rep/<rank>), or already did in the barrier (done);
 *   2. source rank 0 decides as soon as they have (drec/<E>/<r>/dec): the
 *      dead, the participants (every source and the stalled members) and
 *      where each failed delivery resumes;
 *   3. the participants stop just those lanes, revoke the replica comms that
 *      hold a dead member, reset the lanes, meet at drec/<E>/<r>/ready
 *      and replay -- in the version's world, so with no NIXL rebind -- leaving
 *      the dead and the already complete members out of every delivery.
 * The version still commits through the barrier once everything is done.
 * A dead source, a death the coordinator cannot place in etcd or a missing
 * report hands the version to the global path ("global").
 * To remove: delete this block, the blocks and branches marked "domain-local
 * recovery" (here, reshard_sag_view.*, reshard_sag_lanes.h,
 * reshard_sag_nixl_lanes.cc) and the `domainMode` branches. */

std::string drecKey(const easlView* v, uint64_t r, const std::string& what) {
  return epochKey(v->m, "drec", epochOf(v->version, 0)) + "/" + membershipNum(r, 4) + "/" + what;
}

/* Source rank 0: round r's plan. Waits until etcd shows who died, then until
 * every live member of a delivery that holds one has reported -- stalled, here,
 * or done, in the barrier (then it is complete and sits the replay out). A
 * delivery's members are fixed per lane class (one shard, or every replica of
 * a replicated tensor), so "affected" is per lane, never per GPU. */
ncclResult_t decideDomains(easlView* v, ViewState* vs, uint64_t r, json* dec) {
  easlMembership* m = v->m;
  const int S = (int)v->sourceLeases.size();
  const size_t M = v->members.size();
  const int64_t deadline = nowMs() + (int64_t)m->stallTimeoutMs + m->syncTimeoutMs + 3LL * m->leaseTtlSec * 1000;
  auto global = [&](const std::string& why) {
    *dec = json{{"action", "global"}, {"reason", why}};
    return ncclSuccess;
  };
  const int64_t noneAfter = nowMs() + 200; /* deaths reach us through etcd, so it already shows them */
  std::vector<char> dead(M, 0);
  std::set<size_t> newDead;
  while (newDead.empty()) {
    std::vector<int64_t> liveSources;
    std::vector<MemberId> liveMembers;
    NCCL_M2N_CHECK(readLive(m, &liveSources, &liveMembers, nullptr));
    for (int s = 0; s < S; s++) {
      if (liveSources[(size_t)s] != v->sourceLeases[(size_t)s]) return global("source rank " + std::to_string(s) + " failed");
    }
    const std::set<MemberId> live(liveMembers.begin(), liveMembers.end());
    for (size_t i = 0; i < M; i++) {
      dead[i] = live.count(v->members[i]) == 0;
      if (dead[i] && vs->handledDead.count(i) == 0) newDead.insert(i);
    }
    if (newDead.empty()) {
      /* The death that woke us may already be handled (it fell inside the last round). */
      if (nowMs() >= noneAfter) {
        *dec = json{{"action", "none"}};
        return ncclSuccess;
      }
      sleepUnlocked(5);
    }
  }
  /* The deliveries holding a newly dead member, per call, and their live members. */
  std::vector<std::set<std::pair<int, int>>> hit(vs->records.size());
  std::set<std::array<int, 3>> hitKeys; /* deliveries replayed this round: their lanes stop */
  std::set<size_t> affected;
  for (size_t c = 0; c < vs->records.size(); c++) {
    ncclReshardMeshGroupInfo dstInfo{};
    std::vector<Delivery> dels;
    callDeliveries(m, v->isolationAxes, *vs->records[c], v->members, &dstInfo, &dels);
    for (const Delivery& dl : dels) {
      bool holds = false;
      for (size_t i : dl.members) holds = holds || newDead.count(i);
      if (!holds) continue;
      hit[c].insert({dl.shard, dl.domain});
      hitKeys.insert({laneClass(dstInfo), dl.shard, dl.domain});
      for (size_t i : dl.members) {
        if (!dead[i]) affected.insert(i);
      }
    }
  }
  const std::string repPrefix = drecKey(v, r, "rep/");
  const std::string barPrefix = epochKey(m, "rep", v->epoch()) + "/";
  std::map<size_t, json> stalled; /* member index -> its report */
  std::vector<char> excluded = dead;
  for (;;) {
    std::vector<m2n_etcd::KeyValue> a, b;
    int64_t revA = 0, revB = 0;
    NCCL_M2N_CHECK(m->etcd->getPrefix(repPrefix, &a, &revA));
    NCCL_M2N_CHECK(m->etcd->getPrefix(barPrefix, &b, &revB));
    std::map<int, json> here = parseReports(a, repPrefix, S + (int)M), bar = parseReports(b, barPrefix, S + (int)M);
    stalled.clear();
    excluded = dead;
    bool all = true;
    for (size_t i = 0; i < M; i++) {
      if (affected.count(i) == 0) continue;
      const int rank = S + (int)i;
      if (here.count(rank)) {
        stalled[i] = here[rank];
      } else if (bar.count(rank) && bar[rank].value("state", std::string()) == "done") {
        excluded[i] = 1;
      } else if (bar.count(rank)) {
        stalled[i] = bar[rank]; /* stalled in the barrier: it reads this round's decision there */
      } else {
        all = false;
      }
    }
    if (all) break;
    if (nowMs() >= deadline) return global("the members of a failed delivery did not report");
    std::vector<m2n_etcd::KeyValue> puts;
    bool watched;
    {
      M2nApiUnlock apiUnlock;
      watched = membershipWatchFrom(m, jobKey(m, "drec"), m2n_etcd::prefixEnd(jobKey(m, "rep")), std::min(revA, revB) + 1,
                                    (int)std::min<int64_t>(kEtcdWatchSliceMs, std::max<int64_t>(1, deadline - nowMs())), &puts);
    }
    if (!watched) sleepUnlocked(kEtcdPollMaxMs);
  }
  /* A reporter's deferred calls (never issued, e.g. because another GPU died during the last
   * round) are replayed this round too, if every live member of their delivery reported. */
  for (const auto& [i, rep] : stalled) {
    if (!rep.contains("deferred") || !rep["deferred"].is_array()) continue;
    for (const json& cj : rep["deferred"]) {
      const size_t c = cj.get<size_t>();
      if (c >= vs->records.size()) continue;
      ncclReshardMeshGroupInfo dstInfo{};
      std::vector<Delivery> dels;
      callDeliveries(m, v->isolationAxes, *vs->records[c], v->members, &dstInfo, &dels);
      for (const Delivery& dl : dels) {
        if (std::find(dl.members.begin(), dl.members.end(), i) == dl.members.end()) continue;
        bool all = true;
        for (size_t j : dl.members) all = all && (dead[j] || stalled.count(j));
        if (!all) continue;
        hit[c].insert({dl.shard, dl.domain});
        hitKeys.insert({laneClass(dstInfo), dl.shard, dl.domain});
      }
    }
  }
  /* Per call and affected delivery: the first round a stalled member lacks. */
  json resume = json::array();
  for (size_t c = 0; c < vs->records.size(); c++) {
    ncclReshardMeshGroupInfo dstInfo{};
    std::vector<Delivery> dels;
    callDeliveries(m, v->isolationAxes, *vs->records[c], v->members, &dstInfo, &dels, &excluded);
    json entries = json::array();
    for (const Delivery& dl : dels) {
      if (hit[c].count({dl.shard, dl.domain}) == 0) continue;
      int64_t from = -1;
      for (size_t idx : dl.members) {
        const json& rep = stalled[idx];
        if (!rep.contains("rounds") || !rep["rounds"].is_array() || rep["rounds"].size() <= c) continue;
        const int64_t done = rep["rounds"][c].get<int64_t>();
        if (done >= 0 && (from < 0 || done < from)) from = done;
      }
      if (from >= 0) entries.push_back(json::array({(int64_t)dl.shard, (int64_t)dl.domain, from}));
    }
    resume.push_back(entries);
  }
  json parts = json::array(), out = json::array();
  for (const auto& [i, rep] : stalled) parts.push_back(i);
  for (size_t i = 0; i < M; i++) {
    if (excluded[i]) out.push_back(i);
    if (dead[i]) vs->handledDead.insert(i);
  }
  *dec = json{{"action", "recover"}, {"dead", newDead}, {"lanes", hitKeys}, {"participants", parts}, {"excluded", out},
              {"resume", resume}};
  std::map<int, int> perShard; /* resume entries per shard, for the log */
  for (const json& entries : resume) {
    for (const json& e : entries) perShard[e[0].get<int>()]++;
  }
  RESHARD_INFO(v->viewRank, "VIEW-DOMDEC: round %llu dead %s excluded %s participants %s entries/shard %s",
               (unsigned long long)r, json(newDead).dump().c_str(), out.dump().c_str(), parts.dump().c_str(),
               json(perShard).dump().c_str());
  return ncclSuccess;
}

/* A participant's part of round r: stop and reset this GPU's lanes whose
 * delivery holds a newly dead member, meet the other participants, replay. */
ncclResult_t recoverDomains(easlView* v, ViewState* vs, uint64_t r, const json& dec, uint64_t seenDeaths) {
  easlMembership* m = v->m;
  const int S = (int)v->sourceLeases.size();
  const bool isSrc = v->viewRank < S;
  const std::string tag = "domain round " + std::to_string(r) + ": ";
  const int64_t deadline = membershipDeadline(m);
  const std::set<size_t> newDead = dec["dead"].get<std::set<size_t>>();
  std::vector<char> excluded(v->members.size(), 0);
  for (const json& i : dec["excluded"]) excluded[i.get<size_t>()] = 1;

  /* The lanes whose delivery is replayed (holds a newly dead member, or one whose calls were
   * deferred); their receivers (sources). */
  const std::set<std::array<int, 3>> laneHit = dec["lanes"].get<std::set<std::array<int, 3>>>();
  uint64_t mask = 0;
  std::set<int> peerSet;
  for (const auto& rec : vs->records) {
    for (const auto& t : rec->tails) {
      const auto it = vs->laneMembers.find(t.lane);
      const auto key = vs->laneKey.find(t.lane);
      if (it == vs->laneMembers.end() || key == vs->laneKey.end() || laneHit.count(key->second) == 0) continue;
      mask |= 1ULL << t.lane;
      if (isSrc) {
        for (size_t i : it->second) peerSet.insert(S + (int)i);
      }
    }
  }
  const std::vector<int> peers(peerSet.begin(), peerSet.end());
  NCCL_M2N_CHECK(sagViewAbortLanes(vs->ex, mask, peers, deadline));
  mark(vs, tag + "lanes holding the dead GPU(s) aborted");
  if (!isSrc) {
    std::set<MemberId> keep;
    for (size_t i = 0; i < v->members.size(); i++) {
      if (!excluded[i]) keep.insert(v->members[i]);
    }
    std::set<MemberId> gone;
    for (size_t i : newDead) gone.insert(v->members[i]);
    auto holdsDead = [&](const CommEntry& e) {
      for (const MemberId& x : e.members) {
        if (gone.count(x)) return true;
      }
      return false;
    };
    NCCL_M2N_CHECK(revokeComms(vs, holdsDead, keep, deadline, tag));
  }
  NCCL_M2N_CHECK(sagViewResetLanes(vs->ex, mask, deadline));
  for (auto& rec : vs->records) {
    rec->tails.erase(std::remove_if(rec->tails.begin(), rec->tails.end(),
                                    [&](const CallRecord::Tail& t) { return mask >> t.lane & 1; }),
                     rec->tails.end());
  }
  mark(vs, tag + "lanes reset");

  /* No participant replays before all have stopped writing to the failed deliveries. */
  const std::string ready = drecKey(v, r, "ready/");
  NCCL_M2N_CHECK(m->etcd->put(ready + membershipNum((uint64_t)v->viewRank, kSeqChars), "1", /*lease=*/0));
  std::string what = "the participants of domain round " + std::to_string(r);
  for (;;) {
    std::vector<m2n_etcd::KeyValue> kvs;
    int64_t rev = 0;
    NCCL_M2N_CHECK(m->etcd->getPrefix(ready, &kvs, &rev));
    /* Every source and every participant is ready -- or died meanwhile (its replay then
     * stalls and the next round handles it). */
    std::set<int> readyRanks;
    for (const auto& kv : kvs) readyRanks.insert((int)strtol(kv.key.c_str() + ready.size(), nullptr, 10));
    std::vector<int64_t> liveSources;
    std::vector<MemberId> liveMembers;
    NCCL_M2N_CHECK(readLive(m, &liveSources, &liveMembers, nullptr));
    const std::set<MemberId> live(liveMembers.begin(), liveMembers.end());
    bool all = true;
    for (int q = 0; q < S; q++) all = all && readyRanks.count(q);
    for (const json& i : dec["participants"]) {
      const size_t idx = i.get<size_t>();
      all = all && (readyRanks.count(S + (int)idx) || !live.count(v->members[idx]));
    }
    if (all) break;
    NCCL_M2N_CHECK_ARG(nowMs() < deadline, v->viewRank, "domain recovery: timed out waiting for %s", what.c_str());
    std::vector<m2n_etcd::KeyValue> puts;
    bool watched;
    {
      M2nApiUnlock apiUnlock;
      watched = membershipWatchFrom(m, ready, m2n_etcd::prefixEnd(ready), rev + 1, (int)kEtcdWatchSliceMs, &puts);
    }
    if (!watched) sleepUnlocked(kEtcdPollMaxMs);
  }
  mark(vs, tag + "every participant ready");
  /* The deaths seen when the round began are handled; one since then wakes the next round. */
  v->deathsBase = seenDeaths;

  const json& resume = dec["resume"];
  NCCL_M2N_CHECK_ARG(resume.is_array() && resume.size() == vs->records.size(), v->viewRank,
                     "domain recovery: the decision does not cover this GPU's %zu calls", vs->records.size());
  DomainReplay dr;
  dr.epoch = epochOf(v->version, v->generation + r);
  dr.dead = &excluded;
  vs->replayIndex = 0;
  vs->commFormMs = 0.0;
  int replayed = 0;
  for (size_t c = 0; c < vs->records.size(); c++) {
    if (!resume[c].is_array() || resume[c].empty()) continue;
    ResumeMap from;
    for (const json& e : resume[c]) from[{e[0].get<int>(), e[1].get<int>()}] = e[2].get<int64_t>();
    NCCL_M2N_CHECK(runCall(v, vs, vs->records[c].get(), &from, /*replay=*/true, nullptr, &dr));
    replayed++;
  }
  char buf[160];
  snprintf(buf, sizeof(buf), "replay: %d call(s) issued, of which %.1f ms forming replica comms", replayed,
           vs->commFormMs);
  mark(vs, tag + buf);
  return ncclSuccess;
}

/* Take part in the version's domain recovery rounds: apply every decision
 * already published (this GPU may have been elsewhere), then -- a stalled
 * member reports, source rank 0 decides, the others wait -- the next one.
 * *acted: this GPU replayed something, so its local wait starts over. Sets
 * vs->domainGlobal when the version goes to the global path instead. */
ncclResult_t domainRound(easlView* v, ViewState* vs, const LocalOutcome& local, bool* acted) {
  easlMembership* m = v->m;
  vs->recoveries++;
  const int S = (int)v->sourceLeases.size();
  const bool isSrc = v->viewRank < S;
  const int64_t deadline = nowMs() + (int64_t)m->stallTimeoutMs + 2LL * m->syncTimeoutMs + 3LL * m->leaseTtlSec * 1000;
  const uint64_t seen = m->liveness ? m->liveness->deaths() : v->deathsBase; /* what this round can handle */
  *acted = false;
  { /* A GPU that died or left before this view was taken still bumps the liveness count;
     * it is not this view's. etcd shows any counted death already (fence revokes first). */
    std::vector<int64_t> liveSources;
    std::vector<MemberId> liveMembers;
    NCCL_M2N_CHECK(readLive(m, &liveSources, &liveMembers, nullptr));
    const std::set<MemberId> live(liveMembers.begin(), liveMembers.end());
    bool ours = false;
    for (int s = 0; s < S; s++) ours = ours || liveSources[(size_t)s] != v->sourceLeases[(size_t)s];
    for (const MemberId& x : v->members) ours = ours || live.count(x) == 0;
    if (!ours) {
      v->deathsBase = seen;
      *acted = true;
      return ncclSuccess;
    }
  }
  for (;;) {
    const uint64_t r = vs->domainRounds + 1;
    const std::string decKey = drecKey(v, r, "dec");
    bool found = false;
    m2n_etcd::KeyValue kv;
    NCCL_M2N_CHECK(m->etcd->get(decKey, &found, &kv));
    json dec;
    if (found) {
      dec = json::parse(kv.value, nullptr, false);
    } else if (v->viewRank == 0) {
      mark(vs, "domain round " + std::to_string(r) + ": deciding");
      NCCL_M2N_CHECK(decideDomains(v, vs, r, &dec));
      bool created = false;
      std::string existing;
      NCCL_M2N_CHECK(m->etcd->putIfAbsent(decKey, dec.dump(), 0, &created, &existing));
      if (!created) dec = json::parse(existing, nullptr, false);
    } else if (!isSrc && local.done) {
      return ncclSuccess; /* complete here, and no decision left to apply */
    } else {
      if (!isSrc) {
        NCCL_M2N_CHECK(m->etcd->put(drecKey(v, r, "rep/") + membershipNum((uint64_t)v->viewRank, kSeqChars),
                                    json{{"rounds", local.rounds}, {"deferred", local.deferred}}.dump(), /*lease=*/0));
        mark(vs, "domain round " + std::to_string(r) + ": stalled, report written");
      }
      std::string text;
      const std::string what = "the decision of domain round " + std::to_string(r);
      NCCL_M2N_CHECK(membershipWaitKey(m, decKey, deadline, &text, what.c_str()));
      dec = json::parse(text, nullptr, false);
    }
    NCCL_M2N_CHECK_ARG(dec.is_object() && dec.contains("action"), v->viewRank, "domain recovery: malformed decision");
    vs->domainRounds = r;
    if (dec["action"] == "none") { /* nothing new: that death was handled by the previous round */
      v->deathsBase = seen;
      *acted = true;
      return ncclSuccess;
    }
    if (dec["action"] != "recover") {
      RESHARD_WARN(v->viewRank, "view %llu: domain recovery hands over to the global path (%s)",
                   (unsigned long long)v->version, dec.value("reason", std::string("?")).c_str());
      vs->domainGlobal = true;
      return ncclSuccess;
    }
    bool participant = isSrc;
    for (const json& i : dec["participants"]) participant = participant || S + i.get<int>() == v->viewRank;
    if (participant) {
      mark(vs, "domain round " + std::to_string(r) + ": decision received");
      NCCL_M2N_CHECK(recoverDomains(v, vs, r, dec, seen));
      *acted = true;
      return ncclSuccess;
    }
    /* Not ours: the death is handled elsewhere, so wait for our own lanes as usual. */
    v->deathsBase = seen;
    *acted = true;
    return ncclSuccess;
  }
}

/* At the commit: this GPU's replica comms that still hold a member who died
 * this version are revoked (one that was complete sat its domain's replay out
 * and kept its handle), so the next version re-forms them cleanly. */
ncclResult_t revokeDeadComms(easlView* v, ViewState* vs) {
  std::vector<int64_t> liveSources;
  std::vector<MemberId> liveMembers;
  NCCL_M2N_CHECK(readLive(v->m, &liveSources, &liveMembers, nullptr));
  const std::set<MemberId> keep(liveMembers.begin(), liveMembers.end());
  auto lostOne = [&](const CommEntry& e) {
    for (const MemberId& x : e.members) {
      if (keep.count(x) == 0) return true;
    }
    return false;
  };
  return revokeComms(vs, lostOne, keep, membershipDeadline(v->m), "commit: ");
}
/* ===== END domain-local recovery ========================================== */

}  // namespace

/* ------------------------------------------------------------- internal */

bool viewIsLive(easlView* v) {
  std::lock_guard<std::mutex> lock(gViewsMu);
  return v != nullptr && gViews.count(v) != 0;
}

int viewRankOf(const easlView* v) {
  return v->viewRank;
}

void viewReleaseMembershipState(easlMembership* m) {
  M2nApiLock apiLock;
  for (auto it = gViewStates.begin(); it != gViewStates.end(); ++it) {
    if ((*it)->m == m) {
      destroyViewState(it->get());
      gViewStates.erase(it);
      break;
    }
  }
}

void viewStateFinalizeAll() {
  for (auto& vs : gViewStates) destroyViewState(vs.get());
  gViewStates.clear();
}

ncclResult_t viewRunReshard(easlView* v, const easlMesh_t* dstPublicMesh, const easlDistTensor_t* src,
                            const easlDistTensor_t* dst, cudaStream_t callerStream) {
  easlMembership* m = v->m;
  NCCL_M2N_CHECK_ARG(membershipIsLive(m), -1, "easlReshardView: the view's membership handle was destroyed");
  const int S = (int)v->sourceLeases.size();
  const int me = v->viewRank;

  /* Destination mesh = the job's replica mesh; source mesh = the sources. */
  bool sameShape = dstPublicMesh->ndims == (int)m->replicaDims.size();
  for (int i = 0; sameShape && i < dstPublicMesh->ndims; i++) {
    sameShape = dstPublicMesh->dims[i] == m->replicaDims[(size_t)i];
  }
  NCCL_M2N_CHECK_ARG(sameShape, me, "easlReshardView: dst->mesh must have the job's replica mesh shape");
  ReshardMeshInterval srcInterval{};
  NCCL_M2N_CHECK(computeReshardMeshInterval(src->mesh, me, &srcInterval));
  NCCL_M2N_CHECK_ARG(srcInterval.size == S, me, "easlReshardView: src->mesh has %d ranks, the job has %d sources",
                     srcInterval.size, S);
  NCCL_M2N_CHECK_ARG(v->version <= kMaxVersion, me, "easlReshardView: version %llu too large",
                     (unsigned long long)v->version);
  if (me >= 0) {
    NCCL_M2N_CHECK_ARG(me >= S || src->dataPtr != nullptr, me, "easlReshardView: src->dataPtr is NULL on a source");
    NCCL_M2N_CHECK_ARG(me < S || dst->dataPtr != nullptr, me,
                       "easlReshardView: dst->dataPtr is NULL on a destination");
  }

  /* Record the call (descriptors copied; buffers stay the caller's until
   * easlViewComplete returns). */
  ViewState* vs = nullptr;
  NCCL_M2N_CHECK(getViewState(m, &vs));
  if (!vs->haveRecords || vs->recordsVersion != v->version) {
    clearRecords(vs);
    vs->haveRecords = true;
    vs->recordsVersion = v->version;
  }
  std::unique_ptr<CallRecord> rec(new (std::nothrow) CallRecord());
  NCCL_M2N_CHECK_ARG(rec != nullptr, me, "easlReshardView: allocation failed");
  rec->srcMesh = *src->mesh;
  rec->dstMesh = *dst->mesh;
  for (int d = 0; d < EASL_RESHARD_MAX_MESH_DIMS; d++) {
    rec->srcDims[d] = src->mesh->dims[d];
    rec->dstDims[d] = dst->mesh->dims[d];
    rec->srcPl[d] = src->placements[d];
    rec->dstPl[d] = dst->placements[d];
  }
  rec->srcMesh.dims = rec->srcDims;
  rec->dstMesh.dims = rec->dstDims;
  rec->src = *src;
  rec->dst = *dst;
  for (int d = 0; d < src->ndims; d++) {
    rec->srcShape[d] = src->localShape[d];
    rec->dstShape[d] = dst->localShape[d];
  }
  rec->src.localShape = rec->srcShape;
  rec->dst.localShape = rec->dstShape;
  rec->src.mesh = &rec->srcMesh;
  rec->dst.mesh = &rec->dstMesh;
  rec->src.placements = rec->srcPl;
  rec->dst.placements = rec->dstPl;
  CallRecord* r = rec.get();
  vs->records.push_back(std::move(rec));
  return runCall(v, vs, r, nullptr, /*replay=*/false, callerStream);
}

/* ------------------------------------------------------------- public API */

extern "C" {

ncclResult_t easlViewAcquire(easlMembership_t m, uint64_t version, easlView_t* out) {
  m2nClearLastError();
  NCCL_M2N_CHECK_ARG(out != nullptr, -1, "easlViewAcquire: out is NULL");
  *out = nullptr;
  NCCL_M2N_CHECK_ARG(membershipIsLive(m), -1, "easlViewAcquire: unknown membership handle");
  MembershipRole role;
  int sourceRank;
  {
    std::lock_guard<std::mutex> lock(m->mu);
    role = m->role;
    sourceRank = m->sourceRank;
  }
  NCCL_M2N_CHECK_ARG(role != MembershipRole::kNone, -1,
                     "easlViewAcquire: join first (easlSourceJoin or easlMemberJoin)");
  NCCL_M2N_CHECK_ARG(version <= kMaxVersion, -1, "easlViewAcquire: version %llu too large",
                     (unsigned long long)version);

  M2nNvtxRange acquireRange("view: acquire", kM2nNvtxSetup);
  const std::string key = epochKey(m, "views", epochOf(version, 0));
  std::string text;
  if (role == MembershipRole::kSource && sourceRank == 0) {
    std::vector<m2n_etcd::KeyValue> newest;
    const std::string prefix = jobKey(m, "views");
    NCCL_M2N_CHECK(m->etcd->getRange(prefix, m2n_etcd::prefixEnd(prefix), 1, /*descending=*/true, &newest));
    if (!newest.empty() && newest[0].key > key) {
      NCCL_M2N_FAIL(ncclInvalidUsage, -1, "easlViewAcquire: version %llu is older than the newest view",
                    (unsigned long long)version);
    }
    NCCL_M2N_CHECK(publishView(m, version, key, &text));
  } else {
    char what[64];
    snprintf(what, sizeof(what), "view %llu from source rank 0", (unsigned long long)version);
    NCCL_M2N_CHECK(membershipWaitKey(m, key, membershipDeadline(m), &text, what));
  }

  std::unique_ptr<easlView> v(new (std::nothrow) easlView());
  NCCL_M2N_CHECK_ARG(v != nullptr, -1, "easlViewAcquire: allocation failed");
  NCCL_M2N_CHECK(parseView(m, version, text, v.get()));
  {
    std::lock_guard<std::mutex> lock(m->mu);
    v->viewRank = findViewRank(m, v.get());
    v->deathsBase = m->deathsHandled; /* a death after the last version counts for this one */
  }
  updateLivenessRing(v.get());
  RESHARD_DEBUG(-1, "view %llu: this GPU is %s", (unsigned long long)version,
                v->viewRank < 0 ? "not part of it" : ("rank " + std::to_string(v->viewRank)).c_str());
  {
    std::lock_guard<std::mutex> lock(gViewsMu);
    gViews.insert(v.get());
  }
  *out = v.release();
  return ncclSuccess;
}

ncclResult_t easlViewGetInfo(easlView_t v, uint64_t* version, int* numSources, int* numMembers, int* viewRank) {
  m2nClearLastError();
  NCCL_M2N_CHECK_ARG(viewIsLive(v), -1, "easlViewGetInfo: unknown view");
  if (version != nullptr) *version = v->version;
  if (numSources != nullptr) *numSources = (int)v->sourceLeases.size();
  if (numMembers != nullptr) *numMembers = (int)v->members.size();
  if (viewRank != nullptr) *viewRank = v->viewRank;
  return ncclSuccess;
}

namespace {

/* Non-coordinator side of the completion handshake: the decision source rank
 * 0 wrote or, once every GPU reported done, the commit this GPU writes itself
 * (the coordinator would reach the same one; put-if-absent keeps a single
 * decision either way). Watches the job's dec/ .. rep/ key range, so either a
 * report or the decision wakes it. */
ncclResult_t waitDecision(easlView* v, ViewState* vs, uint64_t epoch, const std::string& decKey, int64_t deadline,
                          std::string* decText, bool* domainDec) {
  easlMembership* m = v->m;
  const int W = (int)v->sourceLeases.size() + (int)v->members.size();
  const std::string repPrefix = epochKey(m, "rep", epoch) + "/";
  const std::string watchFrom = jobKey(m, "dec"); /* .. rep/, so drec/ too */
  const std::string watchEnd = m2n_etcd::prefixEnd(jobKey(m, "rep"));
  *domainDec = false;
  int sleepMs = 1;
  for (;;) {
    bool found = false;
    m2n_etcd::KeyValue kv;
    int64_t decRev = 0;
    if (vs->domainMode && !vs->domainGlobal) { /* domain-local recovery: a round this GPU has not applied */
      NCCL_M2N_CHECK(m->etcd->get(drecKey(v, vs->domainRounds + 1, "dec"), &found, &kv, &decRev));
      if (found) {
        *domainDec = true;
        return ncclSuccess;
      }
    }
    NCCL_M2N_CHECK(m->etcd->get(decKey, &found, &kv, &decRev));
    if (found) {
      *decText = kv.value;
      return ncclSuccess;
    }
    std::vector<m2n_etcd::KeyValue> kvs;
    int64_t repRev = 0;
    NCCL_M2N_CHECK(m->etcd->getPrefix(repPrefix, &kvs, &repRev));
    if (allReportsDone(parseReports(kvs, repPrefix, W), W)) {
      const std::string commit = json{{"action", "commit"}}.dump();
      bool created = false;
      std::string existing;
      NCCL_M2N_CHECK(m->etcd->putIfAbsent(decKey, commit, 0, &created, &existing));
      *decText = created ? commit : existing;
      return ncclSuccess;
    }
    const int64_t left = deadline - nowMs();
    if (left <= 0) {
      NCCL_M2N_FAIL(ncclRemoteError, v->viewRank, "timed out waiting for the completion decision of source rank 0 (%s)",
                    decKey.c_str());
    }
    std::vector<m2n_etcd::KeyValue> puts;
    bool watched;
    {
      M2nApiUnlock apiUnlock;
      watched = membershipWatchFrom(m, watchFrom, watchEnd, std::min(decRev, repRev) + 1,
                                    (int)std::min<int64_t>(left, kEtcdWatchSliceMs), &puts);
    }
    if (!watched) {
      sleepUnlocked(sleepMs);
      sleepMs = std::min(sleepMs * 2, kEtcdPollMaxMs);
    }
  }
}

}  // namespace

ncclResult_t easlViewComplete(easlView_t v) {
  NCCL_M2N_CHECK_ARG(!m2nGroupIsActive(), -1, "easlViewComplete is not supported inside easlM2nGroupStart/End");
  M2nApiLock apiLock;
  m2nClearLastError();
  NCCL_M2N_CHECK_ARG(viewIsLive(v), -1, "easlViewComplete: unknown view");
  easlMembership* m = v->m;
  NCCL_M2N_CHECK_ARG(membershipIsLive(m), -1, "easlViewComplete: the view's membership handle was destroyed");
  if (v->viewRank < 0) return ncclSuccess; /* not part of this version */
  ViewState* vs = nullptr;
  NCCL_M2N_CHECK(getViewState(m, &vs));
  if (!vs->haveRecords || vs->recordsVersion != v->version) {
    clearRecords(vs); /* no calls this version */
    vs->haveRecords = true;
    vs->recordsVersion = v->version;
  }
  int savedDev = -1;
  NCCL_M2N_CUDACHECK(cudaGetDevice(&savedDev));
  if (vs->dev >= 0 && vs->dev != savedDev) NCCL_M2N_CUDACHECK(cudaSetDevice(vs->dev));
  struct RestoreDevice {
    int dev;
    ~RestoreDevice() { (void)cudaSetDevice(dev); }
  } restore{savedDev};
  const bool coordinator = v->viewRank == 0;
  const bool isSrc = v->viewRank < (int)v->sourceLeases.size();
  M2nNvtxRange completeRange("view: complete", kM2nNvtxSync);
  vs->timeline.clear();
  vs->domainRounds = 0; /* domain-local recovery: per version */
  vs->domainGlobal = vs->bindGoneEpoch == v->epoch(); /* unbound epoch: only the global path rebinds */
  vs->handledDead.clear();
  mark(vs, "easlViewComplete entered");
  /* Printed on the way out if this call recovered (whatever the outcome). */
  struct PrintTimeline {
    easlView* v;
    ViewState* vs;
    ~PrintTimeline() {
      if ((v->generation == 0 && vs->domainRounds == 0) || vs->timeline.empty()) return;
      const double t0 = vs->timeline.front().second;
      double prev = t0;
      for (const auto& [step, t] : vs->timeline) {
        RESHARD_WARN(v->viewRank, "recovery timeline view %llu: +%9.1f ms (%8.1f ms) %s", (unsigned long long)v->version,
                     t - t0, t - prev, step.c_str());
        prev = t;
      }
    }
  } printTimeline{v, vs};

  for (;;) {
    const uint64_t epoch = v->epoch();
    const std::string gen = "gen " + std::to_string(v->generation) + ": ";
    LocalOutcome local;
    const bool domainOn = vs->domainMode && !vs->domainGlobal; /* domain-local recovery */
    {
      M2nNvtxRange r("view: complete: wait local GPU work", kM2nNvtxSync);
      NCCL_M2N_CHECK(waitLocal(v, vs, &local, /*exitOnDeath=*/domainOn));
    }
    mark(vs, gen + (local.done ? "local work done" : "local work stalled (stall timeout)"));
    if (domainOn && !local.done && m->liveness && m->liveness->deaths() != v->deathsBase) {
      /* domain-local recovery: recover the failed domain now; the others keep
       * transferring. Then wait again (or, handed over, the global way). */
      bool acted = false;
      NCCL_M2N_CHECK(domainRound(v, vs, local, &acted));
      if (acted || vs->domainGlobal) continue;
    }
    if (!local.done) {
      RESHARD_WARN(v->viewRank, "view %llu (generation %llu): transfer stalled: %s", (unsigned long long)v->version,
                   (unsigned long long)v->generation, local.why.c_str());
    }
    const std::string report =
        json{{"state", local.done ? "done" : "stalled"}, {"why", local.why}, {"rounds", local.rounds}}.dump();
    {
      M2nNvtxRange r("view: complete: put report", kM2nNvtxSync);
      NCCL_M2N_CHECK(m->etcd->put(epochKey(m, "rep", epoch) + "/" + membershipNum((uint64_t)v->viewRank, kSeqChars),
                                  report, /*lease=*/0));
    }
    mark(vs, gen + "report written to etcd");

    const std::string decKey = epochKey(m, "dec", epoch);
    std::string decText;
    M2nNvtxRange decRange(coordinator ? "view: complete: decide" : "view: complete: wait decision", kM2nNvtxSync);
    bool domainNext = false; /* domain-local recovery: a round to take part in first */
    if (coordinator) {
      NCCL_M2N_CHECK(decide(v, vs, &decText, &domainNext));
      if (!domainNext) {
        bool created = false;
        std::string existing;
        NCCL_M2N_CHECK(m->etcd->putIfAbsent(decKey, decText, 0, &created, &existing));
        if (!created) decText = existing;
      }
    } else {
      const int64_t deadline =
          nowMs() + (int64_t)m->stallTimeoutMs + 2LL * m->syncTimeoutMs + 3 * m->leaseTtlSec * 1000;
      NCCL_M2N_CHECK(waitDecision(v, vs, epoch, decKey, deadline, &decText, &domainNext));
    }
    if (domainNext) {
      bool acted = false;
      NCCL_M2N_CHECK(domainRound(v, vs, local, &acted));
      continue; /* report again: done, or after the replay */
    }
    json dec = json::parse(decText, nullptr, false);
    NCCL_M2N_CHECK_ARG(dec.is_object() && dec.contains("action") && dec["action"].is_string(), -1,
                       "easlViewComplete: malformed decision %.200s", decText.c_str());
    const std::string action = dec["action"].get<std::string>();
    mark(vs, gen + "decision " + action + " received");
    if (action == "commit") {
      if (vs->domainRounds > 0 && !isSrc) NCCL_M2N_CHECK(revokeDeadComms(v, vs)); /* domain-local recovery */
      destroyRetired(vs); /* every lane of this GPU is done */
      if (m->liveness) m->deathsHandled = m->liveness->deaths();
      RESHARD_INFO(v->viewRank, "view %llu committed after %llu recovery(ies)", (unsigned long long)v->version,
                   (unsigned long long)v->generation);
      return ncclSuccess;
    }
    if (action != "recover") {
      NCCL_M2N_FAIL(ncclRemoteError, v->viewRank, "easlViewComplete: version %llu aborted: %s",
                    (unsigned long long)v->version, dec.value("reason", std::string("?")).c_str());
    }

    /* Recover, then replay every unfinished call from its resume round. Every
     * surviving GPU replays the same calls in the same order. */
    NCCL_M2N_CHECK(recover(v, vs, dec));
    NCCL_M2N_CHECK_ARG(dec.contains("resume") && dec["resume"].is_array() &&
                           dec["resume"].size() == vs->records.size(),
                       -1, "easlViewComplete: the decision does not cover this GPU's %zu calls", vs->records.size());
    const json& resume = dec["resume"];
    int replayed = 0;
    for (size_t i = 0; i < vs->records.size(); i++) {
      if (!resume[i].is_array() || resume[i].empty()) continue;
      ResumeMap from;
      for (const json& e : resume[i]) {
        NCCL_M2N_CHECK_ARG(e.is_array() && e.size() == 3, -1, "easlViewComplete: malformed resume entry");
        from[{e[0].get<int>(), e[1].get<int>()}] = e[2].get<int64_t>();
      }
      NCCL_M2N_CHECK(runCall(v, vs, vs->records[i].get(), &from, /*replay=*/true, nullptr));
      replayed++;
    }
    char buf[160];
    snprintf(buf, sizeof(buf), "replay: %d call(s) issued, of which %.1f ms forming replica comms", replayed,
             vs->commFormMs);
    mark(vs, buf);
  }
}

ncclResult_t easlViewFence(easlView_t v, uint64_t* fence) {
  NCCL_M2N_CHECK_ARG(fence != nullptr, -1, "easlViewFence: fence is NULL");
  M2nApiLock apiLock;
  m2nClearLastError();
  NCCL_M2N_CHECK_ARG(viewIsLive(v), -1, "easlViewFence: unknown view");
  easlMembership* m = v->m;
  NCCL_M2N_CHECK_ARG(membershipIsLive(m), -1, "easlViewFence: the view's membership handle was destroyed");
  ViewState* vs = nullptr;
  NCCL_M2N_CHECK(getViewState(m, &vs));
  if (!vs->haveRecords || vs->recordsVersion != v->version) {
    clearRecords(vs); /* no calls this version yet */
    vs->haveRecords = true;
    vs->recordsVersion = v->version;
  }
  const int S = (int)v->sourceLeases.size();
  ViewState::FenceRec f;
  f.from = vs->fences.empty() ? 0 : vs->fences.back().to;
  f.to = vs->records.size();
  f.recoveries = vs->recoveries;
  f.expected = (int)v->members.size();
  if (f.to > f.from) f.key = vs->records[f.to - 1]->callSeq; /* drawn on every GPU, so all agree */
  std::map<std::string, ViewState::FenceComm> comms;
  comms.swap(vs->fenceComms);
  bool deferred = false;
  for (size_t i = f.from; i < f.to; i++) deferred = deferred || vs->records[i]->deferred;
  /* Like a call after a known death (runCall), the fence is not issued then: the members of a comm
   * must issue the same NCCL work, and a deferred call is replayed from its sources. */
  f.abandoned = deferred || (!vs->domainMode && m->liveness && m->liveness->deaths() != v->deathsBase);
  if (v->viewRank >= S && !f.abandoned && f.to > f.from && vs->ex != nullptr) {
    int dev = -1;
    NCCL_M2N_CUDACHECK(cudaGetDevice(&dev));
    NCCL_M2N_CHECK_ARG(dev == vs->dev, v->viewRank, "easlViewFence: called on device %d, the pipeline is on %d", dev,
                       vs->dev);
    for (const auto& [lineage, fc] : comms) { /* by lineage: the same order on every member */
      auto slot = std::make_shared<SagViewFence>();
      NCCL_M2N_CHECK(sagViewFence(vs->ex, fc.lane, fc.comm, fc.members, slot));
      f.slots.push_back(std::move(slot));
    }
    /* Every source learns that this GPU holds the range: its own unpack is all a recovery would resume from. */
    std::vector<int> sources(S);
    for (int r = 0; r < S; r++) sources[(size_t)r] = r;
    NCCL_M2N_CHECK(sagViewFenceAck(vs->ex, f.key, std::move(sources)));
  }
  *fence = vs->fences.size();
  vs->fences.push_back(std::move(f));
  return ncclSuccess;
}

ncclResult_t easlViewFenceSettled(easlView_t v, uint64_t fence, int wait, int* settled) {
  NCCL_M2N_CHECK_ARG(settled != nullptr, -1, "easlViewFenceSettled: settled is NULL");
  *settled = 0;
  M2nApiLock apiLock;
  m2nClearLastError();
  NCCL_M2N_CHECK_ARG(viewIsLive(v), -1, "easlViewFenceSettled: unknown view");
  easlMembership* m = v->m;
  NCCL_M2N_CHECK_ARG(membershipIsLive(m), -1, "easlViewFenceSettled: the view's membership handle was destroyed");
  if (v->viewRank < 0) { /* not in this version: nothing of it is read or written here */
    *settled = 1;
    return ncclSuccess;
  }
  const bool src = v->viewRank < (int)v->sourceLeases.size();
  ViewState* vs = findViewState(m);
  NCCL_M2N_CHECK_ARG(vs != nullptr && vs->haveRecords && vs->recordsVersion == v->version && fence < vs->fences.size(),
                     v->viewRank, "easlViewFenceSettled: view %llu has no fence %llu", (unsigned long long)v->version,
                     (unsigned long long)fence);
  Liveness* live = m->liveness.get();
  const int64_t deadline = nowMs() + (int64_t)m->stallTimeoutMs;
  for (;;) { /* re-read each pass: the lock is dropped while sleeping and records may grow */
    ViewState::FenceRec& f = vs->fences[fence];
    if (f.abandoned) return ncclSuccess;
    bool all = true;
    for (size_t i = f.from; all && i < f.to; i++) {
      const CallRecord& rec = *vs->records[i];
      if (rec.deferred) return ncclSuccess; /* only easlViewComplete settles it */
      if (src || !rec.isDst) continue;
      for (const auto& t : rec.tails) {
        bool done = false;
        NCCL_M2N_CHECK(tailDone(vs, t, &done));
        if (!done) {
          all = false;
          break;
        }
      }
    }
    if (src) {
      /* An ack from before a recovery may name a GPU whose replay rewrote its data since. */
      if (f.recoveries != vs->recoveries) return ncclSuccess;
      f.acked = f.acked || f.to == f.from || (vs->ex != nullptr && sagViewFenceAcked(vs->ex, f.key, f.expected));
      all = f.acked;
    }
    for (size_t i = 0; all && i < f.slots.size(); i++) {
      bool done = false, holds = false;
      NCCL_M2N_CHECK(sagViewFenceState(*f.slots[i], &done, &holds));
      if (done && !holds) return ncclSuccess; /* aborted or revoked: it never will */
      all = done;
    }
    if (all) {
      *settled = 1;
      return ncclSuccess;
    }
    if (!wait || (vs->ex != nullptr && sagViewFailed(vs->ex)) || (live != nullptr && live->deaths() != v->deathsBase) ||
        nowMs() >= deadline)
      return ncclSuccess;
    sleepUnlocked(1);
  }
}

ncclResult_t easlViewRecovered(easlView_t v, int* recovered) {
  NCCL_M2N_CHECK_ARG(recovered != nullptr, -1, "easlViewRecovered: recovered is NULL");
  M2nApiLock apiLock;
  m2nClearLastError();
  NCCL_M2N_CHECK_ARG(viewIsLive(v), -1, "easlViewRecovered: unknown view");
  ViewState* vs = findViewState(v->m);
  /* A global recovery bumps the generation; a domain-local one replays in the
   * same epoch and is counted per version in domainRounds. */
  *recovered = v->generation > 0 || (vs != nullptr && vs->domainRounds > 0);
  return ncclSuccess;
}

ncclResult_t easlViewRelease(easlView_t v) {
  m2nClearLastError();
  {
    std::lock_guard<std::mutex> lock(gViewsMu);
    if (v == nullptr || gViews.erase(v) == 0) {
      NCCL_M2N_FAIL(ncclInvalidArgument, -1, "easlViewRelease: unknown or already released view");
    }
  }
  delete v;
  return ncclSuccess;
}

}  // extern "C"
