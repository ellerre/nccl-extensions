/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * See LICENSE.txt for more license information.
 ************************************************************************/

/*************************************************************************
 * Membership in etcd: easlMembershipCreate/Destroy, easlSourceJoin,
 * easlMemberJoin/Leave/List. See easl_membership_internal.h for the keys.
 *
 * Liveness: one lease per handle, refreshed every TTL/3 by a background
 * thread. A failed refresh means etcd is unreachable, not that the lease is
 * gone: etcd extends every lease when it regains a leader, so the thread
 * keeps retrying through an outage. The handle is declared lost only when
 * etcd itself reports the lease expired or unknown; its key has then
 * expired, and the caller must create a new handle and join again.
 ************************************************************************/

#include <algorithm>
#include <atomic>
#include <chrono>
#include <climits>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <new>
#include <string>
#include <thread>
#include <unordered_set>
#include <vector>

#include <unistd.h>

#include <nlohmann/json.hpp>

#include "easl_m2n.h"
#include "easl_membership_internal.h"
#include "m2n_checks.h"
#include "m2n_etcd.h"
#include "m2n_log.h"
#include "reshard_internal.h"

using json = nlohmann::json;
using Clock = std::chrono::steady_clock;

static constexpr int kDefaultLeaseTtlSec = 10;
static constexpr int kDefaultOpTimeoutMs = 5000;
static constexpr int kDefaultSyncTimeoutMs = 120000;
static constexpr int kDefaultStallTimeoutMs = 30000;
static constexpr const char* kDefaultKeyPrefix = "/easl_m2n";
static constexpr const char* kDefaultEndpoints = "127.0.0.1:2379";

/* members/<16 hex replicaId>/<8 decimal rankInReplica>. */
static constexpr size_t kReplicaIdChars = 16;
static constexpr size_t kRankChars = 8;
static constexpr long long kMaxRankValue = 99999999LL; /* fits kRankChars */

/* Live handles, so a stale or foreign pointer is rejected, not dereferenced. */
static std::mutex gMembershipsMu;
static std::unordered_set<easlMembership*> gMemberships;

bool membershipIsLive(easlMembership* m) {
  std::lock_guard<std::mutex> lock(gMembershipsMu);
  return m != nullptr && gMemberships.count(m) != 0;
}

std::string membershipNum(uint64_t v, int width) {
  char buf[32];
  snprintf(buf, sizeof(buf), "%0*llu", width, (unsigned long long)v);
  return buf;
}

std::string membershipHex16(uint64_t v) {
  char buf[24];
  snprintf(buf, sizeof(buf), "%016llx", (unsigned long long)v);
  return buf;
}

int64_t membershipNowMs() {
  return std::chrono::duration_cast<std::chrono::milliseconds>(Clock::now().time_since_epoch()).count();
}

int64_t membershipDeadline(const easlMembership* m) {
  return membershipNowMs() + m->syncTimeoutMs;
}

ncclResult_t membershipWaitKey(easlMembership* m, const std::string& key, int64_t deadlineMs, std::string* value,
                               const char* what) {
  int sleepMs = 1;
  for (;;) {
    bool found = false;
    m2n_etcd::KeyValue kv;
    int64_t rev = 0;
    NCCL_M2N_CHECK(m->etcd->get(key, &found, &kv, &rev));
    if (found) {
      *value = kv.value;
      return ncclSuccess;
    }
    const int64_t left = deadlineMs - membershipNowMs();
    if (left <= 0) {
      NCCL_M2N_FAIL(ncclRemoteError, -1, "timed out after %d ms waiting for %s (%s)", m->syncTimeoutMs, what,
                    key.c_str());
    }
    M2nApiUnlock apiUnlock;
    std::vector<m2n_etcd::KeyValue> puts;
    if (membershipWatchFrom(m, key, "", rev + 1, (int)std::min<int64_t>(left, kEtcdWatchSliceMs), &puts)) {
      if (!puts.empty()) {
        *value = puts.back().value;
        return ncclSuccess;
      }
      continue; /* slice ended: re-read and re-check the deadline */
    }
    /* Watch unavailable: poll. */
    std::this_thread::sleep_for(std::chrono::milliseconds(sleepMs));
    sleepMs = std::min(sleepMs * 2, kEtcdPollMaxMs);
  }
}

bool membershipWatchFrom(easlMembership* m, const std::string& key, const std::string& rangeEnd, int64_t startRevision,
                         int waitMs, std::vector<m2n_etcd::KeyValue>* puts) {
  if (m->etcd->watchOnce(key, rangeEnd, startRevision, waitMs, puts) == ncclSuccess) return true;
  static std::atomic<bool> warned{false};
  if (!warned.exchange(true)) {
    RESHARD_WARN(-1, "etcd watch failed (%s); falling back to polling", easlM2nGetLastError());
  }
  m2nClearLastError();
  puts->clear();
  return false;
}

static std::string membersPrefix(const easlMembership* m) {
  return m->jobRoot + "/members/";
}

static std::string memberKey(const easlMembership* m, uint64_t replicaId, int rankInReplica) {
  return membersPrefix(m) + membershipHex16(replicaId) + "/" + membershipNum((uint64_t)rankInReplica, (int)kRankChars);
}

static std::string sourceKey(const easlMembership* m, int sourceRank) {
  return m->jobRoot + "/sources/" + membershipNum((uint64_t)sourceRank, (int)kRankChars);
}

static std::string myKey(const easlMembership* m) {
  return m->role == MembershipRole::kSource ? sourceKey(m, m->sourceRank)
                                            : memberKey(m, m->replicaId, m->rankInReplica);
}

/* Parse "<16 hex>/<8 decimal>" (the part of a member key after the prefix). */
static bool parseMemberSuffix(const std::string& s, easlMemberInfo_t* info) {
  if (s.size() != kReplicaIdChars + 1 + kRankChars || s[kReplicaIdChars] != '/') return false;
  const std::string idText = s.substr(0, kReplicaIdChars);
  const std::string rankText = s.substr(kReplicaIdChars + 1);
  char* end = nullptr;
  unsigned long long id = strtoull(idText.c_str(), &end, 16);
  if (*end != '\0') return false;
  long rank = strtol(rankText.c_str(), &end, 10);
  if (*end != '\0' || rank < 0 || rank > INT_MAX) return false;
  info->replicaId = (uint64_t)id;
  info->rankInReplica = (int)rank;
  return true;
}

static ncclResult_t checkNotLost(easlMembership* m, const char* fn) {
  std::lock_guard<std::mutex> lock(m->mu);
  if (m->lost) {
    NCCL_M2N_FAIL(ncclRemoteError, -1,
                  "%s: membership lease lost (%s); this GPU is no longer registered. Destroy the handle, create a "
                  "new one and join again",
                  fn, m->lostReason.c_str());
  }
  return ncclSuccess;
}

/* etcd answers a keep-alive for an expired lease with TTL 0, and some
 * versions with a "lease not found" error instead. */
static bool isLeaseGoneError(const char* detail) {
  return detail != nullptr && strstr(detail, "lease not found") != nullptr;
}

static void keeperLoop(easlMembership* m) {
  const auto ttl = std::chrono::milliseconds(m->leaseTtlSec * 1000);
  const auto interval = std::max(ttl / 3, std::chrono::milliseconds(200));
  const auto retry = std::min(interval, std::chrono::milliseconds(500));
  bool unreachable = false;
  Clock::time_point lastOk = Clock::now();
  auto wait = interval;
  for (;;) {
    {
      std::unique_lock<std::mutex> lock(m->mu);
      if (m->cv.wait_for(lock, wait, [m] { return m->stop; })) return;
    }
    m2nClearLastError();
    int64_t left = 0;
    ncclResult_t rc = m->etcd->leaseKeepAlive(m->leaseId, &left);
    if (rc == ncclSuccess && left > 0) {
      if (unreachable) {
        RESHARD_WARN(-1, "membership: etcd reachable again after %.1fs; lease %lld kept",
                     std::chrono::duration<double>(Clock::now() - lastOk).count(), (long long)m->leaseId);
        unreachable = false;
      }
      lastOk = Clock::now();
      wait = interval;
      continue;
    }
    const bool gone = rc == ncclSuccess || isLeaseGoneError(easlM2nGetLastError());
    if (!gone) {
      /* No answer from etcd: keep retrying. If etcd has lost quorum, the
       * lease survives (etcd extends leases on leader election). If only
       * this process is cut off from a healthy etcd, the lease does expire
       * there; the next refresh that gets through reports "lease not
       * found" and the handle is declared lost below. */
      if (!unreachable) {
        RESHARD_WARN(-1, "membership: cannot refresh lease %lld (%s); retrying until etcd answers",
                     (long long)m->leaseId, easlM2nGetLastError());
        unreachable = true;
      }
      wait = retry;
      continue;
    }
    std::lock_guard<std::mutex> lock(m->mu);
    m->lost = true;
    m->lostReason = rc == ncclSuccess ? "etcd reports the lease expired" : easlM2nGetLastError();
    m->role = MembershipRole::kNone; /* the key expired with the lease */
    RESHARD_WARN(-1, "membership: lease %lld lost (%s); this GPU is no longer registered", (long long)m->leaseId,
                 m->lostReason.c_str());
    return;
  }
}

static ncclResult_t validateConfig(const easlMembershipConfig_t* c) {
  NCCL_M2N_CHECK_ARG(c != nullptr, -1, "easlMembershipCreate: config is required (jobId, replicaMesh, sourceCount)");
  if (c->size != sizeof(easlMembershipConfig_t) || c->magic != EASL_M2N_API_MAGIC) {
    NCCL_M2N_FAIL(ncclInvalidArgument, -1,
                  "easlMembershipCreate: malformed easlMembershipConfig_t (size=%zu, magic=0x%x). Use "
                  "EASL_MEMBERSHIP_CONFIG_INITIALIZER.",
                  c->size, c->magic);
  }
  NCCL_M2N_CHECK_ARG(c->jobId != nullptr && c->jobId[0] != '\0' && strchr(c->jobId, '/') == nullptr, -1,
                     "easlMembershipCreate: jobId must be a non-empty string without '/'");
  if (c->keyPrefix != nullptr) {
    size_t n = strlen(c->keyPrefix);
    NCCL_M2N_CHECK_ARG(n >= 2 && c->keyPrefix[0] == '/' && c->keyPrefix[n - 1] != '/', -1,
                       "easlMembershipCreate: keyPrefix '%s' must start with '/' and not end with '/'",
                       c->keyPrefix);
  }
  const easlMesh_t* mesh = c->replicaMesh;
  NCCL_M2N_CHECK_ARG(mesh != nullptr, -1, "easlMembershipCreate: replicaMesh is required");
  NCCL_M2N_CHECK_ARG(mesh->size >= sizeof(easlMesh_t) && mesh->version == EASL_M2N_API_VERSION, -1,
                     "easlMembershipCreate: malformed replicaMesh (size=%zu, version=%u). Use "
                     "EASL_M2N_MESH_INITIALIZER.",
                     mesh->size, mesh->version);
  NCCL_M2N_CHECK_ARG(mesh->ndims >= 1 && mesh->ndims <= EASL_RESHARD_MAX_MESH_DIMS && mesh->dims != nullptr, -1,
                     "easlMembershipCreate: replicaMesh needs 1 to %d dims (got ndims=%d%s)",
                     EASL_RESHARD_MAX_MESH_DIMS, mesh->ndims, mesh->dims == nullptr ? ", dims NULL" : "");
  long long size = 1;
  for (int i = 0; i < mesh->ndims; i++) {
    NCCL_M2N_CHECK_ARG(mesh->dims[i] > 0, -1, "easlMembershipCreate: replicaMesh->dims[%d] = %d must be positive",
                       i, mesh->dims[i]);
    size *= mesh->dims[i];
    NCCL_M2N_CHECK_ARG(size <= kMaxRankValue, -1, "easlMembershipCreate: replicaMesh has too many ranks");
  }
  NCCL_M2N_CHECK_ARG(c->sourceCount > 0 && c->sourceCount <= kMaxRankValue, -1,
                     "easlMembershipCreate: sourceCount must be positive (got %d)", c->sourceCount);
  NCCL_M2N_CHECK_ARG(c->leaseTtlSec == EASL_M2N_CONFIG_UNDEF_INT || c->leaseTtlSec >= 2, -1,
                     "easlMembershipCreate: leaseTtlSec must be at least 2 (got %d)", c->leaseTtlSec);
  NCCL_M2N_CHECK_ARG(c->opTimeoutMs == EASL_M2N_CONFIG_UNDEF_INT || c->opTimeoutMs > 0, -1,
                     "easlMembershipCreate: opTimeoutMs must be positive (got %d)", c->opTimeoutMs);
  NCCL_M2N_CHECK_ARG(c->syncTimeoutMs == EASL_M2N_CONFIG_UNDEF_INT || c->syncTimeoutMs > 0, -1,
                     "easlMembershipCreate: syncTimeoutMs must be positive (got %d)", c->syncTimeoutMs);
  NCCL_M2N_CHECK_ARG(c->stallTimeoutMs == EASL_M2N_CONFIG_UNDEF_INT || c->stallTimeoutMs > 0, -1,
                     "easlMembershipCreate: stallTimeoutMs must be positive (got %d)", c->stallTimeoutMs);
  NCCL_M2N_CHECK_ARG(c->isolationAxes == EASL_M2N_CONFIG_UNDEF_INT ||
                         (c->isolationAxes >= 0 && c->isolationAxes < (1 << c->replicaMesh->ndims)),
                     -1, "easlMembershipCreate: isolationAxes 0x%x names axes outside the %d-axis replica mesh",
                     c->isolationAxes, c->replicaMesh->ndims);
  return ncclSuccess;
}

static std::string dimsText(const std::vector<int>& dims) {
  std::string s = "[";
  for (size_t i = 0; i < dims.size(); i++) s += (i ? "," : "") + std::to_string(dims[i]);
  return s + "]";
}

/* Record the job's replica mesh and source count, or check them against the
 * recorded ones. */
static ncclResult_t checkJobConfig(easlMembership* m) {
  const std::string key = m->jobRoot + "/config";
  const std::string mine =
      json{{"v", 2}, {"replicaMesh", m->replicaDims}, {"sourceCount", m->sourceCount},
           {"isolationAxes", m->isolationAxes}}.dump();
  bool created = false;
  std::string existing;
  NCCL_M2N_CHECK(m->etcd->putIfAbsent(key, mine, /*lease=*/0, &created, &existing));
  if (created) return ncclSuccess;
  json j = json::parse(existing, nullptr, false);
  std::vector<int> recordedMesh;
  int recordedSources = -1;
  if (j.is_object()) {
    if (j.contains("replicaMesh") && j["replicaMesh"].is_array()) {
      for (const json& d : j["replicaMesh"]) recordedMesh.push_back(d.is_number_integer() ? d.get<int>() : -1);
    }
    recordedSources = j.value("sourceCount", -1);
    if (j.value("isolationAxes", -1) != m->isolationAxes) {
      NCCL_M2N_FAIL(ncclInvalidArgument, -1,
                    "easlMembershipCreate: job %s records isolationAxes 0x%x, this process passed 0x%x. If this is a "
                    "new job reusing the id, clear it with: etcdctl del --prefix '%s/'",
                    m->jobRoot.c_str(), j.value("isolationAxes", -1), m->isolationAxes, m->jobRoot.c_str());
    }
  }
  if (recordedMesh != m->replicaDims || recordedSources != m->sourceCount) {
    NCCL_M2N_FAIL(ncclInvalidArgument, -1,
                  "easlMembershipCreate: job %s records replicaMesh %s and sourceCount %d, this process passed %s "
                  "and %d. If this is a new job reusing the id, clear it with: etcdctl del --prefix '%s/'",
                  m->jobRoot.c_str(), recordedMesh.empty() ? existing.c_str() : dimsText(recordedMesh).c_str(),
                  recordedSources, dimsText(m->replicaDims).c_str(), m->sourceCount, m->jobRoot.c_str());
  }
  return ncclSuccess;
}

/* Common part of easlSourceJoin and easlMemberJoin: claim `key` under the
 * handle's lease. */
static ncclResult_t claimKey(easlMembership* m, const std::string& key, const char* fn, const char* what,
                             const std::string& liveAddr = std::string()) {
  NCCL_M2N_CHECK(checkNotLost(m, fn));
  {
    std::lock_guard<std::mutex> lock(m->mu);
    if (m->role != MembershipRole::kNone) {
      NCCL_M2N_FAIL(ncclInvalidUsage, -1, "%s: this handle already joined; call easlMemberLeave first", fn);
    }
  }
  char host[256] = "?";
  (void)gethostname(host, sizeof(host) - 1);
  json val = {{"v", 2}, {"host", host}, {"pid", (long long)getpid()}, {"lease", std::to_string(m->leaseId)}};
  if (!liveAddr.empty()) val["live"] = liveAddr; /* the liveness ring connects here */
  const std::string value = val.dump();
  bool created = false;
  std::string existing;
  NCCL_M2N_CHECK(m->etcd->putIfAbsent(key, value, m->leaseId, &created, &existing));
  if (!created) NCCL_M2N_FAIL(ncclInvalidUsage, -1, "%s: %s is already held by %s", fn, what, existing.c_str());
  return ncclSuccess;
}

extern "C" {

ncclResult_t easlMembershipCreate(const easlMembershipConfig_t* config, easlMembership_t* out) {
  m2nClearLastError();
  NCCL_M2N_CHECK_ARG(out != nullptr, -1, "easlMembershipCreate: out is NULL");
  *out = nullptr;
  NCCL_M2N_CHECK(validateConfig(config));

  std::unique_ptr<easlMembership> m(new (std::nothrow) easlMembership());
  if (!m) NCCL_M2N_FAIL(ncclSystemError, -1, "easlMembershipCreate: allocation failed");

  // NOLINTNEXTLINE(concurrency-mt-unsafe): getenv, as in applyReshardEnv.
  const char* envEndpoints = getenv("EASL_ETCD_ENDPOINTS");
  const char* endpoints = config->endpoints != nullptr ? config->endpoints
                          : envEndpoints != nullptr    ? envEndpoints
                                                       : kDefaultEndpoints;
  const int timeoutMs = config->opTimeoutMs == EASL_M2N_CONFIG_UNDEF_INT ? kDefaultOpTimeoutMs : config->opTimeoutMs;
  const int ttl = config->leaseTtlSec == EASL_M2N_CONFIG_UNDEF_INT ? kDefaultLeaseTtlSec : config->leaseTtlSec;

  m2n_etcd::Client* client = nullptr;
  NCCL_M2N_CHECK(m2n_etcd::Client::create(endpoints, timeoutMs, &client));
  m->etcd.reset(client);
  m->jobRoot = std::string(config->keyPrefix != nullptr ? config->keyPrefix : kDefaultKeyPrefix) + "/" + config->jobId;
  m->replicaDims.assign(config->replicaMesh->dims, config->replicaMesh->dims + config->replicaMesh->ndims);
  m->replicaSize = 1;
  for (int d : m->replicaDims) m->replicaSize *= d;
  m->sourceCount = config->sourceCount;
  m->syncTimeoutMs =
      config->syncTimeoutMs == EASL_M2N_CONFIG_UNDEF_INT ? kDefaultSyncTimeoutMs : config->syncTimeoutMs;
  m->stallTimeoutMs =
      config->stallTimeoutMs == EASL_M2N_CONFIG_UNDEF_INT ? kDefaultStallTimeoutMs : config->stallTimeoutMs;
  m->isolationAxes = config->isolationAxes == EASL_M2N_CONFIG_UNDEF_INT ? 0 : config->isolationAxes;

  NCCL_M2N_CHECK(checkJobConfig(m.get()));
  NCCL_M2N_CHECK(m->etcd->leaseGrant(ttl, &m->leaseId, &m->leaseTtlSec));

  try {
    m->keeper = std::thread(keeperLoop, m.get());
  } catch (const std::exception& e) {
    (void)m->etcd->leaseRevoke(m->leaseId);
    NCCL_M2N_FAIL(ncclSystemError, -1, "easlMembershipCreate: cannot start the lease thread: %s", e.what());
  }

  RESHARD_INFO(-1, "membership: connected to %s (replica mesh %s, %d sources) via %s, lease %lld ttl %llds",
               m->jobRoot.c_str(), dimsText(m->replicaDims).c_str(), m->sourceCount, endpoints, (long long)m->leaseId,
               (long long)m->leaseTtlSec);
  {
    std::lock_guard<std::mutex> lock(gMembershipsMu);
    gMemberships.insert(m.get());
  }
  *out = m.release();
  return ncclSuccess;
}

ncclResult_t easlMembershipDestroy(easlMembership_t membership) {
  m2nClearLastError();
  {
    std::lock_guard<std::mutex> lock(gMembershipsMu);
    if (membership == nullptr || gMemberships.erase(membership) == 0) {
      NCCL_M2N_FAIL(ncclInvalidArgument, -1, "easlMembershipDestroy: unknown or already destroyed handle");
    }
  }
  std::unique_ptr<easlMembership> m(membership);
  viewReleaseMembershipState(m.get());
  m->liveness.reset(); /* goodbyes, before the lease (and member key) goes */
  {
    std::lock_guard<std::mutex> lock(m->mu);
    m->stop = true;
  }
  m->cv.notify_all();
  if (m->keeper.joinable()) m->keeper.join();
  if (!m->lost && m->etcd->leaseRevoke(m->leaseId) != ncclSuccess) {
    RESHARD_WARN(-1, "membership: revoking lease %lld failed (%s); %s expires after %llds", (long long)m->leaseId,
                 easlM2nGetLastError(), m->role != MembershipRole::kNone ? "this GPU's key" : "the lease",
                 (long long)m->leaseTtlSec);
  }
  m2nClearLastError();
  return ncclSuccess;
}

ncclResult_t easlSourceJoin(easlMembership_t m, int sourceRank) {
  m2nClearLastError();
  NCCL_M2N_CHECK_ARG(membershipIsLive(m), -1, "easlSourceJoin: unknown membership handle");
  NCCL_M2N_CHECK_ARG(sourceRank >= 0 && sourceRank < m->sourceCount, -1,
                     "easlSourceJoin: sourceRank %d outside [0, %d)", sourceRank, m->sourceCount);
  char what[48];
  snprintf(what, sizeof(what), "source rank %d", sourceRank);
  NCCL_M2N_CHECK(claimKey(m, sourceKey(m, sourceRank), "easlSourceJoin", what));
  /* Sources only watch for deaths (no ring: a failed source aborts). */
  std::unique_ptr<Liveness> lv;
  if (Liveness::create(m, /*listen=*/false, &lv) != ncclSuccess) {
    RESHARD_WARN(-1, "membership: no fast failure detection (%s)", easlM2nGetLastError());
    m2nClearLastError();
  }
  {
    std::lock_guard<std::mutex> lock(m->mu);
    m->role = MembershipRole::kSource;
    m->sourceRank = sourceRank;
    m->liveness = std::move(lv);
  }
  RESHARD_INFO(-1, "membership: joined as source rank %d", sourceRank);
  return ncclSuccess;
}

ncclResult_t easlMemberJoin(easlMembership_t m, uint64_t replicaId, int rankInReplica) {
  m2nClearLastError();
  NCCL_M2N_CHECK_ARG(membershipIsLive(m), -1, "easlMemberJoin: unknown membership handle");
  NCCL_M2N_CHECK_ARG(rankInReplica >= 0 && rankInReplica < m->replicaSize, -1,
                     "easlMemberJoin: rankInReplica %d outside the replica mesh %s (%d ranks)", rankInReplica,
                     dimsText(m->replicaDims).c_str(), m->replicaSize);
  char what[64];
  snprintf(what, sizeof(what), "rank %d of replica %llu", rankInReplica, (unsigned long long)replicaId);
  /* The liveness listener first: its address goes into the member key. */
  std::unique_ptr<Liveness> lv;
  if (Liveness::create(m, /*listen=*/true, &lv) != ncclSuccess) {
    RESHARD_WARN(-1, "membership: no fast failure detection (%s)", easlM2nGetLastError());
    m2nClearLastError();
  } else {
    lv->setSelf(replicaId, rankInReplica, m->leaseId);
  }
  NCCL_M2N_CHECK(claimKey(m, memberKey(m, replicaId, rankInReplica), "easlMemberJoin", what,
                          lv ? lv->address() : std::string()));
  {
    std::lock_guard<std::mutex> lock(m->mu);
    m->role = MembershipRole::kMember;
    m->replicaId = replicaId;
    m->rankInReplica = rankInReplica;
    m->liveness = std::move(lv);
  }
  RESHARD_INFO(-1, "membership: joined as rank %d of replica %llu", rankInReplica, (unsigned long long)replicaId);
  return ncclSuccess;
}

ncclResult_t easlMemberLeave(easlMembership_t m) {
  m2nClearLastError();
  NCCL_M2N_CHECK_ARG(membershipIsLive(m), -1, "easlMemberLeave: unknown membership handle");
  std::string key;
  {
    std::lock_guard<std::mutex> lock(m->mu);
    if (m->role == MembershipRole::kNone) return ncclSuccess;
    key = myKey(m);
  }
  /* Goodbyes first, so the ring peers do not take the leave for a death. */
  std::unique_ptr<Liveness> lv;
  {
    std::lock_guard<std::mutex> lock(m->mu);
    lv = std::move(m->liveness);
  }
  lv.reset();
  NCCL_M2N_CHECK(m->etcd->del(key));
  {
    std::lock_guard<std::mutex> lock(m->mu);
    m->role = MembershipRole::kNone;
  }
  RESHARD_INFO(-1, "membership: left (%s)", key.c_str());
  return ncclSuccess;
}

ncclResult_t easlMemberList(easlMembership_t m, easlMemberInfo_t* members, int capacity, int* count,
                            uint64_t* revision) {
  m2nClearLastError();
  NCCL_M2N_CHECK_ARG(membershipIsLive(m), -1, "easlMemberList: unknown membership handle");
  NCCL_M2N_CHECK_ARG(count != nullptr, -1, "easlMemberList: count is NULL");
  NCCL_M2N_CHECK_ARG(capacity >= 0 && (capacity == 0 || members != nullptr), -1,
                     "easlMemberList: members is NULL with capacity %d", capacity);

  const std::string prefix = membersPrefix(m);
  std::vector<m2n_etcd::KeyValue> kvs;
  int64_t rev = 0;
  NCCL_M2N_CHECK(m->etcd->getPrefix(prefix, &kvs, &rev));
  int n = 0;
  for (const auto& kv : kvs) {
    easlMemberInfo_t info;
    if (!parseMemberSuffix(kv.key.substr(prefix.size()), &info) || info.rankInReplica >= m->replicaSize) {
      RESHARD_WARN(-1, "membership: ignoring unexpected key %s", kv.key.c_str());
      continue;
    }
    if (n < capacity) members[n] = info;
    n++;
  }
  *count = n;
  if (revision != nullptr) *revision = (uint64_t)rev;
  return ncclSuccess;
}

}  // extern "C"

/* Used by easl_view.cc to read members back from a range listing. */
bool membershipParseMemberKey(const easlMembership* m, const std::string& key, easlMemberInfo_t* info) {
  const std::string prefix = membersPrefix(m);
  if (key.compare(0, prefix.size(), prefix) != 0) return false;
  return parseMemberSuffix(key.substr(prefix.size()), info) && info->rankInReplica < m->replicaSize;
}

int membershipDomainOf(const easlMembership* m, int axes, int rankInReplica) {
  /* Row-major coordinate of rankInReplica, keeping only the masked axes. */
  const int n = (int)m->replicaDims.size();
  int rest = rankInReplica;
  int coord[8] = {0};
  for (int a = n - 1; a >= 0; a--) {
    coord[a] = rest % m->replicaDims[(size_t)a];
    rest /= m->replicaDims[(size_t)a];
  }
  int domain = 0;
  for (int a = 0; a < n; a++) {
    if (axes & (1 << a)) domain = domain * m->replicaDims[(size_t)a] + coord[a];
  }
  return domain;
}
