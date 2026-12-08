/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * See LICENSE.txt for more license information.
 ************************************************************************/

/*************************************************************************
 * Membership handle internals, shared by easl_membership.cc (join/leave)
 * and easl_view.cc (per-version views, replica comms, metadata exchange).
 *
 * etcd layout under <keyPrefix>/<jobId>:
 *   config                          {"v":2,"replicaMesh":[..],"sourceCount":S}
 *   sources/<rank %08d>             one key per source GPU (lease-bound)
 *   members/<id %016llx>/<r %08d>   one key per destination GPU (lease-bound)
 *   views/<version %020llu>         the view of one weight version
 *   x/<version>/<seq %08d>/<rank>   NIXL metadata exchange of one version
 *   comms/<lineage>/rec/<version>   replica set a replica comm was formed for
 *   comms/<lineage>/uid/<version>   ncclUniqueId to form or grow it
 * Fixed-width numbers keep etcd's byte order equal to numeric order.
 ************************************************************************/

#ifndef EASL_M2N_MEMBERSHIP_INTERNAL_H_
#define EASL_M2N_MEMBERSHIP_INTERNAL_H_

#include <condition_variable>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "easl_liveness.h"
#include "easl_m2n.h"
#include "m2n_etcd.h"

enum class MembershipRole { kNone, kSource, kMember };

struct easlMembership {
  std::unique_ptr<m2n_etcd::Client> etcd;
  std::string jobRoot; /* <keyPrefix>/<jobId> */
  std::vector<int> replicaDims;
  int replicaSize = 0; /* product of replicaDims */
  int sourceCount = 0;
  int syncTimeoutMs = 0;
  int stallTimeoutMs = 0;
  /* Caller-chosen isolation mask, fixed for the lifetime of the membership. */
  int isolationAxes = 0;
  /* Dead-GPU detection (easl_liveness.h); created by a join, dropped (with
   * goodbyes) by a leave or destroy. */
  std::unique_ptr<Liveness> liveness;
  uint64_t deathsHandled = 0; /* liveness deaths covered by the last commit or recovery */
  int64_t leaseId = 0;
  int64_t leaseTtlSec = 0;

  /* Keep-alive thread and the state below, all guarded by mu. */
  std::thread keeper;
  std::mutex mu;
  std::condition_variable cv;
  bool stop = false;
  bool lost = false;
  std::string lostReason;

  /* This handle's registration, valid while role != kNone. */
  MembershipRole role = MembershipRole::kNone;
  int sourceRank = -1;
  uint64_t replicaId = 0;
  int rankInReplica = -1;
};

/* True for a handle returned by easlMembershipCreate and not yet destroyed. */
bool membershipIsLive(easlMembership* m);

/* Fixed-width key pieces. */
std::string membershipNum(uint64_t v, int width); /* zero-padded decimal */
std::string membershipHex16(uint64_t v);

/* Longest sleep between two polls of etcd while a transfer waits on it (key
 * waits, the metadata exchange, the view snapshot, the completion decision).
 * Every handshake of a version pays up to one such sleep after the key it
 * waits for appears, so a 50 ms cap cost ~10-50 ms per handshake; at 4 ms a
 * waiting GPU sends at most ~250 small range requests per second. */
inline constexpr int kEtcdPollMaxMs = 4;

/* Longest single etcd watch before a waiter re-reads and re-checks its
 * deadline or liveness. The watch wakes as soon as the key is put, so this
 * only bounds how stale a waiter's other checks can get. */
inline constexpr int kEtcdWatchSliceMs = 50;

/* Wait for `key` to exist or `deadlineMs` (steady clock, ms) to pass, with
 * an etcd watch (polling if watches fail). Releases the M2N API lock while
 * waiting. */
ncclResult_t membershipWaitKey(easlMembership* m, const std::string& key, int64_t deadlineMs, std::string* value,
                               const char* what);

/* One watch slice (m2n_etcd::Client::watchOnce). False, with *puts empty
 * and the error cleared, if the watch could not run: the caller polls. */
bool membershipWatchFrom(easlMembership* m, const std::string& key, const std::string& rangeEnd, int64_t startRevision,
                         int waitMs, std::vector<m2n_etcd::KeyValue>* puts);

/* Parse a full members/... key; false for anything else. */
bool membershipParseMemberKey(const easlMembership* m, const std::string& key, easlMemberInfo_t* info);

/* A destination GPU's isolation domain under `axes` (a mask over
 * replicaDims): its coordinate inside its replica on those axes, as a
 * row-major index (0 for axes == 0). */
int membershipDomainOf(const easlMembership* m, int axes, int rankInReplica);

/* Now on the steady clock, in ms, and a deadline syncTimeoutMs from now. */
int64_t membershipNowMs();
int64_t membershipDeadline(const easlMembership* m);

/* Called by easlMembershipDestroy: drops the view-path state (NIXL agent,
 * streams, replica comms) that belongs to this handle. Defined in
 * easl_view.cc. */
void viewReleaseMembershipState(easlMembership* m);

#endif /* EASL_M2N_MEMBERSHIP_INTERNAL_H_ */
