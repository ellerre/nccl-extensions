/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * See LICENSE.txt for more license information.
 ************************************************************************/

/*************************************************************************
 * Fast detection of dead destination GPUs (easl_liveness.cc).
 *
 * Without it a dead GPU is noticed only through timeouts: its lease expires
 * (leaseTtlSec) and the survivors stall for stallTimeoutMs before they
 * report. Here:
 *
 *   Ring. Each destination listens on a TCP port (published in its member
 *   key) and keeps one connection to each of its next two destinations in
 *   the view, ordered by isolation domain, so a GPU is watched first by the
 *   GPUs its failure blocks. Both ends of a connection watch each other: a
 *   connection that ends without a goodbye (EOF or reset -- the kernel closes
 *   a dead process's sockets at once -- or a TCP keepalive timeout, ~3 s, for
 *   a lost node or link) means the peer is gone.
 *
 *   Fence. The GPU that notices revokes the dead GPU's etcd lease, which
 *   removes its member key at once. A GPU fenced by mistake (alive but cut
 *   off) finds its lease gone and drops out, as with an expired lease.
 *
 *   Watch. Every handle, sources included, watches members/ for deleted
 *   keys, so each GPU learns of a death within milliseconds of the fence (or
 *   of a lease expiring, the fallback when no watcher survives).
 *
 * Sources take no part in the ring: a source failure aborts the version and
 * is caught by its lease.
 *
 * Environment: EASL_LIVENESS=0 disables the ring (the watch stays);
 * EASL_LIVENESS_ADDR sets the address to publish (default: the local address
 * that routes to etcd); EASL_LIVENESS_PORT the port (default: any).
 ************************************************************************/

#ifndef EASL_M2N_LIVENESS_H_
#define EASL_M2N_LIVENESS_H_

#include <atomic>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "nccl.h"

struct easlMembership;

struct LivenessPeer {
  uint64_t replicaId = 0;
  int rankInReplica = 0;
  int64_t lease = 0;
  std::string addr; /* "ip:port" */
};

class Liveness {
 public:
  /* Started by a join. `listen` (destinations) opens the ring listener;
   * every handle gets the members/ watch. */
  static ncclResult_t create(easlMembership* m, bool listen, std::unique_ptr<Liveness>* out);
  ~Liveness(); /* says goodbye on every connection, so no peer fences this GPU */

  /* "ip:port" of the listener, empty when there is none. */
  const std::string& address() const { return address_; }
  bool ringEnabled() const { return listenFd_ >= 0; }

  /* This GPU's identity, sent in the hello on each connection. */
  void setSelf(uint64_t replicaId, int rankInReplica, int64_t lease);

  /* The GPUs this one watches. `signature` names the ring; a call with the
   * same signature as the last one is a no-op (no etcd read needed). */
  bool sameRing(const std::string& signature);
  void setTargets(const std::string& signature, std::vector<LivenessPeer> targets);

  /* Deaths seen so far (fences done here plus member keys deleted in etcd);
   * it only grows. lastDeath() describes the latest. */
  uint64_t deaths() const { return deaths_.load(std::memory_order_acquire); }
  std::string lastDeath();

 private:
  struct Conn;
  explicit Liveness(easlMembership* m) : m_(m) {}
  ncclResult_t startListener();
  void ringLoop();
  void watchLoop();
  void fence(uint64_t replicaId, int rankInReplica, int64_t lease, const std::string& why);
  void noteDeath(const std::string& what);

  easlMembership* m_;
  std::string address_;
  int listenFd_ = -1;
  int wakeFd_ = -1; /* eventfd: wakes the ring thread on new targets / stop */

  std::mutex mu_; /* guards everything below except the atomics */
  bool stop_ = false;
  uint64_t selfReplica_ = 0;
  int selfRank_ = -1;
  int64_t selfLease_ = 0;
  std::string ringSig_;
  std::vector<LivenessPeer> targets_;
  bool targetsChanged_ = false;
  std::vector<int64_t> fenced_;
  std::string lastDeath_;

  std::atomic<uint64_t> deaths_{0};
  std::thread ring_;
  std::thread watch_;
};

#endif /* EASL_M2N_LIVENESS_H_ */
