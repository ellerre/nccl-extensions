/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * See LICENSE.txt for more license information.
 ************************************************************************/

/*************************************************************************
 * Fast detection of dead destination GPUs. See easl_liveness.h.
 *
 * Wire format: 32-byte messages, "EASL", type ('H' hello / 'B' goodbye),
 * then the sender's replicaId (u64 at 8), rankInReplica (i32 at 16) and
 * lease (i64 at 24). The connector sends a hello when connected, so the
 * accepting side knows whom it watches; either side sends a goodbye before a
 * planned close (ring change, leave, destroy), so the other does not fence.
 ************************************************************************/

#include "easl_liveness.h"

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <map>

#include <arpa/inet.h>
#include <fcntl.h>
#include <ifaddrs.h>
#include <net/if.h>
#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <sys/eventfd.h>
#include <sys/socket.h>
#include <unistd.h>

#include "easl_membership_internal.h"
#include "m2n_checks.h"
#include "m2n_etcd.h"
#include "m2n_log.h"

namespace {

constexpr size_t kMsgBytes = 32;
constexpr char kHello = 'H';
constexpr char kBye = 'B';
constexpr int64_t kConnectGiveUpMs = 1000; /* refused/failed connects for this long = dead */
constexpr int64_t kConnectRetryMs = 100;
constexpr int kPollMs = 100;
constexpr int kWatchSliceMs = 200;

int64_t nowMs() {
  return std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now().time_since_epoch())
      .count();
}

std::string encode(char type, uint64_t replicaId, int32_t rank, int64_t lease) {
  std::string s(kMsgBytes, '\0');
  memcpy(&s[0], "EASL", 4);
  s[4] = type;
  memcpy(&s[8], &replicaId, 8);
  memcpy(&s[16], &rank, 4);
  memcpy(&s[24], &lease, 8);
  return s;
}

bool decode(const char* p, char* type, uint64_t* replicaId, int32_t* rank, int64_t* lease) {
  if (memcmp(p, "EASL", 4) != 0) return false;
  *type = p[4];
  memcpy(replicaId, p + 8, 8);
  memcpy(rank, p + 16, 4);
  memcpy(lease, p + 24, 8);
  return true;
}

/* Dead peers show as EOF/reset at once; a lost node or link only through
 * keepalive (~1 s idle + 2 probes 1 s apart) or an unacknowledged send. */
void tuneSocket(int fd) {
  int one = 1;
  (void)setsockopt(fd, SOL_SOCKET, SO_KEEPALIVE, &one, sizeof(one));
  int idle = 1, intvl = 1, cnt = 2;
  (void)setsockopt(fd, IPPROTO_TCP, TCP_KEEPIDLE, &idle, sizeof(idle));
  (void)setsockopt(fd, IPPROTO_TCP, TCP_KEEPINTVL, &intvl, sizeof(intvl));
  (void)setsockopt(fd, IPPROTO_TCP, TCP_KEEPCNT, &cnt, sizeof(cnt));
  unsigned int userTimeoutMs = 3000;
  (void)setsockopt(fd, IPPROTO_TCP, TCP_USER_TIMEOUT, &userTimeoutMs, sizeof(userTimeoutMs));
  (void)setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
  (void)fcntl(fd, F_SETFL, fcntl(fd, F_GETFL) | O_NONBLOCK);
  (void)fcntl(fd, F_SETFD, FD_CLOEXEC);
}

bool isLoopback(const std::string& ip) {
  return ip.rfind("127.", 0) == 0 || ip == "::1";
}

/* The local IPv4 address other hosts can reach this one at: the one that
 * routes to etcd (no packet is sent), else the first non-loopback interface. */
std::string localAddress(const easlMembership* m) {
  // NOLINTNEXTLINE(concurrency-mt-unsafe): getenv, as in applyReshardEnv.
  if (const char* a = getenv("EASL_LIVENESS_ADDR")) {
    if (a[0] != '\0') return a;
  }
  std::string host, port;
  m->etcd->firstEndpoint(&host, &port);
  struct addrinfo hints;
  memset(&hints, 0, sizeof(hints));
  hints.ai_family = AF_INET;
  hints.ai_socktype = SOCK_DGRAM;
  struct addrinfo* res = nullptr;
  std::string ip;
  if (getaddrinfo(host.c_str(), port.c_str(), &hints, &res) == 0 && res != nullptr) {
    const int fd = socket(AF_INET, SOCK_DGRAM, 0);
    if (fd >= 0) {
      if (connect(fd, res->ai_addr, res->ai_addrlen) == 0) {
        struct sockaddr_in local;
        socklen_t len = sizeof(local);
        char buf[INET_ADDRSTRLEN] = {0};
        if (getsockname(fd, (struct sockaddr*)&local, &len) == 0 &&
            inet_ntop(AF_INET, &local.sin_addr, buf, sizeof(buf)) != nullptr) {
          ip = buf;
        }
      }
      close(fd);
    }
    freeaddrinfo(res);
  }
  if (!ip.empty() && !isLoopback(ip)) return ip;
  struct ifaddrs* ifs = nullptr;
  if (getifaddrs(&ifs) == 0) {
    for (struct ifaddrs* i = ifs; i != nullptr; i = i->ifa_next) {
      if (i->ifa_addr == nullptr || i->ifa_addr->sa_family != AF_INET || !(i->ifa_flags & IFF_UP) ||
          (i->ifa_flags & IFF_LOOPBACK)) {
        continue;
      }
      char buf[INET_ADDRSTRLEN] = {0};
      if (inet_ntop(AF_INET, &((struct sockaddr_in*)i->ifa_addr)->sin_addr, buf, sizeof(buf)) != nullptr) {
        ip = buf;
        break;
      }
    }
    freeifaddrs(ifs);
  }
  return ip.empty() ? "127.0.0.1" : ip;
}

}  // namespace

/* One connection of the ring: outgoing (to a GPU this one watches) or
 * accepted (from a GPU that watches this one; it is watched back). */
struct Liveness::Conn {
  int fd = -1;
  bool outgoing = false;
  bool connecting = false;
  bool known = false; /* peer identity known (outgoing: from the target; accepted: after its hello) */
  LivenessPeer peer;
  std::string in;           /* partial message */
  int64_t firstFailMs = 0;  /* outgoing: first failed connect of the current streak */
  int64_t nextTryMs = 0;
  int64_t connectStartMs = 0; /* outgoing: when the pending connect began */
};

ncclResult_t Liveness::create(easlMembership* m, bool listen, std::unique_ptr<Liveness>* out) {
  std::unique_ptr<Liveness> lv(new Liveness(m));
  // NOLINTNEXTLINE(concurrency-mt-unsafe): getenv, as in applyReshardEnv.
  const char* off = getenv("EASL_LIVENESS");
  if (listen && !(off != nullptr && strcmp(off, "0") == 0)) {
    NCCL_M2N_CHECK(lv->startListener());
    lv->wakeFd_ = eventfd(0, EFD_NONBLOCK | EFD_CLOEXEC);
    if (lv->wakeFd_ < 0) NCCL_M2N_FAIL(ncclSystemError, -1, "liveness: eventfd: %s", strerror(errno));
    lv->ring_ = std::thread([p = lv.get()] { p->ringLoop(); });
  }
  lv->watch_ = std::thread([p = lv.get()] { p->watchLoop(); });
  *out = std::move(lv);
  return ncclSuccess;
}

ncclResult_t Liveness::startListener() {
  listenFd_ = socket(AF_INET, SOCK_STREAM | SOCK_NONBLOCK | SOCK_CLOEXEC, 0);
  if (listenFd_ < 0) NCCL_M2N_FAIL(ncclSystemError, -1, "liveness: socket: %s", strerror(errno));
  int one = 1;
  (void)setsockopt(listenFd_, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
  struct sockaddr_in a;
  memset(&a, 0, sizeof(a));
  a.sin_family = AF_INET;
  a.sin_addr.s_addr = htonl(INADDR_ANY);
  // NOLINTNEXTLINE(concurrency-mt-unsafe): getenv, as in applyReshardEnv.
  const char* port = getenv("EASL_LIVENESS_PORT");
  a.sin_port = htons((uint16_t)(port != nullptr ? atoi(port) : 0));
  if (bind(listenFd_, (struct sockaddr*)&a, sizeof(a)) != 0 || ::listen(listenFd_, 64) != 0) {
    const int e = errno;
    close(listenFd_);
    listenFd_ = -1;
    NCCL_M2N_FAIL(ncclSystemError, -1, "liveness: bind/listen: %s", strerror(e));
  }
  socklen_t len = sizeof(a);
  (void)getsockname(listenFd_, (struct sockaddr*)&a, &len);
  address_ = localAddress(m_) + ":" + std::to_string(ntohs(a.sin_port));
  RESHARD_INFO(-1, "liveness: listening on %s", address_.c_str());
  return ncclSuccess;
}

Liveness::~Liveness() {
  {
    std::lock_guard<std::mutex> lk(mu_);
    stop_ = true;
  }
  if (wakeFd_ >= 0) {
    uint64_t one = 1;
    (void)!write(wakeFd_, &one, sizeof(one));
  }
  if (ring_.joinable()) ring_.join(); /* says goodbye and closes every connection */
  if (watch_.joinable()) watch_.join();
  if (listenFd_ >= 0) close(listenFd_);
  if (wakeFd_ >= 0) close(wakeFd_);
}

void Liveness::setSelf(uint64_t replicaId, int rankInReplica, int64_t lease) {
  std::lock_guard<std::mutex> lk(mu_);
  selfReplica_ = replicaId;
  selfRank_ = rankInReplica;
  selfLease_ = lease;
}

bool Liveness::sameRing(const std::string& signature) {
  std::lock_guard<std::mutex> lk(mu_);
  return signature == ringSig_;
}

void Liveness::setTargets(const std::string& signature, std::vector<LivenessPeer> targets) {
  {
    std::lock_guard<std::mutex> lk(mu_);
    ringSig_ = signature;
    targets_ = std::move(targets);
    targetsChanged_ = true;
  }
  if (wakeFd_ >= 0) {
    uint64_t one = 1;
    (void)!write(wakeFd_, &one, sizeof(one));
  }
}

std::string Liveness::lastDeath() {
  std::lock_guard<std::mutex> lk(mu_);
  return lastDeath_;
}

void Liveness::noteDeath(const std::string& what) {
  {
    std::lock_guard<std::mutex> lk(mu_);
    lastDeath_ = what;
  }
  deaths_.fetch_add(1, std::memory_order_acq_rel);
}

void Liveness::fence(uint64_t replicaId, int rankInReplica, int64_t lease, const std::string& why) {
  {
    std::lock_guard<std::mutex> lk(mu_);
    if (lease == selfLease_ || lease == 0) return;
    if (std::find(fenced_.begin(), fenced_.end(), lease) != fenced_.end()) return;
    fenced_.push_back(lease);
  }
  m2nClearLastError();
  const ncclResult_t rc = m_->etcd->leaseRevoke(lease); /* removes its member key for everyone */
  RESHARD_WARN(-1, "liveness: rank %d of replica %llu (lease %lld) is gone (%s); %s", rankInReplica,
               (unsigned long long)replicaId, (long long)lease, why.c_str(),
               rc == ncclSuccess ? "fenced" : "lease already gone");
  m2nClearLastError();
  noteDeath("rank " + std::to_string(rankInReplica) + " of replica " + std::to_string(replicaId) + " (" + why + ")");
}

void Liveness::ringLoop() {
  std::vector<std::unique_ptr<Conn>> conns;
  std::vector<LivenessPeer> targets;
  std::string hello;
  std::string bye;
  auto closeConn = [&](Conn& c, bool sayBye) {
    if (c.fd >= 0) {
      if (sayBye && !c.connecting) (void)send(c.fd, bye.data(), bye.size(), MSG_NOSIGNAL | MSG_DONTWAIT);
      close(c.fd);
    }
    c.fd = -1;
  };
  auto samePeer = [](const LivenessPeer& a, const LivenessPeer& b) {
    return a.replicaId == b.replicaId && a.rankInReplica == b.rankInReplica && a.lease == b.lease;
  };
  for (;;) {
    bool reconcile = false;
    {
      std::lock_guard<std::mutex> lk(mu_);
      if (stop_) break;
      hello = encode(kHello, selfReplica_, selfRank_, selfLease_);
      bye = encode(kBye, selfReplica_, selfRank_, selfLease_);
      if (targetsChanged_) {
        targets = targets_;
        targetsChanged_ = false;
        reconcile = true;
      }
    }
    const int64_t now = nowMs();
    if (reconcile) {
      /* Drop watches no longer wanted (with a goodbye), add new ones. */
      for (auto& c : conns) {
        if (!c->outgoing) continue;
        bool wanted = false;
        for (const auto& t : targets) wanted = wanted || samePeer(t, c->peer);
        if (!wanted) closeConn(*c, true);
      }
      for (const auto& t : targets) {
        bool have = false;
        for (const auto& c : conns) have = have || (c->outgoing && c->fd != -2 && samePeer(t, c->peer) && c->known);
        if (have) continue;
        std::unique_ptr<Conn> c(new Conn());
        c->outgoing = true;
        c->known = true;
        c->peer = t;
        c->nextTryMs = now;
        conns.push_back(std::move(c));
      }
    }
    /* Outgoing connects due now. */
    for (auto& c : conns) {
      if (!c->outgoing || c->fd >= 0 || c->fd == -2 || c->nextTryMs > now) continue;
      const size_t colon = c->peer.addr.rfind(':');
      struct sockaddr_in a;
      memset(&a, 0, sizeof(a));
      a.sin_family = AF_INET;
      a.sin_port = htons((uint16_t)atoi(c->peer.addr.c_str() + (colon == std::string::npos ? 0 : colon + 1)));
      bool failed = colon == std::string::npos ||
                    inet_pton(AF_INET, c->peer.addr.substr(0, colon).c_str(), &a.sin_addr) != 1;
      if (!failed) {
        c->fd = socket(AF_INET, SOCK_STREAM | SOCK_NONBLOCK | SOCK_CLOEXEC, 0);
        failed = c->fd < 0;
      }
      if (!failed) {
        tuneSocket(c->fd);
        const int rc = connect(c->fd, (struct sockaddr*)&a, sizeof(a));
        if (rc == 0) {
          c->connecting = false;
          (void)send(c->fd, hello.data(), hello.size(), MSG_NOSIGNAL | MSG_DONTWAIT);
          c->firstFailMs = 0;
        } else if (errno == EINPROGRESS) {
          c->connecting = true;
          c->connectStartMs = now;
        } else {
          failed = true;
        }
      }
      if (failed) {
        closeConn(*c, false);
        if (c->firstFailMs == 0) c->firstFailMs = now;
        c->nextTryMs = now + kConnectRetryMs;
      }
    }
    /* A connect to a host that is down gets no answer at all (no reset):
     * count one pending for kConnectGiveUpMs as failed. */
    for (auto& c : conns) {
      if (c->outgoing && c->fd >= 0 && c->connecting && now - c->connectStartMs >= kConnectGiveUpMs) {
        closeConn(*c, false);
        c->connecting = false;
        if (c->firstFailMs == 0) c->firstFailMs = c->connectStartMs;
        c->nextTryMs = now;
      }
    }
    /* Give up on targets that refused (or did not answer) for a whole second:
     * nothing listens at their address any more. */
    for (auto& c : conns) {
      if (c->outgoing && c->fd == -1 && c->firstFailMs != 0 && now - c->firstFailMs >= kConnectGiveUpMs) {
        fence(c->peer.replicaId, c->peer.rankInReplica, c->peer.lease, "its liveness port refuses connections");
        c->fd = -2; /* done with this one */
      }
    }
    conns.erase(std::remove_if(conns.begin(), conns.end(),
                               [](const std::unique_ptr<Conn>& c) {
                                 return c->fd == -2 || (!c->outgoing && c->fd < 0);
                               }),
                conns.end());
    /* Outgoing entries closed by a reconcile: forget them too. */
    {
      std::vector<std::unique_ptr<Conn>> keep;
      for (auto& c : conns) {
        bool wanted = !c->outgoing;
        for (const auto& t : targets) wanted = wanted || samePeer(t, c->peer);
        if (wanted) keep.push_back(std::move(c));
      }
      conns.swap(keep);
    }

    std::vector<struct pollfd> fds;
    fds.push_back({wakeFd_, POLLIN, 0});
    fds.push_back({listenFd_, POLLIN, 0});
    std::vector<Conn*> polled;
    for (auto& c : conns) {
      if (c->fd < 0) continue;
      fds.push_back({c->fd, (short)(c->connecting ? POLLOUT : POLLIN), 0});
      polled.push_back(c.get());
    }
    const int n = poll(fds.data(), fds.size(), kPollMs);
    if (n <= 0) continue;
    if (fds[0].revents & POLLIN) {
      uint64_t v;
      (void)!read(wakeFd_, &v, sizeof(v));
    }
    if (fds[1].revents & POLLIN) {
      for (;;) {
        const int fd = accept4(listenFd_, nullptr, nullptr, SOCK_NONBLOCK | SOCK_CLOEXEC);
        if (fd < 0) break;
        tuneSocket(fd);
        std::unique_ptr<Conn> c(new Conn());
        c->fd = fd;
        conns.push_back(std::move(c));
      }
    }
    for (size_t i = 0; i < polled.size(); i++) {
      Conn& c = *polled[i];
      const short ev = fds[i + 2].revents;
      if (ev == 0) continue;
      if (c.connecting) {
        int err = 0;
        socklen_t len = sizeof(err);
        (void)getsockopt(c.fd, SOL_SOCKET, SO_ERROR, &err, &len);
        if (err == 0 && (ev & POLLOUT)) {
          c.connecting = false;
          c.firstFailMs = 0;
          (void)send(c.fd, hello.data(), hello.size(), MSG_NOSIGNAL | MSG_DONTWAIT);
        } else {
          closeConn(c, false);
          c.connecting = false;
          if (c.firstFailMs == 0) c.firstFailMs = nowMs();
          c.nextTryMs = nowMs() + kConnectRetryMs;
        }
        continue;
      }
      /* Read whatever arrived: hellos, goodbyes, or the end. */
      bool gone = false;
      bool byeSeen = false;
      std::string why;
      char buf[256];
      for (;;) {
        const ssize_t r = recv(c.fd, buf, sizeof(buf), 0);
        if (r > 0) {
          c.in.append(buf, (size_t)r);
          continue;
        }
        if (r == 0) {
          gone = true;
          why = "connection closed";
        } else if (errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR) {
          gone = true;
          why = strerror(errno);
        }
        break;
      }
      while (c.in.size() >= kMsgBytes) {
        char type;
        uint64_t rid;
        int32_t rank;
        int64_t lease;
        if (decode(c.in.data(), &type, &rid, &rank, &lease)) {
          if (type == kHello && !c.outgoing) {
            c.known = true;
            c.peer.replicaId = rid;
            c.peer.rankInReplica = rank;
            c.peer.lease = lease;
          } else if (type == kBye) {
            byeSeen = true;
          }
        }
        c.in.erase(0, kMsgBytes);
      }
      if (!gone && (ev & (POLLERR | POLLHUP))) {
        gone = true;
        why = "connection error";
      }
      if (byeSeen) {
        closeConn(c, false); /* planned close: not a death */
        if (c.outgoing) c.fd = -2;
        continue;
      }
      if (gone) {
        closeConn(c, false);
        if (c.known) fence(c.peer.replicaId, c.peer.rankInReplica, c.peer.lease, why);
        if (c.outgoing) c.fd = -2; /* do not reconnect to a dead peer */
      }
    }
  }
  for (auto& c : conns) closeConn(*c, true);
}

void Liveness::watchLoop() {
  const std::string prefix = m_->jobRoot + "/members/";
  const std::string end = m2n_etcd::prefixEnd(prefix);
  int64_t rev = -1;
  for (;;) {
    {
      std::lock_guard<std::mutex> lk(mu_);
      if (stop_) return;
    }
    m2nClearLastError();
    if (rev < 0) {
      std::vector<m2n_etcd::KeyValue> kvs;
      if (m_->etcd->getRange(prefix, end, 1, false, &kvs, &rev) != ncclSuccess) {
        rev = -1;
        std::this_thread::sleep_for(std::chrono::milliseconds(kWatchSliceMs));
        continue;
      }
    }
    std::vector<m2n_etcd::KeyValue> puts;
    std::vector<m2n_etcd::KeyValue> deletes;
    if (m_->etcd->watchOnce(prefix, end, rev + 1, kWatchSliceMs, &puts, &deletes) != ncclSuccess) {
      rev = -1; /* e.g. compacted: re-read the revision */
      std::this_thread::sleep_for(std::chrono::milliseconds(kWatchSliceMs));
      continue;
    }
    if (puts.empty() && deletes.empty()) continue; /* slice over, nothing changed */
    int64_t seen = rev;
    for (const auto& kv : puts) seen = std::max(seen, kv.modRevision);
    for (const auto& kv : deletes) {
      seen = std::max(seen, kv.modRevision);
      easlMemberInfo_t info;
      if (membershipParseMemberKey(m_, kv.key, &info)) {
        noteDeath("rank " + std::to_string(info.rankInReplica) + " of replica " + std::to_string(info.replicaId) +
                  " left the membership");
      }
    }
    rev = seen > rev ? seen : -1; /* continue right after the last event seen (or re-read) */
  }
}
