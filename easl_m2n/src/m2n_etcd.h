/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * See LICENSE.txt for more license information.
 ************************************************************************/

/*************************************************************************
 * Minimal etcd v3 client over the HTTP/JSON gateway (etcd 3.4+, /v3/...).
 *
 * No dependency beyond POSIX sockets and the vendored nlohmann/json: one
 * HTTP/1.1 POST per request with "Connection: close", plain TCP (no TLS).
 * Endpoints are tried in order starting from the last one that answered, so
 * a cluster member going down only costs one failed connect.
 *
 * Keys and values are raw bytes; base64 encoding for the gateway is done
 * here. etcd's int64 fields arrive as JSON strings and are converted here.
 * Every call returns ncclSuccess or sets the thread's last error and
 * returns ncclRemoteError (network / etcd error) or ncclSystemError.
 ************************************************************************/

#ifndef EASL_M2N_ETCD_H_
#define EASL_M2N_ETCD_H_

#include <atomic>
#include <cstdint>
#include <string>
#include <vector>

#include "nccl.h"

namespace m2n_etcd {

struct KeyValue {
  std::string key;
  std::string value;
  int64_t createRevision = 0;
  int64_t modRevision = 0;
  int64_t lease = 0;
};

class Client {
 public:
  /* endpoints: comma-separated host:port list ("http://" prefix accepted). */
  static ncclResult_t create(const std::string& endpoints, int timeoutMs, Client** out);

  /* Put key=value, attached to `lease` when non-zero. */
  ncclResult_t put(const std::string& key, const std::string& value, int64_t lease, int64_t* revision = nullptr);

  /* Put only if the key does not exist. *created reports which happened;
   * when it already existed, *existing (if non-null) receives its value. */
  ncclResult_t putIfAbsent(const std::string& key, const std::string& value, int64_t lease, bool* created,
                           std::string* existing = nullptr, int64_t* revision = nullptr);

  /* Single key. *found is false when absent. */
  ncclResult_t get(const std::string& key, bool* found, KeyValue* kv, int64_t* revision = nullptr);

  /* Every key starting with `prefix`, sorted by key, read at one revision. */
  ncclResult_t getPrefix(const std::string& prefix, std::vector<KeyValue>* kvs, int64_t* revision);

  /* Keys in [key, rangeEnd), sorted by key (descending when `descending`),
   * at most `limit` of them (0: no limit). */
  ncclResult_t getRange(const std::string& key, const std::string& rangeEnd, int64_t limit, bool descending,
                        std::vector<KeyValue>* kvs, int64_t* revision = nullptr);

  /* Number of keys starting with `prefix`, without their values. */
  ncclResult_t countPrefix(const std::string& prefix, int64_t* count);

  /* Delete every key in [key, rangeEnd). */
  ncclResult_t delRange(const std::string& key, const std::string& rangeEnd, int64_t* deleted = nullptr);

  /* Delete one key; *deleted (optional) counts removed keys (0 or 1). */
  ncclResult_t del(const std::string& key, int64_t* deleted = nullptr);

  /* Block until a key in [key, rangeEnd) (rangeEnd empty: just `key`) is
   * put at a revision >= startRevision, or `waitMs` passes. Returns the
   * puts of the first event batch in *puts (empty on timeout). Deletes are
   * not reported unless `deletes` is given: then deleted keys (a revoked or
   * expired lease removes its keys this way) are returned there (key and
   * modRevision, the revision of the delete) and end the wait too. Pass startRevision = (revision of a read that missed) + 1
   * so a put between the read and the watch is not lost. One-shot: opens a
   * gateway watch stream and closes it on return. */
  ncclResult_t watchOnce(const std::string& key, const std::string& rangeEnd, int64_t startRevision, int waitMs,
                         std::vector<KeyValue>* puts, std::vector<KeyValue>* deletes = nullptr);

  ncclResult_t leaseGrant(int ttlSec, int64_t* leaseId, int64_t* grantedTtl);
  /* *ttl is the remaining TTL after the refresh; <= 0 means the lease is gone. */
  ncclResult_t leaseKeepAlive(int64_t leaseId, int64_t* ttl);
  ncclResult_t leaseRevoke(int64_t leaseId);

  /* The first configured endpoint (e.g. to find the local address that
   * routes to etcd). */
  void firstEndpoint(std::string* host, std::string* port) const {
    *host = endpoints_.empty() ? std::string() : endpoints_[0].host;
    *port = endpoints_.empty() ? std::string() : endpoints_[0].port;
  }

  int timeoutMs() const {
    return timeoutMs_;
  }

 private:
  struct Endpoint {
    std::string host;
    std::string port;
  };
  Client() = default;

  /* POST `body` to `path` and return the parsed JSON response text. */
  ncclResult_t call(const char* path, const std::string& body, std::string* response);
  ncclResult_t callOne(const Endpoint& ep, const char* path, const std::string& body, std::string* response,
                       std::string* why, bool* connected);

  std::vector<Endpoint> endpoints_;
  std::atomic<size_t> current_{0};
  int timeoutMs_ = 5000;
};

std::string base64Encode(const std::string& in);
bool base64Decode(const std::string& in, std::string* out);

/* Smallest key greater than every key with this prefix (etcd range_end). */
std::string prefixEnd(const std::string& prefix);

}  // namespace m2n_etcd

#endif /* EASL_M2N_ETCD_H_ */
