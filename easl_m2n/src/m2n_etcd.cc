/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * See LICENSE.txt for more license information.
 ************************************************************************/

/*************************************************************************
 * etcd v3 HTTP/JSON gateway client. See m2n_etcd.h.
 ************************************************************************/

#include "m2n_etcd.h"

#include <cerrno>
#include <chrono>
#include <cstring>
#include <new>

#include <fcntl.h>
#include <netdb.h>
#include <poll.h>
#include <sys/socket.h>
#include <unistd.h>

#include <nlohmann/json.hpp>

#include "easl_m2n.h"
#include "m2n_checks.h"
#include "m2n_log.h"

namespace m2n_etcd {

using json = nlohmann::json;
using Clock = std::chrono::steady_clock;

/* A response bigger than this is treated as an error (a membership listing
 * is a few KB; this only guards against a runaway peer). */
static constexpr size_t kMaxResponseBytes = 64u << 20;

/* ---------------------------------------------------------------- base64 */

static const char kB64[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

std::string base64Encode(const std::string& in) {
  std::string out;
  out.reserve((in.size() + 2) / 3 * 4);
  size_t i = 0;
  for (; i + 2 < in.size(); i += 3) {
    uint32_t v = ((uint8_t)in[i] << 16) | ((uint8_t)in[i + 1] << 8) | (uint8_t)in[i + 2];
    out += kB64[(v >> 18) & 63];
    out += kB64[(v >> 12) & 63];
    out += kB64[(v >> 6) & 63];
    out += kB64[v & 63];
  }
  if (i + 1 == in.size()) {
    uint32_t v = (uint8_t)in[i] << 16;
    out += kB64[(v >> 18) & 63];
    out += kB64[(v >> 12) & 63];
    out += "==";
  } else if (i + 2 == in.size()) {
    uint32_t v = ((uint8_t)in[i] << 16) | ((uint8_t)in[i + 1] << 8);
    out += kB64[(v >> 18) & 63];
    out += kB64[(v >> 12) & 63];
    out += kB64[(v >> 6) & 63];
    out += '=';
  }
  return out;
}

static int b64Value(char c) {
  if (c >= 'A' && c <= 'Z') return c - 'A';
  if (c >= 'a' && c <= 'z') return c - 'a' + 26;
  if (c >= '0' && c <= '9') return c - '0' + 52;
  if (c == '+' || c == '-') return 62;
  if (c == '/' || c == '_') return 63;
  return -1;
}

bool base64Decode(const std::string& in, std::string* out) {
  out->clear();
  uint32_t acc = 0;
  int bits = 0;
  for (char c : in) {
    if (c == '=') break;
    int v = b64Value(c);
    if (v < 0) return false;
    acc = (acc << 6) | (uint32_t)v;
    bits += 6;
    if (bits >= 8) {
      bits -= 8;
      out->push_back((char)((acc >> bits) & 0xff));
    }
  }
  return true;
}

std::string prefixEnd(const std::string& prefix) {
  std::string end = prefix;
  while (!end.empty()) {
    unsigned char c = (unsigned char)end.back();
    if (c < 0xff) {
      end.back() = (char)(c + 1);
      return end;
    }
    end.pop_back();
  }
  /* Every byte was 0xff: "\0" means "to the end of the keyspace". */
  return std::string(1, '\0');
}

/* ------------------------------------------------------------ JSON helpers */

/* etcd encodes int64/uint64 as JSON strings; accept numbers too. Absent
 * fields are proto3 defaults (0). */
static int64_t jsonInt(const json& obj, const char* field) {
  auto it = obj.find(field);
  if (it == obj.end() || it->is_null()) return 0;
  if (it->is_number_integer()) return it->get<int64_t>();
  if (it->is_number_unsigned()) return (int64_t)it->get<uint64_t>();
  if (it->is_string()) {
    const std::string& s = it->get_ref<const std::string&>();
    char* end = nullptr;
    errno = 0;
    long long v = strtoll(s.c_str(), &end, 10);
    if (errno == 0 && end != s.c_str() && *end == '\0') return (int64_t)v;
  }
  return 0;
}

static bool jsonBool(const json& obj, const char* field) {
  auto it = obj.find(field);
  return it != obj.end() && it->is_boolean() && it->get<bool>();
}

static ncclResult_t parseResponse(const std::string& text, const char* path, json* out) {
  /* A gateway stream answer is newline-delimited; the first message is the
   * one we asked for. */
  size_t nl = text.find('\n');
  const std::string first = nl == std::string::npos ? text : text.substr(0, nl);
  json j = json::parse(first, nullptr, /*allow_exceptions=*/false);
  if (j.is_discarded() || !j.is_object()) {
    NCCL_M2N_FAIL(ncclRemoteError, -1, "etcd %s: unparseable response: %.200s", path, first.c_str());
  }
  /* Unary errors: {"error":"..","code":N,"message":".."}; stream errors:
   * {"error":{"grpc_code":N,"message":".."}}. */
  auto err = j.find("error");
  if (err != j.end() && !err->is_null()) {
    std::string msg;
    if (err->is_string()) {
      msg = err->get<std::string>();
    } else if (err->is_object() && err->contains("message") && (*err)["message"].is_string()) {
      msg = (*err)["message"].get<std::string>();
    } else {
      msg = err->dump();
    }
    NCCL_M2N_FAIL(ncclRemoteError, -1, "etcd %s: %s", path, msg.c_str());
  }
  /* A stream response wraps the message in {"result": ...}. */
  auto res = j.find("result");
  if (res != j.end() && res->is_object()) {
    *out = *res;
  } else {
    *out = std::move(j);
  }
  return ncclSuccess;
}

static bool parseKv(const json& kvj, KeyValue* kv) {
  if (!kvj.is_object()) return false;
  if (!base64Decode(kvj.value("key", std::string()), &kv->key)) return false;
  if (!base64Decode(kvj.value("value", std::string()), &kv->value)) return false;
  kv->createRevision = jsonInt(kvj, "create_revision");
  kv->modRevision = jsonInt(kvj, "mod_revision");
  kv->lease = jsonInt(kvj, "lease");
  return true;
}

/* -------------------------------------------------------------- transport */

static int msLeft(Clock::time_point deadline) {
  auto left = std::chrono::duration_cast<std::chrono::milliseconds>(deadline - Clock::now()).count();
  return left <= 0 ? 0 : (int)std::min<long long>(left, 1 << 30);
}

struct FdGuard {
  int fd = -1;
  ~FdGuard() {
    if (fd >= 0) close(fd);
  }
};

/* Connect to host:port before `deadline`. Returns the socket or -1 with *why. */
static int connectTo(const std::string& host, const std::string& port, Clock::time_point deadline, std::string* why) {
  struct addrinfo hints;
  memset(&hints, 0, sizeof(hints));
  hints.ai_family = AF_UNSPEC;
  hints.ai_socktype = SOCK_STREAM;
  struct addrinfo* res = nullptr;
  int gai = getaddrinfo(host.c_str(), port.c_str(), &hints, &res);
  if (gai != 0) {
    *why = std::string("resolve: ") + gai_strerror(gai);
    return -1;
  }
  int fd = -1;
  for (struct addrinfo* ai = res; ai != nullptr; ai = ai->ai_next) {
    fd = socket(ai->ai_family, ai->ai_socktype | SOCK_NONBLOCK | SOCK_CLOEXEC, ai->ai_protocol);
    if (fd < 0) {
      *why = std::string("socket: ") + strerror(errno);
      continue;
    }
    int rc = connect(fd, ai->ai_addr, ai->ai_addrlen);
    if (rc != 0 && errno == EINPROGRESS) {
      struct pollfd p = {fd, POLLOUT, 0};
      rc = poll(&p, 1, msLeft(deadline));
      if (rc == 1) {
        int soErr = 0;
        socklen_t len = sizeof(soErr);
        getsockopt(fd, SOL_SOCKET, SO_ERROR, &soErr, &len);
        if (soErr == 0) break;
        *why = std::string("connect: ") + strerror(soErr);
      } else {
        *why = rc == 0 ? "connect: timed out" : std::string("connect: ") + strerror(errno);
      }
    } else if (rc == 0) {
      break;
    } else {
      *why = std::string("connect: ") + strerror(errno);
    }
    close(fd);
    fd = -1;
  }
  freeaddrinfo(res);
  return fd;
}

/* Decode a chunked body. Returns 1 when complete, 0 when more input is
 * needed, -1 on malformed input. */
static int decodeChunked(const std::string& raw, size_t pos, std::string* body) {
  body->clear();
  for (;;) {
    size_t eol = raw.find("\r\n", pos);
    if (eol == std::string::npos) return 0;
    char* end = nullptr;
    unsigned long long n = strtoull(raw.c_str() + pos, &end, 16);
    if (end == raw.c_str() + pos) return -1;
    pos = eol + 2;
    if (n == 0) return 1;
    if (raw.size() < pos + n + 2) return 0;
    body->append(raw, pos, n);
    pos += n + 2;
  }
}

ncclResult_t Client::callOne(const Endpoint& ep, const char* path, const std::string& body, std::string* response,
                             std::string* why, bool* connected) {
  *connected = false;
  const Clock::time_point deadline = Clock::now() + std::chrono::milliseconds(timeoutMs_);
  FdGuard sock;
  sock.fd = connectTo(ep.host, ep.port, deadline, why);
  if (sock.fd < 0) return ncclRemoteError;
  *connected = true;

  std::string req;
  req.reserve(body.size() + 256);
  req += "POST ";
  req += path;
  req += " HTTP/1.1\r\nHost: ";
  req += ep.host + ":" + ep.port;
  req += "\r\nContent-Type: application/json\r\nContent-Length: ";
  req += std::to_string(body.size());
  req += "\r\nConnection: close\r\n\r\n";
  req += body;

  size_t sent = 0;
  while (sent < req.size()) {
    ssize_t n = send(sock.fd, req.data() + sent, req.size() - sent, MSG_NOSIGNAL);
    if (n > 0) {
      sent += (size_t)n;
      continue;
    }
    if (n < 0 && (errno == EAGAIN || errno == EWOULDBLOCK || errno == EINTR)) {
      struct pollfd p = {sock.fd, POLLOUT, 0};
      int rc = poll(&p, 1, msLeft(deadline));
      if (rc <= 0) {
        *why = rc == 0 ? "send: timed out" : std::string("send: ") + strerror(errno);
        return ncclRemoteError;
      }
      continue;
    }
    *why = std::string("send: ") + strerror(errno);
    return ncclRemoteError;
  }

  /* Read until the body is complete: Content-Length, the last chunk, the
   * first newline-delimited stream message, or EOF. */
  std::string raw;
  size_t headerEnd = std::string::npos;
  bool chunked = false;
  long long contentLength = -1;
  int status = 0;
  char buf[16384];
  for (;;) {
    if (headerEnd == std::string::npos) {
      size_t he = raw.find("\r\n\r\n");
      if (he != std::string::npos) {
        headerEnd = he + 4;
        if (sscanf(raw.c_str(), "HTTP/%*d.%*d %d", &status) != 1) {
          *why = "malformed HTTP status line";
          return ncclRemoteError;
        }
        std::string headers = raw.substr(0, he);
        for (auto& c : headers) c = (char)tolower((unsigned char)c);
        size_t te = headers.find("\r\ntransfer-encoding:");
        chunked = te != std::string::npos && headers.find("chunked", te) < headers.find("\r\n", te + 2);
        size_t cl = headers.find("\r\ncontent-length:");
        if (cl != std::string::npos) contentLength = strtoll(headers.c_str() + cl + 17, nullptr, 10);
      }
    }
    if (headerEnd != std::string::npos) {
      if (chunked) {
        int done = decodeChunked(raw, headerEnd, response);
        if (done < 0) {
          *why = "malformed chunked body";
          return ncclRemoteError;
        }
        if (done == 1 || response->find('\n') != std::string::npos) break;
      } else if (contentLength >= 0 && raw.size() - headerEnd >= (size_t)contentLength) {
        response->assign(raw, headerEnd, (size_t)contentLength);
        break;
      }
    }
    if (raw.size() > kMaxResponseBytes) {
      *why = "response too large";
      return ncclRemoteError;
    }
    struct pollfd p = {sock.fd, POLLIN, 0};
    int rc = poll(&p, 1, msLeft(deadline));
    if (rc == 0) {
      *why = "response timed out";
      return ncclRemoteError;
    }
    if (rc < 0) {
      if (errno == EINTR) continue;
      *why = std::string("poll: ") + strerror(errno);
      return ncclRemoteError;
    }
    ssize_t n = recv(sock.fd, buf, sizeof(buf), 0);
    if (n > 0) {
      raw.append(buf, (size_t)n);
      continue;
    }
    if (n < 0 && (errno == EAGAIN || errno == EWOULDBLOCK || errno == EINTR)) continue;
    if (n < 0) {
      *why = std::string("recv: ") + strerror(errno);
      return ncclRemoteError;
    }
    /* EOF */
    if (headerEnd == std::string::npos) {
      *why = "connection closed before the response";
      return ncclRemoteError;
    }
    if (chunked) {
      if (decodeChunked(raw, headerEnd, response) < 0 || response->empty()) {
        *why = "connection closed mid-response";
        return ncclRemoteError;
      }
    } else {
      response->assign(raw, headerEnd, std::string::npos);
    }
    break;
  }

  if (status != 200) {
    /* Keep the gateway's JSON error text: parseResponse reports it. */
    if (response->find("\"error\"") == std::string::npos) {
      *why = "HTTP status " + std::to_string(status) + ": " + response->substr(0, 200);
      return ncclRemoteError;
    }
  }
  return ncclSuccess;
}

ncclResult_t Client::call(const char* path, const std::string& body, std::string* response) {
  const size_t n = endpoints_.size();
  const size_t start = current_.load(std::memory_order_relaxed);
  std::string errors;
  for (size_t i = 0; i < n; i++) {
    const size_t idx = (start + i) % n;
    const Endpoint& ep = endpoints_[idx];
    std::string why;
    bool connected = false;
    response->clear();
    ncclResult_t rc = callOne(ep, path, body, response, &why, &connected);
    if (rc == ncclSuccess) {
      if (idx != start) current_.store(idx, std::memory_order_relaxed);
      return ncclSuccess;
    }
    errors += (errors.empty() ? "" : "; ") + ep.host + ":" + ep.port + ": " + why;
    /* A request that reached etcd and then failed may have been applied;
     * only fail over when we could not connect at all. */
    if (connected) break;
  }
  NCCL_M2N_FAIL(ncclRemoteError, -1, "etcd %s failed: %s", path, errors.c_str());
}

/* ------------------------------------------------------------------ API */

ncclResult_t Client::create(const std::string& endpoints, int timeoutMs, Client** out) {
  *out = nullptr;
  Client* c = new (std::nothrow) Client();
  if (c == nullptr) NCCL_M2N_FAIL(ncclSystemError, -1, "etcd: failed to allocate client");
  c->timeoutMs_ = timeoutMs > 0 ? timeoutMs : 5000;
  size_t pos = 0;
  while (pos <= endpoints.size()) {
    size_t comma = endpoints.find(',', pos);
    std::string ep = endpoints.substr(pos, comma == std::string::npos ? std::string::npos : comma - pos);
    pos = comma == std::string::npos ? endpoints.size() + 1 : comma + 1;
    /* Trim whitespace and an optional http:// scheme. */
    while (!ep.empty() && isspace((unsigned char)ep.front())) ep.erase(ep.begin());
    while (!ep.empty() && isspace((unsigned char)ep.back())) ep.pop_back();
    if (ep.empty()) continue;
    if (ep.rfind("https://", 0) == 0) {
      delete c;
      NCCL_M2N_FAIL(ncclInvalidArgument, -1, "etcd endpoint %s: TLS is not supported; use an http endpoint",
                    ep.c_str());
    }
    if (ep.rfind("http://", 0) == 0) ep = ep.substr(7);
    while (!ep.empty() && ep.back() == '/') ep.pop_back();
    Endpoint e;
    size_t colon = ep.rfind(':');
    if (!ep.empty() && ep.front() == '[') { /* [ipv6]:port */
      size_t close = ep.find(']');
      if (close == std::string::npos) {
        delete c;
        NCCL_M2N_FAIL(ncclInvalidArgument, -1, "etcd endpoint '%s' is malformed", ep.c_str());
      }
      e.host = ep.substr(1, close - 1);
      e.port = close + 1 < ep.size() && ep[close + 1] == ':' ? ep.substr(close + 2) : "2379";
    } else if (colon != std::string::npos) {
      e.host = ep.substr(0, colon);
      e.port = ep.substr(colon + 1);
    } else {
      e.host = ep;
      e.port = "2379";
    }
    if (e.host.empty() || e.port.empty()) {
      delete c;
      NCCL_M2N_FAIL(ncclInvalidArgument, -1, "etcd endpoint '%s' is malformed", ep.c_str());
    }
    c->endpoints_.push_back(e);
  }
  if (c->endpoints_.empty()) {
    delete c;
    NCCL_M2N_FAIL(ncclInvalidArgument, -1, "etcd: no endpoints given");
  }
  *out = c;
  return ncclSuccess;
}

ncclResult_t Client::put(const std::string& key, const std::string& value, int64_t lease, int64_t* revision) {
  json req = {{"key", base64Encode(key)}, {"value", base64Encode(value)}};
  if (lease != 0) req["lease"] = std::to_string(lease);
  std::string text;
  NCCL_M2N_CHECK(call("/v3/kv/put", req.dump(), &text));
  json resp;
  NCCL_M2N_CHECK(parseResponse(text, "/v3/kv/put", &resp));
  if (revision != nullptr) *revision = resp.contains("header") ? jsonInt(resp["header"], "revision") : 0;
  return ncclSuccess;
}

ncclResult_t Client::putIfAbsent(const std::string& key, const std::string& value, int64_t lease, bool* created,
                                 std::string* existing, int64_t* revision) {
  const std::string k = base64Encode(key);
  json put = {{"key", k}, {"value", base64Encode(value)}};
  if (lease != 0) put["lease"] = std::to_string(lease);
  json req = {
      {"compare", json::array({{{"key", k}, {"target", "CREATE"}, {"result", "EQUAL"}, {"create_revision", "0"}}})},
      {"success", json::array({{{"request_put", put}}})},
      {"failure", json::array({{{"request_range", {{"key", k}}}}})},
  };
  std::string text;
  NCCL_M2N_CHECK(call("/v3/kv/txn", req.dump(), &text));
  json resp;
  NCCL_M2N_CHECK(parseResponse(text, "/v3/kv/txn", &resp));
  *created = jsonBool(resp, "succeeded");
  if (revision != nullptr) *revision = resp.contains("header") ? jsonInt(resp["header"], "revision") : 0;
  if (!*created && existing != nullptr) {
    existing->clear();
    /* failure branch: responses[0].response_range.kvs[0] */
    auto rs = resp.find("responses");
    if (rs != resp.end() && rs->is_array() && !rs->empty()) {
      const json& rr = (*rs)[0].value("response_range", json::object());
      auto kvs = rr.find("kvs");
      KeyValue kv;
      if (kvs != rr.end() && kvs->is_array() && !kvs->empty() && parseKv((*kvs)[0], &kv)) *existing = kv.value;
    }
  }
  return ncclSuccess;
}

ncclResult_t Client::get(const std::string& key, bool* found, KeyValue* kv, int64_t* revision) {
  json req = {{"key", base64Encode(key)}};
  std::string text;
  NCCL_M2N_CHECK(call("/v3/kv/range", req.dump(), &text));
  json resp;
  NCCL_M2N_CHECK(parseResponse(text, "/v3/kv/range", &resp));
  if (revision != nullptr) *revision = resp.contains("header") ? jsonInt(resp["header"], "revision") : 0;
  *found = false;
  auto kvs = resp.find("kvs");
  if (kvs != resp.end() && kvs->is_array() && !kvs->empty()) {
    if (!parseKv((*kvs)[0], kv)) NCCL_M2N_FAIL(ncclRemoteError, -1, "etcd /v3/kv/range: malformed key-value");
    *found = true;
  }
  return ncclSuccess;
}

ncclResult_t Client::watchOnce(const std::string& key, const std::string& rangeEnd, int64_t startRevision,
                               int waitMs, std::vector<KeyValue>* puts, std::vector<KeyValue>* deletes) {
  puts->clear();
  if (deletes != nullptr) deletes->clear();
  json create = {{"key", base64Encode(key)}, {"start_revision", std::to_string(startRevision)}};
  if (!rangeEnd.empty()) create["range_end"] = base64Encode(rangeEnd);
  const std::string body = json{{"create_request", create}}.dump();
  const Endpoint& ep = endpoints_[current_.load(std::memory_order_relaxed) % endpoints_.size()];
  const Clock::time_point connectDeadline = Clock::now() + std::chrono::milliseconds(timeoutMs_);
  const Clock::time_point deadline = Clock::now() + std::chrono::milliseconds(std::max(0, waitMs));
  std::string why;
  FdGuard sock;
  sock.fd = connectTo(ep.host, ep.port, connectDeadline, &why);
  if (sock.fd < 0) NCCL_M2N_FAIL(ncclRemoteError, -1, "etcd /v3/watch: %s", why.c_str());

  std::string req = "POST /v3/watch HTTP/1.1\r\nHost: " + ep.host + ":" + ep.port +
                    "\r\nContent-Type: application/json\r\nContent-Length: " + std::to_string(body.size()) +
                    "\r\nConnection: close\r\n\r\n" + body;
  size_t sent = 0;
  while (sent < req.size()) {
    ssize_t n = send(sock.fd, req.data() + sent, req.size() - sent, MSG_NOSIGNAL);
    if (n > 0) {
      sent += (size_t)n;
      continue;
    }
    if (n < 0 && (errno == EAGAIN || errno == EWOULDBLOCK || errno == EINTR)) {
      struct pollfd p = {sock.fd, POLLOUT, 0};
      if (poll(&p, 1, msLeft(connectDeadline)) <= 0) NCCL_M2N_FAIL(ncclRemoteError, -1, "etcd /v3/watch: send timed out");
      continue;
    }
    NCCL_M2N_FAIL(ncclRemoteError, -1, "etcd /v3/watch: send: %s", strerror(errno));
  }

  /* The answer is a stream of newline-delimited JSON messages, usually in a
   * chunked body: first {"result":{"created":true}}, then one per event
   * batch. Read until a batch with a put arrives or the wait ends. */
  std::string raw;
  std::string stream;
  size_t headerEnd = std::string::npos;
  bool chunked = false;
  size_t consumed = 0;
  char buf[16384];
  for (;;) {
    if (headerEnd == std::string::npos) {
      size_t he = raw.find("\r\n\r\n");
      if (he != std::string::npos) {
        headerEnd = he + 4;
        int status = 0;
        if (sscanf(raw.c_str(), "HTTP/%*d.%*d %d", &status) != 1 || status != 200) {
          NCCL_M2N_FAIL(ncclRemoteError, -1, "etcd /v3/watch: HTTP status %d", status);
        }
        std::string headers = raw.substr(0, he);
        for (auto& c : headers) c = (char)tolower((unsigned char)c);
        size_t te = headers.find("\r\ntransfer-encoding:");
        chunked = te != std::string::npos && headers.find("chunked", te) < headers.find("\r\n", te + 2);
      }
    }
    if (headerEnd != std::string::npos) {
      if (chunked) {
        if (decodeChunked(raw, headerEnd, &stream) < 0) NCCL_M2N_FAIL(ncclRemoteError, -1, "etcd /v3/watch: malformed chunked body");
      } else {
        stream.assign(raw, headerEnd, std::string::npos);
      }
      size_t nl;
      while ((nl = stream.find('\n', consumed)) != std::string::npos) {
        const std::string line = stream.substr(consumed, nl - consumed);
        consumed = nl + 1;
        if (line.find_first_not_of(" \r\t") == std::string::npos) continue;
        json msg;
        NCCL_M2N_CHECK(parseResponse(line, "/v3/watch", &msg));
        if (jsonBool(msg, "canceled")) {
          NCCL_M2N_FAIL(ncclRemoteError, -1, "etcd /v3/watch: canceled (%s)", msg.value("cancel_reason", std::string("compacted?")).c_str());
        }
        auto evs = msg.find("events");
        if (evs == msg.end() || !evs->is_array()) continue;
        for (const json& ev : *evs) {
          const bool isPut = ev.value("type", std::string("PUT")) == "PUT";
          if (!isPut && deletes == nullptr) continue;
          KeyValue kv;
          if (!ev.contains("kv") || !parseKv(ev["kv"], &kv)) continue;
          if (isPut) {
            puts->push_back(std::move(kv));
          } else {
            deletes->push_back(std::move(kv));
          }
        }
        if (!puts->empty() || (deletes != nullptr && !deletes->empty())) return ncclSuccess;
      }
    }
    if (raw.size() > kMaxResponseBytes) NCCL_M2N_FAIL(ncclRemoteError, -1, "etcd /v3/watch: response too large");
    const int left = msLeft(deadline);
    if (left <= 0) return ncclSuccess; /* timed out: nothing yet */
    struct pollfd p = {sock.fd, POLLIN, 0};
    int rc = poll(&p, 1, left);
    if (rc == 0) return ncclSuccess;
    if (rc < 0) {
      if (errno == EINTR) continue;
      NCCL_M2N_FAIL(ncclRemoteError, -1, "etcd /v3/watch: poll: %s", strerror(errno));
    }
    ssize_t n = recv(sock.fd, buf, sizeof(buf), 0);
    if (n > 0) {
      raw.append(buf, (size_t)n);
      continue;
    }
    if (n < 0 && (errno == EAGAIN || errno == EWOULDBLOCK || errno == EINTR)) continue;
    NCCL_M2N_FAIL(ncclRemoteError, -1, "etcd /v3/watch: %s", n < 0 ? strerror(errno) : "connection closed");
  }
}

ncclResult_t Client::getPrefix(const std::string& prefix, std::vector<KeyValue>* kvs, int64_t* revision) {
  return getRange(prefix, prefixEnd(prefix), 0, false, kvs, revision);
}

ncclResult_t Client::countPrefix(const std::string& prefix, int64_t* count) {
  json req = {{"key", base64Encode(prefix)}, {"range_end", base64Encode(prefixEnd(prefix))}, {"count_only", true}};
  std::string text;
  NCCL_M2N_CHECK(call("/v3/kv/range", req.dump(), &text));
  json resp;
  NCCL_M2N_CHECK(parseResponse(text, "/v3/kv/range", &resp));
  *count = jsonInt(resp, "count");
  return ncclSuccess;
}

ncclResult_t Client::delRange(const std::string& key, const std::string& rangeEnd, int64_t* deleted) {
  json req = {{"key", base64Encode(key)}, {"range_end", base64Encode(rangeEnd)}};
  std::string text;
  NCCL_M2N_CHECK(call("/v3/kv/deleterange", req.dump(), &text));
  json resp;
  NCCL_M2N_CHECK(parseResponse(text, "/v3/kv/deleterange", &resp));
  if (deleted != nullptr) *deleted = jsonInt(resp, "deleted");
  return ncclSuccess;
}

ncclResult_t Client::getRange(const std::string& key, const std::string& rangeEnd, int64_t limit, bool descending,
                              std::vector<KeyValue>* kvs, int64_t* revision) {
  json req = {{"key", base64Encode(key)},
              {"range_end", base64Encode(rangeEnd)},
              {"sort_order", descending ? "DESCEND" : "ASCEND"},
              {"sort_target", "KEY"}};
  if (limit > 0) req["limit"] = std::to_string(limit);
  std::string text;
  NCCL_M2N_CHECK(call("/v3/kv/range", req.dump(), &text));
  json resp;
  NCCL_M2N_CHECK(parseResponse(text, "/v3/kv/range", &resp));
  if (revision != nullptr) *revision = resp.contains("header") ? jsonInt(resp["header"], "revision") : 0;
  kvs->clear();
  auto arr = resp.find("kvs");
  if (arr != resp.end() && arr->is_array()) {
    kvs->reserve(arr->size());
    for (const json& e : *arr) {
      KeyValue kv;
      if (!parseKv(e, &kv)) NCCL_M2N_FAIL(ncclRemoteError, -1, "etcd /v3/kv/range: malformed key-value");
      kvs->push_back(std::move(kv));
    }
  }
  /* "more" is only set with a limit; we never pass one. */
  return ncclSuccess;
}

ncclResult_t Client::del(const std::string& key, int64_t* deleted) {
  json req = {{"key", base64Encode(key)}};
  std::string text;
  NCCL_M2N_CHECK(call("/v3/kv/deleterange", req.dump(), &text));
  json resp;
  NCCL_M2N_CHECK(parseResponse(text, "/v3/kv/deleterange", &resp));
  if (deleted != nullptr) *deleted = jsonInt(resp, "deleted");
  return ncclSuccess;
}

ncclResult_t Client::leaseGrant(int ttlSec, int64_t* leaseId, int64_t* grantedTtl) {
  json req = {{"TTL", std::to_string(ttlSec)}};
  std::string text;
  NCCL_M2N_CHECK(call("/v3/lease/grant", req.dump(), &text));
  json resp;
  NCCL_M2N_CHECK(parseResponse(text, "/v3/lease/grant", &resp));
  *leaseId = jsonInt(resp, "ID");
  *grantedTtl = jsonInt(resp, "TTL");
  if (*leaseId == 0 || *grantedTtl <= 0) {
    NCCL_M2N_FAIL(ncclRemoteError, -1, "etcd /v3/lease/grant: no lease granted (%.200s)", text.c_str());
  }
  return ncclSuccess;
}

ncclResult_t Client::leaseKeepAlive(int64_t leaseId, int64_t* ttl) {
  json req = {{"ID", std::to_string(leaseId)}};
  std::string text;
  NCCL_M2N_CHECK(call("/v3/lease/keepalive", req.dump(), &text));
  json resp;
  NCCL_M2N_CHECK(parseResponse(text, "/v3/lease/keepalive", &resp));
  *ttl = jsonInt(resp, "TTL");
  return ncclSuccess;
}

ncclResult_t Client::leaseRevoke(int64_t leaseId) {
  json req = {{"ID", std::to_string(leaseId)}};
  std::string text;
  NCCL_M2N_CHECK(call("/v3/lease/revoke", req.dump(), &text));
  json resp;
  return parseResponse(text, "/v3/lease/revoke", &resp);
}

}  // namespace m2n_etcd
