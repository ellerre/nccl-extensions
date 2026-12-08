/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * See LICENSE.txt for more license information.
 ************************************************************************/

/*************************************************************************
 * Helpers of the view path's NIXL lane transport (reshard_sag_nixl_lanes.cc):
 * token comparison, timing and the notification codec.
 ************************************************************************/

#ifndef EASL_M2N_RESHARD_SAG_NIXL_COMMON_H_
#define EASL_M2N_RESHARD_SAG_NIXL_COMMON_H_

#include <chrono>
#include <cstdint>
#include <cstring>
#include <string>

namespace easlnixl {

/* Wrap-safe a >= b for round tokens. */
inline bool tokenGeq(uint32_t a, uint32_t b) {
  return (int32_t)(a - b) >= 0;
}

inline double nowUs() {
  return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

/* Notification payload: type, callSeq, value, sender's rank in the world. */
constexpr char kNotifData = 'D';
constexpr char kNotifCredit = 'C';
constexpr char kNotifAck = 'A'; /* view path: a destination unpacked a fenced range (callSeq = key) */
constexpr size_t kNotifBytes = 1 + 8 + 4 + 4;

inline std::string encodeNotif(char type, uint64_t callSeq, uint32_t value, int32_t from) {
  std::string s(kNotifBytes, '\0');
  s[0] = type;
  memcpy(&s[1], &callSeq, 8);
  memcpy(&s[9], &value, 4);
  memcpy(&s[13], &from, 4);
  return s;
}

/* View-path (lanes) credits carry the receiver's gather slot phase as well as
 * the round count: value = rounds | phase << kCreditPhaseShift. */
constexpr uint32_t kCreditPhaseShift = 24;
constexpr uint32_t kCreditRoundsMask = (1u << kCreditPhaseShift) - 1;
inline uint32_t packLaneCredit(uint32_t rounds, uint32_t phase) {
  return (rounds & kCreditRoundsMask) | (phase << kCreditPhaseShift);
}
inline uint32_t laneCreditRounds(uint32_t v) {
  return v & kCreditRoundsMask;
}
inline uint32_t laneCreditPhase(uint32_t v) {
  return v >> kCreditPhaseShift;
}

inline bool decodeNotif(const std::string& s, char* type, uint64_t* callSeq, uint32_t* value, int32_t* from) {
  if (s.size() != kNotifBytes) return false;
  *type = s[0];
  memcpy(callSeq, &s[1], 8);
  memcpy(value, &s[9], 4);
  memcpy(from, &s[13], 4);
  return true;
}

} // namespace easlnixl

#endif /* EASL_M2N_RESHARD_SAG_NIXL_COMMON_H_ */
