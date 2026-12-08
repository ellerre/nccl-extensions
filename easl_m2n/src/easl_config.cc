/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * See LICENSE.txt for more license information.
 ************************************************************************/

/*
 * Runtime configuration, resolved at the first easlM2nInit of each
 * init/finalize epoch: resetReshardRuntimeConfig() restores the defaults,
 * then applyReshardEnv() applies the environment. The variable names are the
 * NCCL M2N ones, so the same job scripts drive either library.
 */

#include <cstdlib>
#include <cstring>
#include <strings.h>

#include "m2n_checks.h"
#include "m2n_env_parse.h"
#include "m2n_log.h"
#include "reshard_internal.h"

namespace {

bool parseBoolEnv(const char* s, bool* out) {
  if (s == nullptr || out == nullptr) return false;
  if (strcasecmp(s, "1") == 0 || strcasecmp(s, "true") == 0 || strcasecmp(s, "yes") == 0 || strcasecmp(s, "on") == 0) {
    *out = true;
    return true;
  }
  if (strcasecmp(s, "0") == 0 || strcasecmp(s, "false") == 0 || strcasecmp(s, "no") == 0 || strcasecmp(s, "off") == 0) {
    *out = false;
    return true;
  }
  return false;
}

/* NCCL M2N selects SCATTER_ALLGATHER with these; here it is the only mode. */
bool selectsScatterAllgather(const char* copyAlgorithm, const char* netMode) {
  const bool pipe = copyAlgorithm == nullptr || strcasecmp(copyAlgorithm, "PIPE") == 0;
  const bool sag = netMode == nullptr || strcasecmp(netMode, "SCATTER_ALLGATHER") == 0 ||
                   strcasecmp(netMode, "SCATTER-ALLGATHER") == 0 || strcasecmp(netMode, "SAG") == 0;
  return pipe && sag;
}

} // namespace

void resetReshardRuntimeConfig() {
  gReshardPipeBcastChunkBytes = kPipeBcastDefaultChunkBytes;
  gReshardPipeSagVerify = false;
  gReshardPipeSagSerialize = false;
  gReshardPipeSagRegister = true;
  gReshardPipeSagCopyEngine = true;
  gReshardPipeSagSlots = kPipeSagDefaultSlots;
  gReshardUseInternalStreams = true;
}

ncclResult_t validateReshardConfigHeader(const easlM2nConfig_t* config) {
  if (config == nullptr) return ncclSuccess;

  if (config->size != sizeof(easlM2nConfig_t) || config->magic != EASL_M2N_API_MAGIC) {
    NCCL_M2N_FAIL(ncclInvalidArgument, -1,
                  "EASL M2N config: rejecting malformed easlM2nConfig_t "
                  "(size=%zu, magic=0x%x, version=%u). Use EASL_M2N_CONFIG_INITIALIZER.",
                  config->size, config->magic, config->version);
  }

  if (config->version != EASL_M2N_API_VERSION) {
    RESHARD_WARN(-1,
                 "easlM2nInit: easlM2nConfig_t.version=%u, library API_VERSION=%u; "
                 "behavior may differ across versions.",
                 config->version, EASL_M2N_API_VERSION);
  }

  return ncclSuccess;
}

// `getenv` is the only POSIX path to read process env vars. Library init runs
// once on the first calling thread before easlM2nInit returns, so concurrent
// env mutation by user code is the caller's problem.
//
// NOLINTBEGIN(concurrency-mt-unsafe)
void applyReshardEnv() {
  ReshardLogLevel lvl;
  if (reshardLogLevelFromStr(getenv("NCCL_RESHARD_LOG_LEVEL"), &lvl)) reshardSetLogLevel(lvl);

  const char* copyAlgorithm = getenv("NCCL_RESHARD_COPY_ALGORITHM");
  const char* netMode = getenv("NCCL_RESHARD_PIPE_NET_MODE");
  if (!selectsScatterAllgather(copyAlgorithm, netMode)) {
    RESHARD_INFO(-1,
                 "EASL M2N always runs SCATTER_ALLGATHER; ignoring NCCL_RESHARD_COPY_ALGORITHM=%s "
                 "NCCL_RESHARD_PIPE_NET_MODE=%s",
                 copyAlgorithm != nullptr ? copyAlgorithm : "(unset)", netMode != nullptr ? netMode : "(unset)");
  }

  size_t chunkBytes = 0;
  if (parseM2nEnvSize(getenv("NCCL_RESHARD_PIPE_BCAST_CHUNK_SIZE"), &chunkBytes, false)) {
    gReshardPipeBcastChunkBytes = chunkBytes;
  }

  bool flag;
  if (parseBoolEnv(getenv("NCCL_RESHARD_PIPE_SAG_VERIFY"), &flag)) {
    gReshardPipeSagVerify = flag;
  }
  if (parseBoolEnv(getenv("NCCL_RESHARD_PIPE_SAG_SERIALIZE"), &flag)) {
    gReshardPipeSagSerialize = flag;
  }
  if (parseBoolEnv(getenv("NCCL_RESHARD_PIPE_SAG_REGISTER"), &flag)) {
    gReshardPipeSagRegister = flag;
  }
  if (parseBoolEnv(getenv("NCCL_RESHARD_PIPE_SAG_COPY_ENGINE"), &flag)) {
    gReshardPipeSagCopyEngine = flag;
  }
  int slots = 0;
  if (parseM2nPositiveEnvInt(getenv("NCCL_RESHARD_PIPE_SAG_SLOTS"), &slots)) {
    if (slots > kPipeSagMaxSlots) {
      RESHARD_WARN(-1, "NCCL_RESHARD_PIPE_SAG_SLOTS=%d exceeds the maximum; using %d", slots, kPipeSagMaxSlots);
      slots = kPipeSagMaxSlots;
    }
    gReshardPipeSagSlots = slots;
  }
  /* easlReshard's NIXL X(m) transport was removed; old scripts still set this. */
  if (const char* transport = getenv("NCCL_RESHARD_PIPE_SAG_TRANSPORT")) {
    if (strcasecmp(transport, "nccl") != 0) {
      RESHARD_WARN(-1, "NCCL_RESHARD_PIPE_SAG_TRANSPORT=%s is no longer supported; easlReshard uses nccl", transport);
    }
  }
  if (parseBoolEnv(getenv("NCCL_RESHARD_USE_INTERNAL_STREAMS"), &flag)) {
    gReshardUseInternalStreams = flag;
  }
}
// NOLINTEND(concurrency-mt-unsafe)
