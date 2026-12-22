#pragma once
#include "h200_engine_api.h"
#include <array>

namespace h200_peer {

constexpr int kExchangeStripes = 256;
constexpr uint32_t kExchangeDataOffset = 2u * 1024u * 1024u;
constexpr uint32_t kExchangeBankBytes = 8u * 1024u * 1024u;
constexpr uint32_t kExchangeBytes = kExchangeDataOffset + 2u * kExchangeBankBytes;
constexpr size_t kExchangeControlOffset = 1920u * 1024u + sizeof(uint32_t);
constexpr size_t kExchangeControlEnd = kExchangeControlOffset + 2u * kExchangeStripes * sizeof(uint32_t);
constexpr size_t kPayloadTailOffset = kExchangeControlEnd;
constexpr uint32_t kProtocol = 0x48583203u;

struct Contract {
    uint32_t protocol;
    uint32_t bytes;
    uint32_t stripes;
    int32_t rank;
    uint32_t enabled;
};

constexpr size_t kHeaderOffset = kExchangeControlOffset - sizeof(Contract);
constexpr Contract contract(int rank, bool enabled) {
    return Contract{kProtocol, kExchangeBytes, kExchangeStripes, rank, enabled ? 1u : 0u};
}

constexpr bool compatible(Contract peer, int rank, size_t available) {
    return peer.protocol == kProtocol && peer.rank == rank && (rank == 0 || rank == 1) &&
        peer.bytes == kExchangeBytes && available >= kExchangeBytes &&
        peer.stripes == kExchangeStripes && peer.enabled <= 1u;
}

static_assert(sizeof(Contract) == 20);
static_assert(kHeaderOffset >= 512u * 1024u);
static_assert(kExchangeControlEnd <= kExchangeDataOffset);
static_assert(compatible(contract(0, true), 0, kExchangeBytes));
static_assert(!compatible(contract(0, true), 1, kExchangeBytes));
static_assert(!compatible(contract(1, true), 1, kExchangeBytes - 1u));
static_assert(!compatible(Contract{}, 0, kExchangeBytes));
static_assert(!compatible(Contract{kProtocol, kExchangeBytes, 64u, 1, 1u}, 1, kExchangeBytes));

inline std::array<H200BufferView, 2> peer_payload_views(void *ptr, size_t bytes) {
    return {{
        {ptr, kHeaderOffset},
        {static_cast<uint8_t *>(ptr) + kPayloadTailOffset, bytes - kPayloadTailOffset}
    }};
}
}
