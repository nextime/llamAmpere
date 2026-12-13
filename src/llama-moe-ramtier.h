#pragma once

// fork (RAMTIER): hot-expert RAM tier, --moe-ram-mib N|auto (off by default).
//
// The hottest host experts that the VRAM cache does not hold are page-locked for the GPU, so their cache misses upload by DMA and the page cache cannot drop them; the others are read from the model file with O_DIRECT (llama-moe-coldread.h) and never fill the page cache.
// Ranking: the STRP profile (--moe-profile), else round-robin across the layers; gate/up/down of one expert are pinned together, the top experts the VRAM cache holds are skipped.
// Budget: available RAM (cgroup-aware) - headroom - page-cache reserve for the data still read through the mapping - staging.
// Lossless: every reader still uses w->data + e*nb[2] and gets the file's bytes. Linux only; off with the pinned MoE arena, PINHOST, the NVMe tier or an mlocked model.

#include "llama-moe-coldread.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <utility>
#include <vector>

struct llama_model;

struct llama_moe_ramtier_state {
    std::vector<std::pair<void *, size_t>> runs; // page-locked, unregistered at model teardown
    size_t pinned_bytes     = 0;
    size_t max_expert_bytes = 0; // largest one-expert copy (all its tensors)
    size_t n_experts        = 0;
    size_t ring_bytes       = 0; // the MoE cache's pinned upload ring for cold experts
    bool   hooked           = false;
    std::unique_ptr<llama_moe_coldread> cold;

    llama_moe_ramtier_state() = default;
    llama_moe_ramtier_state(const llama_moe_ramtier_state &) = delete;
    llama_moe_ramtier_state & operator=(const llama_moe_ramtier_state &) = delete;
    ~llama_moe_ramtier_state();

    bool active() const { return !runs.empty(); }
};

bool llama_moe_ramtier_requested();

// once per model, after the host experts are final and before the MoE cache is built (ONEGRAPH borrows the registrations); ink_cache_bytes: the MoE cache budget
void llama_moe_ramtier_prepare(const llama_model & model, size_t ink_cache_bytes);

// nullptr when the tier is off
const llama_moe_ramtier_state * llama_moe_ramtier_get(const llama_model & model);
llama_moe_coldread * llama_moe_ramtier_reader(const llama_model & model);
