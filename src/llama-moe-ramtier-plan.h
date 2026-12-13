#pragma once

// fork (RAMTIER): the planning half of the hot-expert RAM tier (llama-moe-ramtier.h), without ggml or CUDA so that tests/test-moe-ramtier.cpp can check it

#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

// a ranked STRP list: u32 { "STRP", 1, n_layer, n_expert, max listed, count }, then count u32 entries layer | expert << 16 (best first), optionally followed by a u32 rank per (layer, expert)
struct llama_strp_list {
    uint32_t n_layer  = 0;
    uint32_t n_expert = 0;
    std::vector<uint32_t> rank;                       // [n_layer*n_expert], UINT32_MAX = unlisted
    std::vector<std::pair<uint32_t, uint32_t>> order; // (layer, expert), best first
};

bool llama_strp_parse(const void * data, size_t size, llama_strp_list & out, std::string & err);

struct llama_ramtier_expert {
    int32_t layer;
    int32_t expert;
};

// every (layer, expert) of the given layers, hottest first: the profile's order, then the unlisted experts round-robin across the layers
std::vector<llama_ramtier_expert> llama_ramtier_rank(const std::vector<int32_t> & layers, int32_t n_expert, const llama_strp_list * prof);

// the ranking from position skip while the experts fit the budget; layer_bytes[il] is the size of one expert of layer il
std::vector<llama_ramtier_expert> llama_ramtier_select(const std::vector<llama_ramtier_expert> & ranked, size_t skip, size_t budget,
        const std::vector<size_t> & layer_bytes, size_t * taken_bytes);

struct llama_ramtier_run {
    uintptr_t lo;
    uintptr_t hi;
    uint32_t  rank; // the best rank of the experts in the run
};

// page-align the ranges outward and merge the ones that overlap or touch, hottest run first
std::vector<llama_ramtier_run> llama_ramtier_merge(std::vector<llama_ramtier_run> ranges, size_t page);

// split runs larger than max_bytes at page boundaries (0 = no split)
std::vector<llama_ramtier_run> llama_ramtier_split(const std::vector<llama_ramtier_run> & runs, size_t page, size_t max_bytes);

// explicit_bytes, else max(2 GiB, 5% of limit)
size_t llama_ramtier_headroom(size_t explicit_bytes, uint64_t limit);

// page cache left for the data still read through the mapping: explicit_bytes (SIZE_MAX = auto), else the streamed bytes capped at max(4 GiB, 25% of limit)
size_t llama_ramtier_reserve(size_t explicit_bytes, size_t streamed_bytes, uint64_t limit);

// requested_bytes (SIZE_MAX = auto) clamped to what is available above the floor
size_t llama_ramtier_budget(size_t requested_bytes, size_t available, size_t floor_bytes);

// pinning page-cache pages does not lower MemAvailable, so the start figure minus what was pinned is checked as well
bool llama_ramtier_may_pin(size_t avail_start, size_t avail_now, size_t pinned, size_t run_bytes, size_t floor_bytes);

// "off" / "0" -> 0, "auto" -> SIZE_MAX, a MiB count -> bytes
bool llama_ramtier_parse_mib(const char * value, size_t & bytes);
