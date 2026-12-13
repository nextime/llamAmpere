#include "llama-moe-ramtier-plan.h"

#include <algorithm>
#include <cstdio>
#include <cstring>

bool llama_strp_parse(const void * data, size_t size, llama_strp_list & out, std::string & err) {
    const char * list = (const char *) data;
    uint32_t head[6] = {};
    if (size < sizeof(head) || memcmp(list, "STRP", 4) != 0) {
        char buf[128];
        snprintf(buf, sizeof(buf), "is not a ranked STRP list (file is %zu bytes, no STRP header)", size);
        err = buf;
        return false;
    }
    memcpy(head, list, sizeof(head));
    const uint32_t n_layer_list = head[2], n_expert_list = head[3], count = head[5];
    const size_t n_slots = (size_t) n_layer_list*n_expert_list;
    const size_t pair_bytes = sizeof(head) + (size_t) count*sizeof(uint32_t);
    if (head[1] != 1 || n_layer_list == 0 || n_layer_list > 4096 || n_expert_list == 0 || n_expert_list > 4096 ||
            count == 0 || count > head[4] || head[4] > n_slots ||
            (size != pair_bytes && size != pair_bytes + n_slots*sizeof(uint32_t))) {
        char buf[384];
        snprintf(buf, sizeof(buf), "has a bad STRP header or size (%zu bytes; version %u, %u layers x %u experts, "
            "%u listed): expected %zu bytes (4-byte pairs) or %zu bytes (pairs + per-slot rank table)", size, head[1],
            n_layer_list, n_expert_list, count, pair_bytes, pair_bytes + n_slots*sizeof(uint32_t));
        err = buf;
        return false;
    }
    out.n_layer  = n_layer_list;
    out.n_expert = n_expert_list;
    out.rank.assign(n_slots, UINT32_MAX);
    out.order.clear();
    out.order.reserve(count);
    for (uint32_t i = 0; i < count; ++i) {
        uint32_t p;
        memcpy(&p, list + sizeof(head) + (size_t) i*sizeof(p), sizeof(p));
        const uint32_t il = p & 0xFFFF, e = p >> 16;
        if (il >= n_layer_list || e >= n_expert_list || out.rank[(size_t) il*n_expert_list + e] != UINT32_MAX) {
            char buf[160];
            snprintf(buf, sizeof(buf), "entry %u (layer %u expert %u) is out of range or repeated", i, il, e);
            err = buf;
            return false;
        }
        out.rank[(size_t) il*n_expert_list + e] = i;
        out.order.emplace_back(il, e);
    }
    if (size != pair_bytes) {
        for (size_t i = 0; i < n_slots; ++i) {
            uint32_t v;
            memcpy(&v, list + pair_bytes + i*sizeof(v), sizeof(v));
            if (v != out.rank[i]) {
                char buf[128];
                snprintf(buf, sizeof(buf), "per-slot rank table disagrees with its pair list at slot %zu", i);
                err = buf;
                return false;
            }
        }
    }
    return true;
}

std::vector<llama_ramtier_expert> llama_ramtier_rank(const std::vector<int32_t> & layers, int32_t n_expert,
        const llama_strp_list * prof) {
    std::vector<llama_ramtier_expert> out;
    if (layers.empty() || n_expert <= 0) {
        return out;
    }
    int32_t max_layer = 0;
    for (int32_t il : layers) {
        max_layer = std::max(max_layer, il);
    }
    // index of each layer in `layers`, -1 = not a tier layer (also dedups a repeated layer)
    std::vector<int32_t> pos((size_t) max_layer + 1, -1);
    std::vector<int32_t> uniq;
    for (int32_t il : layers) {
        if (il >= 0 && pos[il] < 0) {
            pos[il] = (int32_t) uniq.size();
            uniq.push_back(il);
        }
    }
    std::vector<uint8_t> taken(uniq.size()*(size_t) n_expert, 0);
    out.reserve(taken.size());
    if (prof && prof->n_expert == (uint32_t) n_expert) {
        for (const auto & le : prof->order) {
            const int32_t il = (int32_t) le.first, e = (int32_t) le.second;
            if (il > max_layer || pos[il] < 0 || e >= n_expert) {
                continue;
            }
            uint8_t & t = taken[(size_t) pos[il]*n_expert + e];
            if (!t) {
                t = 1;
                out.push_back({ il, e });
            }
        }
    }
    for (int32_t e = 0; e < n_expert; ++e) {
        for (size_t i = 0; i < uniq.size(); ++i) {
            if (!taken[i*(size_t) n_expert + e]) {
                out.push_back({ uniq[i], e });
            }
        }
    }
    return out;
}

std::vector<llama_ramtier_run> llama_ramtier_merge(std::vector<llama_ramtier_run> ranges, size_t page) {
    const uintptr_t mask = ~(uintptr_t) (page - 1);
    for (auto & r : ranges) {
        r.lo &= mask;
        r.hi = (r.hi + page - 1) & mask;
    }
    std::sort(ranges.begin(), ranges.end(), [](const llama_ramtier_run & a, const llama_ramtier_run & b) {
        return a.lo != b.lo ? a.lo < b.lo : a.hi < b.hi;
    });
    std::vector<llama_ramtier_run> merged;
    for (const auto & r : ranges) {
        if (r.hi <= r.lo) {
            continue;
        }
        if (!merged.empty() && r.lo <= merged.back().hi) {
            merged.back().hi   = std::max(merged.back().hi, r.hi);
            merged.back().rank = std::min(merged.back().rank, r.rank);
        } else {
            merged.push_back(r);
        }
    }
    std::stable_sort(merged.begin(), merged.end(), [](const llama_ramtier_run & a, const llama_ramtier_run & b) {
        return a.rank != b.rank ? a.rank < b.rank : a.lo < b.lo;
    });
    return merged;
}

std::vector<llama_ramtier_run> llama_ramtier_split(const std::vector<llama_ramtier_run> & runs, size_t page, size_t max_bytes) {
    if (max_bytes == 0) {
        return runs;
    }
    const size_t step = std::max(page, max_bytes / page * page);
    std::vector<llama_ramtier_run> out;
    for (const auto & r : runs) {
        for (uintptr_t lo = r.lo; lo < r.hi; lo += step) {
            out.push_back({ lo, std::min<uintptr_t>(r.hi, lo + step), r.rank });
        }
    }
    return out;
}

std::vector<llama_ramtier_expert> llama_ramtier_select(const std::vector<llama_ramtier_expert> & ranked, size_t skip, size_t budget,
        const std::vector<size_t> & layer_bytes, size_t * taken_bytes) {
    std::vector<llama_ramtier_expert> out;
    size_t used = 0;
    for (size_t i = skip; i < ranked.size(); ++i) {
        const int32_t il = ranked[i].layer;
        const size_t b = il >= 0 && (size_t) il < layer_bytes.size() ? layer_bytes[il] : 0;
        if (b == 0) {
            continue;
        }
        if (b > budget - used) {
            break;
        }
        used += b;
        out.push_back(ranked[i]);
    }
    if (taken_bytes) {
        *taken_bytes = used;
    }
    return out;
}

size_t llama_ramtier_headroom(size_t explicit_bytes, uint64_t limit) {
    if (explicit_bytes > 0) {
        return explicit_bytes;
    }
    constexpr uint64_t two_gib = 2ull << 30;
    const uint64_t pct = limit / 20;
    return (size_t) std::max(two_gib, pct);
}

size_t llama_ramtier_reserve(size_t explicit_bytes, size_t streamed_bytes, uint64_t limit) {
    if (explicit_bytes != SIZE_MAX) {
        return explicit_bytes;
    }
    constexpr uint64_t four_gib = 4ull << 30;
    const uint64_t cap = std::max(four_gib, limit / 4);
    return (size_t) std::min<uint64_t>(streamed_bytes, cap);
}

size_t llama_ramtier_budget(size_t requested_bytes, size_t available, size_t headroom) {
    const size_t room = available > headroom ? available - headroom : 0;
    return std::min(requested_bytes, room);
}

bool llama_ramtier_may_pin(size_t avail_start, size_t avail_now, size_t pinned, size_t run_bytes, size_t headroom) {
    const size_t by_start = avail_start > pinned ? avail_start - pinned : 0;
    const size_t avail = std::min(by_start, avail_now);
    return avail >= headroom && run_bytes <= avail - headroom;
}

bool llama_ramtier_parse_mib(const char * value, size_t & bytes) {
    if (!value) {
        return false;
    }
    if (strcmp(value, "off") == 0 || strcmp(value, "0") == 0) {
        bytes = 0;
        return true;
    }
    if (strcmp(value, "auto") == 0) {
        bytes = SIZE_MAX;
        return true;
    }
    if (!*value) {
        return false;
    }
    unsigned long long mib = 0;
    for (const char * c = value; *c; ++c) {
        if (*c < '0' || *c > '9') {
            return false;
        }
        mib = mib*10 + (unsigned long long) (*c - '0');
        if (mib > (1ull << 24)) { // 16 TiB
            return false;
        }
    }
    bytes = (size_t) mib << 20;
    return true;
}
