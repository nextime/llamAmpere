#include "llama-moe-ramtier.h"
#include "llama-moe-ramtier-plan.h"

#include "llama-impl.h"
#include "llama-model.h"
#include "llama-moe-arena.h"
#include "llama-moe-nvme.h"

#include "ggml-backend.h"

#include <algorithm>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

#ifdef __linux__
#include <sys/mman.h>
#include <unistd.h>
#endif

static ggml_backend_reg_t ramtier_cuda_reg() {
    return ggml_backend_reg_by_name("CUDA");
}

static size_t ramtier_env_mib(const char * name, size_t def) {
    const char * v = getenv(name);
    size_t b = 0;
    if (!v || !*v) {
        return def;
    }
    if (!llama_ramtier_parse_mib(v, b) || b == SIZE_MAX) {
        LLAMA_LOG_WARN("%s: [RAMTIER] %s='%s' is not a MiB count, ignored\n", __func__, name, v);
        return def;
    }
    return b;
}

// copies from a model mapping with pageable parts read them through the cold reader (ggml-cuda ggml_cuda_memcpy_h2d_async)
static bool ramtier_hook_covers(void * user, const void * src, size_t n) {
    return ((llama_moe_coldread *) user)->covers(src, n);
}

static bool ramtier_hook_read(void * user, const void * src, size_t n, void * dst) {
    return ((llama_moe_coldread *) user)->read_many({ { src, n, dst } });
}

static void ramtier_set_hook(llama_moe_coldread * cold) {
    ggml_backend_reg_t reg = ramtier_cuda_reg();
    auto set = reg ? (void (*)(bool (*)(void *, const void *, size_t), bool (*)(void *, const void *, size_t, void *), void *))
            ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_set_host_reader") : nullptr;
    if (set) {
        set(cold ? ramtier_hook_covers : nullptr, cold ? ramtier_hook_read : nullptr, cold);
    }
}

llama_moe_ramtier_state::~llama_moe_ramtier_state() {
    if (hooked) {
        ramtier_set_hook(nullptr);
    }
    if (cold) {
        const llama_moe_cold_stats st = cold->stats();
        if (st.reads > 0) {
            LLAMA_LOG_INFO("llama_moe_ramtier: [RAMTIER] cold reads: %llu (%.1f MiB, %.2f ms avg, %llu buffered, %llu fallbacks), %.1f MiB copied from the tier\n",
                    (unsigned long long) st.reads, st.bytes/1048576.0, st.ns_total/1e6/(double) st.reads,
                    (unsigned long long) st.buffered, (unsigned long long) st.fallbacks, st.tier_bytes/1048576.0);
        }
        cold.reset();
    }
    ggml_backend_reg_t reg = runs.empty() ? nullptr : ramtier_cuda_reg();
    auto unpin = reg ? (void (*)(void * const *, size_t)) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_host_unpin_batch") : nullptr;
    if (unpin) {
        std::vector<void *> ptrs;
        for (const auto & r : runs) {
            ptrs.push_back(r.first);
        }
        unpin(ptrs.data(), ptrs.size());
    }
}

bool llama_moe_ramtier_requested() {
#ifdef __linux__
    size_t b = 0;
    return llama_ramtier_parse_mib(getenv("LLAMA_MOE_RAMTIER_MIB"), b) && b != 0;
#else
    return false;
#endif
}

const llama_moe_ramtier_state * llama_moe_ramtier_get(const llama_model & model) {
    const auto p = std::static_pointer_cast<llama_moe_ramtier_state>(model.moe_ramtier());
    return p && p->active() ? p.get() : nullptr;
}

llama_moe_coldread * llama_moe_ramtier_reader(const llama_model & model) {
    const auto p = std::static_pointer_cast<llama_moe_ramtier_state>(model.moe_ramtier());
    return p && p->active() ? p->cold.get() : nullptr;
}

#ifdef __linux__
namespace {

struct ramtier_layer {
    int32_t il;
    int64_t n_expert = -1;
    std::vector<const ggml_tensor *> t; // gate_up / gate / up / down
    size_t expert_bytes  = 0;           // the pinned bytes of one expert
    size_t expert_stride = 0;           // what one copy of the expert reads at most
};

std::vector<const ggml_tensor *> ramtier_layer_experts(const llama_layer & layer) {
    std::vector<const ggml_tensor *> res;
    for (const ggml_tensor * t : { layer.ffn_gate_up_exps, layer.ffn_gate_exps, layer.ffn_up_exps, layer.ffn_down_exps }) {
        if (t != nullptr) {
            res.push_back(t);
        }
    }
    return res;
}

long long ramtier_status_kb(const char * key) {
    std::ifstream f("/proc/self/status");
    std::string line;
    const size_t n = strlen(key);
    while (std::getline(f, line)) {
        if (line.compare(0, n, key) == 0) {
            return atoll(line.c_str() + n);
        }
    }
    return -1;
}

// the loader leaves the expert ranges MADV_RANDOM and unprefetched for the tier: CPU readers of the mapping get normal readahead back
struct ramtier_advice_guard {
    const llama_model & model;
    ~ramtier_advice_guard() {
        const size_t page = (size_t) sysconf(_SC_PAGESIZE);
        for (const auto & layer : model.layers) {
            for (const ggml_tensor * t : ramtier_layer_experts(layer)) {
                if (t->data == nullptr || t->buffer == nullptr || !ggml_backend_buffer_is_host(t->buffer)) {
                    continue;
                }
                const uintptr_t lo = (uintptr_t) t->data & ~(uintptr_t) (page - 1);
                const uintptr_t hi = ((uintptr_t) t->data + ggml_nbytes(t) + page - 1) & ~(uintptr_t) (page - 1);
                madvise((void *) lo, hi - lo, MADV_NORMAL);
            }
        }
    }
};

}
#endif

void llama_moe_ramtier_prepare(const llama_model & model, size_t ink_cache_bytes) {
    if (model.moe_ramtier() || model.hparams.n_expert == 0 || !llama_moe_ramtier_requested()) {
        return;
    }
    size_t requested = 0;
    llama_ramtier_parse_mib(getenv("LLAMA_MOE_RAMTIER_MIB"), requested);
    // decided once per model, whatever the outcome
    auto state = std::make_shared<llama_moe_ramtier_state>();
    model.moe_ramtier_set(state);
#ifndef __linux__
    GGML_UNUSED(ink_cache_bytes);
#else
    const ramtier_advice_guard guard { model };
    const int64_t t0 = ggml_time_us();
    ggml_backend_reg_t reg = ramtier_cuda_reg();
    auto pin_ro      = reg ? (bool (*)(void *, size_t)) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_host_pin_ro") : nullptr;
    auto pin_rw      = reg ? (bool (*)(void *, size_t)) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_host_pin") : nullptr;
    auto is_unpinned = reg ? (bool (*)(const void *, size_t)) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_host_is_unpinned") : nullptr;
    const char * why_off = nullptr;
    if (!pin_ro || !pin_rw || !is_unpinned) {
        why_off = "no CUDA backend with host registration";
    } else if (llama_moe_nvme_enabled()) {
        why_off = "the NVMe tier owns the host experts";
    } else if (ramtier_status_kb("VmLck:") > 0) {
        why_off = "the model is mlocked";
    }
    if (why_off) {
        LLAMA_LOG_WARN("%s: [RAMTIER] off: %s\n", __func__, why_off);
        return;
    }

    const size_t page = (size_t) sysconf(_SC_PAGESIZE);
    const auto maps = model.mapped_ranges();
    auto in_mapping = [&](uintptr_t lo, uintptr_t hi) {
        for (const auto & m : maps) {
            if (lo >= (uintptr_t) m.first && hi <= (uintptr_t) m.first + m.second) {
                return true;
            }
        }
        return false;
    };

    // host expert layers: plain host memory at data + e*nb[2] that nobody page-locked yet
    enum { R_NOT_HOST, R_REPACK, R_LAYOUT, R_PINNED, R_N };
    size_t rej[R_N] = {};
    std::vector<ramtier_layer> layers;
    std::vector<const ggml_tensor *> seen;
    int32_t n_expert = 0;
    for (int32_t il = 0; il < (int32_t) model.layers.size(); ++il) {
        ramtier_layer L;
        L.il = il;
        int reason = -1;
        for (const ggml_tensor * t : ramtier_layer_experts(model.layers[il])) {
            const size_t row_bytes = (size_t) t->nb[1]*(size_t) t->ne[1];
            const char * bname = t->buffer ? ggml_backend_buft_name(ggml_backend_buffer_get_type(t->buffer)) : "";
            if (t->data == nullptr || t->buffer == nullptr || !ggml_backend_buffer_is_host(t->buffer)) {
                reason = R_NOT_HOST;
            } else if (strstr(bname, "REPACK") || strstr(bname, "AMX") || strstr(bname, "KLEIDI")) {
                reason = R_REPACK;
            } else if (t->ne[3] != 1 || t->ne[2] <= 0 || row_bytes == 0 || row_bytes > (size_t) t->nb[2] ||
                    (L.n_expert >= 0 && L.n_expert != t->ne[2])) {
                reason = R_LAYOUT;
            } else if (strstr(bname, "_Host") || !is_unpinned(t->data, (size_t) (t->ne[2] - 1)*t->nb[2] + row_bytes)) {
                reason = R_PINNED;
            }
            if (reason >= 0) {
                break;
            }
            L.n_expert = t->ne[2];
            L.t.push_back(t);
            L.expert_bytes  += row_bytes;
            L.expert_stride += (size_t) t->nb[2];
        }
        if (reason >= 0) {
            rej[reason]++;
            continue;
        }
        if (L.t.empty() || std::find(seen.begin(), seen.end(), L.t.front()) != seen.end()) {
            continue; // a dense layer, or a looped visit of a layer already listed
        }
        seen.push_back(L.t.front());
        if (n_expert != 0 && n_expert != (int32_t) L.n_expert) {
            rej[R_LAYOUT]++;
            continue;
        }
        n_expert = (int32_t) L.n_expert;
        layers.push_back(std::move(L));
    }
    if (layers.empty()) {
        LLAMA_LOG_WARN("%s: [RAMTIER] off: no host expert layer qualifies (%zu not host memory, %zu CPU-repacked, %zu expert layout, %zu already page-locked)\n",
                __func__, rej[R_NOT_HOST], rej[R_REPACK], rej[R_LAYOUT], rej[R_PINNED]);
        return;
    }

    std::vector<int32_t> ils;
    std::vector<size_t> layer_bytes(model.layers.size(), 0);
    std::vector<int32_t> layer_idx(model.layers.size(), -1);
    size_t total_bytes = 0, max_expert = 0;
    for (size_t i = 0; i < layers.size(); ++i) {
        ils.push_back(layers[i].il);
        layer_bytes[layers[i].il] = layers[i].expert_bytes;
        layer_idx[layers[i].il] = (int32_t) i;
        total_bytes += layers[i].expert_bytes*(size_t) layers[i].n_expert;
        max_expert = std::max(max_expert, layers[i].expert_stride);
    }
    llama_strp_list prof;
    const char * path = getenv("GGML_MOE_CACHE_PROFILE_LOAD");
    if (path && *path) {
        std::ifstream f(path, std::ios::binary);
        std::vector<char> img((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
        std::string err;
        if (!llama_strp_parse(img.data(), img.size(), prof, err) || prof.n_expert != (uint32_t) n_expert) {
            LLAMA_LOG_WARN("%s: [RAMTIER] profile %s is not a ranked list for this model (%s), ranking round-robin\n", __func__, path,
                    err.empty() ? "expert count" : err.c_str());
            prof = llama_strp_list();
        }
    }
    const auto ranked = llama_ramtier_rank(ils, n_expert, prof.order.empty() ? nullptr : &prof);
    const size_t skip = std::min(ranked.size(), ink_cache_bytes / std::max<size_t>(1, total_bytes / ranked.size()));

    const uint64_t limit = llama_moe_arena::total_memory();
    const size_t headroom = llama_ramtier_headroom(ramtier_env_mib("LLAMA_MOE_RAMTIER_HEADROOM_MIB", 0), limit);
    size_t streamed = 0;
    for (const auto & tn : model.tensors_by_name) {
        const ggml_tensor * t = tn.second;
        if (t != nullptr && t->data != nullptr && t->buffer != nullptr && t->view_src == nullptr && ggml_backend_buffer_is_host(t->buffer) &&
                strstr(tn.first.c_str(), "_exps") == nullptr && in_mapping((uintptr_t) t->data, (uintptr_t) t->data + ggml_nbytes(t))) {
            streamed += ggml_nbytes(t);
        }
    }
    const char * reserve_env = getenv("LLAMA_MOE_RAMTIER_RESERVE_MIB");
    const size_t reserve = llama_ramtier_reserve(reserve_env && *reserve_env ? ramtier_env_mib("LLAMA_MOE_RAMTIER_RESERVE_MIB", SIZE_MAX) : SIZE_MAX, streamed, limit);
    state->ring_bytes = std::clamp<size_t>((size_t) n_expert*max_expert/2, size_t(256) << 20, size_t(1) << 30);
    const size_t staging = 64*max_expert + state->ring_bytes;
    const size_t floor_bytes = headroom + reserve + staging;
    const size_t avail0 = llama_moe_arena::available_memory();
    const size_t budget = avail0 > 1 ? llama_ramtier_budget(requested, avail0, floor_bytes) : 0;
    const double GiB = 1073741824.0;
    LLAMA_LOG_INFO("%s: [RAMTIER] budget %.2f GiB = available %.2f - headroom %.2f - page-cache reserve %.2f (%.2f GiB read through the mapping) - staging %.2f\n",
            __func__, budget/GiB, avail0/GiB, headroom/GiB, reserve/GiB, streamed/GiB, staging/GiB);

    const auto sel = llama_ramtier_select(ranked, skip, budget, layer_bytes, nullptr);
    if (sel.empty()) {
        LLAMA_LOG_WARN("%s: [RAMTIER] off: the budget holds no expert past the %zu the VRAM cache keeps\n", __func__, skip);
        return;
    }
    std::vector<llama_ramtier_run> ranges;
    for (size_t i = 0; i < sel.size(); ++i) {
        for (const ggml_tensor * t : layers[layer_idx[sel[i].layer]].t) {
            const uintptr_t lo = (uintptr_t) t->data + (uintptr_t) sel[i].expert*(uintptr_t) t->nb[2];
            ranges.push_back({ lo, lo + (uintptr_t) t->nb[1]*(uintptr_t) t->ne[1], (uint32_t) i });
        }
    }
    const auto runs = llama_ramtier_split(llama_ramtier_merge(std::move(ranges), page), page, size_t(512) << 20);

    std::string err;
    state->cold = llama_moe_coldread::create(maps, 16, true, err);
    if (!state->cold) {
        LLAMA_LOG_WARN("%s: [RAMTIER] off: %s\n", __func__, err.c_str());
        return;
    }
    // copies whose source mixes page-locked and pageable pages are split at the registration boundaries (ggml-cuda moe-cache.cu)
    setenv("GGML_MOE_CACHE_FILL_SPLIT", "1", 0);

    // hottest run first: read-only in place on the file pages; when the driver refuses that, the run is replaced by an anonymous copy read with O_DIRECT and pinned writable
    bool fill_mode = false, stopped = false;
    size_t pinned = 0, processed = 0, n_skipped = 0, avail_now = avail0, since_check = 0;
    for (const auto & r : runs) {
        const size_t bytes = r.hi - r.lo;
        if (since_check == 0 || since_check >= (size_t(256) << 20)) {
            avail_now = llama_moe_arena::available_memory();
            since_check = 0;
        }
        if (!llama_ramtier_may_pin(avail0, avail_now, pinned, bytes, floor_bytes)) {
            stopped = true;
            break;
        }
        void * p = (void *) r.lo;
        processed++;
        if (!is_unpinned(p, bytes)) {
            continue;
        }
        const bool file = in_mapping(r.lo, r.hi);
        bool ok = false;
        if (!file) {
            ok = pin_rw(p, bytes);
        } else if (!fill_mode) {
            madvise(p, bytes, MADV_WILLNEED);
            ok = pin_ro(p, bytes);
            fill_mode = !ok;
        }
        if (!ok && file && fill_mode) {
            // an O_DIRECT read into a private file mapping would still fault every page in through the page cache
            std::string why;
            void * tmp = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
            if (tmp == MAP_FAILED) {
                why = std::string("mmap: ") + strerror(errno);
            } else if (!state->cold->read_aligned(p, bytes, tmp, &why)) {
                munmap(tmp, bytes);
            } else if (mremap(tmp, bytes, bytes, MREMAP_MAYMOVE | MREMAP_FIXED, p) == MAP_FAILED) {
                why = std::string("mremap: ") + strerror(errno);
                munmap(tmp, bytes);
            } else {
                ok = pin_rw(p, bytes);
                why = ok ? "" : "page-lock refused";
            }
            if (!ok) {
                if (n_skipped++ < 3) {
                    LLAMA_LOG_WARN("%s: [RAMTIER] run %p (%.1f MiB) skipped: %s\n", __func__, p, bytes/1048576.0, why.c_str());
                }
                continue;
            }
        }
        if (!ok) {
            stopped = true;
            break;
        }
        state->runs.emplace_back(p, bytes);
        pinned += bytes;
        since_check += bytes;
    }
    if (state->runs.empty()) {
        state->cold.reset();
        LLAMA_LOG_WARN("%s: [RAMTIER] off: no run could be page-locked\n", __func__);
        return;
    }
    // an expert's ranges sit in runs of rank <= its own, and the runs went hottest first
    state->n_experts = processed < runs.size() ? (size_t) runs[processed].rank : sel.size();
    state->pinned_bytes = pinned;
    state->max_expert_bytes = max_expert;
    std::vector<std::pair<uintptr_t, uintptr_t>> tier;
    for (const auto & r : state->runs) {
        tier.emplace_back((uintptr_t) r.first, (uintptr_t) r.first + r.second);
    }
    state->cold->set_tier(std::move(tier));
    ramtier_set_hook(state->cold.get());
    state->hooked = true;
    // prompt ubatches go through the MoE cache (routed experts only) rather than op offload, which uploads every layer's whole expert tensors
    setenv("LLAMA_MOE_CACHE_MAX_BATCH", "512", 0);

    LLAMA_LOG_INFO("%s: [RAMTIER] %zu experts, %.2f GiB of %.2f GiB host experts page-locked in %zu runs (%s%s), ranked by %s, %zu left to the VRAM cache, cold experts read %s, %.0f ms\n",
            __func__, state->n_experts, pinned/GiB, total_bytes/GiB, state->runs.size(),
            fill_mode ? "O_DIRECT copies" : "read-only in place", stopped ? ", stopped at the RAM floor" : "",
            prof.order.empty() ? "round-robin" : path, skip, state->cold->direct() ? "with O_DIRECT" : "buffered",
            (ggml_time_us() - t0)/1000.0);
#endif
}
