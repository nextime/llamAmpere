#pragma once

// fork (RAMTIER): reads model file bytes by their mapped address with O_DIRECT on a small thread pool, so experts outside the VRAM cache and the RAM tier never go through the page cache; bytes inside the tier's page-locked runs are copied from RAM

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

struct llama_moe_cold_stats {
    uint64_t reads      = 0; // cold segments read from the file
    uint64_t bytes      = 0; // cold bytes asked for
    uint64_t bytes_file = 0; // bytes read from the file (aligned supersets)
    uint64_t tier_bytes = 0; // bytes copied from the page-locked tier instead
    uint64_t buffered   = 0; // segments read without O_DIRECT
    uint64_t fallbacks  = 0; // segments copied from the mapping after a read error
    uint64_t ns_total   = 0; // time in file reads, summed over the readers
};

struct llama_moe_cold_job {
    const void * host; // an address inside a model mapping
    size_t       len;
    void       * dst;  // any alignment
};

class llama_moe_coldread {
public:
    // mappings: the model's file mappings (addr, size), resolved to their files through /proc/self/maps; direct = false skips O_DIRECT (buffered reads + POSIX_FADV_DONTNEED)
    static std::unique_ptr<llama_moe_coldread> create(const std::vector<std::pair<const void *, size_t>> & mappings,
            int n_threads, bool direct, std::string & err);
    ~llama_moe_coldread();

    // the page-locked tier runs [lo, hi), set once before the first read
    void set_tier(std::vector<std::pair<uintptr_t, uintptr_t>> runs);

    bool covers(const void * p, size_t n) const;
    bool in_tier(const void * p, size_t n) const;

    // copy [host, host + len) into dst on the calling thread; false when host is not in a mapping
    bool read(const void * host, size_t len, void * dst);
    // read() of every job on the pool, cut in 1 MiB pieces
    bool read_many(const std::vector<llama_moe_cold_job> & jobs);
    // the file bytes of a page-aligned range straight into a page-aligned dst, zeros past EOF; why: the failing step
    bool read_aligned(const void * host, size_t len, void * dst, std::string * why = nullptr);

    llama_moe_cold_stats stats() const;
    bool direct() const;

private:
    llama_moe_coldread() = default;
    struct impl;
    std::unique_ptr<impl> pimpl;
};
