#include "llama-moe-coldread.h"

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <mutex>
#include <thread>

#if defined(__linux__)
#include <cerrno>
#include <fcntl.h>
#include <unistd.h>
#define LLAMA_COLDREAD_POSIX 1
#endif

namespace {

constexpr size_t cr_align = 4096;           // O_DIRECT offset / buffer alignment
constexpr size_t cr_chunk = size_t(8) << 20; // largest single pread

struct cr_file {
    std::string path;
    int fd_direct = -1;
    int fd_buf    = -1;
};

struct cr_region {
    uintptr_t lo = 0, hi = 0;
    size_t file_off = 0; // file offset of lo
    int file = -1;
};

uint64_t cr_now_ns() {
    return (uint64_t) std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now().time_since_epoch()).count();
}

}

struct llama_moe_coldread::impl {
    std::vector<cr_file> files;
    std::vector<cr_region> regions; // sorted by lo
    std::vector<std::pair<uintptr_t, uintptr_t>> tier; // sorted, disjoint
    bool all_direct = true;

    std::atomic<uint64_t> reads{0}, bytes{0}, bytes_file{0}, tier_bytes{0}, buffered{0}, fallbacks{0}, ns_total{0};

    // pool: every worker takes part in every batch
    std::vector<std::thread> threads;
    std::mutex mtx;
    std::condition_variable cv, cv_done;
    const std::vector<llama_moe_cold_job> * jobs = nullptr;
    std::atomic<size_t> next{0};
    std::atomic<bool> all_ok{true};
    uint64_t gen = 0;
    int busy = 0;
    bool stop = false;
    std::mutex batch_mtx; // one read_many batch at a time

    ~impl() {
        {
            std::lock_guard<std::mutex> lk(mtx);
            stop = true;
        }
        cv.notify_all();
        for (auto & t : threads) {
            t.join();
        }
        for (auto & f : files) {
#ifdef LLAMA_COLDREAD_POSIX
            if (f.fd_direct >= 0) { close(f.fd_direct); }
            if (f.fd_buf >= 0)    { close(f.fd_buf); }
#endif
        }
    }

    const cr_region * find(uintptr_t p, size_t n) const {
        auto it = std::upper_bound(regions.begin(), regions.end(), p, [](uintptr_t v, const cr_region & r) { return v < r.lo; });
        if (it == regions.begin()) {
            return nullptr;
        }
        const cr_region & r = *std::prev(it);
        return p >= r.lo && p < r.hi && n <= r.hi - p ? &r : nullptr;
    }

    // the tier run holding p, else the first run starting after p (or end)
    std::vector<std::pair<uintptr_t, uintptr_t>>::const_iterator tier_at(uintptr_t p) const {
        auto it = std::upper_bound(tier.begin(), tier.end(), p,
                [](uintptr_t v, const std::pair<uintptr_t, uintptr_t> & r) { return v < r.first; });
        if (it != tier.begin() && p < std::prev(it)->second) {
            return std::prev(it);
        }
        return it;
    }

    bool cold(const cr_region & r, uintptr_t a, size_t n, char * out) {
#ifdef LLAMA_COLDREAD_POSIX
        thread_local std::vector<char> store;
        const cr_file & f = files[r.file];
        const uint64_t t0 = cr_now_ns();
        for (size_t done_all = 0; done_all < n;) {
            const size_t c   = std::min(cr_chunk, n - done_all);
            const size_t off = r.file_off + (a + done_all - r.lo);
            const size_t fa  = off & ~(cr_align - 1);
            const size_t fe  = (off + c + cr_align - 1) & ~(cr_align - 1);
            if (store.size() < fe - fa + cr_align) {
                store.assign(fe - fa + cr_align, 0);
            }
            char * bounce = (char *) (((uintptr_t) store.data() + cr_align - 1) & ~(uintptr_t) (cr_align - 1));
            const size_t need = off + c - fa;
            bool ok = false;
            for (int pass = 0; pass < 2 && !ok; ++pass) {
                const int fd = pass == 0 ? f.fd_direct : f.fd_buf;
                if (fd < 0) {
                    continue;
                }
                size_t done = 0;
                while (done < need) {
                    const ssize_t k = pread(fd, bounce + done, fe - fa - done, (off_t) (fa + done));
                    if (k < 0 && errno == EINTR) {
                        continue;
                    }
                    if (k <= 0) {
                        break;
                    }
                    done += (size_t) k;
                }
                ok = done >= need;
                if (ok) {
                    bytes_file += done;
                    if (pass == 1) {
                        buffered++;
                        posix_fadvise(fd, (off_t) fa, (off_t) done, POSIX_FADV_DONTNEED);
                    }
                }
            }
            if (ok) {
                memcpy(out + done_all, bounce + (off - fa), c);
            } else {
                memcpy(out + done_all, (const char *) (a + done_all), c);
                fallbacks++;
            }
            done_all += c;
        }
        const uint64_t dt = cr_now_ns() - t0;
        reads++;
        bytes += n;
        ns_total += dt;
        return true;
#else
        memcpy(out, (const void *) a, n);
        fallbacks++;
        return true;
#endif
    }

    bool read(const void * host, size_t len, void * dst) {
        const uintptr_t a0 = (uintptr_t) host;
        const cr_region * r = find(a0, std::max<size_t>(len, 1));
        if (r == nullptr) {
            return false;
        }
        char * out = (char *) dst;
        for (uintptr_t a = a0, end = a0 + len; a < end;) {
            auto it = tier_at(a);
            if (it != tier.end() && a >= it->first) {
                const size_t n = std::min<uintptr_t>(end, it->second) - a;
                memcpy(out + (a - a0), (const void *) a, n);
                tier_bytes += n;
                a += n;
            } else {
                const uintptr_t stop_at = it != tier.end() ? std::min<uintptr_t>(end, it->first) : end;
                cold(*r, a, stop_at - a, out + (a - a0));
                a = stop_at;
            }
        }
        return true;
    }

    void drain(const std::vector<llama_moe_cold_job> & js) {
        for (size_t i = next.fetch_add(1); i < js.size(); i = next.fetch_add(1)) {
            if (!read(js[i].host, js[i].len, js[i].dst)) {
                all_ok = false;
            }
        }
    }

    void worker() {
        uint64_t seen = 0;
        for (;;) {
            const std::vector<llama_moe_cold_job> * js = nullptr;
            {
                std::unique_lock<std::mutex> lk(mtx);
                cv.wait(lk, [&] { return stop || gen != seen; });
                if (stop) {
                    return;
                }
                seen = gen;
                js = jobs;
            }
            drain(*js);
            {
                std::lock_guard<std::mutex> lk(mtx);
                busy--;
            }
            cv_done.notify_all();
        }
    }
};

std::unique_ptr<llama_moe_coldread> llama_moe_coldread::create(const std::vector<std::pair<const void *, size_t>> & mappings,
        int n_threads, bool direct, std::string & err) {
#ifndef LLAMA_COLDREAD_POSIX
    (void) mappings;
    (void) n_threads;
    (void) direct;
    err = "cold reads need Linux";
    return nullptr;
#else
    std::unique_ptr<llama_moe_coldread> cr(new llama_moe_coldread());
    cr->pimpl = std::make_unique<impl>();
    impl & P = *cr->pimpl;
    std::vector<std::string> maps_lines;
    {
        std::ifstream maps("/proc/self/maps");
        for (std::string line; std::getline(maps, line);) {
            maps_lines.push_back(std::move(line));
        }
    }
    for (const auto & m : mappings) {
        const uintptr_t addr = (uintptr_t) m.first, end = addr + m.second;
        // parts of the mapping may be unmapped or replaced by now: the largest file-backed piece gives the file and its offset
        std::string path;
        unsigned long long file_off = 0;
        size_t best = 0;
        for (const std::string & line : maps_lines) {
            unsigned long lo = 0, hi = 0, inode = 0;
            char perms[8] = {}, dev[16] = {};
            unsigned long long off = 0;
            int pos = 0;
            if (sscanf(line.c_str(), "%lx-%lx %7s %llx %15s %lu %n", &lo, &hi, perms, &off, dev, &inode, &pos) < 6 ||
                    hi <= addr || lo >= end || inode == 0 || pos <= 0 || (size_t) pos >= line.size() || line[pos] != '/') {
                continue;
            }
            std::string pth = line.substr(pos);
            const std::string del = " (deleted)";
            if (pth.size() > del.size() && pth.compare(pth.size() - del.size(), del.size(), del) == 0) {
                continue;
            }
            const size_t cover = std::min<uintptr_t>(hi, end) - std::max<uintptr_t>(lo, addr);
            if (cover > best && (lo >= addr ? off >= lo - addr : true)) {
                best = cover;
                path = pth;
                file_off = lo >= addr ? off - (lo - addr) : off + (addr - lo); // file offset of addr
            }
        }
        if (path.empty()) {
            char buf[160];
            snprintf(buf, sizeof(buf), "mapping %p (%zu bytes) has no file-backed part in /proc/self/maps; ", m.first, m.second);
            err += buf;
            continue;
        }
        int fi = -1;
        for (size_t i = 0; i < P.files.size(); ++i) {
            if (P.files[i].path == path) {
                fi = (int) i;
            }
        }
        if (fi < 0) {
            cr_file f;
            f.path = path;
            f.fd_buf = open(path.c_str(), O_RDONLY | O_CLOEXEC);
            f.fd_direct = direct ? open(path.c_str(), O_RDONLY | O_CLOEXEC | O_DIRECT) : -1;
            if (f.fd_direct >= 0) {
                // one probe read decides whether this filesystem takes O_DIRECT
                void * probe = nullptr;
                if (posix_memalign(&probe, cr_align, cr_align) == 0) {
                    if (pread(f.fd_direct, probe, cr_align, 0) < 0 && errno == EINVAL) {
                        close(f.fd_direct);
                        f.fd_direct = -1;
                    }
                    free(probe);
                }
            }
            if (f.fd_buf < 0 && f.fd_direct < 0) {
                err += "cannot open " + path + ": " + strerror(errno) + "; ";
                continue;
            }
            P.all_direct = P.all_direct && f.fd_direct >= 0;
            fi = (int) P.files.size();
            P.files.push_back(std::move(f));
        }
        // the last page of the mapping may run past EOF, as a page-aligned run may
        P.regions.push_back({ addr, addr + ((m.second + cr_align - 1) & ~(cr_align - 1)), (size_t) file_off, fi });
    }
    if (P.regions.empty()) {
        err += "no model file mapping could be opened for reading";
        return nullptr;
    }
    std::sort(P.regions.begin(), P.regions.end(), [](const cr_region & a, const cr_region & b) { return a.lo < b.lo; });
    for (int i = 0; i < std::max(0, n_threads - 1); ++i) {
        P.threads.emplace_back([&P] { P.worker(); });
    }
    return cr;
#endif
}

llama_moe_coldread::~llama_moe_coldread() = default;

void llama_moe_coldread::set_tier(std::vector<std::pair<uintptr_t, uintptr_t>> runs) {
    std::sort(runs.begin(), runs.end());
    std::vector<std::pair<uintptr_t, uintptr_t>> merged;
    for (const auto & r : runs) {
        if (r.second <= r.first) {
            continue;
        }
        if (!merged.empty() && r.first <= merged.back().second) {
            merged.back().second = std::max(merged.back().second, r.second);
        } else {
            merged.push_back(r);
        }
    }
    pimpl->tier = std::move(merged);
}

bool llama_moe_coldread::covers(const void * p, size_t n) const {
    return pimpl->find((uintptr_t) p, std::max<size_t>(n, 1)) != nullptr;
}

bool llama_moe_coldread::in_tier(const void * p, size_t n) const {
    const uintptr_t a = (uintptr_t) p;
    auto it = pimpl->tier_at(a);
    return it != pimpl->tier.end() && a >= it->first && n <= it->second - a;
}

bool llama_moe_coldread::read(const void * host, size_t len, void * dst) {
    return pimpl->read(host, len, dst);
}

bool llama_moe_coldread::read_many(const std::vector<llama_moe_cold_job> & jobs_in) {
    impl & P = *pimpl;
    // pieces keep every reader (the queue depth) busy when a few large jobs are asked for
    const size_t piece = size_t(1) << 20;
    std::vector<llama_moe_cold_job> split;
    const std::vector<llama_moe_cold_job> * jp = &jobs_in;
    if (!P.threads.empty()) {
        bool need = false;
        for (const auto & j : jobs_in) {
            need = need || j.len > piece;
        }
        if (need) {
            for (const auto & j : jobs_in) {
                for (size_t o = 0; o < j.len; o += piece) {
                    split.push_back({ (const char *) j.host + o, std::min(piece, j.len - o), (char *) j.dst + o });
                }
            }
            jp = &split;
        }
    }
    const std::vector<llama_moe_cold_job> & jobs = *jp;
    if (jobs.size() <= 1 || P.threads.empty()) {
        bool ok = true;
        for (const auto & j : jobs) {
            ok = P.read(j.host, j.len, j.dst) && ok;
        }
        return ok;
    }
    std::lock_guard<std::mutex> bl(P.batch_mtx);
    {
        std::lock_guard<std::mutex> lk(P.mtx);
        P.jobs = &jobs;
        P.next = 0;
        P.all_ok = true;
        P.busy = (int) P.threads.size();
        P.gen++;
    }
    P.cv.notify_all();
    P.drain(jobs);
    std::unique_lock<std::mutex> lk(P.mtx);
    P.cv_done.wait(lk, [&] { return P.busy == 0; });
    P.jobs = nullptr;
    return P.all_ok.load();
}

bool llama_moe_coldread::read_aligned(const void * host, size_t len, void * dst, std::string * why) {
#ifdef LLAMA_COLDREAD_POSIX
    impl & P = *pimpl;
    char buf[320];
    auto fail = [&](const char * fmt, auto... args) {
        if (why) {
            snprintf(buf, sizeof(buf), fmt, args...);
            *why = buf;
        }
        return false;
    };
    const uintptr_t a0 = (uintptr_t) host;
    const cr_region * r = P.find(a0, std::max<size_t>(len, 1));
    if (r == nullptr) {
        return fail("%p + %zu is not inside a model file mapping the reader resolved", host, len);
    }
    const size_t f0 = r->file_off + (a0 - r->lo);
    const cr_file & f = P.files[r->file];
    if (((uintptr_t) dst & (cr_align - 1)) != 0 || (len & (cr_align - 1)) != 0 || (f0 & (cr_align - 1)) != 0) {
        return fail("unaligned: dst %p, len %zu, file offset %zu of %s", dst, len, f0, f.path.c_str());
    }
    const uint64_t t0 = cr_now_ns();
    for (size_t o = 0; o < len;) {
        const size_t c = std::min(cr_chunk, len - o);
        bool ok = false;
        int err_no = 0;
        const char * step = "no descriptor";
        for (int pass = 0; pass < 2 && !ok; ++pass) {
            const int fd = pass == 0 ? f.fd_direct : f.fd_buf;
            if (fd < 0) {
                continue;
            }
            size_t done = 0;
            bool eof = false;
            while (done < c) {
                const ssize_t k = pread(fd, (char *) dst + o + done, c - done, (off_t) (f0 + o + done));
                if (k < 0 && errno == EINTR) {
                    continue;
                }
                if (k < 0) {
                    err_no = errno;
                    step = pass == 0 ? "pread O_DIRECT" : "pread buffered";
                }
                if (k == 0) {
                    eof = true; // a run may end in the last, partial page of the file
                }
                if (k <= 0) {
                    break;
                }
                done += (size_t) k;
            }
            ok = done == c || eof;
            if (ok) {
                if (done < c) {
                    memset((char *) dst + o + done, 0, c - done);
                }
                P.bytes_file += done;
                if (pass == 1) {
                    posix_fadvise(fd, (off_t) (f0 + o), (off_t) done, POSIX_FADV_DONTNEED);
                }
            }
        }
        if (!ok) {
            return fail("%s failed at file offset %zu (+%zu of %zu) of %s: %s", step, f0 + o, c, len, f.path.c_str(),
                    err_no ? strerror(err_no) : "short read");
        }
        o += c;
    }
    P.ns_total += cr_now_ns() - t0;
    return true;
#else
    (void) host;
    (void) len;
    (void) dst;
    if (why) {
        *why = "cold reads need Linux";
    }
    return false;
#endif
}

llama_moe_cold_stats llama_moe_coldread::stats() const {
    const impl & P = *pimpl;
    llama_moe_cold_stats s;
    s.reads      = P.reads.load();
    s.bytes      = P.bytes.load();
    s.bytes_file = P.bytes_file.load();
    s.tier_bytes = P.tier_bytes.load();
    s.buffered   = P.buffered.load();
    s.fallbacks  = P.fallbacks.load();
    s.ns_total   = P.ns_total.load();
    return s;
}

bool llama_moe_coldread::direct() const {
    return pimpl->all_direct;
}
