// fork (RAMTIER): the hot-expert RAM tier's planning (ranking, selection, page runs, budget) and its cold reader, CPU only

#include "../src/llama-moe-ramtier-plan.h"
#include "../src/llama-moe-coldread.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#if defined(__linux__)
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

static int n_fail = 0;

#define CHECK(cond) do { if (!(cond)) { fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); n_fail++; } } while (0)

static std::vector<char> make_strp(uint32_t n_layer, uint32_t n_expert, const std::vector<std::pair<uint32_t, uint32_t>> & order,
        bool with_table) {
    const uint32_t head[6] = { 0, 1, n_layer, n_expert, n_layer*n_expert, (uint32_t) order.size() };
    std::vector<char> out(sizeof(head));
    memcpy(out.data(), head, sizeof(head));
    memcpy(out.data(), "STRP", 4);
    for (const auto & le : order) {
        const uint32_t p = le.first | le.second << 16;
        out.insert(out.end(), (const char *) &p, (const char *) &p + 4);
    }
    if (with_table) {
        std::vector<uint32_t> rank((size_t) n_layer*n_expert, UINT32_MAX);
        for (size_t i = 0; i < order.size(); ++i) {
            rank[(size_t) order[i].first*n_expert + order[i].second] = (uint32_t) i;
        }
        out.insert(out.end(), (const char *) rank.data(), (const char *) (rank.data() + rank.size()));
    }
    return out;
}

static void test_strp() {
    const std::vector<std::pair<uint32_t, uint32_t>> order = { {1, 3}, {0, 0}, {2, 1} };
    for (bool table : { false, true }) {
        auto img = make_strp(3, 4, order, table);
        llama_strp_list l;
        std::string err;
        CHECK(llama_strp_parse(img.data(), img.size(), l, err));
        CHECK(l.n_layer == 3 && l.n_expert == 4);
        CHECK(l.order.size() == 3 && l.order[0].first == 1 && l.order[0].second == 3);
        CHECK(l.rank[1*4 + 3] == 0 && l.rank[0] == 1 && l.rank[2*4 + 1] == 2 && l.rank[5] == UINT32_MAX);
    }
    {
        llama_strp_list l;
        std::string err;
        const char junk[32] = "NOPE";
        CHECK(!llama_strp_parse(junk, sizeof(junk), l, err) && err.find("STRP") != std::string::npos);
        CHECK(!llama_strp_parse(nullptr, 0, l, err));
    }
    {
        // repeated entry
        auto img = make_strp(3, 4, { {0, 1}, {0, 1} }, false);
        llama_strp_list l;
        std::string err;
        CHECK(!llama_strp_parse(img.data(), img.size(), l, err) && err.find("repeated") != std::string::npos);
    }
    {
        // truncated
        auto img = make_strp(3, 4, order, false);
        img.pop_back();
        llama_strp_list l;
        std::string err;
        CHECK(!llama_strp_parse(img.data(), img.size(), l, err));
    }
    {
        // table that disagrees with the pairs
        auto img = make_strp(3, 4, order, true);
        uint32_t bad = 7;
        memcpy(img.data() + img.size() - 4, &bad, 4);
        llama_strp_list l;
        std::string err;
        CHECK(!llama_strp_parse(img.data(), img.size(), l, err) && err.find("disagrees") != std::string::npos);
    }
}

static void test_rank() {
    // round-robin fallback: expert 0 of every layer, then expert 1, ...
    {
        auto r = llama_ramtier_rank({ 0, 2, 5 }, 3, nullptr);
        CHECK(r.size() == 9);
        const int32_t want[9][2] = { {0,0},{2,0},{5,0},{0,1},{2,1},{5,1},{0,2},{2,2},{5,2} };
        for (int i = 0; i < 9 && i < (int) r.size(); ++i) {
            CHECK(r[i].layer == want[i][0] && r[i].expert == want[i][1]);
        }
    }
    // profile first (entries of non-tier layers skipped), then the rest round-robin, every pair exactly once
    {
        auto img = make_strp(6, 3, { {5, 2}, {1, 0}, {0, 1}, {2, 2} }, false);
        llama_strp_list l;
        std::string err;
        CHECK(llama_strp_parse(img.data(), img.size(), l, err));
        auto r = llama_ramtier_rank({ 0, 2, 5 }, 3, &l);
        CHECK(r.size() == 9);
        CHECK(r[0].layer == 5 && r[0].expert == 2);
        CHECK(r[1].layer == 0 && r[1].expert == 1);
        CHECK(r[2].layer == 2 && r[2].expert == 2);
        CHECK(r[3].layer == 0 && r[3].expert == 0); // fallback starts
        std::vector<int> seen(6*3, 0);
        for (const auto & x : r) {
            seen[x.layer*3 + x.expert]++;
        }
        for (int il : { 0, 2, 5 }) {
            for (int e = 0; e < 3; ++e) {
                CHECK(seen[il*3 + e] == 1);
            }
        }
    }
    // a profile for another expert count is ignored (pure round-robin)
    {
        auto img = make_strp(2, 8, { {1, 7} }, false);
        llama_strp_list l;
        std::string err;
        CHECK(llama_strp_parse(img.data(), img.size(), l, err));
        auto r = llama_ramtier_rank({ 0, 1 }, 4, &l);
        CHECK(r.size() == 8 && r[0].layer == 0 && r[0].expert == 0);
    }
    // duplicate layers are visited once
    {
        auto r = llama_ramtier_rank({ 3, 3, 1 }, 2, nullptr);
        CHECK(r.size() == 4 && r[0].layer == 3 && r[1].layer == 1);
    }
    CHECK(llama_ramtier_rank({}, 4, nullptr).empty());
}

static void test_select() {
    const std::vector<llama_ramtier_expert> ranked = { {0,0},{1,0},{0,1},{1,1},{0,2} };
    const std::vector<size_t> bytes = { 100, 300 }; // one expert of layer 0, of layer 1
    size_t taken = 0;
    // skip the first expert (VRAM cache), then 300 + 100 = 400 fits, the next 300 does not -> stop (prefix)
    auto s = llama_ramtier_select(ranked, 1, 500, bytes, &taken);
    CHECK(s.size() == 2 && s[0].layer == 1 && s[1].layer == 0 && s[1].expert == 1 && taken == 400);
    s = llama_ramtier_select(ranked, 0, 0, bytes, &taken);
    CHECK(s.empty() && taken == 0);
    s = llama_ramtier_select(ranked, 0, SIZE_MAX, bytes, &taken);
    CHECK(s.size() == 5 && taken == 900);
    s = llama_ramtier_select(ranked, 10, SIZE_MAX, bytes, &taken);
    CHECK(s.empty());
}

static void test_merge() {
    const size_t page = 4096;
    // two experts sharing a page merge; a far one stays apart; order = best rank first
    std::vector<llama_ramtier_run> in = {
        { 0x10000 + 5000, 0x10000 + 9000, 7 },   // pages 0x11000..0x13000
        { 0x10000 + 9000, 0x10000 + 12000, 3 },  // touches the first on page 0x12000
        { 0x40000 + 10, 0x40000 + 20, 1 },       // one page
        { 0x80000, 0x80000, 0 },                 // empty: dropped
    };
    auto m = llama_ramtier_merge(in, page);
    CHECK(m.size() == 2);
    CHECK(m[0].lo == 0x40000 && m[0].hi == 0x41000 && m[0].rank == 1);
    CHECK(m[1].lo == 0x11000 && m[1].hi == 0x13000 && m[1].rank == 3);
    // adjacent (touching, not overlapping) page ranges merge too
    m = llama_ramtier_merge({ { 0x1000, 0x2000, 2 }, { 0x2000, 0x3000, 5 } }, page);
    CHECK(m.size() == 1 && m[0].lo == 0x1000 && m[0].hi == 0x3000 && m[0].rank == 2);
    // no page is in two runs
    m = llama_ramtier_merge({ { 0x1000, 0x1800, 2 }, { 0x1900, 0x1a00, 1 }, { 0x5000, 0x5001, 0 } }, page);
    CHECK(m.size() == 2 && m[0].lo == 0x5000 && m[0].hi == 0x6000 && m[1].lo == 0x1000 && m[1].hi == 0x2000 && m[1].rank == 1);

    auto sp = llama_ramtier_split({ { 0x0, 0xA000, 4 } }, page, 0x4000);
    CHECK(sp.size() == 3 && sp[0].hi == 0x4000 && sp[1].lo == 0x4000 && sp[2].hi == 0xA000 && sp[2].rank == 4);
    sp = llama_ramtier_split({ { 0x0, 0xA000, 4 } }, page, 0);
    CHECK(sp.size() == 1);
}

static void test_budget() {
    const size_t GiB = 1ull << 30;
    CHECK(llama_ramtier_headroom(0, 0) == 2*GiB);
    CHECK(llama_ramtier_headroom(0, 20*GiB) == 2*GiB);          // 5% = 1 GiB < 2 GiB
    CHECK(llama_ramtier_headroom(0, 100*GiB) == 5*GiB);         // 5%
    CHECK(llama_ramtier_headroom(3*GiB, 100*GiB) == 3*GiB);     // explicit
    // auto: everything above the headroom
    CHECK(llama_ramtier_budget(SIZE_MAX, 30*GiB, 2*GiB) == 28*GiB);
    // explicit size is clamped to what is available above the headroom
    CHECK(llama_ramtier_budget(10*GiB, 30*GiB, 2*GiB) == 10*GiB);
    CHECK(llama_ramtier_budget(40*GiB, 30*GiB, 2*GiB) == 28*GiB);
    CHECK(llama_ramtier_budget(SIZE_MAX, 1*GiB, 2*GiB) == 0);
    CHECK(llama_ramtier_budget(0, 30*GiB, 2*GiB) == 0);
    // floor re-check: pinned bytes count against the start figure even if MemAvailable did not move
    CHECK(llama_ramtier_may_pin(10*GiB, 10*GiB, 0, 8*GiB, 2*GiB));
    CHECK(!llama_ramtier_may_pin(10*GiB, 10*GiB, 1*GiB, 8*GiB, 2*GiB));
    CHECK(!llama_ramtier_may_pin(10*GiB, 5*GiB, 0, 4*GiB, 2*GiB));   // RAM went away meanwhile
    CHECK(!llama_ramtier_may_pin(10*GiB, 10*GiB, 12*GiB, 1, 2*GiB));
    CHECK(!llama_ramtier_may_pin(1*GiB, 1*GiB, 0, 0, 2*GiB));

    // page-cache reserve for the data still streamed through the mapping
    CHECK(llama_ramtier_reserve(SIZE_MAX, 27*GiB, 36*GiB) == 9*GiB);   // 25% of the limit
    CHECK(llama_ramtier_reserve(SIZE_MAX, 27*GiB, 8*GiB) == 4*GiB);    // the 4 GiB floor of the cap
    CHECK(llama_ramtier_reserve(SIZE_MAX, 1*GiB, 36*GiB) == 1*GiB);    // no more than is streamed
    CHECK(llama_ramtier_reserve(SIZE_MAX, 27*GiB, 0) == 4*GiB);        // unknown limit
    CHECK(llama_ramtier_reserve(3*GiB, 27*GiB, 36*GiB) == 3*GiB);      // explicit
    CHECK(llama_ramtier_reserve(0, 27*GiB, 36*GiB) == 0);              // explicit none

    size_t b = 0;
    CHECK(llama_ramtier_parse_mib("off", b) && b == 0);
    CHECK(llama_ramtier_parse_mib("0", b) && b == 0);
    CHECK(llama_ramtier_parse_mib("auto", b) && b == SIZE_MAX);
    CHECK(llama_ramtier_parse_mib("2048", b) && b == 2*GiB);
    CHECK(!llama_ramtier_parse_mib("", b));
    CHECK(!llama_ramtier_parse_mib("-5", b));
    CHECK(!llama_ramtier_parse_mib("12G", b));
    CHECK(!llama_ramtier_parse_mib("99999999999", b));
    CHECK(!llama_ramtier_parse_mib(nullptr, b));
}

#if defined(__linux__)
// cold reader: a file mapped like a model, read back through the reader with and without a "tier" run
static void test_coldread_dir(const char * dir, bool direct) {
    std::string path = std::string(dir) + "/test-moe-ramtier-XXXXXX";
    std::vector<char> tmpl(path.begin(), path.end());
    tmpl.push_back(0);
    const int fd = mkstemp(tmpl.data());
    if (fd < 0) {
        fprintf(stderr, "skip cold reader checks in %s: cannot create a temp file\n", dir);
        return;
    }
    const size_t size = (size_t(3) << 20) + 12345; // not a page multiple: the last page is partial
    std::vector<unsigned char> ref(size);
    uint32_t x = 2463534242u;
    for (auto & b : ref) {
        x ^= x << 13; x ^= x >> 17; x ^= x << 5;
        b = (unsigned char) x;
    }
    CHECK(write(fd, ref.data(), size) == (ssize_t) size);
    fsync(fd);
    void * map = mmap(nullptr, size, PROT_READ, MAP_SHARED, fd, 0);
    CHECK(map != MAP_FAILED);
    if (map == MAP_FAILED) {
        close(fd);
        unlink(tmpl.data());
        return;
    }
    const char * base = (const char *) map;
    std::string err;
    auto cr = llama_moe_coldread::create({ { map, size } }, 3, direct, err);
    CHECK(cr != nullptr);
    if (cr) {
        // a tier run of pages [64 KiB, 1 MiB)
        cr->set_tier({ { (uintptr_t) base + (64 << 10), (uintptr_t) base + (1 << 20) } });
        const size_t span = (size + 4095) & ~(size_t) 4095; // the mapping covers whole pages
        CHECK(cr->covers(base, size) && cr->covers(base, span) && !cr->covers(base, span + 1) && !cr->covers(base - 1, 1));
        CHECK(cr->in_tier(base + (64 << 10), 100) && !cr->in_tier(base + (64 << 10) - 1, 2) && !cr->in_tier(base, 10));
        struct rng { size_t off, len; };
        const rng cases[] = { { 0, 1 }, { 7, 4096 }, { 4095, 2 }, { 60000, 100000 }, { (64 << 10), 4096 },
                              { 1000000, 200000 }, { size - 5000, 5000 }, { 3, size - 3 } };
        for (const rng & c : cases) {
            std::vector<unsigned char> out(c.len + 1, 0xAB);
            CHECK(cr->read(base + c.off, c.len, out.data()));
            CHECK(memcmp(out.data(), ref.data() + c.off, c.len) == 0);
            CHECK(out[c.len] == 0xAB); // nothing written past the end
        }
        // the same through the pool
        std::vector<std::vector<unsigned char>> outs(8);
        std::vector<llama_moe_cold_job> jobs;
        for (size_t i = 0; i < outs.size(); ++i) {
            const size_t off = i*377777 % (size - 300000), len = 200000 + i*1111;
            outs[i].assign(len, 0);
            jobs.push_back({ base + off, len, outs[i].data() });
        }
        // one job larger than a piece (1 MiB): split over the readers, crossing the tier run
        outs.emplace_back(size - 4099, 0);
        jobs.push_back({ base + 4099, size - 4099, outs.back().data() });
        CHECK(cr->read_many(jobs));
        for (size_t i = 0; i < outs.size(); ++i) {
            CHECK(memcmp(outs[i].data(), ref.data() + ((const char *) jobs[i].host - base), jobs[i].len) == 0);
        }
        CHECK(outs.size() == 9);
        // not covered: refused, nothing copied
        unsigned char one = 0x5A;
        CHECK(!cr->read(&one, 1, &one) && one == 0x5A);
        // aligned reads straight into a page-aligned buffer, the last (partial) page included: zeros past EOF
        const size_t page_tail = size & ~(size_t) 4095;
        void * al = nullptr;
        CHECK(posix_memalign(&al, 4096, 8192) == 0);
        memset(al, 0xCD, 8192);
        CHECK(cr->read_aligned(base + 4096, 8192, al));
        CHECK(memcmp(al, ref.data() + 4096, 8192) == 0);
        memset(al, 0xCD, 8192);
        CHECK(cr->read_aligned(base + page_tail, 4096, al));
        CHECK(memcmp(al, ref.data() + page_tail, size - page_tail) == 0);
        bool zeros = true;
        for (size_t i = size - page_tail; i < 4096; ++i) {
            zeros = zeros && ((unsigned char *) al)[i] == 0;
        }
        CHECK(zeros);
        CHECK(!cr->read_aligned(base + 1, 4096, al));        // unaligned source
        CHECK(!cr->read_aligned(base, 4096, (char *) al + 1)); // unaligned destination
        free(al);
        const auto st = cr->stats();
        CHECK(st.reads > 0 && st.bytes > 0 && st.bytes_file >= st.bytes && st.tier_bytes > 0);
        CHECK(st.fallbacks == 0);
        printf("cold reader in %s: %s, %llu reads, %.1f MiB from the file, %llu buffered\n", dir,
                cr->direct() ? "O_DIRECT" : "buffered", (unsigned long long) st.reads, st.bytes_file/1048576.0,
                (unsigned long long) st.buffered);
    }
    munmap(map, size);
    close(fd);
    unlink(tmpl.data());
}


// the tier's anonymous copy of a run, on a read-only file mapping whose head is unmapped and with a range already replaced
static void test_fill_dir(const char * dir, bool direct) {
    std::string path = std::string(dir) + "/test-moe-ramtier-fill-XXXXXX";
    std::vector<char> tmpl(path.begin(), path.end());
    tmpl.push_back(0);
    int fd = mkstemp(tmpl.data());
    if (fd < 0) {
        fprintf(stderr, "skip fill checks in %s: cannot create a temp file\n", dir);
        return;
    }
    const size_t page = 4096, size = (size_t(2) << 20) + 777;
    std::vector<unsigned char> ref(size);
    for (size_t i = 0; i < size; ++i) {
        ref[i] = (unsigned char) (i*2654435761u >> 13);
    }
    CHECK(write(fd, ref.data(), size) == (ssize_t) size);
    close(fd);
    CHECK(chmod(tmpl.data(), 0444) == 0);
    fd = open(tmpl.data(), O_RDONLY);
    CHECK(fd >= 0);
    char * base = (char *) mmap(nullptr, size, PROT_READ, MAP_SHARED, fd, 0);
    CHECK(base != MAP_FAILED);
    if (fd < 0 || base == MAP_FAILED) {
        unlink(tmpl.data());
        return;
    }
    // the first 64 KiB unmapped (a released fragment), 64 KiB at 256 KiB replaced by anonymous memory
    CHECK(munmap(base, 64 << 10) == 0);
    void * anon = mmap(base + (256 << 10), 64 << 10, PROT_READ | PROT_WRITE, MAP_FIXED | MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    CHECK(anon != MAP_FAILED);
    std::string err;
    auto cr = llama_moe_coldread::create({ { base, size } }, 2, direct, err);
    CHECK(cr != nullptr);
    if (cr) {
        CHECK(cr->covers(base + (1 << 20), 100));
        std::vector<unsigned char> out(300000);
        CHECK(cr->read(base + (512 << 10) + 3, out.size(), out.data()));
        CHECK(memcmp(out.data(), ref.data() + (512 << 10) + 3, out.size()) == 0);
        // the run: pages [1 MiB, 1.5 MiB) and the last, partial page
        const struct { size_t off, len; } runs[] = { { 1 << 20, 512 << 10 }, { size & ~(page - 1), page } };
        for (const auto & r : runs) {
            void * tmp = mmap(nullptr, r.len, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
            CHECK(tmp != MAP_FAILED);
            std::string why;
            const bool ok = cr->read_aligned(base + r.off, r.len, tmp, &why);
            CHECK(ok);
            if (!ok) {
                fprintf(stderr, "  read_aligned: %s\n", why.c_str());
                munmap(tmp, r.len);
                continue;
            }
            CHECK(mremap(tmp, r.len, r.len, MREMAP_MAYMOVE | MREMAP_FIXED, base + r.off) != MAP_FAILED);
            const size_t n = std::min(r.len, size - r.off);
            CHECK(memcmp(base + r.off, ref.data() + r.off, n) == 0);
            bool zeros = true;
            for (size_t i = n; i < r.len; ++i) {
                zeros = zeros && base[r.off + i] == 0;
            }
            CHECK(zeros);
            base[r.off] ^= 1; // the run is writable anonymous memory now, the file is untouched
            base[r.off] ^= 1;
        }
        // reads after the swap still give the file's bytes, from both sides of the swapped run
        out.assign(600000, 0);
        CHECK(cr->read(base + (1 << 20) - 1000, out.size(), out.data()));
        CHECK(memcmp(out.data(), ref.data() + (1 << 20) - 1000, out.size()) == 0);
        // misuse is refused with a reason
        std::string why;
        void * al = nullptr;
        CHECK(posix_memalign(&al, page, page) == 0);
        CHECK(!cr->read_aligned(base + 100, page, al, &why) && why.find("unaligned") != std::string::npos);
        CHECK(!cr->read_aligned(base + (8 << 20), page, al, &why) && why.find("not inside") != std::string::npos);
        free(al);
    }
    // the file stayed as written
    std::vector<unsigned char> back(size);
    CHECK(pread(fd, back.data(), size, 0) == (ssize_t) size && back == ref);
    munmap(base + (64 << 10), size - (64 << 10));
    close(fd);
    chmod(tmpl.data(), 0644);
    unlink(tmpl.data());
}

static void test_coldread() {
    const char * dir = getenv("TMPDIR");
    test_coldread_dir(".", true);                   // usually a disk filesystem: O_DIRECT
    test_coldread_dir(dir && *dir ? dir : "/tmp", true);
    test_coldread_dir(".", false);                  // buffered reads + POSIX_FADV_DONTNEED
    test_fill_dir(".", false);
    test_fill_dir(".", true);
    test_fill_dir(dir && *dir ? dir : "/tmp", true);
}
#else
static void test_coldread() {}
#endif

int main() {
    test_strp();
    test_rank();
    test_select();
    test_merge();
    test_budget();
    test_coldread();
    if (n_fail) {
        fprintf(stderr, "test-moe-ramtier: %d check(s) failed\n", n_fail);
        return 1;
    }
    printf("test-moe-ramtier: all checks passed\n");
    return 0;
}
