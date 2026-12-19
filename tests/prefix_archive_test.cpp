#include "../src/prefix_archive.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#ifndef _WIN32
#include <sys/stat.h>
#endif

namespace fs = std::filesystem;
using Archive = tintero::PrefixArchive;
using Bytes = Archive::Bytes;
#define CHECK(x) do { if (!(x)) throw std::runtime_error(std::string(#x) + " (line " + std::to_string(__LINE__) + ")"); } while (false)

namespace {
void set_env(const char* name, const std::string& value) {
#ifdef _WIN32
    _putenv_s(name, value.c_str());
#else
    if (value.empty()) unsetenv(name);
    else setenv(name, value.c_str(), 1);
#endif
}

// A fake engine: three pieces (two that grow by row, one by whole groups of four rows) and a
// small state. What it holds depends on `lineage`: the same tokens read again give other bytes.
constexpr size_t state_bytes = 48;
std::vector<size_t> pieces(size_t n) { return {n * 6, n * 2, n / 4 * 3}; }
uint8_t row_byte(int lineage, size_t piece, size_t at) { return uint8_t(lineage * 31 + piece * 17 + at * 7 + at / 251); }
Bytes state_at(int lineage, size_t n) { return Bytes(state_bytes, uint8_t(n * 13 + lineage)); }
struct Engine {
    int lineage = 1;
    size_t captured = 0, largest = 0;
    Archive::Capture capture() {
        return [this](size_t from, size_t to, bool state) {
            Archive::Rows r;
            if (state) r.state = state_at(lineage, to);
            const auto a = pieces(from), b = pieces(to);
            for (size_t i = 0; i < a.size(); ++i)
                for (size_t at = a[i]; at < b[i]; ++at) r.rows.push_back(row_byte(lineage, i, at));
            captured += r.rows.size();
            largest = std::max(largest, to - from);
            return r;
        };
    }
};
// What the engine would import: the state at `n`, then every piece's rows [0, n).
Bytes expected(int lineage, size_t n) {
    Bytes data = state_at(lineage, n);
    const auto p = pieces(n);
    for (size_t i = 0; i < p.size(); ++i)
        for (size_t at = 0; at < p[i]; ++at) data.push_back(row_byte(lineage, i, at));
    return data;
}
std::vector<int> tokens(size_t n, int start = 1) {
    std::vector<int> t(n);
    std::iota(t.begin(), t.end(), start);
    return t;
}
std::vector<int> join(std::vector<int> a, const std::vector<int>& b) {
    a.insert(a.end(), b.begin(), b.end());
    return a;
}
} // namespace

int main() {
    try {
        const fs::path dir = fs::temp_directory_path() /
            ("tintero-archive-test-" + std::to_string(std::random_device{}()));
        fs::create_directory(dir);
#ifndef _WIN32
        fs::permissions(dir, fs::perms::owner_all, fs::perm_options::replace);
#endif
        struct Cleanup {
            fs::path dir;
            ~Cleanup() { std::error_code ec; fs::remove_all(dir, ec); }
        } cleanup{dir};
        const auto model = dir.parent_path() / (dir.filename().string() + "-model");
        std::ofstream(model) << "fixture";
        struct Gone { fs::path p; ~Gone() { std::error_code ec; fs::remove(p, ec); } } gone{model};
        const std::vector<std::string> shards{model.string()};
        std::vector<Archive*> live;
        auto open = [&](Archive& a, const std::string& layout = "test", size_t context = 4096) {
            a.open(shards, layout, context, state_bytes, true);
            if (a) live = {&a};
        };
        auto files = [&] {
            for (Archive* a : live) a->reading({}, 0);              // (any call waits for the writer)
            std::vector<fs::path> found;
            for (auto& f : fs::directory_iterator(dir))
                if (f.path().extension() == ".bin") found.push_back(f.path());
            return found;
        };

        set_env("TINTERO_PREFIX_PERSIST_DIR", "");
        Archive off;
        open(off);
        CHECK(!off);
        set_env("TINTERO_PREFIX_PERSIST_DIR", dir.string());
        set_env("TINTERO_PREFIX_PERSIST_MIB", "-1");
        open(off);
        CHECK(!off);
        set_env("TINTERO_PREFIX_PERSIST_MIB", "1");
        set_env("TINTERO_PREFIX_PERSIST_STEP", "8");
        off.open(shards, "test", 4096, state_bytes, false);
        CHECK(!off);
        std::puts("PASS opt-in, invalid budget and unsupported configurations");

        Engine engine;
        const auto first = tokens(40);
        {
            Archive a;
            open(a);
            CHECK(a);
            Archive busy;
            open(busy);
            CHECK(!busy);
            a.save(first, 7, pieces, engine.capture());              // shorter than a step: nothing
            CHECK(files().empty());
            a.reading(first, 0);
            a.save(first, 32, pieces, engine.capture());
            CHECK(engine.largest == 8);                                // in segments of a step
            auto hit = a.load(join(first, {99}), 0, pieces);
            CHECK(hit.length == 32 && hit.data == expected(1, 32));
            CHECK(!a.load(tokens(32), 0, pieces).length);             // never the whole prompt
            CHECK(!a.load(join(first, {99}), 32, pieces).length);     // nothing past what the engine has
            CHECK(!a.load(tokens(40, 2), 0, pieces).length);
            // The next turn appends only its new rows.
            const auto second = join(first, tokens(20, 500));
            engine.captured = 0;
            a.reading(second, 32);
            a.save(second, 56, pieces, engine.capture());
            CHECK(engine.captured == 24 * 8 + (56 / 4 - 32 / 4) * 3);
            CHECK(files().size() == 1);
            hit = a.load(join(second, {7}), 0, pieces);
            CHECK(hit.length == 56 && hit.data == expected(1, 56));
            hit = a.load(join(first, tokens(9, 700)), 0, pieces);      // a turn that went another way
            CHECK(hit.length == 32 && hit.data == expected(1, 32));
            // Less than a step more: not worth a state.
            engine.captured = 0;
            a.save(join(second, tokens(5, 900)), 61, pieces, engine.capture());
            CHECK(!engine.captured);
        }
        std::puts("PASS a file per conversation, segments of a step, appends, the longest start and exclusive access");

        {
            Archive a;
            open(a);
            const auto second = join(first, tokens(20, 500));
            // A new engine has not read this file: no appends until it loads it.
            engine.captured = 0;
            a.save(join(second, tokens(20, 800)), 72, pieces, engine.capture());
            CHECK(files().size() == 1);                                // a new file replaced the older one
            CHECK(engine.captured == 72 * 8 + 72 / 4 * 3);
            auto hit = a.load(join(second, tokens(20, 800)), 0, pieces);
            CHECK(hit.length == 72 && hit.data == expected(1, 72));
            // The engine read the same tokens again (other bytes): a new file, never mixed.
            engine.lineage = 2;
            const auto third = join(join(second, tokens(20, 800)), tokens(30, 1200));
            a.reading(third, 10);
            a.save(third, 96, pieces, engine.capture());
            CHECK(files().size() == 1);
            hit = a.load(join(third, {1}), 0, pieces);
            CHECK(hit.length == 96 && hit.data == expected(2, 96));
            // A changed message: the file keeps what is before it and goes on from there.
            auto edited = third;
            edited[50] = -5;
            a.reading(edited, 50);
            engine.captured = 0;
            a.save(edited, 80, pieces, engine.capture());
            CHECK(engine.captured == (80 - 48) * 8 + (80 / 4 - 48 / 4) * 3);
            CHECK(files().size() == 1);
            hit = a.load(join(edited, {1}), 0, pieces);
            CHECK(hit.length == 80 && hit.data == expected(2, 80));
            CHECK(!a.load(third, 0, pieces).length);                  // (the old state at 96 is gone)
        }
        std::puts("PASS a new engine, a prompt read again and a changed message");

        // Leftovers of a killed engine: a half-written new file and a torn last segment.
        const auto probe = tokens(48, 3000);
        auto fresh_file = [&] {
            live.clear();
            for (const auto& f : files()) fs::remove(f);
            Archive a;
            open(a);
            a.save(probe, 40, pieces, engine.capture());
            CHECK(files().size() == 1);
            return files().front();
        };
        auto file = fresh_file();
        const auto size = fs::file_size(file);
        std::ofstream(dir / "tintero-archive-v1-0123456789abcdef.bin.pending") << "unfinished";
        { std::ofstream(file, std::ios::app | std::ios::binary) << "torn segment"; }
        {
            Archive a;
            open(a);
            CHECK(!fs::exists(dir / "tintero-archive-v1-0123456789abcdef.bin.pending"));
            CHECK(fs::file_size(file) == size);
            auto hit = a.load(probe, 0, pieces);
            CHECK(hit.length == 40 && hit.data == expected(2, 40));
        }
        // A changed byte in the rows: the conversation is read again and the bad part goes.
        {
            std::fstream f(file, std::ios::in | std::ios::out | std::ios::binary);
            f.seekp(-1, std::ios::end);
            f.put('X');
        }
        {
            Archive a;
            open(a);
            CHECK(!a.load(probe, 0, pieces).length);
            CHECK(fs::file_size(file) < size);
            CHECK(!a.load(probe, 0, pieces).length);
        }
        std::puts("PASS unfinished files, torn and corrupt segments");

        // Another layout, context, setting or model: nothing matches.
        file = fresh_file();
        live.clear();
        {
            Archive a;
            open(a, "other");
            CHECK(a && !a.load(probe, 0, pieces).length);
        }
        {
            Archive a;
            open(a, "test", 4095);
            CHECK(!a.load(probe, 0, pieces).length);
        }
        set_env("TINTERO_QWEN4_FIXTURE", "1");
        {
            Archive a;
            open(a);
            CHECK(!a.load(probe, 0, pieces).length);
        }
        set_env("TINTERO_QWEN4_FIXTURE", "");
        {
            Archive a;
            open(a);
            CHECK(a.load(probe, 0, pieces).length == 40);
        }
        std::ofstream(model, std::ios::app) << "changed";
        {
            Archive a;
            open(a);
            CHECK(!a.load(probe, 0, pieces).length);
        }
        live.clear();
        std::puts("PASS layout, context, settings and model identity");

        // The budget: the least recently used conversations go.
        for (const auto& f : files()) fs::remove(f);
        set_env("TINTERO_PREFIX_PERSIST_STEP", "64");
        {
            Archive a;
            open(a);
            engine.lineage = 1;
            for (int c = 0; c < 70; ++c) {
                const auto t = tokens(80, 10000 * (c + 1));
                a.reading(t, 0);
                a.save(t, 64, pieces, engine.capture());
            }
            CHECK(files().size() == 64);
            CHECK(a.load(join(tokens(64, 700000), {1}), 0, pieces).length == 64);
            CHECK(!a.load(join(tokens(64, 10000), {1}), 0, pieces).length);
        }
        live.clear();
        set_env("TINTERO_PREFIX_PERSIST_STEP", "1024");
        {
            Archive a;
            open(a, "test", 65536);
            for (int c = 1; c <= 3; ++c) {
                const auto big = tokens(50001, 100000 * c);
                a.reading(big, 0);
                a.save(big, 50000, pieces, engine.capture());
            }
            uint64_t total = 0;
            for (const auto& f : files()) total += fs::file_size(f);
            CHECK(total <= (1u << 20));
            CHECK(a.load(tokens(50001, 300000), 0, pieces).length == 50000);
            CHECK(!a.load(tokens(50001, 100000), 0, pieces).length);
        }
        live.clear();
        // Files unused for a week go.
        for (const auto& f : files())
            fs::last_write_time(f, fs::file_time_type::clock::now() - std::chrono::hours(24 * 8));
        {
            Archive a;
            open(a);
            CHECK(files().empty());
        }
        std::puts("PASS budget, file count and expiry");
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL %s\n", e.what());
        return 1;
    }
}
