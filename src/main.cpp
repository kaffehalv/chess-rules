// chess-rules: generates the bucket-balanced legal / illegal move dataset.
//
//   chess-rules --out train.bin --samples-per-kind 1000000 --split train --variant mixed --threads 8 --seed 1
//
// Writes <out> (80-byte records, see cr::Example) and <out>.json (layout, counts per bucket).

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <charconv>
#include <numeric>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "chess-rules/generator.hpp"
#include "chess-rules/rules.hpp"
#include "chess-rules/weights.hpp"

[[noreturn]] void exit_with_message(const char* msg = nullptr) {
    if (msg) {
        std::cerr << "error: " << msg << "\n\n";
    }
    std::cerr
        << "usage: chess-rules --split [train|eval|test] --samples-per-kind N [options]\n"
           "  --out                          filename (default <split>.bin)\n"
           "  --dir                          directory (not used if --out is set)\n"
           "  --variant standard|960|mixed   start positions (default mixed)\n"
           "  --threads T                    independent shards (default: hardware threads)\n"
           "  --seed S                       (default [train, eval, test] = [1, 2, 3])\n"
           "  --min-play-share X             minimum share of iterations on plain random play (default 0.25)\n"
           "  --kind-weight NAME=W[,NAME=W]  size of legal kinds relative to samples-per-kind (default 1, 0 = none)\n"
           "  --reason-weight NAME=W[,..]    size of illegal reasons relative to each other (default 1)\n"
           "  --weights FILE                 weights from a file, one `kind|reason NAME WEIGHT` per line\n"
           "  --no-shuffle                   keep generation order\n"
           "  --verbose\n";
    std::exit(msg ? EXIT_FAILURE : EXIT_SUCCESS);
}

struct Args {
    std::filesystem::path out_path;
    std::uint64_t per_kind = 0;
    std::uint64_t seed     = 1;
    int split              = -1;
    cr::Variant variant    = cr::Variant::MIXED;
    int threads            = static_cast<int>(std::max(1u, std::thread::hardware_concurrency()));
    bool shuffle           = true;
    bool verbose           = false;
    double play_share      = 0.25;
    cr::Weights weights;
};

Args parse_args(int argc, char** argv) {
    Args args;

    std::filesystem::path dir;
    bool user_seed = false;

    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];

        auto next = [&]() -> std::string {
            if (i + 1 >= argc) {
                exit_with_message("missing value");
            }
            return argv[++i];
        };

        // Reads a value and checks that it is a full number (nothing left over), so that e.g. "1.5" is not
        // silently truncated to "1" for an integer option.
        auto parse_u64 = [&](const char* what) -> std::uint64_t {
            const std::string value = next();
            std::uint64_t v = 0;
            const char* first = value.c_str();
            const char* last  = first + value.size();
            const auto res    = std::from_chars(first, last, v);
            if (res.ec != std::errc() || res.ptr != last) {
                exit_with_message((std::string("invalid number for ") + what + ": " + value).c_str());
            }
            return v;
        };
        auto parse_i32 = [&](const char* what) -> int {
            const std::string value = next();
            int v = 0;
            const char* first = value.c_str();
            const char* last  = first + value.size();
            const auto res    = std::from_chars(first, last, v);
            if (res.ec != std::errc() || res.ptr != last) {
                exit_with_message((std::string("invalid number for ") + what + ": " + value).c_str());
            }
            return v;
        };
        auto parse_number = [&](const char* what) -> double {
            const std::string value = next();
            std::size_t end         = 0;
            try {
                const double v = std::stod(value, &end);
                if (end != value.size()) {
                    throw std::invalid_argument("trailing junk");
                }
                return v;
            } catch (const std::exception&) {
                exit_with_message((std::string("invalid number for ") + what + ": " + value).c_str());
            }
        };

        if (a == "--out") {
            args.out_path = next();
        } else if (a == "--dir") {
            dir = next();
        } else if (a == "--samples-per-kind") {
            args.per_kind = parse_u64("--samples-per-kind");
        } else if (a == "--seed") {
            args.seed = parse_u64("--seed");
            user_seed = true;
        } else if (a == "--threads") {
            args.threads = std::max(1, parse_i32("--threads"));
        } else if (a == "--split") {
            const std::string v = next();
            args.split          = v == "train" ? 0 : (v == "eval" ? 1 : (v == "test" ? 2 : -1));
            if (args.split < 0) {
                exit_with_message("split must be train, eval or test");
            }
        } else if (a == "--variant") {
            const std::string v = next();
            args.variant =
                v == "standard" ? cr::Variant::STANDARD : (v == "960" ? cr::Variant::CHESS960 : cr::Variant::MIXED);
            if (v != "standard" && v != "960" && v != "mixed") {
                exit_with_message("variant must be standard, 960 or mixed");
            }
        } else if (a == "--min-play-share") {
            args.play_share = parse_number("--min-play-share");
        } else if (a == "--kind-weight" || a == "--reason-weight" || a == "--weights") {
            const std::string value = next();
            try {
                if (a == "--weights") {
                    args.weights.load(value);
                } else {
                    args.weights.set_list(a == "--kind-weight" ? "kind" : "reason", value);
                }
            } catch (const std::invalid_argument& e) {
                exit_with_message(e.what());
            }
        } else if (a == "--no-shuffle") {
            args.shuffle = false;
        } else if (a == "--verbose") {
            args.verbose = true;
        } else if (a == "--help" || a == "-h") {
            exit_with_message();
        } else {
            exit_with_message(("unknown option " + a).c_str());
        }
    }

    if (args.split < 0 || args.per_kind == 0) {
        exit_with_message("--split and --samples-per-kind are required");
    }

    try {
        args.weights.validate();
    } catch (const std::invalid_argument& e) {
        exit_with_message(e.what());
    }

    if (!user_seed) {
        args.seed = args.split + 1;
    }

    if (args.out_path.empty()) {
        if (!dir.empty()) {
            std::filesystem::create_directories(dir);
        }
        args.out_path = dir / std::filesystem::path(args.split == 0 ? "train" : (args.split == 1 ? "eval" : "test"))
                                  .replace_extension("bin");
    }

    // every shard needs a share of the largest legal kind
    const cr::KindQuota quota   = args.weights.quota(args.per_kind);
    const std::uint64_t largest = *std::max_element(quota.begin(), quota.end());
    if (largest == 0) {
        exit_with_message("the weights leave no examples");
    }
    args.threads = static_cast<int>(std::min<std::uint64_t>(args.threads, largest));

    return args;
}

std::pair<std::vector<cr::Example>, cr::Stats> run(const Args& args) {
    const auto starts = cr::split_chess960_starts(0)[args.split];
    const auto quota  = args.weights.quota(args.per_kind);  // examples per legal kind, shared out over the shards

    std::vector<std::vector<cr::Example>> parts(args.threads);
    std::vector<cr::Stats> stats(args.threads);
    std::vector<std::thread> pool;
    for (int t = 0; t < args.threads; ++t) {
        pool.emplace_back([&, t] {
            cr::Config cfg;
            cfg.kind_target =
                args.per_kind / args.threads + (static_cast<std::uint64_t>(t) < args.per_kind % args.threads ? 1 : 0);
            for (int k = 0; k < cr::NUM_KINDS; ++k) {
                const auto threads = static_cast<std::uint64_t>(args.threads);
                cfg.kind_quota[k]  = quota[k] / threads + (static_cast<std::uint64_t>(t) < quota[k] % threads ? 1 : 0);
            }
            cfg.weights = args.weights;
            cfg.seed    = args.seed * 0x9E3779B97F4A7C15ull + static_cast<std::uint64_t>(t) * 0xD1B54A32D192ED03ull + 1;
            cfg.split   = args.split;
            cfg.variant = args.variant;
            cfg.starts  = starts;
            cfg.min_play_share = args.play_share;
            cfg.verbose        = args.verbose && t == 0;
            cr::Shard shard(cfg);
            shard.run(parts[t]);
            stats[t] = shard.stats();
        });
    }

    for (auto& th : pool) {
        th.join();
    }

    std::vector<cr::Example> all;
    all.reserve(std::accumulate(quota.begin(), quota.end(), std::uint64_t{0}));
    cr::Stats total;
    for (int t = 0; t < args.threads; ++t) {
        all.insert(all.end(), parts[t].begin(), parts[t].end());
        total.merge(stats[t]);
        std::vector<cr::Example>().swap(parts[t]);
    }

    if (args.shuffle) {
        cr::Rng rng(args.seed ^ 0xABCDEF);
        for (std::size_t i = all.size() - 1; i > 0; --i) {
            std::swap(all[i], all[rng.below(static_cast<std::uint32_t>(i + 1))]);
        }
    }

    return {all, total};
}

void write_bin(const std::filesystem::path& path, const std::vector<cr::Example>& examples) {
    std::ofstream f(path, std::ios::binary);
    if (!f) {
        exit_with_message("cannot open output file");
    }
    f.write(reinterpret_cast<const char*>(examples.data()),
            static_cast<std::streamsize>(examples.size() * sizeof(cr::Example)));
    f.flush();
    if (!f) {
        exit_with_message("cannot write output file");
    }
}

void write_json(const std::filesystem::path& path, const Args& args, const cr::Stats stats,
                const std::size_t num_examples, const double secs) {
    std::ofstream j(path);
    if (!j) {
        exit_with_message("cannot open output file");
    }
    j << "{\n  \"record_bytes\": 80,\n  \"examples\": " << num_examples << ",\n  \"seed\": " << args.seed
      << ",\n  \"split\": \""
      << (args.split == 0   ? "train"
          : args.split == 1 ? "eval"
                            : "test")
      << "\",\n  \"variant\": \""
      << (args.variant == cr::Variant::STANDARD   ? "standard"
          : args.variant == cr::Variant::CHESS960 ? "960"
                                                  : "mixed")
      << "\",\n  \"threads\": " << args.threads << ",\n  \"seconds\": " << secs << ",\n";
    j << "  \"layout\": {\n"
         "    \"bitboards\": \"uint64[9]: white, black, pawns, knights, bishops, rooks, queens, kings, castling rooks; "
         "bit i = square i, a1 = 0, h1 = 7, a8 = 56\",\n"
         "    \"legal_move, illegal_move\": \"uint16: to | from << 6 | promo << 12 (0 none, 1 N, 2 B, 3 R, 4 Q); "
         "castling is king "
         "takes own rook; resign is 65 (b1 b1)\",\n"
         "    \"ep_file\": \"uint8: file of the last double pawn push, 255 = none\",\n"
         "    \"white_to_move\": \"uint8\",\n"
         "    \"legal_kind, illegal_reason\": \"uint8 bucket ids, names below\"\n  },\n";
    j << "  \"kind_weights\": {";
    for (int k = 0; k < cr::NUM_KINDS; ++k) {
        j << (k ? ", " : "") << "\"" << cr::kind_name(k) << "\": " << args.weights.kinds[k];
    }
    j << "},\n  \"reason_weights\": {";
    for (int r = 0; r < cr::NUM_REASONS; ++r) {
        j << (r ? ", " : "") << "\"" << cr::reason_name(r) << "\": " << args.weights.reasons[r];
    }
    j << "},\n  \"kinds_asked\": {";
    for (int k = 0; k < cr::NUM_KINDS; ++k) {
        j << (k ? ", " : "") << "\"" << cr::kind_name(k) << "\": " << stats.kind_target[k];
    }
    j << "},\n  \"reasons_asked\": {";
    for (int r = 0; r < cr::NUM_REASONS; ++r) {
        j << (r ? ", " : "") << "\"" << cr::reason_name(r) << "\": " << std::llround(stats.reason_target[r]);
    }
    j << "},\n  \"kinds\": {";
    for (int k = 0; k < cr::NUM_KINDS; ++k) {
        j << (k ? ", " : "") << "\"" << cr::kind_name(k) << "\": " << stats.kind[k];
    }
    j << "},\n  \"reasons\": {";
    for (int r = 0; r < cr::NUM_REASONS; ++r) {
        j << (r ? ", " : "") << "\"" << cr::reason_name(r) << "\": " << stats.reason[r];
    }
    j << "},\n  \"kind_names\": [";
    for (int k = 0; k < cr::NUM_KINDS; ++k) {
        j << (k ? ", " : "") << "\"" << cr::kind_name(k) << "\"";
    }
    j << "],\n  \"reason_names\": [";
    for (int r = 0; r < cr::NUM_REASONS; ++r) {
        j << (r ? ", " : "") << "\"" << cr::reason_name(r) << "\"";
    }
    j << "],\n  \"examples_by_source\": {";
    for (int s = 0; s < cr::Shard::NUM_SOURCES; ++s) {
        j << (s ? ", " : "") << "\"" << cr::Shard::source_name(s) << "\": " << stats.source_examples[s];
    }
    j << "}\n}\n";
    j.flush();
    if (!j) {
        exit_with_message("cannot write output file");
    }
}

// What the weights asked for against what the sources could supply. The legal kinds always get exactly their
// number. An illegal reason that is too rare for its share gets less (more than 10% less is reported), and the
// other reasons make up the difference.
void report_supply(const cr::Stats& stats) {
    bool short_of_any = false;
    for (int r = 0; r < cr::NUM_REASONS; ++r) {
        const double asked = stats.reason_target[r], got = static_cast<double>(stats.reason[r]);
        if (got < 0.9 * asked) {
            short_of_any = true;
            std::cerr << "warning: reason " << cr::reason_name(r) << ": asked for about " << std::llround(asked)
                      << ", the sources supplied " << stats.reason[r] << " (" << std::llround(100 * got / asked)
                      << "%)\n";
        }
    }
    if (short_of_any) {
        std::cerr << "         the other reasons got the difference\n";
    }
}

int main(int argc, char** argv) {
    Args args;
    try {
        args = parse_args(argc, argv);
    } catch (const std::exception& e) {
        exit_with_message(e.what());
    }

    const auto t0                = std::chrono::steady_clock::now();
    const auto [examples, stats] = run(args);
    write_bin(args.out_path, examples);
    const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

    std::filesystem::path json_path = args.out_path;
    json_path.replace_extension("json");
    write_json(json_path, args, stats, examples.size(), secs);

    std::cerr << "wrote " << examples.size() << " examples to " << args.out_path << " in " << secs << " s ("
              << static_cast<std::uint64_t>(examples.size() / secs) << " examples/s)\n";
    report_supply(stats);

    return EXIT_SUCCESS;
}
