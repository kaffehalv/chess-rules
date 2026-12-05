#include <array>
#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <cstring>
#include <set>
#include <tuple>
#include <utility>
#include <vector>

#include "chess-rules/generator.hpp"

namespace {

using BoardKey = std::tuple<std::array<std::uint64_t, 9>, int, int>;

cr::Config small_config(const std::uint64_t kind_target, const std::uint64_t seed, const int split = 0) {
    cr::Config config;
    config.kind_target       = kind_target;
    config.seed              = seed;
    config.split             = split;
    config.calibration_iters = 3000;
    return config;
}

BoardKey board_key(const cr::Example& example) {
    std::array<std::uint64_t, 9> bitboards{};
    for (int i = 0; i < 9; ++i) {
        bitboards[i] = example.bitboards[i];
    }
    return {bitboards, example.white_to_move, example.ep_file};
}

// The same position with the colours swapped and the board mirrored vertically: the network sees the same tensors.
cr::Example mirrored(const cr::Example& example) {
    cr::Example m = example;
    for (int i = 0; i < 9; ++i) {
        m.bitboards[i] = __builtin_bswap64(example.bitboards[i]);
    }
    std::swap(m.bitboards[0], m.bitboards[1]);
    m.white_to_move = example.white_to_move ? 0 : 1;
    return m;
}

std::vector<cr::Example> generate(const cr::Config& config) {
    cr::Shard shard(config);
    std::vector<cr::Example> examples;
    shard.run(examples);
    return examples;
}

}  // namespace

TEST_CASE("every legal kind gets exactly the requested number of examples", "[generator]") {
    constexpr std::uint64_t N = 400;
    cr::Shard shard(small_config(N, 9));
    std::vector<cr::Example> examples;
    shard.run(examples);

    REQUIRE(examples.size() == N * cr::NUM_KINDS);

    std::array<std::uint64_t, cr::NUM_KINDS> kinds{};
    for (const cr::Example& example : examples) {
        ++kinds[example.legal_kind];
    }
    for (int kind = 0; kind < cr::NUM_KINDS; ++kind) {
        INFO(cr::kind_name(kind));
        REQUIRE(kinds[kind] == N);
        REQUIRE(shard.stats().kind[kind] == N);
    }
}

TEST_CASE("the illegal reasons are balanced too", "[generator]") {
    constexpr std::uint64_t N = 400;
    cr::Shard shard(small_config(N, 9));
    std::vector<cr::Example> examples;
    shard.run(examples);

    const double target = static_cast<double>(N) * cr::NUM_KINDS / cr::NUM_REASONS;
    for (int reason = 0; reason < cr::NUM_REASONS; ++reason) {
        INFO(cr::reason_name(reason));
        REQUIRE(shard.stats().reason[reason] >= target * 0.9);
        REQUIRE(shard.stats().reason[reason] <= target * 1.1);
    }
}

TEST_CASE("the quota matrix has the requested row sums and no cell for an impossible pairing", "[generator]") {
    cr::Shard shard(small_config(1000, 3));

    for (int kind = 0; kind < cr::NUM_KINDS; ++kind) {
        std::uint64_t row = 0;
        for (int reason = 0; reason < cr::NUM_REASONS; ++reason) {
            row += shard.quota_[kind][reason];
        }
        INFO(cr::kind_name(kind));
        REQUIRE(row == 1000);
    }

    // a position without legal moves cannot also contain a legal castling move or a legal en passant capture
    REQUIRE(shard.quota_[cr::RESIGN][cr::KS_EP] == 0);
    REQUIRE(shard.quota_[cr::CASTLING_KINGSIDE][cr::KS_EP] == 0);
}

TEST_CASE("every record is internally consistent", "[generator]") {
    const std::vector<cr::Example> examples = generate(small_config(300, 21));

    for (const cr::Example& example : examples) {
        REQUIRE(example.legal_move != example.illegal_move);
        REQUIRE((example.legal_move == cr::Code::resign().raw()) == (example.legal_kind == cr::RESIGN));
        REQUIRE(example.illegal_move != cr::Code::resign().raw());
        REQUIRE(example.legal_kind < cr::NUM_KINDS);
        REQUIRE(example.illegal_reason < cr::NUM_REASONS);
        REQUIRE(example.white_to_move <= 1);
        REQUIRE((example.ep_file < 8 || example.ep_file == 255));
        REQUIRE(cr::Code::from_raw(example.legal_move).has_value());
        REQUIRE(cr::Code::from_raw(example.illegal_move).has_value());

        const std::uint64_t white = example.bitboards[0];
        const std::uint64_t black = example.bitboards[1];
        const std::uint64_t kings = example.bitboards[7];
        REQUIRE((white & black) == 0);
        REQUIRE(__builtin_popcountll(kings & white) == 1);
        REQUIRE(__builtin_popcountll(kings & black) == 1);
        REQUIRE((example.bitboards[8] & ~example.bitboards[5]) == 0);  // castling rooks are rooks
    }
}

TEST_CASE("the same seed gives byte-identical output", "[generator]") {
    const std::vector<cr::Example> first  = generate(small_config(150, 77));
    const std::vector<cr::Example> second = generate(small_config(150, 77));
    const std::vector<cr::Example> other  = generate(small_config(150, 78));

    REQUIRE(first.size() == second.size());
    REQUIRE(std::memcmp(first.data(), second.data(), first.size() * sizeof(cr::Example)) == 0);
    REQUIRE(std::memcmp(first.data(), other.data(), first.size() * sizeof(cr::Example)) != 0);
}

TEST_CASE("the splits never share a position, not even mirrored", "[generator]") {
    const std::vector<cr::Example> train = generate(small_config(150, 5, 0));
    const std::vector<cr::Example> eval  = generate(small_config(150, 6, 1));
    const std::vector<cr::Example> test  = generate(small_config(150, 7, 2));

    std::set<BoardKey> train_boards;
    for (const cr::Example& example : train) {
        train_boards.insert(board_key(example));
        train_boards.insert(board_key(mirrored(example)));
    }

    int shared = 0;
    for (const std::vector<cr::Example>* other : {&eval, &test}) {
        for (const cr::Example& example : *other) {
            shared += static_cast<int>(train_boards.count(board_key(example)));
        }
    }
    REQUIRE(shared == 0);
}

TEST_CASE("a position and its colour-mirrored twin share their key", "[generator]") {
    cr::Shard shard(small_config(50, 3));
    int checked = 0;
    for (int i = 0; i < 2000; ++i) {
        if (!shard.build(cr::Shard::SPARSE)) {
            continue;
        }
        const cr::Example example = cr::Shard::make_example(shard.scratch_, -1, cr::Code(), cr::Code(), 0, 0);
        REQUIRE(cr::position_key(example) == cr::position_key(mirrored(example)));
        ++checked;
    }
    REQUIRE(checked > 100);

    // the key covers the side to move, the castling rooks and the en passant file (an asymmetric position: in a
    // symmetric one, changing only the side to move gives the mirrored twin, which rightly has the same key)
    const chess::Board board("r3k2r/pppp1ppp/8/4p3/4P3/2N5/PPPP1PPP/R3K2R w KQkq - 0 1", true);
    const cr::Example base   = cr::Shard::make_example(board, -1, cr::Code(), cr::Code(), 0, 0);
    cr::Example other_side   = base;
    other_side.white_to_move = 0;
    cr::Example no_castling  = base;
    no_castling.bitboards[8] = 0;
    cr::Example en_passant   = base;
    en_passant.ep_file       = 4;
    for (const cr::Example& other : {other_side, no_castling, en_passant}) {
        REQUIRE(cr::position_key(base) != cr::position_key(other));
    }
}

TEST_CASE("the split of a position depends only on its hash", "[generator]") {
    int counts[3] = {0, 0, 0};
    for (std::uint64_t hash = 0; hash < 100000; ++hash) {
        const int split = cr::split_of(hash * 0x9E3779B97F4A7C15ull);
        REQUIRE(split >= 0);
        REQUIRE(split <= 2);
        ++counts[split];
    }

    REQUIRE(counts[0] > 78000);
    REQUIRE(counts[0] < 82000);
    REQUIRE(counts[1] > 8000);
    REQUIRE(counts[2] > 8000);
}

TEST_CASE("a position without any pseudo-legal move still yields a resign example", "[generator]") {
    // stalemate in which every white piece is blocked
    const std::string fen = "7k/8/8/8/1r6/rPq5/BRP5/KB6 w - - 0 1";
    chess::Board board(fen, true);

    cr::Config config = small_config(
        50, 1, cr::split_of(cr::position_key(cr::Shard::make_example(board, -1, cr::Code(), cr::Code(), 0, 0))));
    cr::Shard shard(config);
    shard.an_.analyze_legal(board);
    std::vector<cr::Example> examples;

    bool emitted = false;
    for (int attempt = 0; attempt < 100 && !emitted; ++attempt) {
        emitted = shard.consider(board, -1, examples);
    }

    REQUIRE(emitted);
    REQUIRE(examples.size() == 1);
    REQUIRE(examples[0].legal_kind == cr::RESIGN);
    REQUIRE(examples[0].legal() == cr::Code::resign());
}

namespace {

std::array<std::uint64_t, cr::NUM_KINDS> kind_counts(const std::vector<cr::Example>& examples) {
    std::array<std::uint64_t, cr::NUM_KINDS> counts{};
    for (const cr::Example& example : examples) {
        ++counts[example.legal_kind];
    }
    return counts;
}

std::array<std::uint64_t, cr::NUM_REASONS> reason_counts(const std::vector<cr::Example>& examples) {
    std::array<std::uint64_t, cr::NUM_REASONS> counts{};
    for (const cr::Example& example : examples) {
        ++counts[example.illegal_reason];
    }
    return counts;
}

}  // namespace

TEST_CASE("the weights of the legal kinds scale their number of examples", "[generator][weights]") {
    cr::Config config = small_config(200, 31);
    config.weights.set("kind", "castle_queen", 2);
    config.weights.set("kind", "resign", 0.5);
    config.weights.set("kind", "pawn_single", 0);
    const auto examples = generate(config);
    const auto counts   = kind_counts(examples);

    REQUIRE(counts[cr::CASTLING_QUEENSIDE] == 400);
    REQUIRE(counts[cr::RESIGN] == 100);
    REQUIRE(counts[cr::PAWN_SINGLE] == 0);
    REQUIRE(counts[cr::KNIGHT] == 200);
    REQUIRE(examples.size() == 200 * 10 + 400 + 100);
}

TEST_CASE("an explicit quota replaces the base and the weights", "[generator][weights]") {
    cr::Config config = small_config(200, 32);
    config.weights.set("kind", "knight", 5);  // ignored: the quota is explicit
    config.kind_quota.fill(120);
    config.kind_quota[cr::ROOK] = 37;
    const auto counts           = kind_counts(generate(config));

    REQUIRE(counts[cr::ROOK] == 37);
    REQUIRE(counts[cr::KNIGHT] == 120);
    REQUIRE(counts[cr::KING] == 120);
}

TEST_CASE("the weights of the illegal reasons set their shares of the examples", "[generator][weights]") {
    cr::Config config = small_config(300, 33);
    config.weights.set("reason", "ks_pinned", 4);
    config.weights.set("reason", "ks_unresolved_check", 3);
    config.weights.set("reason", "geometry", 0);
    const auto examples = generate(config);
    const auto counts   = reason_counts(examples);
    const double total  = static_cast<double>(examples.size());
    const double weight = 4 + 3 + 12;  // 15 reasons, geometry removed: 12 of weight 1

    REQUIRE(counts[cr::GEOMETRY] == 0);
    REQUIRE(static_cast<double>(counts[cr::KS_PINNED]) == Catch::Approx(total * 4 / weight).epsilon(0.03));
    REQUIRE(static_cast<double>(counts[cr::KS_UNRESOLVED_CHECK]) == Catch::Approx(total * 3 / weight).epsilon(0.03));
    REQUIRE(static_cast<double>(counts[cr::BLOCKED]) == Catch::Approx(total / weight).epsilon(0.05));
}

TEST_CASE("the targets are recorded in the statistics", "[generator][weights]") {
    cr::Config config = small_config(100, 34);
    config.weights.set("kind", "knight", 3);
    config.weights.set("reason", "ks_ep", 2);
    cr::Shard shard(config);
    std::vector<cr::Example> out;
    shard.run(out);

    REQUIRE(shard.stats().kind_target[cr::KNIGHT] == 300);
    REQUIRE(shard.stats().kind[cr::KNIGHT] == 300);
    double asked = 0;
    for (const double n : shard.stats().reason_target) {
        asked += n;
    }
    REQUIRE(asked == Catch::Approx(static_cast<double>(out.size())));
    REQUIRE(shard.stats().reason_target[cr::KS_EP] == Catch::Approx(2 * shard.stats().reason_target[cr::BLOCKED]));
}

TEST_CASE("the weights are checked when the generator starts", "[generator][weights]") {
    cr::Config config = small_config(100, 35);
    for (int k = 0; k < cr::NUM_KINDS; ++k) {
        config.weights.set("kind", cr::kind_name(k), 0);
    }

    REQUIRE_THROWS_AS(cr::Shard(config), std::invalid_argument);
}

TEST_CASE("the hard sources supply examples in an ordinary run", "[generator][hard]") {
    cr::Shard shard(small_config(200, 36));
    std::vector<cr::Example> out;
    shard.run(out);

    std::uint64_t hard_examples = 0;
    for (int s = cr::Shard::DOUBLE_CHECK; s < cr::Shard::NUM_SOURCES; ++s) {
        hard_examples += shard.stats().source_examples[s];
    }
    REQUIRE(hard_examples > 0);
    REQUIRE(out.size() == 200 * cr::NUM_KINDS);
}

TEST_CASE("every record is consistent and the output is reproducible, hard positions included", "[generator][hard]") {
    cr::Config config = small_config(250, 37);
    const auto first  = generate(config);
    const auto second = generate(config);

    REQUIRE(first.size() == second.size());
    REQUIRE(std::memcmp(first.data(), second.data(), first.size() * sizeof(cr::Example)) == 0);
    for (const cr::Example& example : first) {
        REQUIRE(__builtin_popcountll(example.bitboards[7] & example.bitboards[0]) == 1);
        REQUIRE(__builtin_popcountll(example.bitboards[7] & example.bitboards[1]) == 1);
        REQUIRE((example.bitboards[8] & ~example.bitboards[5]) == 0);  // castling rooks are rooks
        REQUIRE(example.legal_move != example.illegal_move);
    }
}

TEST_CASE("a dataset is the same with any number of threads and has no duplicate records", "[generator]") {
    cr::Config job = small_config(0, 11);
    job.kind_quota.fill(90);
    job.kind_quota[cr::KNIGHT] = 17;

    const cr::Dataset one  = cr::generate_dataset(job, 1);
    const cr::Dataset four = cr::generate_dataset(job, 4);

    REQUIRE(one.partitions == cr::MAX_PARTITIONS);
    REQUIRE(one.examples.size() == 12 * 90 + 17);
    REQUIRE(one.examples.size() == four.examples.size());
    REQUIRE(std::memcmp(one.examples.data(), four.examples.data(), one.examples.size() * sizeof(cr::Example)) == 0);

    std::set<std::vector<unsigned char>> records;
    std::array<std::uint64_t, cr::NUM_KINDS> kinds{};
    std::uint64_t by_source = 0;
    for (const cr::Example& example : one.examples) {
        const auto* bytes = reinterpret_cast<const unsigned char*>(&example);
        records.emplace(bytes, bytes + sizeof(example));
        ++kinds[example.legal_kind];
    }
    for (const std::uint64_t n : one.stats.source_examples) {
        by_source += n;
    }
    REQUIRE(records.size() == one.examples.size());
    for (int k = 0; k < cr::NUM_KINDS; ++k) {
        REQUIRE(kinds[k] == job.kind_quota[k]);
        REQUIRE(one.stats.kind[k] == job.kind_quota[k]);
    }
    REQUIRE(by_source == one.examples.size());
}

TEST_CASE("a small dataset uses fewer partitions, and every partition gets work", "[generator]") {
    cr::Config job = small_config(0, 12);
    job.kind_quota.fill(2);
    job.kind_quota[cr::PAWN_SINGLE] = 3;

    const cr::Dataset d = cr::generate_dataset(job, 3);
    REQUIRE(d.partitions == 12 * 2 + 3);
    REQUIRE(d.examples.size() == 12 * 2 + 3);
}

TEST_CASE("partitions of a small dataset keep the reasons balanced", "[generator]") {
    // 60 examples per kind over 64 partitions: about one example per kind in every partition. The cells are fitted
    // for the whole dataset, so the reasons stay balanced even though no partition can be balanced on its own.
    cr::Config job      = small_config(60, 13);
    const cr::Dataset d = cr::generate_dataset(job, 4);

    REQUIRE(d.partitions == cr::MAX_PARTITIONS);
    std::array<std::uint64_t, cr::NUM_REASONS> reasons{};
    std::array<std::uint64_t, cr::NUM_KINDS> kinds{};
    for (const cr::Example& example : d.examples) {
        ++reasons[example.illegal_reason];
        ++kinds[example.legal_kind];
    }
    for (int k = 0; k < cr::NUM_KINDS; ++k) {
        REQUIRE(kinds[k] == 60);
    }
    const double share = 60.0 * cr::NUM_KINDS / cr::NUM_REASONS;  // 52
    for (int r = 0; r < cr::NUM_REASONS; ++r) {
        INFO("reason " << cr::reason_name(r));
        REQUIRE(static_cast<double>(reasons[r]) > 0.5 * share);
        REQUIRE(static_cast<double>(reasons[r]) < 1.5 * share);
    }
}
