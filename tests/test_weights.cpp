#include <catch2/catch_test_macros.hpp>
#include <filesystem>
#include <fstream>
#include <string>

#include "chess-rules/weights.hpp"

namespace {

std::filesystem::path write_file(const std::string& name, const std::string& text) {
    const std::filesystem::path path = std::filesystem::temp_directory_path() / name;
    std::ofstream(path) << text;
    return path;
}

int kind_index(const std::string& name) {
    for (int k = 0; k < cr::NUM_KINDS; ++k) {
        if (name == cr::kind_name(k)) {
            return k;
        }
    }
    return -1;
}

int reason_index(const std::string& name) {
    for (int r = 0; r < cr::NUM_REASONS; ++r) {
        if (name == cr::reason_name(r)) {
            return r;
        }
    }
    return -1;
}

}  // namespace

TEST_CASE("weights are 1 until set", "[weights]") {
    const cr::Weights weights;

    REQUIRE(weights.uniform());
    REQUIRE_NOTHROW(weights.validate());
    for (const std::uint64_t n : weights.quota(1234)) {
        REQUIRE(n == 1234);
    }
}

TEST_CASE("a weight is set by name", "[weights]") {
    cr::Weights weights;
    weights.set("kind", "castle_queen", 2.5);
    weights.set("reason", "ks_pinned", 4);

    REQUIRE(weights.kinds[kind_index("castle_queen")] == 2.5);
    REQUIRE(weights.reasons[reason_index("ks_pinned")] == 4);
    REQUIRE(weights.kinds[kind_index("knight")] == 1);
    REQUIRE_FALSE(weights.uniform());
}

TEST_CASE("every name of every kind and reason is accepted", "[weights]") {
    cr::Weights weights;
    for (int k = 0; k < cr::NUM_KINDS; ++k) {
        REQUIRE_NOTHROW(weights.set("kind", cr::kind_name(k), 3));
    }
    for (int r = 0; r < cr::NUM_REASONS; ++r) {
        REQUIRE_NOTHROW(weights.set("reason", cr::reason_name(r), 3));
    }
}

TEST_CASE("a wrong name lists the valid ones", "[weights]") {
    cr::Weights weights;

    try {
        weights.set("kind", "pawn_triple", 2);
        FAIL("expected an exception");
    } catch (const std::invalid_argument& e) {
        const std::string message = e.what();
        REQUIRE(message.find("pawn_triple") != std::string::npos);
        REQUIRE(message.find("pawn_double") != std::string::npos);
    }
    REQUIRE_THROWS_AS(weights.set("reason", "knight", 2), std::invalid_argument);  // a kind, not a reason
    REQUIRE_THROWS_AS(weights.set("bucket", "knight", 2), std::invalid_argument);
}

TEST_CASE("a weight must be a number that is not negative", "[weights]") {
    cr::Weights weights;

    REQUIRE_THROWS_AS(weights.set("kind", "knight", -1), std::invalid_argument);
    REQUIRE_THROWS_AS(weights.set_list("kind", "knight=nan"), std::invalid_argument);
    REQUIRE_THROWS_AS(weights.set_list("kind", "knight=inf"), std::invalid_argument);
    REQUIRE_THROWS_AS(weights.set_list("kind", "knight=two"), std::invalid_argument);
    REQUIRE_THROWS_AS(weights.set_list("kind", "knight=2x"), std::invalid_argument);
    REQUIRE_NOTHROW(weights.set("kind", "knight", 0));
}

TEST_CASE("a list of assignments", "[weights]") {
    cr::Weights weights;
    weights.set_list("reason", "ks_pinned=4,ks_ep=0.5");

    REQUIRE(weights.reasons[reason_index("ks_pinned")] == 4);
    REQUIRE(weights.reasons[reason_index("ks_ep")] == 0.5);
    REQUIRE_THROWS_AS(weights.set_list("reason", "ks_pinned"), std::invalid_argument);
    REQUIRE_THROWS_AS(weights.set_list("reason", "=4"), std::invalid_argument);
    REQUIRE_THROWS_AS(weights.set_list("reason", "ks_pinned="), std::invalid_argument);
    REQUIRE_THROWS_AS(weights.set_list("reason", "ks_pinned=2,nothing=1"), std::invalid_argument);
}

TEST_CASE("weights are read from a file", "[weights]") {
    const auto path = write_file("cr_weights_ok.txt",
                                 "# the hard ones\n"
                                 "\n"
                                 "reason ks_pinned 4   # a pinned piece\n"
                                 "reason ks_unresolved_check 3\n"
                                 "kind pawn_enpassant 2\n");
    cr::Weights weights;
    weights.load(path.string());

    REQUIRE(weights.reasons[reason_index("ks_pinned")] == 4);
    REQUIRE(weights.reasons[reason_index("ks_unresolved_check")] == 3);
    REQUIRE(weights.kinds[kind_index("pawn_enpassant")] == 2);
    REQUIRE(weights.reasons[reason_index("blocked")] == 1);
}

TEST_CASE("an error in a weights file names the line", "[weights]") {
    const auto path = write_file("cr_weights_bad.txt", "reason ks_pinned 4\nkind knight\n");
    cr::Weights weights;

    try {
        weights.load(path.string());
        FAIL("expected an exception");
    } catch (const std::invalid_argument& e) {
        REQUIRE(std::string(e.what()).find("cr_weights_bad.txt:2") != std::string::npos);
    }
    REQUIRE_THROWS_AS(weights.load((std::filesystem::temp_directory_path() / "cr_no_such_file.txt").string()),
                      std::invalid_argument);
    const auto extra = write_file("cr_weights_extra.txt", "kind knight 2 3\n");
    REQUIRE_THROWS_AS(weights.load(extra.string()), std::invalid_argument);
}

TEST_CASE("a group of buckets cannot be removed entirely", "[weights]") {
    cr::Weights no_kinds;
    for (int k = 0; k < cr::NUM_KINDS; ++k) {
        no_kinds.set("kind", cr::kind_name(k), 0);
    }
    cr::Weights no_reasons;
    for (int r = 0; r < cr::NUM_REASONS; ++r) {
        no_reasons.set("reason", cr::reason_name(r), 0);
    }

    REQUIRE_THROWS_AS(no_kinds.validate(), std::invalid_argument);
    REQUIRE_THROWS_AS(no_reasons.validate(), std::invalid_argument);
}

TEST_CASE("the quota of a kind is the rounded product of its weight and the base", "[weights]") {
    cr::Weights weights;
    weights.set("kind", "knight", 2);
    weights.set("kind", "bishop", 0.5);
    weights.set("kind", "rook", 0);
    weights.set("kind", "queen", 0.3333);
    const cr::KindQuota quota = weights.quota(1001);

    REQUIRE(quota[kind_index("knight")] == 2002);
    REQUIRE(quota[kind_index("bishop")] == 501);  // 500.5 rounds away from zero
    REQUIRE(quota[kind_index("rook")] == 0);
    REQUIRE(quota[kind_index("queen")] == 334);
    REQUIRE(quota[kind_index("king")] == 1001);
}
