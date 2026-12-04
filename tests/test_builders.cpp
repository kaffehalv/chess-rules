#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>

#include "chess-rules/generator.hpp"
#include "chess.hpp"

namespace {

cr::Config small_config(const std::uint64_t seed) {
    cr::Config config;
    config.kind_target       = 100;
    config.seed              = seed;
    config.calibration_iters = 1000;
    return config;
}

constexpr int ATTEMPTS             = 20000;
constexpr int MIN_BUILT            = 1000;
constexpr std::uint64_t BACK_RANKS = 0xFF000000000000FFull;

}  // namespace

TEST_CASE("every builder produces valid positions", "[builders]") {
    const auto source = GENERATE(cr::Shard::SPARSE, cr::Shard::CASTLE, cr::Shard::EP, cr::Shard::PROMO, cr::Shard::PIN,
                                 cr::Shard::TERMINAL, cr::Shard::DOUBLE_CHECK, cr::Shard::DOUBLE_PIN,
                                 cr::Shard::EP_HARD, cr::Shard::CASTLE_HARD);
    INFO("source: " << cr::Shard::source_name(source));

    cr::Shard shard(small_config(5));
    int built = 0;

    for (int i = 0; i < ATTEMPTS; ++i) {
        if (!shard.build(source)) {
            continue;
        }
        ++built;

        const chess::Board& board = shard.scratch_;
        const chess::Color stm    = board.sideToMove();

        REQUIRE(board.pieces(chess::PieceType::KING, chess::Color::WHITE).count() == 1);
        REQUIRE(board.pieces(chess::PieceType::KING, chess::Color::BLACK).count() == 1);
        REQUIRE_FALSE(
            chess::attacks::king(board.kingSq(chess::Color::WHITE)).check(board.kingSq(chess::Color::BLACK).index()));
        REQUIRE((board.pieces(chess::PieceType::PAWN).getBits() & BACK_RANKS) == 0);

        REQUIRE_FALSE(board.isAttacked(board.kingSq(~stm), stm));  // the side not to move is not in check
        REQUIRE(board.us(chess::Color::WHITE).count() <= 16);      // no side may have more than 16 pieces
        REQUIRE(board.us(chess::Color::BLACK).count() <= 16);
    }

    REQUIRE(built > MIN_BUILT);
}

TEST_CASE("the terminal builder only produces checkmates and stalemates", "[builders]") {
    cr::Shard shard(small_config(6));
    int mates      = 0;
    int stalemates = 0;

    for (int i = 0; i < ATTEMPTS; ++i) {
        if (!shard.build(cr::Shard::TERMINAL)) {
            continue;
        }
        shard.an_.analyze_legal(shard.scratch_);
        REQUIRE(shard.an_.no_moves);
        if (shard.an_.in_check) {
            ++mates;
        } else {
            ++stalemates;
        }
    }

    REQUIRE(mates > 100);
    REQUIRE(stalemates > 100);
}

TEST_CASE("the en passant builder records the file of the double push", "[builders]") {
    cr::Shard shard(small_config(7));
    int built              = 0;
    int illegal_en_passant = 0;

    for (int i = 0; i < ATTEMPTS; ++i) {
        if (!shard.build(cr::Shard::EP)) {
            continue;
        }
        ++built;

        REQUIRE(shard.ep_file_ >= 0);
        REQUIRE(shard.ep_file_ < 8);

        // the pusher's pawn now stands on the fourth (white) or fifth (black) rank of that file
        const chess::Board& board = shard.scratch_;
        const int rank            = board.sideToMove() == chess::Color::WHITE ? 4 : 3;
        REQUIRE(board.at<chess::PieceType>(chess::Square(rank * 8 + shard.ep_file_)) == chess::PieceType::PAWN);

        shard.an_.analyze_legal(board);
        shard.an_.analyze_pseudo(board);
        if (!shard.an_.ks[cr::KS_EP - cr::KS_FIRST].empty()) {
            ++illegal_en_passant;
        }
    }

    REQUIRE(built > MIN_BUILT);
    REQUIRE(illegal_en_passant > 100);
}

TEST_CASE("the castle builder produces castling moves and castling mistakes", "[builders]") {
    cr::Shard shard(small_config(8));
    int legal_castles   = 0;
    int unsafe_castles  = 0;
    int rule_violations = 0;

    for (int i = 0; i < ATTEMPTS; ++i) {
        if (!shard.build(cr::Shard::CASTLE)) {
            continue;
        }
        shard.an_.analyze_legal(shard.scratch_);
        shard.an_.analyze_pseudo(shard.scratch_);

        legal_castles +=
            shard.an_.kind_available(cr::CASTLING_KINGSIDE) || shard.an_.kind_available(cr::CASTLING_QUEENSIDE);
        unsafe_castles += !shard.an_.ks[cr::KS_CASTLING - cr::KS_FIRST].empty();
        rule_violations += shard.propose(cr::CASTLING_RULE, shard.scratch_).has_value();
    }

    REQUIRE(legal_castles > 1000);
    REQUIRE(unsafe_castles > 100);
    REQUIRE(rule_violations > 1000);
}

TEST_CASE("the pin builder produces pinned pieces", "[builders]") {
    cr::Shard shard(small_config(9));
    int pins = 0;

    for (int i = 0; i < ATTEMPTS; ++i) {
        if (!shard.build(cr::Shard::PIN)) {
            continue;
        }
        shard.an_.analyze_legal(shard.scratch_);
        shard.an_.analyze_pseudo(shard.scratch_);
        pins += !shard.an_.ks[cr::KS_PINNED - cr::KS_FIRST].empty();
    }

    REQUIRE(pins > 1000);
}

TEST_CASE("the promotion builder produces promotions", "[builders]") {
    cr::Shard shard(small_config(10));
    int promotions = 0;

    for (int i = 0; i < ATTEMPTS; ++i) {
        if (!shard.build(cr::Shard::PROMO)) {
            continue;
        }
        shard.an_.analyze_legal(shard.scratch_);
        promotions += shard.an_.kind_available(cr::PAWN_PROMOTION);
    }

    REQUIRE(promotions > 1000);
}

namespace {

// How many pieces of `color` are pinned to their king: taking one away lets a slider of the other side attack the
// king. Computed from attack sets, independently of how the generator classifies illegal moves.
int pinned_pieces(const chess::Board& board, const chess::Color color) {
    using chess::PieceType;
    const chess::Square king = board.kingSq(color);
    const std::uint64_t occ  = board.occ().getBits();
    const std::uint64_t own  = board.us(color).getBits();
    const chess::Color enemy = ~color;
    const std::uint64_t straight =
        (board.pieces(PieceType::ROOK, enemy) | board.pieces(PieceType::QUEEN, enemy)).getBits();
    const std::uint64_t diagonal =
        (board.pieces(PieceType::BISHOP, enemy) | board.pieces(PieceType::QUEEN, enemy)).getBits();

    const auto attackers = [&](const std::uint64_t blockers) {
        return (chess::attacks::rook(king, chess::Bitboard(blockers)).getBits() & straight) |
               (chess::attacks::bishop(king, chess::Bitboard(blockers)).getBits() & diagonal);
    };
    const std::uint64_t seen = attackers(occ);
    int pinned               = 0;
    for (int sq = 0; sq < 64; ++sq) {
        if (((own >> sq) & 1) && sq != king.index()) {
            pinned += (attackers(occ & ~(1ull << sq)) & ~seen) != 0;
        }
    }
    return pinned;
}

}  // namespace

TEST_CASE("the double check builder makes double checks in which only the king can move", "[builders]") {
    cr::Shard shard(small_config(11));
    int built = 0, trusted = 0, blockable = 0;

    for (int i = 0; i < ATTEMPTS; ++i) {
        if (!shard.build(cr::Shard::DOUBLE_CHECK)) {
            continue;
        }
        ++built;
        REQUIRE(shard.scratch_.checkers().count() == 2);

        shard.an_.analyze_legal(shard.scratch_);
        if (!shard.an_.trusted) {
            continue;  // the library mishandles some double checks; the generator drops those
        }
        ++trusted;
        for (const chess::Move m : shard.an_.legal) {
            REQUIRE(shard.scratch_.at(m.from()).type() == chess::PieceType::KING);
        }
        shard.an_.analyze_pseudo(shard.scratch_);
        blockable += !shard.an_.ks[cr::KS_UNRESOLVED_CHECK - cr::KS_FIRST].empty();
    }

    REQUIRE(built > MIN_BUILT);
    REQUIRE(trusted > built * 8 / 10);
    REQUIRE(blockable > trusted / 4);  // moves that capture or block one checker, which is not enough
}

TEST_CASE("the double pin builder pins two pieces to the king", "[builders]") {
    cr::Shard shard(small_config(12));
    int built = 0, with_check = 0;

    for (int i = 0; i < ATTEMPTS; ++i) {
        if (!shard.build(cr::Shard::DOUBLE_PIN)) {
            continue;
        }
        ++built;
        REQUIRE(pinned_pieces(shard.scratch_, shard.scratch_.sideToMove()) >= 2);
        with_check += shard.scratch_.inCheck();
    }

    REQUIRE(built > MIN_BUILT);
    REQUIRE(with_check > built / 10);  // the knight check variant
}

TEST_CASE("the hard en passant builder makes checks and pins around an en passant capture", "[builders]") {
    cr::Shard shard(small_config(13));
    int built = 0, checks = 0, pins = 0, capturable = 0;

    for (int i = 0; i < ATTEMPTS; ++i) {
        if (!shard.build(cr::Shard::EP_HARD)) {
            continue;
        }
        ++built;
        REQUIRE(shard.ep_file_ >= 0);
        checks += shard.scratch_.inCheck();
        pins += pinned_pieces(shard.scratch_, shard.scratch_.sideToMove()) >= 1;
        shard.an_.analyze_legal(shard.scratch_);
        capturable += shard.an_.kind_available(cr::PAWN_ENPASSANT);
    }

    REQUIRE(built > MIN_BUILT);
    REQUIRE(checks > built / 4);      // the double push gives check
    REQUIRE(pins > built / 4);        // the capturing pawn is pinned
    REQUIRE(capturable > built / 5);  // and the capture is sometimes legal anyway
}

TEST_CASE("the hard castling builder pins the castling rook along the back rank", "[builders]") {
    cr::Shard shard(small_config(14));
    int built = 0, offered = 0;

    for (int i = 0; i < ATTEMPTS; ++i) {
        if (!shard.build(cr::Shard::CASTLE_HARD)) {
            continue;
        }
        ++built;
        REQUIRE(!shard.scratch_.inCheck());
        const cr::Example example =
            cr::Shard::make_example(shard.scratch_, -1, cr::Code::resign(), cr::Code(0, 1), 0, 0);
        REQUIRE((example.bitboards[8] & ~example.bitboards[5]) == 0);  // every castling right has its rook
        REQUIRE(example.bitboards[8] != 0);

        // one king a side, 16 pieces a side at most
        REQUIRE(shard.scratch_.pieces(chess::PieceType::KING, chess::Color::WHITE).count() == 1);
        REQUIRE(shard.scratch_.pieces(chess::PieceType::KING, chess::Color::BLACK).count() == 1);
        REQUIRE(shard.scratch_.us(chess::Color::WHITE).count() <= 16);
        REQUIRE(shard.scratch_.us(chess::Color::BLACK).count() <= 16);

        // the pinned rook's castle is not a legal move: the king would end in check, a king safety violation
        shard.an_.analyze_legal(shard.scratch_);
        shard.an_.analyze_pseudo(shard.scratch_);
        bool pinned_castle = false;
        for (const cr::Code castle : shard.an_.ks[cr::KS_CASTLING - cr::KS_FIRST]) {
            pinned_castle |= cr::classify(shard.scratch_, shard.an_, castle) == cr::KS_CASTLING;
        }
        REQUIRE(pinned_castle);
        offered += shard.propose(cr::KS_CASTLING, shard.scratch_).has_value();
    }

    REQUIRE(built > MIN_BUILT / 2);
    REQUIRE(offered == built);
}

TEST_CASE("builders that play a move never leave the mover's king attacked", "[builders]") {
    // The library mishandles some impossible double checks and then allows a move that does not resolve them. That
    // is rare (about 1 in 10000 builds), so this needs many builds.
    const auto source = GENERATE(cr::Shard::EP, cr::Shard::EP_HARD, cr::Shard::TERMINAL);
    INFO("source: " << cr::Shard::source_name(source));
    cr::Shard shard(small_config(15));
    int built = 0;

    for (int i = 0; i < 300000; ++i) {
        if (!shard.build(source)) {
            continue;
        }
        ++built;
        const chess::Board& board = shard.scratch_;
        REQUIRE_FALSE(board.isAttacked(board.kingSq(~board.sideToMove()), board.sideToMove()));
    }

    REQUIRE(built > MIN_BUILT);
}
