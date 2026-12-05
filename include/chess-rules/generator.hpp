#pragma once
// Bucket-balanced dataset generator for legal / illegal move classification (standard chess and Chess960).
//
// Every example is (board, one legal move, one illegal move). The legal move belongs to one of 13 kinds
// (RESIGN = the side to move has no legal move at all), the illegal move to one of 15 reasons it is illegal.
// Every example fills one cell (kind, reason). A short calibration run measures which cells each position
// source can supply, cell quotas are fitted so that every kind has the same number of examples and every
// reason has about the same number, and then the generator spends its time on whichever sources can still
// fill open cells. Positions come from random play, sparse random boards and builders for rare situations
// (castling, en passant, promotion, pins, checkmate / stalemate).

#include <algorithm>
#include <atomic>
#include <memory>
#include <numeric>
#include <optional>
#include <string>
#include <thread>
#include <unordered_set>
#include <utility>

#include "chess-rules/chess960.hpp"
#include "chess-rules/rules.hpp"
#include "chess-rules/weights.hpp"

namespace cr {

enum class Variant { STANDARD, CHESS960, MIXED };

struct Config {
    std::uint64_t kind_target = 1000;  // examples per legal kind of weight 1
    Weights weights;                   // relative size of every legal kind and illegal reason, 1 unless set
    KindQuota kind_quota{};            // exact examples per legal kind; all zero = kind_target scaled by the weights
    std::uint64_t seed = 1;
    int split          = 0;  // 0 train, 1 validation, 2 test (by position_key, 80 / 10 / 10)
    Variant variant    = Variant::MIXED;
    std::vector<int> starts;  // Chess960 start indices used for play; empty = all 960
    std::uint32_t max_plies = 250;
    int calibration_iters   = 10000;  // iterations per source used to measure what each source can supply
    double min_play_share   = 0.25;   // minimum share of iterations spent on plain random play ...
    double min_sparse_share = 0.10;   // ... and on sparse random boards, to keep the data close to real positions
    bool verbose            = false;
    std::vector<double> supply;  // a calibration to reuse (Shard::supply_ of another shard); empty = calibrate
    // Exact examples per cell [kind * NUM_REASONS + reason], for a part of a larger dataset whose cells were fitted
    // as a whole; overrides kind_quota and kind_target. Empty = fit the cells here.
    std::vector<std::uint64_t> cell_quota;
};

constexpr int MAX_SOURCES = 16;

struct Stats {
    std::array<std::uint64_t, NUM_KINDS> kind{};
    std::array<std::uint64_t, NUM_KINDS> kind_target{};  // what was asked for ...
    std::array<double, NUM_REASONS> reason_target{};     // ... to compare with what the sources could supply
    std::array<std::uint64_t, NUM_REASONS> reason{};
    std::array<std::array<std::uint64_t, NUM_REASONS>, NUM_KINDS> joint{};
    std::array<std::uint64_t, MAX_SOURCES> source_iterations{};
    std::array<std::uint64_t, MAX_SOURCES> source_examples{};
    std::uint64_t iterations     = 0;
    std::uint64_t rejected_split = 0, rejected_no_kind = 0, rejected_no_illegal = 0;

    void merge(const Stats& o) {
        for (int i = 0; i < NUM_KINDS; ++i) {
            kind[i] += o.kind[i];
            kind_target[i] += o.kind_target[i];
        }
        for (int i = 0; i < NUM_REASONS; ++i) {
            reason[i] += o.reason[i];
            reason_target[i] += o.reason_target[i];
        }
        for (int i = 0; i < NUM_KINDS; ++i) {
            for (int j = 0; j < NUM_REASONS; ++j) {
                joint[i][j] += o.joint[i][j];
            }
        }
        for (int i = 0; i < MAX_SOURCES; ++i) {
            source_iterations[i] += o.source_iterations[i];
            source_examples[i] += o.source_examples[i];
        }
        iterations += o.iterations;
        rejected_split += o.rejected_split;
        rejected_no_kind += o.rejected_no_kind;
        rejected_no_illegal += o.rejected_no_illegal;
    }
};

// The position of a record as the network sees it: from the side to move. When black is to move the board is mirrored
// vertically and the colours are swapped, as the Python loader does, so a position and its colour-mirrored twin (same
// tensors, same answers) get the same key. Covers the pieces, the castling rooks and the en passant file; not the
// moves, kind or reason.
inline std::uint64_t position_key(const Example& e) {
    std::uint64_t bb[9];
    for (int i = 0; i < 9; ++i) {
        bb[i] = e.white_to_move ? e.bitboards[i] : __builtin_bswap64(e.bitboards[i]);  // byte j is rank j
    }
    if (!e.white_to_move) {
        std::swap(bb[0], bb[1]);
    }
    std::uint64_t h = 0xcbf29ce484222325ull;
    auto mix        = [&h](std::uint64_t v) {
        h ^= v;
        h *= 0x100000001b3ull;
        h ^= h >> 29;
    };
    for (const std::uint64_t v : bb) {
        mix(v);
    }
    mix(e.ep_file);
    return h;
}

// Which of the three splits a position belongs to, from its position_key. A position can never be in two splits, and
// neither can it and its colour-mirrored twin.
inline int split_of(std::uint64_t hash) {
    std::uint64_t z = hash + 0x9E3779B97F4A7C15ull;
    z               = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z               = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    z ^= z >> 31;
    const int r = static_cast<int>(z % 100);
    return r < 80 ? 0 : (r < 90 ? 1 : 2);
}

// Board under construction: FEN characters, 0 = empty.
struct Grid {
    std::array<char, 64> c;
    std::uint64_t occ = 0;
    Grid() { c.fill(0); }
    bool empty(int sq) const { return !((occ >> sq) & 1); }
    void put(int sq, char ch) {
        c[sq] = ch;
        occ |= 1ull << sq;
    }
    void remove(int sq) {
        c[sq] = 0;
        occ &= ~(1ull << sq);
    }
    int count(char ch) const {
        int n = 0;
        for (const char x : c) {
            n += x == ch;
        }
        return n;
    }
};

inline Grid grid_from_placement(const std::string& placement) {
    Grid g;
    int rank = 7, file = 0;
    for (const char ch : placement) {
        if (ch == '/') {
            --rank;
            file = 0;
        } else if (ch >= '1' && ch <= '8') {
            file += ch - '0';
        } else {
            g.put(rank * 8 + file, ch);
            ++file;
        }
    }
    return g;
}

inline std::string grid_fen(const Grid& g, bool white_to_move, const std::string& castling) {
    std::string s;
    for (int r = 7; r >= 0; --r) {
        int empty = 0;
        for (int f = 0; f < 8; ++f) {
            const char ch = g.c[r * 8 + f];
            if (!ch) {
                ++empty;
            } else {
                if (empty) {
                    s += static_cast<char>('0' + empty);
                }
                empty = 0;
                s += ch;
            }
        }
        if (empty) {
            s += static_cast<char>('0' + empty);
        }
        if (r) {
            s += '/';
        }
    }
    s += white_to_move ? " w " : " b ";
    s += castling.empty() ? "-" : castling;
    s += " - 0 1";
    return s;
}

inline int chebyshev(int a, int b) {
    return std::max(std::abs((a & 7) - (b & 7)), std::abs((a >> 3) - (b >> 3)));
}

class Shard {
   public:
    enum Source {
        PLAY,
        SPARSE,
        CASTLE,
        EP,
        PROMO,
        PIN,
        TERMINAL,
        DOUBLE_CHECK,  // the hard builders: rare positions that decide whether a model really knows the rules
        DOUBLE_PIN,
        EP_HARD,
        CASTLE_HARD,
        NUM_SOURCES
    };
    static_assert(NUM_SOURCES <= MAX_SOURCES);
    static const char* source_name(int s) {
        static const char* n[] = {"play",     "sparse",       "castle",     "en_passant",      "promotion",  "pin",
                                  "terminal", "double_check", "double_pin", "en_passant_hard", "castle_hard"};
        return n[s];
    }

    explicit Shard(Config cfg) : cfg_(std::move(cfg)), rng_(cfg_.seed) {
        if (cfg_.starts.empty()) {
            cfg_.starts.resize(960);
            std::iota(cfg_.starts.begin(), cfg_.starts.end(), 0);
        }
        scratch_.set960(true);
        play_.set960(true);
        cfg_.weights.validate();
        if (!(cfg_.min_play_share >= 0) || !(cfg_.min_sparse_share >= 0) ||
            !(cfg_.min_play_share + cfg_.min_sparse_share < 1)) {
            throw std::invalid_argument("min_play_share and min_sparse_share must be >= 0 and sum to less than 1");
        }
        set_targets();
        if (cfg_.supply.empty()) {
            calibrate(cfg_.calibration_iters);
        } else {
            if (cfg_.supply.size() != static_cast<std::size_t>(NUM_SOURCES) * NUM_KINDS * NUM_REASONS) {
                throw std::invalid_argument("supply has the wrong size");
            }
            supply_ = std::move(cfg_.supply);
            cfg_.supply.clear();
        }
        if (cfg_.cell_quota.empty()) {
            compute_quota();
        } else {
            use_cell_quota();
        }
    }

    const Stats& stats() const { return stats_; }

    // Generates until every cell has reached its quota (so every legal kind has its number of examples). Can be called
    // again after forget() to replace the examples that were taken back.
    void run(std::vector<Example>& out) {
        std::uint64_t made = 0;
        for (const std::uint64_t n : stats_.kind) {
            made += n;
        }
        out.reserve(out.size() + (total_target_ > made ? total_target_ - made : 0));
        std::uint64_t last_progress = stats_.iterations, total = 0, next_report = 1;
        weight_age_ = 1 << 30;  // the open cells may have changed since the last call
        while (!all_full()) {
            const Source src = pick_source();
            ++stats_.iterations;
            ++stats_.source_iterations[src];
            if (step(src, out)) {
                ++stats_.source_examples[src];
                sources_.push_back(static_cast<std::uint8_t>(src));
                last_progress = stats_.iterations;
                ++total;
            } else if (stats_.iterations - last_progress > 3'000'000ull) {
                // The remaining cells are too rare to fill; hand their quota to better supplied cells of the same row.
                if (!rebalance_stalled()) {
                    std::cerr << "no progress and nothing left to rebalance\n";
                    std::abort();
                }
                if (cfg_.verbose) {
                    std::cerr << "stalled: rebalanced the rarest open cell\n";
                }
                last_progress = stats_.iterations;
                weight_age_   = 1 << 30;
            }
            if (cfg_.verbose && total >= next_report) {
                report(total);
                next_report = total + std::max<std::uint64_t>(1, total_target_ / 20);
            }
        }
    }

    bool rebalance_stalled() {
        int bk = -1, br = -1;
        double best = 1e300;
        for (int k = 0; k < NUM_KINDS; ++k) {
            if (!kind_open(k)) {
                continue;
            }
            for (int r = 0; r < NUM_REASONS; ++r) {
                if (!cell_open(k, r)) {
                    continue;
                }
                double sup = 0;
                for (int s = 0; s < NUM_SOURCES; ++s) {
                    sup += supply(s, k, r);
                }
                if (sup < best) {
                    best = sup;
                    bk   = k;
                    br   = r;
                }
            }
        }
        if (bk < 0) {
            return false;
        }
        const std::uint64_t left = quota_[bk][br] - stats_.joint[bk][br];
        quota_[bk][br]           = stats_.joint[bk][br];
        int target               = -1;
        double top               = -1;
        for (int r = 0; r < NUM_REASONS; ++r) {
            if (r == br) {
                continue;
            }
            double sup = 0;
            for (int s = 0; s < NUM_SOURCES; ++s) {
                sup += supply(s, bk, r);
            }
            if (sup > top) {
                top    = sup;
                target = r;
            }
        }
        if (target < 0 || top <= 0) {
            return false;
        }
        quota_[bk][target] += left;
        return true;
    }

   public:  // internals are public on purpose: every builder and helper is unit-testable
    Config cfg_;
    Rng rng_;
    chess::Board scratch_, play_;
    Analysis an_;
    Stats stats_;
    int ep_file_            = -1;  // for scratch_ positions
    int play_ep_            = -1;
    std::uint32_t play_ply_ = 0;
    bool game_active_       = false;
    std::unordered_set<std::uint64_t> seen_;  // hashes of records already emitted in this shard
    std::vector<std::uint8_t> sources_;       // the source of every example run() emitted, in order

    // Takes back an example that run() emitted from `source`, so that the next run() replaces it. Its hash stays in
    // seen_: the replacement is never the same record.
    void forget(const Example& e, const int source) {
        --stats_.kind[e.legal_kind];
        --stats_.reason[e.illegal_reason];
        --stats_.joint[e.legal_kind][e.illegal_reason];
        --stats_.source_examples[source];
    }

    // ------------------------------------------------------------------ quotas and scheduling
    //
    // Every example fills one cell (legal kind, illegal reason). Cell quotas are chosen so that every kind
    // has its number of examples and every reason has its share, using only cells that some
    // source can actually produce. Cells fill independently, so there is no lockstep pacing; the scheduler
    // simply sends effort to the sources that can supply the cells that are still open.
    static constexpr double SOURCE_COST[NUM_SOURCES] = {1.5, 1.4, 3.2, 1.5, 1.6, 0.95,
                                                        2.3, 0.9, 0.8, 1.3, 1.75};  // microseconds / iteration

    KindQuota row_target_{};                        // examples per legal kind
    std::uint64_t total_target_ = 0;                // examples in all
    std::array<double, NUM_REASONS> col_target_{};  // examples per illegal reason that the weights ask for
    std::array<std::array<std::uint64_t, NUM_REASONS>, NUM_KINDS> quota_{};
    std::vector<double> supply_;  // [source][kind][reason]: P(a position offers this cell)
    double weight_[NUM_SOURCES] = {};
    int weight_age_             = 1 << 30;

    double& supply(int s, int k, int r) { return supply_[(s * NUM_KINDS + k) * NUM_REASONS + r]; }

    bool cell_open(int k, int r) const { return stats_.joint[k][r] < quota_[k][r]; }
    bool kind_open(int k) const { return stats_.kind[k] < row_target_[k]; }

    bool all_full() const {
        for (int k = 0; k < NUM_KINDS; ++k) {
            if (kind_open(k)) {
                return false;
            }
        }
        return true;
    }

    // One pass of every source without emitting anything: measures which (kind, reason) cells each source offers.
    void calibrate(int iterations) {
        supply_.assign(static_cast<std::size_t>(NUM_SOURCES) * NUM_KINDS * NUM_REASONS, 0.0);
        std::vector<int> counts(supply_.size(), 0);
        for (int s = 0; s < NUM_SOURCES; ++s) {
            for (int i = 0; i < iterations; ++i) {
                const chess::Board* board = &scratch_;
                ep_file_                  = -1;
                if (s == PLAY) {
                    if (!game_active_ && !new_game()) {
                        continue;
                    }
                    an_.analyze_legal(play_);
                    board = &play_;
                } else {
                    if (!build(static_cast<Source>(s))) {
                        continue;
                    }
                    an_.analyze_legal(scratch_);
                }
                an_.analyze_pseudo(*board);
                bool ok[NUM_REASONS];
                for (int r = 0; r < NUM_REASONS; ++r) {
                    ok[r] = propose(r, *board).has_value();
                }
                for (int k = 0; k < NUM_KINDS; ++k) {
                    if (!an_.kind_available(k)) {
                        continue;
                    }
                    for (int r = 0; r < NUM_REASONS; ++r) {
                        if (ok[r]) {
                            ++counts[(s * NUM_KINDS + k) * NUM_REASONS + r];
                        }
                    }
                }
                if (s == PLAY) {
                    advance_game();
                }
            }
            game_active_ = false;
            for (int k = 0; k < NUM_KINDS; ++k) {
                for (int r = 0; r < NUM_REASONS; ++r) {
                    supply(s, k, r) = double(counts[(s * NUM_KINDS + k) * NUM_REASONS + r]) / iterations;
                }
            }
        }
    }

    // What the weights ask for: a number of examples per legal kind and a share of the total per illegal reason.
    void set_targets() {
        const bool explicit_quota =
            std::any_of(cfg_.kind_quota.begin(), cfg_.kind_quota.end(), [](const std::uint64_t n) { return n > 0; });
        row_target_ = explicit_quota ? cfg_.kind_quota : cfg_.weights.quota(cfg_.kind_target);
        set_column_targets();
    }

    // The total and the share of every reason in it, from row_target_.
    void set_column_targets() {
        total_target_ = 0;
        for (const std::uint64_t n : row_target_) {
            total_target_ += n;
        }
        double weight_sum = 0;
        for (const double w : cfg_.weights.reasons) {
            weight_sum += w;
        }
        for (int r = 0; r < NUM_REASONS; ++r) {
            col_target_[r] = double(total_target_) * cfg_.weights.reasons[r] / weight_sum;
        }
        stats_.kind_target   = row_target_;
        stats_.reason_target = col_target_;
    }

    // The cells as given in the config: the rows are their sums.
    void use_cell_quota() {
        if (cfg_.cell_quota.size() != static_cast<std::size_t>(NUM_KINDS) * NUM_REASONS) {
            throw std::invalid_argument("cell_quota has the wrong size");
        }
        for (int k = 0; k < NUM_KINDS; ++k) {
            row_target_[k] = 0;
            for (int r = 0; r < NUM_REASONS; ++r) {
                quota_[k][r] = cfg_.cell_quota[k * NUM_REASONS + r];
                row_target_[k] += quota_[k][r];
            }
        }
        set_column_targets();
    }

    // Iterative proportional fitting: row k sums to the examples of legal kind k, column r to the share of reason r.
    void compute_quota() {
        double q[NUM_KINDS][NUM_REASONS];
        for (int k = 0; k < NUM_KINDS; ++k) {
            for (int r = 0; r < NUM_REASONS; ++r) {
                double best = 0;
                for (int s = 0; s < NUM_SOURCES; ++s) {
                    best = std::max(best, supply(s, k, r));
                }
                // cells that are too rare to fill are dropped; rare-ish cells get a smaller prior
                q[k][r] = best >= 2e-3 ? std::clamp(best / 0.02, 0.05, 1.0) : 0.0;
            }
        }
        for (int it = 0; it < 500; ++it) {
            for (int k = 0; k < NUM_KINDS; ++k) {
                double sum = 0;
                for (int r = 0; r < NUM_REASONS; ++r) {
                    sum += q[k][r];
                }
                if (sum > 0) {
                    for (int r = 0; r < NUM_REASONS; ++r) {
                        q[k][r] *= double(row_target_[k]) / sum;
                    }
                }
            }
            for (int r = 0; r < NUM_REASONS; ++r) {
                double sum = 0;
                for (int k = 0; k < NUM_KINDS; ++k) {
                    sum += q[k][r];
                }
                if (sum > 0) {
                    for (int k = 0; k < NUM_KINDS; ++k) {
                        q[k][r] *= col_target_[r] / sum;
                    }
                }
            }
        }
        // round each row to integers that sum to exactly the examples of its legal kind (largest remainder)
        for (int k = 0; k < NUM_KINDS; ++k) {
            double sum = 0;
            for (int r = 0; r < NUM_REASONS; ++r) {
                sum += q[k][r];
            }
            std::array<std::pair<double, int>, NUM_REASONS> frac;
            std::uint64_t assigned = 0;
            for (int r = 0; r < NUM_REASONS; ++r) {
                const double v = sum > 0 ? q[k][r] * double(row_target_[k]) / sum : 0.0;
                quota_[k][r]   = static_cast<std::uint64_t>(v);
                assigned += quota_[k][r];
                frac[r] = {-(v - std::floor(v)), r};
            }
            std::sort(frac.begin(), frac.end());
            for (std::uint64_t i = 0; assigned < row_target_[k] && i < NUM_REASONS && sum > 0; ++i, ++assigned) {
                ++quota_[k][frac[i].second];
            }
        }
    }

    void refresh_weights() {
        double total = 0;
        for (int s = 0; s < NUM_SOURCES; ++s) {
            double none = 1.0;
            for (int k = 0; k < NUM_KINDS; ++k) {
                if (!kind_open(k)) {
                    continue;
                }
                for (int r = 0; r < NUM_REASONS; ++r) {
                    if (cell_open(k, r)) {
                        none *= 1.0 - supply(s, k, r);
                    }
                }
            }
            weight_[s] = ((1.0 - none) + 1e-4) / SOURCE_COST[s];
            total += weight_[s];
        }
        // random play and sparse boards keep a minimum share so the data stays close to real positions
        const double play_floor   = cfg_.min_play_share / (1.0 - cfg_.min_play_share - cfg_.min_sparse_share);
        const double sparse_floor = cfg_.min_sparse_share / (1.0 - cfg_.min_play_share - cfg_.min_sparse_share);
        double others             = total - weight_[PLAY] - weight_[SPARSE];
        weight_[PLAY]             = std::max(weight_[PLAY], play_floor * others);
        weight_[SPARSE]           = std::max(weight_[SPARSE], sparse_floor * others);
    }

    Source pick_source() {
        if (++weight_age_ >= 256) {
            refresh_weights();
            weight_age_ = 0;
        }
        double total = 0;
        for (const double w : weight_) {
            total += w;
        }
        double pick = rng_.uniform() * total;
        for (int s = 0; s < NUM_SOURCES; ++s) {
            if (pick < weight_[s]) {
                return static_cast<Source>(s);
            }
            pick -= weight_[s];
        }
        return PLAY;
    }

    void report(std::uint64_t total) const {
        std::cerr << "[" << total << " examples] kinds:";
        for (int k = 0; k < NUM_KINDS; ++k) {
            std::cerr << " " << int(100 * stats_.kind[k] / std::max<std::uint64_t>(1, row_target_[k])) << "%";
        }
        std::cerr << "\n";
    }

    // ------------------------------------------------------------------ one iteration
    bool build(Source src) {
        ep_file_ = -1;
        switch (src) {
            case SPARSE:
                return build_sparse();
            case CASTLE:
                return build_castle();
            case EP:
                return build_ep();
            case PROMO:
                return build_promo();
            case PIN:
                return build_pin();
            case DOUBLE_CHECK:
                return build_double_check();
            case DOUBLE_PIN:
                return build_double_pin();
            case EP_HARD:
                return build_ep_hard();
            case CASTLE_HARD:
                return build_castle_hard();
            default:
                return build_terminal();
        }
    }

    bool step(Source src, std::vector<Example>& out) {
        if (src == PLAY) {
            if (!game_active_ && !new_game()) {
                return false;
            }
            an_.analyze_legal(play_);
            const bool emitted = consider(play_, play_ep_, out);
            advance_game();
            return emitted;
        }
        if (!build(src)) {
            return false;
        }
        an_.analyze_legal(scratch_);
        return consider(scratch_, ep_file_, out);
    }

    // an_.analyze_legal(b) has been run. Emits at most one example.
    bool consider(const chess::Board& b, int ep_file, std::vector<Example>& out) {
        if (!an_.trusted) {
            return false;
        }
        if (split_of(position_key(make_example(b, ep_file, Code(), Code(), 0, 0))) != cfg_.split) {
            ++stats_.rejected_split;
            return false;
        }

        // Candidate kinds: available here and still open, the emptiest rows first.
        std::array<std::pair<double, int>, NUM_KINDS> kinds;
        int nk = 0;
        for (int k = 0; k < NUM_KINDS; ++k) {
            if (!kind_open(k) || !an_.kind_available(k)) {
                continue;
            }
            kinds[nk++] = {-double(stats_.kind[k]) / double(row_target_[k]) + rng_.uniform() * 1e-6, k};
        }
        if (nk == 0) {
            ++stats_.rejected_no_kind;
            return false;
        }
        std::sort(kinds.begin(), kinds.begin() + nk);
        an_.analyze_pseudo(b);

        for (int i = 0; i < nk; ++i) {
            const int kind = kinds[i].second;

            // Reasons whose cell in this row is open, the emptiest cells first.
            std::array<std::pair<double, int>, NUM_REASONS> reasons;
            int nr = 0;
            for (int r = 0; r < NUM_REASONS; ++r) {
                if (!cell_open(kind, r)) {
                    continue;
                }
                const double left = double(quota_[kind][r] - stats_.joint[kind][r]) / double(quota_[kind][r]);
                reasons[nr++]     = {-left + rng_.uniform() * 1e-6, r};
            }
            std::sort(reasons.begin(), reasons.begin() + nr);
            for (int j = 0; j < nr; ++j) {
                const int reason = reasons[j].second;
                const auto c     = propose(reason, b);
                if (!c) {
                    continue;
                }
                if (classify(b, an_, *c) != reason) {
                    std::cerr << "internal error: proposal for " << reason_name(reason) << " classified as "
                              << reason_name(classify(b, an_, *c)) << "\n";
                    std::abort();
                }
                Code legal = Code::resign();
                if (kind != RESIGN) {
                    const auto& moves = an_.by_kind[kind];
                    legal             = Code::of(moves[rng_.below(static_cast<std::uint32_t>(moves.size()))]);
                }
                const Example e       = make_example(b, ep_file, legal, *c, kind, reason);
                const std::uint64_t h = hash_example(e);
                if (!seen_.insert(h).second) {
                    continue;  // this exact record was emitted earlier: try another reason
                }
                out.push_back(e);
                ++stats_.kind[kind];
                ++stats_.reason[reason];
                ++stats_.joint[kind][reason];
                return true;
            }
        }
        ++stats_.rejected_no_illegal;
        return false;
    }

    static std::uint64_t hash_example(const Example& e) {
        const auto* p   = reinterpret_cast<const unsigned char*>(&e);
        std::uint64_t h = 0xcbf29ce484222325ull;
        for (std::size_t i = 0; i < sizeof(e); ++i) {
            h ^= p[i];
            h *= 0x100000001b3ull;
        }
        return h;
    }

    static Example make_example(const chess::Board& b, int ep_file, Code legal, Code illegal, int kind, int reason) {
        using chess::Color;
        using chess::PieceType;
        Example e;
        std::memset(&e, 0, sizeof(e));
        e.bitboards[0] = b.us(Color::WHITE).getBits();
        e.bitboards[1] = b.us(Color::BLACK).getBits();
        e.bitboards[2] = b.pieces(PieceType::PAWN).getBits();
        e.bitboards[3] = b.pieces(PieceType::KNIGHT).getBits();
        e.bitboards[4] = b.pieces(PieceType::BISHOP).getBits();
        e.bitboards[5] = b.pieces(PieceType::ROOK).getBits();
        e.bitboards[6] = b.pieces(PieceType::QUEEN).getBits();
        e.bitboards[7] = b.pieces(PieceType::KING).getBits();

        const auto rights   = b.castlingRights();
        std::uint64_t rooks = 0;
        for (const Color c : {Color::WHITE, Color::BLACK}) {
            for (const auto side :
                 {chess::Board::CastlingRights::Side::KING_SIDE, chess::Board::CastlingRights::Side::QUEEN_SIDE}) {
                if (rights.has(c, side)) {
                    rooks |= 1ull << ((c == Color::WHITE ? 0 : 56) + static_cast<int>(rights.getRookFile(c, side)));
                }
            }
        }
        e.bitboards[8]   = rooks;
        e.legal_move     = legal.raw();
        e.illegal_move   = illegal.raw();
        e.ep_file        = ep_file < 0 ? 255 : static_cast<std::uint8_t>(ep_file);
        e.white_to_move  = b.sideToMove() == Color::WHITE;
        e.legal_kind     = static_cast<std::uint8_t>(kind);
        e.illegal_reason = static_cast<std::uint8_t>(reason);
        return e;
    }

    // ------------------------------------------------------------------ illegal move proposals
    int other_square(int from) {
        int s = static_cast<int>(rng_.below(63));
        return s >= from ? s + 1 : s;
    }

    int near_square(int from, int d) {
        for (int t = 0; t < 8; ++t) {
            const int dx = rng_.range(-d, d), dy = rng_.range(-d, d);
            const int f = (from & 7) + dx, r = (from >> 3) + dy;
            if ((dx || dy) && f >= 0 && f < 8 && r >= 0 && r < 8) {
                return r * 8 + f;
            }
        }
        return other_square(from);
    }

    std::optional<Code> propose(int r, const chess::Board& b) {
        using chess::PieceType;
        const chess::Color us   = b.sideToMove();
        const chess::Color them = ~us;
        const std::uint64_t occ = b.occ().getBits();
        const std::uint64_t own = b.us(us).getBits();
        const std::uint64_t opp = b.us(them).getBits();
        const int dir           = us == chess::Color::WHITE ? 8 : -8;
        const int start_rank    = us == chess::Color::WHITE ? 1 : 6;
        const int last_rank     = us == chess::Color::WHITE ? 7 : 0;
        constexpr int TRIES     = 16;

        auto accept = [&](Code c) -> std::optional<Code> {
            return classify(b, an_, c) == r ? std::optional<Code>(c) : std::nullopt;
        };
        auto type_at = [&](int sq) { return b.at<chess::Piece>(chess::Square(sq)).type(); };

        switch (r) {
            case SAME_SQUARE: {
                int s = static_cast<int>(rng_.below(63));
                if (s >= 1) {
                    ++s;  // never b1: b1->b1 is the resign code
                }
                return accept(Code(s, s));
            }
            case EMPTY_FROM: {
                const std::uint64_t empty = ~occ;
                for (int t = 0; t < TRIES; ++t) {
                    const int from = pick_bit(empty, rng_);
                    const int to   = rng_.chance(0.5) ? other_square(from) : near_square(from, 3);
                    if (const auto c = accept(Code(from, to))) {
                        return c;
                    }
                }
                return std::nullopt;
            }
            case OPPONENT_PIECE: {
                if (!opp) {
                    return std::nullopt;
                }
                for (int t = 0; t < TRIES; ++t) {
                    const int from = pick_bit(opp, rng_);
                    int to         = other_square(from);
                    if (rng_.chance(0.5)) {
                        const std::uint64_t pat =
                            attack_pattern(type_at(from), them, from, chess::Bitboard(occ)).getBits() & ~opp;
                        if (pat) {
                            to = pick_bit(pat, rng_);
                        }
                    }
                    if (const auto c = accept(Code(from, to))) {
                        return c;
                    }
                }
                return std::nullopt;
            }
            case OWN_CAPTURE: {
                for (int t = 0; t < TRIES; ++t) {
                    const int from = pick_bit(own, rng_);
                    const std::uint64_t pat =
                        attack_pattern(type_at(from), us, from, chess::Bitboard(occ)).getBits() & own;
                    if (!pat) {
                        continue;
                    }
                    if (const auto c = accept(Code(from, pick_bit(pat, rng_)))) {
                        return c;
                    }
                }
                return std::nullopt;
            }
            case GEOMETRY: {
                for (int t = 0; t < TRIES; ++t) {
                    const int from = pick_bit(own, rng_);
                    const int to   = rng_.chance(0.5) ? other_square(from) : near_square(from, 2);
                    if (const auto c = accept(Code(from, to))) {
                        return c;
                    }
                }
                return std::nullopt;
            }
            case BLOCKED: {
                std::array<std::pair<int, std::uint64_t>, 32> cand;
                int n = 0;
                for (const PieceType pt :
                     {PieceType(PieceType::BISHOP), PieceType(PieceType::ROOK), PieceType(PieceType::QUEEN)}) {
                    std::uint64_t bb = b.pieces(pt, us).getBits();
                    while (bb && n < 32) {
                        const int sq = __builtin_ctzll(bb);
                        bb &= bb - 1;
                        const std::uint64_t blocked = attack_pattern(pt, us, sq, chess::Bitboard(0)).getBits() &
                                                      ~attack_pattern(pt, us, sq, chess::Bitboard(occ)).getBits() &
                                                      ~own;
                        if (blocked) {
                            cand[n++] = {sq, blocked};
                        }
                    }
                }
                if (!n) {
                    return std::nullopt;
                }
                const auto& [from, targets] = cand[rng_.below(n)];
                return accept(Code(from, pick_bit(targets, rng_)));
            }
            case PAWN_BLOCKED: {
                std::array<Code, 64> cand;
                int n               = 0;
                std::uint64_t pawns = b.pieces(PieceType::PAWN, us).getBits();
                while (pawns && n < 60) {
                    const int from = __builtin_ctzll(pawns);
                    pawns &= pawns - 1;
                    const int f1 = from + dir, f2 = f1 + dir;
                    const bool o1 = (occ >> f1) & 1;
                    auto add      = [&](int to) {
                        const int promo = ((to >> 3) == last_rank && rng_.chance(0.5))
                                              ? rng_.range(KNIGHT_PROMOTION, QUEEN_PROMOTION)
                                              : NO_PROMOTION;
                        cand[n++]       = Code(from, to, promo);
                    };
                    if (o1) {
                        add(f1);
                    }
                    if ((from >> 3) == start_rank && (o1 || ((occ >> f2) & 1))) {
                        add(f2);
                    }
                }
                if (!n) {
                    return std::nullopt;
                }
                return accept(cand[rng_.below(n)]);
            }
            case PAWN_RULE: {
                const std::uint64_t pawns = b.pieces(PieceType::PAWN, us).getBits();
                if (!pawns) {
                    return std::nullopt;
                }
                for (int t = 0; t < TRIES; ++t) {
                    const int from = pick_bit(pawns, rng_);
                    const int to   = near_square(from, 2);
                    if (const auto c = accept(Code(from, to))) {
                        return c;
                    }
                }
                return std::nullopt;
            }
            case PROMOTION_RULE: {
                for (int t = 0; t < TRIES; ++t) {
                    Code c;
                    const auto& promos = an_.by_kind[PAWN_PROMOTION];
                    if (rng_.chance(0.4) && !promos.empty()) {
                        // A legal promotion without saying what the pawn becomes.
                        c = Code::of(promos[rng_.below(static_cast<std::uint32_t>(promos.size()))]).without_promo();
                    } else {
                        if (an_.pseudo.size() == 0) {
                            return std::nullopt;
                        }
                        c = Code::of(an_.pseudo.m[rng_.below(static_cast<std::uint32_t>(an_.pseudo.size()))]);
                        if (c.promo() != NO_PROMOTION) {
                            c = c.without_promo();
                        } else {
                            // a promotion piece nobody asked for
                            c = c.with_promo(rng_.range(KNIGHT_PROMOTION, QUEEN_PROMOTION));
                        }
                    }
                    if (const auto a = accept(c)) {
                        return a;
                    }
                }
                return std::nullopt;
            }
            case CASTLING_RULE: {
                const std::uint64_t rooks = b.pieces(PieceType::ROOK, us).getBits();
                if (!rooks) {
                    return std::nullopt;
                }
                const int king = b.kingSq(us).index();
                for (int t = 0; t < 8; ++t) {
                    if (const auto c = accept(Code(king, pick_bit(rooks, rng_)))) {
                        return c;
                    }
                }
                return std::nullopt;
            }
            default: {
                const auto& pool = an_.ks[r - KS_FIRST];
                if (pool.empty()) {
                    return std::nullopt;
                }
                return pool[rng_.below(static_cast<std::uint32_t>(pool.size()))];
            }
        }
    }

    // ------------------------------------------------------------------ random play
    int pick_start() {
        switch (cfg_.variant) {
            case Variant::STANDARD:
                return 518;
            case Variant::CHESS960:
                return cfg_.starts[rng_.below(static_cast<std::uint32_t>(cfg_.starts.size()))];
            default:
                return rng_.chance(0.125) ? 518
                                          : cfg_.starts[rng_.below(static_cast<std::uint32_t>(cfg_.starts.size()))];
        }
    }

    static int double_push_file(const chess::Board& b, const chess::Move m) {
        if (b.at<chess::PieceType>(m.from()) == chess::PieceType::PAWN &&
            std::abs((m.to().index() >> 3) - (m.from().index() >> 3)) == 2) {
            return m.from().index() & 7;
        }
        return -1;
    }

    bool new_game() {
        const int start = pick_start();
        if (!play_.setFen(chess960_fen(start))) {
            return false;
        }
        play_ep_  = -1;
        play_ply_ = 0;
        // Random opening plies so that games from the same start do not share their first positions.
        const int warmup = start == 518 ? rng_.range(4, 10) : rng_.range(0, 6);
        chess::Movelist moves;
        for (int i = 0; i < warmup; ++i) {
            chess::movegen::legalmoves(moves, play_);
            if (moves.empty()) {
                return false;
            }
            const chess::Move m = moves[rng_.below(static_cast<std::uint32_t>(moves.size()))];
            play_ep_            = double_push_file(play_, m);
            play_.makeMove(m);
            ++play_ply_;
        }
        game_active_ = true;
        return true;
    }

    // an_ holds the legal moves of play_.
    void advance_game() {
        if (an_.no_moves || play_ply_ >= cfg_.max_plies || play_.isInsufficientMaterial()) {
            game_active_ = false;
            return;
        }
        const chess::Move m = an_.legal[rng_.below(static_cast<std::uint32_t>(an_.legal.size()))];
        play_ep_            = double_push_file(play_, m);
        play_.makeMove(m);
        ++play_ply_;
    }

    // ------------------------------------------------------------------ position builders
    bool place_random_piece(Grid& g, bool white) {
        static const char kinds[] = {'P', 'N', 'B', 'R', 'Q'};
        static const int caps[]   = {8, 4, 4, 4, 3};
        for (int t = 0; t < 10; ++t) {
            const int i = static_cast<int>(rng_.below(5));
            char ch     = kinds[i];
            if (!white) {
                ch = static_cast<char>(ch - 'A' + 'a');
            }
            if (g.count(ch) >= caps[i]) {
                continue;
            }
            for (int u = 0; u < 20; ++u) {
                const int sq = static_cast<int>(rng_.below(64));
                if (!g.empty(sq)) {
                    continue;
                }
                if (i == 0 && ((sq >> 3) == 0 || (sq >> 3) == 7)) {
                    continue;
                }
                g.put(sq, ch);
                return true;
            }
        }
        return false;
    }

    bool place_kings(Grid& g) {
        int wk = -1;
        for (int t = 0; t < 50 && wk < 0; ++t) {
            const int sq = static_cast<int>(rng_.below(64));
            if (g.empty(sq)) {
                wk = sq;
            }
        }
        if (wk < 0) {
            return false;
        }
        g.put(wk, 'K');
        for (int t = 0; t < 50; ++t) {
            const int bk = static_cast<int>(rng_.below(64));
            if (g.empty(bk) && chebyshev(wk, bk) >= 2) {
                g.put(bk, 'k');
                return true;
            }
        }
        return false;
    }

    // Loads the grid into scratch_ and checks that the side not to move is not in check.
    bool load(const Grid& g, bool white_to_move, const std::string& castling = "") {
        for (const char right : castling) {  // a castling right needs its rook
            const bool white_right = right >= 'A' && right <= 'H';
            if ((white_right || (right >= 'a' && right <= 'h')) &&
                g.c[(white_right ? 0 : 56) + right - (white_right ? 'A' : 'a')] != (white_right ? 'R' : 'r')) {
                return false;
            }
        }
        if (!scratch_.setFen(grid_fen(g, white_to_move, castling))) {
            return false;
        }
        const chess::Color stm = scratch_.sideToMove();
        if (scratch_.isAttacked(scratch_.kingSq(~stm), stm)) {
            return false;  // the side not to move is in check
        }
        return scratch_.checkers().count() <= 2;  // the library asserts on 3+ checkers
    }

    int random_extra_count() {
        const double r = rng_.uniform();
        return r < 0.55 ? rng_.range(0, 4) : (r < 0.9 ? rng_.range(5, 9) : rng_.range(10, 14));
    }

    bool build_sparse() {
        Grid g;
        if (!place_kings(g)) {
            return false;
        }
        const int n = random_extra_count();
        for (int i = 0; i < n; ++i) {
            place_random_piece(g, rng_.chance(0.5));
        }
        return load(g, rng_.chance(0.5));
    }

    bool build_castle() {
        const std::string fen = chess960_fen(pick_start());
        Grid g                = grid_from_placement(fen.substr(0, fen.find(' ')));

        std::array<std::array<int, 2>, 2> rook_file{};  // [color][0 = queen side, 1 = king side]
        for (int c = 0; c < 2; ++c) {
            const int base = c == 0 ? 0 : 56;
            int seen       = 0;
            for (int f = 0; f < 8; ++f) {
                if (g.c[base + f] == (c == 0 ? 'R' : 'r')) {
                    rook_file[c][seen++] = f;
                }
            }
        }

        for (int c = 0; c < 2; ++c) {
            const int base = c == 0 ? 0 : 56;
            const double p = 0.3 + 0.7 * rng_.uniform();
            for (int f = 0; f < 8; ++f) {
                const char ch = g.c[base + f];
                if (ch == 'K' || ch == 'k' || ch == 'R' || ch == 'r') {
                    continue;
                }
                if (rng_.chance(p)) {
                    g.remove(base + f);
                }
            }
            // pawns in front of the back rank
            for (int f = 0; f < 8; ++f) {
                const int sq = (c == 0 ? 8 : 48) + f;
                if (rng_.chance(0.3)) {
                    g.remove(sq);
                }
            }
        }
        bool has_rook[2][2] = {{true, true}, {true, true}};
        for (int c = 0; c < 2; ++c) {
            for (int s = 0; s < 2; ++s) {
                if (rng_.chance(0.08)) {
                    g.remove((c == 0 ? 0 : 56) + rook_file[c][s]);
                    has_rook[c][s] = false;
                }
            }
        }

        // a few extras and attackers, but never with more than 16 pieces a side
        int white_left   = 16 - count_color(g, true);
        int black_left   = 16 - count_color(g, false);
        const int extras = rng_.range(0, 4);
        for (int i = 0; i < extras; ++i) {
            const bool extra_white = rng_.chance(0.5);
            if (extra_white ? white_left <= 0 : black_left <= 0) {
                continue;
            }
            if (extra_white) {
                --white_left;
            } else {
                --black_left;
            }
            if (!place_random_piece(g, extra_white)) {
                if (extra_white) {
                    ++white_left;
                } else {
                    ++black_left;
                }
            }
        }
        if (rng_.chance(0.6)) {
            const int attackers = rng_.range(1, 2);
            for (int i = 0; i < attackers; ++i) {
                const bool white_attacker = rng_.chance(0.5);
                const char ch             = "RQB"[rng_.below(3)];
                if (white_attacker ? white_left <= 0 : black_left <= 0) {
                    continue;
                }
                bool placed = false;
                for (int t = 0; t < 20; ++t) {
                    const int sq = rng_.range(1, 6) * 8 + static_cast<int>(rng_.below(8));
                    if (g.empty(sq)) {
                        g.put(sq, white_attacker ? ch : static_cast<char>(ch - 'A' + 'a'));
                        placed = true;
                        break;
                    }
                }
                if (placed) {
                    if (white_attacker) {
                        --white_left;
                    } else {
                        --black_left;
                    }
                }
            }
        }

        std::string castling;
        for (int c = 0; c < 2; ++c) {
            for (int s = 0; s < 2; ++s) {
                if (has_rook[c][s] && rng_.chance(0.9)) {
                    castling += static_cast<char>((c == 0 ? 'A' : 'a') + rook_file[c][s]);
                }
            }
        }
        return load(g, rng_.chance(0.5), castling);
    }

    bool build_promo() {
        Grid g;
        const bool white = rng_.chance(0.5);
        const int rank7  = white ? 6 : 1;
        const int last   = white ? 7 : 0;
        const int pawns  = rng_.range(1, 2);
        for (int i = 0; i < pawns; ++i) {
            const int f = static_cast<int>(rng_.below(8));
            if (g.empty(rank7 * 8 + f)) {
                g.put(rank7 * 8 + f, white ? 'P' : 'p');
            }
            if (rng_.chance(0.5)) {  // something to capture on the promotion rank
                const int tf = f + (rng_.chance(0.5) ? 1 : -1);
                if (tf >= 0 && tf < 8 && g.empty(last * 8 + tf)) {
                    const char ch = "NBRQ"[rng_.below(4)];
                    g.put(last * 8 + tf, white ? static_cast<char>(ch - 'A' + 'a') : ch);
                }
            }
        }
        // kings must not stand on a square we already used
        if (!place_kings(g)) {
            return false;
        }
        const int n = rng_.range(0, 6);
        for (int i = 0; i < n; ++i) {
            place_random_piece(g, rng_.chance(0.5));
        }
        return load(g, white);
    }

    bool build_pin() {
        static const int dx[8] = {1, -1, 0, 0, 1, 1, -1, -1};
        static const int dy[8] = {0, 0, 1, -1, 1, -1, 1, -1};
        Grid g;
        const bool white = rng_.chance(0.5);
        const int king   = static_cast<int>(rng_.below(64));
        g.put(king, white ? 'K' : 'k');

        const int d = static_cast<int>(rng_.below(8));
        std::array<int, 7> ray;
        int len = 0;
        for (int s = 1; s < 8; ++s) {
            const int f = (king & 7) + dx[d] * s, r = (king >> 3) + dy[d] * s;
            if (f < 0 || f > 7 || r < 0 || r > 7) {
                break;
            }
            ray[len++] = r * 8 + f;
        }
        if (len < 2) {
            return false;
        }
        const int i = rng_.range(0, len - 2);
        const int j = rng_.range(i + 1, len - 1);

        static const char own_types[] = {'P', 'N', 'B', 'R', 'Q'};
        const char own_ch             = own_types[rng_.below(5)];
        if (own_ch == 'P' && ((ray[i] >> 3) == 0 || (ray[i] >> 3) == 7)) {
            return false;
        }
        g.put(ray[i], white ? own_ch : static_cast<char>(own_ch - 'A' + 'a'));

        const bool orthogonal = d < 4;
        const char pinner     = rng_.chance(0.3) ? 'Q' : (orthogonal ? 'R' : 'B');
        g.put(ray[j], white ? static_cast<char>(pinner - 'A' + 'a') : pinner);

        // the opposing king
        bool placed = false;
        for (int t = 0; t < 50 && !placed; ++t) {
            const int sq = static_cast<int>(rng_.below(64));
            if (g.empty(sq) && chebyshev(sq, king) >= 2) {
                g.put(sq, white ? 'k' : 'K');
                placed = true;
            }
        }
        if (!placed) {
            return false;
        }
        const int n = rng_.range(0, 5);
        for (int k = 0; k < n; ++k) {
            place_random_piece(g, rng_.chance(0.5));
        }
        return load(g, white);
    }

    bool build_ep() {
        Grid g;
        const bool white_push = rng_.chance(0.5);
        const int f           = static_cast<int>(rng_.below(8));
        const int start       = white_push ? 1 : 6;
        const int mid         = white_push ? 2 : 5;
        const int dest        = white_push ? 3 : 4;
        const char pusher     = white_push ? 'P' : 'p';
        const char enemy      = white_push ? 'p' : 'P';

        g.put(start * 8 + f, pusher);
        g.put(mid * 8 + f, '*');  // must stay empty
        g.put(dest * 8 + f, '*');

        const bool disc = rng_.chance(0.4);  // arrange a discovered check along the rank
        int fe          = f + (rng_.chance(0.5) ? 1 : -1);
        if (fe < 0 || fe > 7) {
            fe = f + (f == 0 ? 1 : -1);
        }
        g.put(dest * 8 + fe, enemy);
        if (!disc && rng_.chance(0.3)) {
            const int other = 2 * f - fe;
            if (other >= 0 && other < 8) {
                g.put(dest * 8 + other, enemy);
            }
        }

        bool kings_placed = false;
        if (disc) {
            const int lo = std::min(f, fe), hi = std::max(f, fe);
            const bool king_left = rng_.chance(0.5);
            const int kf = king_left ? rng_.range(0, lo - 1 < 0 ? 0 : lo - 1) : rng_.range(hi + 1 > 7 ? 7 : hi + 1, 7);
            const int sf = king_left ? rng_.range(hi + 1 > 7 ? 7 : hi + 1, 7) : rng_.range(0, lo - 1 < 0 ? 0 : lo - 1);
            const bool feasible = king_left ? (lo >= 1 && hi <= 6) : (lo >= 1 && hi <= 6);
            if (feasible) {
                // everything between king, pawns and slider on this rank must be empty
                const int a = std::min(kf, sf), z = std::max(kf, sf);
                bool clear = true;
                for (int x = a; x <= z; ++x) {
                    const int sq = dest * 8 + x;
                    if (x == kf || x == sf) {
                        continue;
                    }
                    if (x == f || x == fe) {
                        continue;
                    }
                    if (!g.empty(sq)) {
                        clear = false;
                    } else {
                        g.put(sq, '*');
                    }
                }
                if (clear && g.empty(dest * 8 + kf) && g.empty(dest * 8 + sf)) {
                    g.put(dest * 8 + kf, white_push ? 'k' : 'K');
                    g.put(dest * 8 + sf, white_push ? (rng_.chance(0.5) ? 'R' : 'Q') : (rng_.chance(0.5) ? 'r' : 'q'));
                    // the pusher's own king somewhere else
                    for (int t = 0; t < 50 && !kings_placed; ++t) {
                        const int sq = static_cast<int>(rng_.below(64));
                        if (g.empty(sq) && chebyshev(sq, dest * 8 + kf) >= 2) {
                            g.put(sq, white_push ? 'K' : 'k');
                            kings_placed = true;
                        }
                    }
                }
            }
            if (!kings_placed) {
                return false;
            }
        } else if (!place_kings(g)) {
            return false;
        }

        const int n = rng_.range(0, 6);
        for (int i = 0; i < n; ++i) {
            place_random_piece(g, rng_.chance(0.5));
        }
        for (char& ch : g.c) {
            if (ch == '*') {
                ch = 0;
            }
        }
        g.occ = 0;
        for (int sq = 0; sq < 64; ++sq) {
            if (g.c[sq]) {
                g.occ |= 1ull << sq;
            }
        }

        if (!load(g, white_push)) {
            return false;
        }
        const Code push = Code(start * 8 + f, dest * 8 + f);
        chess::Movelist legal;
        chess::movegen::legalmoves(legal, scratch_);
        for (const chess::Move m : legal) {
            if (Code::of(m) == push) {
                scratch_.makeMove(m);  // the library records the en passant square: an enemy pawn is adjacent
                ep_file_ = f;
                // see build_ep_hard: a push allowed in an impossible double check leaves the king attacked
                return !scratch_.isAttacked(scratch_.kingSq(~scratch_.sideToMove()), scratch_.sideToMove());
            }
        }
        return false;
    }

    // ------------------------------------------------------------------ hard position builders
    //
    // Random play and random boards rarely reach the positions in which a model that has only learned the common
    // cases goes wrong: double checks, several pinned pieces, en passant with a check or a pin, castling that a
    // rook on the back rank makes illegal. These builders make them on purpose. Like the other builders they only
    // propose positions; the labels come from the rules.

    static char as_color(const char piece, const bool white) {
        return white ? piece : static_cast<char>(piece - 'A' + 'a');
    }

    // The squares from `from` in direction d (0-3 straight, 4-7 diagonal), the nearest first, up to the edge.
    static int ray_squares(const int from, const int d, std::array<int, 7>& ray) {
        static const int dx[8] = {1, -1, 0, 0, 1, 1, -1, -1};
        static const int dy[8] = {0, 0, 1, -1, 1, -1, 1, -1};
        int len                = 0;
        for (int step = 1; step < 8; ++step) {
            const int f = (from & 7) + dx[d] * step, r = (from >> 3) + dy[d] * step;
            if (f < 0 || f > 7 || r < 0 || r > 7) {
                break;
            }
            ray[len++] = r * 8 + f;
        }
        return len;
    }

    // How many (non-marker) pieces of the given colour are on the grid.
    static int count_color(const Grid& g, const bool white) {
        int n = 0;
        for (const char ch : g.c) {
            if (ch == 0 || ch == '*') {
                continue;
            }
            const bool upper = ch >= 'A' && ch <= 'Z';
            if (upper == white) {
                ++n;
            }
        }
        return n;
    }

    // '*' marks squares that must stay empty while pieces are added to a grid; this turns the marks into empty squares.
    static void clear_markers(Grid& g) {
        g.occ = 0;
        for (int sq = 0; sq < 64; ++sq) {
            if (g.c[sq] == '*') {
                g.c[sq] = 0;
            }
            if (g.c[sq]) {
                g.occ |= 1ull << sq;
            }
        }
    }

    // A king of the given colour on a random empty square at least two steps from `other`.
    bool place_king_away(Grid& g, const int other, const bool white) {
        for (int t = 0; t < 50; ++t) {
            const int sq = static_cast<int>(rng_.below(64));
            if (g.empty(sq) && chebyshev(sq, other) >= 2) {
                g.put(sq, white ? 'K' : 'k');
                return true;
            }
        }
        return false;
    }

    // Puts a piece that checks the king of colour `white` on `king`. Type 0: rook or queen, 1: bishop or queen,
    // 2: knight, 3: pawn.
    bool place_checker(Grid& g, const int king, const bool white, const int type) {
        if (type <= 1) {
            std::array<int, 7> ray;
            const int len = ray_squares(king, type == 0 ? rng_.range(0, 3) : rng_.range(4, 7), ray);
            if (len == 0) {
                return false;
            }
            const int sq = ray[rng_.below(static_cast<std::uint32_t>(len))];
            if (!g.empty(sq)) {
                return false;
            }
            g.put(sq, as_color(rng_.chance(0.3) ? 'Q' : (type == 0 ? 'R' : 'B'), !white));
            return true;
        }
        const int file = king & 7, rank = king >> 3;
        if (type == 2) {
            static const int jump[8][2] = {{1, 2}, {2, 1}, {-1, 2}, {-2, 1}, {1, -2}, {2, -1}, {-1, -2}, {-2, -1}};
            const int first             = static_cast<int>(rng_.below(8));
            for (int i = 0; i < 8; ++i) {
                const int f = file + jump[(first + i) & 7][0], r = rank + jump[(first + i) & 7][1];
                if (f >= 0 && f <= 7 && r >= 0 && r <= 7 && g.empty(r * 8 + f)) {
                    g.put(r * 8 + f, as_color('N', !white));
                    return true;
                }
            }
            return false;
        }
        // an enemy pawn attacks towards its own promotion side: a black pawn above a white king, a white one below
        const int pawn_rank = white ? rank + 1 : rank - 1;
        const int pawn_file = file + (rng_.chance(0.5) ? 1 : -1);
        if (pawn_rank < 1 || pawn_rank > 6 || pawn_file < 0 || pawn_file > 7 || !g.empty(pawn_rank * 8 + pawn_file)) {
            return false;
        }
        g.put(pawn_rank * 8 + pawn_file, as_color('P', !white));
        return true;
    }

    // The side to move is in check from two different kinds of piece. Only king moves are legal, and capturing or
    // blocking one of the checkers does not help. Two checkers of the same kind are avoided on purpose: the library
    // mishandles them and they cannot occur in a game (see library_handles_checks).
    bool build_double_check() {
        Grid g;
        const bool white = rng_.chance(0.5);  // the side in check
        const int king   = static_cast<int>(rng_.below(64));
        g.put(king, as_color('K', white));

        const int first = rng_.range(0, 3);
        int second      = rng_.range(0, 2);
        if (second >= first) {
            ++second;
        }
        if (!place_checker(g, king, white, first) || !place_checker(g, king, white, second) ||
            !place_king_away(g, king, !white)) {
            return false;
        }
        const int n = rng_.range(2, 7);  // mostly defenders: pieces that could capture or block one of the checkers
        for (int i = 0; i < n; ++i) {
            place_random_piece(g, rng_.chance(0.65) ? white : !white);
        }
        return load(g, white) && scratch_.checkers().count() == 2;
    }

    // Two pieces of the side to move are pinned to its king along two different lines, each of them may only move
    // along its own line. Sometimes a knight gives check as well, which a pinned piece cannot capture.
    bool build_double_pin() {
        Grid g;
        const bool white = rng_.chance(0.5);
        const int king   = static_cast<int>(rng_.below(64));
        g.put(king, as_color('K', white));

        const int first = rng_.range(0, 7);
        int second      = rng_.range(0, 6);
        if (second >= first) {
            ++second;
        }
        for (const int d : {first, second}) {
            std::array<int, 7> ray;
            const int len = ray_squares(king, d, ray);
            if (len < 2) {
                return false;
            }
            const int i       = rng_.range(0, len - 2);
            const int j       = rng_.range(i + 1, len - 1);
            const char own    = "PNBBRRQQ"[rng_.below(8)];
            const char pinner = rng_.chance(0.3) ? 'Q' : (d < 4 ? 'R' : 'B');
            if (own == 'P' && ((ray[i] >> 3) == 0 || (ray[i] >> 3) == 7)) {
                return false;
            }
            g.put(ray[i], as_color(own, white));
            g.put(ray[j], as_color(pinner, !white));
            for (int step = 0; step < j; ++step) {
                if (g.empty(ray[step])) {
                    g.put(ray[step], '*');  // nothing may land between the king and the pinner
                }
            }
        }
        if (rng_.chance(0.25) && !place_checker(g, king, white, 2)) {
            return false;
        }
        if (!place_king_away(g, king, !white)) {
            return false;
        }
        const int n = rng_.range(0, 4);
        for (int i = 0; i < n; ++i) {
            place_random_piece(g, rng_.chance(0.5));
        }
        clear_markers(g);
        return load(g, white);
    }

    // En passant positions that are hard to judge. Either the double push gives check, so that the capture is one
    // of the ways out of it, or the capturing pawn is pinned, so that the capture is legal only along the pin line.
    bool build_ep_hard() {
        Grid g;
        const bool white_push = rng_.chance(0.5);
        const int dir         = white_push ? 1 : -1;
        const int f           = static_cast<int>(rng_.below(8));
        const int start       = white_push ? 1 : 6;
        const int mid         = start + dir;
        const int dest        = start + 2 * dir;
        const int fe          = f + (rng_.chance(0.5) ? 1 : -1);
        if (fe < 0 || fe > 7) {
            return false;
        }
        g.put(start * 8 + f, as_color('P', white_push));
        g.put(mid * 8 + f, '*');
        g.put(dest * 8 + f, '*');
        const int capturer = dest * 8 + fe;
        g.put(capturer, as_color('P', !white_push));

        int enemy_king = -1;
        if (rng_.chance(0.5)) {
            // the pushed pawn attacks the enemy king: it stands one rank beyond the pawn, a file to the side
            const int kf = f + (rng_.chance(0.5) ? 1 : -1);
            if (kf < 0 || kf > 7) {
                return false;
            }
            enemy_king = (dest + dir) * 8 + kf;
            g.put(enemy_king, as_color('K', !white_push));
        } else {
            // the capturing pawn is pinned along a file or a diagonal: the king on one side of it, a slider of the
            // pusher on the other
            static const int lines[3][2] = {{2, 3}, {4, 7}, {5, 6}};
            const int* line              = lines[rng_.below(3)];
            const int swap               = rng_.chance(0.5) ? 1 : 0;
            std::array<int, 7> toward_king, toward_pinner;
            const int king_len   = ray_squares(capturer, line[swap], toward_king);
            const int pinner_len = ray_squares(capturer, line[1 - swap], toward_pinner);
            if (king_len < 1 || pinner_len < 1) {
                return false;
            }
            const int a = rng_.range(1, king_len), b = rng_.range(1, pinner_len);
            const std::array<int, 7>* rays[2] = {&toward_king, &toward_pinner};
            const int distance[2]             = {a, b};
            for (int side = 0; side < 2; ++side) {
                for (int step = 0; step < distance[side]; ++step) {
                    const int sq = (*rays[side])[step];
                    if (step + 1 < distance[side] && g.c[sq] == '*') {
                        continue;  // the square of the en passant capture is on the line and stays empty
                    }
                    if (!g.empty(sq)) {
                        return false;
                    }
                    g.put(sq, '*');
                }
            }
            enemy_king       = toward_king[a - 1];
            const int pinner = toward_pinner[b - 1];
            g.put(enemy_king, as_color('K', !white_push));
            const bool straight = line[0] < 4;
            g.put(pinner, as_color(rng_.chance(0.3) ? 'Q' : (straight ? 'R' : 'B'), white_push));
        }
        if (!place_king_away(g, enemy_king, white_push)) {
            return false;
        }
        const int n = rng_.range(0, 4);
        for (int i = 0; i < n; ++i) {
            place_random_piece(g, rng_.chance(0.5));
        }
        clear_markers(g);
        if (!load(g, white_push)) {
            return false;
        }
        const Code push = Code(start * 8 + f, dest * 8 + f);
        chess::Movelist legal;
        chess::movegen::legalmoves(legal, scratch_);
        for (const chess::Move m : legal) {
            if (Code::of(m) == push) {
                scratch_.makeMove(m);  // the library records the en passant square: an enemy pawn is adjacent
                ep_file_ = f;
                // A push that the library allowed while the king was in an impossible double check (see
                // library_handles_checks) leaves the pusher's king attacked: not a position of any game.
                return !scratch_.isAttacked(scratch_.kingSq(~scratch_.sideToMove()), scratch_.sideToMove());
            }
        }
        return false;
    }

    // Chess960 castling in which an enemy rook or queen on the back rank pins the castling rook along the
    // back rank: while the rook is there it shields the squares behind it, so the king is not in check, and
    // once it has moved the king's destination is attacked. The castle is illegal because the king would end
    // in check (KS_CASTLING). The attacker stands beyond every square the castle uses, and everything between
    // the attacker, the king, the rook and their destinations is empty. Needs a start position in which there
    // is room for the attacker outside the rook and the king's destination.
    bool build_castle_hard() {
        const std::string fen = chess960_fen(pick_start());
        Grid g                = grid_from_placement(fen.substr(0, fen.find(' ')));
        const bool white      = rng_.chance(0.5);
        const int base        = white ? 0 : 56;

        int king_file = -1;
        std::array<int, 2> rook_file{-1, -1};  // queen side, king side
        for (int f = 0; f < 8; ++f) {
            if (g.c[base + f] == as_color('K', white)) {
                king_file = f;
            }
        }
        for (int f = 0; f < 8; ++f) {
            if (g.c[base + f] == as_color('R', white)) {
                rook_file[f < king_file ? 0 : 1] = f;
            }
        }
        const int side = rng_.range(0, 1);
        const int rf   = rook_file[side];
        if (rf < 0) {
            return false;
        }
        const int king_dest = side == 0 ? 2 : 6, rook_dest = side == 0 ? 3 : 5;
        // Beyond the rook and the king's destination: an attacker on a square the castle uses would make it
        // illegal for another reason (a blocked path), and one between the king's destination and the rook
        // would not attack the destination. The rook is on the outside of the king, so these are all the
        // squares beyond every square of the castle.
        const int inner = side == 0 ? std::min(rf, king_dest) : std::max(rf, king_dest);
        if (side == 0 ? inner < 1 : inner > 6) {
            return false;  // no room for the attacker
        }
        const int attacker = side == 0 ? rng_.range(0, inner - 1) : rng_.range(inner + 1, 7);
        const int lo       = std::min({king_file, rf, king_dest, rook_dest, attacker});
        const int hi       = std::max({king_file, rf, king_dest, rook_dest, attacker});
        const int other    = rook_file[1 - side];
        if (other >= lo && other <= hi) {
            // the other rook would be on the path or on the attacker's line; silently removing it would
            // lose a rook the position is supposed to keep
            return false;
        }
        for (int f = lo; f <= hi; ++f) {
            if (f != king_file && f != rf && f != other) {
                g.remove(base + f);  // the path is free, and so is the line between the attacker and the rook
            }
        }
        // the enemy slider is an extra enemy piece: prune one enemy pawn so the enemy stays within 16 pieces
        const int enemy_pawn_rank = white ? 6 : 1;
        const int enemy_pawn      = white ? 'p' : 'P';
        std::vector<int> enemy_pawns;
        for (int f = 0; f < 8; ++f) {
            const int sq = enemy_pawn_rank * 8 + f;
            if (g.c[sq] == enemy_pawn) {
                enemy_pawns.push_back(sq);
            }
        }
        if (enemy_pawns.empty()) {
            return false;
        }
        g.remove(enemy_pawns[rng_.below(static_cast<std::uint32_t>(enemy_pawns.size()))]);

        g.put(base + attacker, as_color(rng_.chance(0.5) ? 'R' : 'Q', !white));
        for (int f = lo; f <= hi; ++f) {
            if (g.empty(base + f)) {
                g.put(base + f, '*');
            }
        }

        // a few extras, but never with more than 16 pieces a side
        int stm_left = 16 - count_color(g, white);
        int opp_left = 16 - count_color(g, !white);
        const int n  = rng_.range(0, 3);
        for (int i = 0; i < n; ++i) {
            const bool extra_white = rng_.chance(0.5);
            if (extra_white == white) {
                if (stm_left <= 0) {
                    continue;
                }
                --stm_left;
            } else {
                if (opp_left <= 0) {
                    continue;
                }
                --opp_left;
            }
            if (!place_random_piece(g, extra_white)) {
                if (extra_white == white) {
                    ++stm_left;
                } else {
                    ++opp_left;
                }
            }
        }
        clear_markers(g);

        std::string castling(1, static_cast<char>((white ? 'A' : 'a') + rf));
        if (other >= 0 && g.c[base + other] == as_color('R', white) && rng_.chance(0.5)) {  // not removed above
            castling += static_cast<char>((white ? 'A' : 'a') + other);
        }
        if (!load(g, white, castling)) {
            return false;
        }
        // the intended scenario: the king is not in check, and the target castle is illegal because of the
        // back-rank attacker (the extras must not make the castle illegal for a different reason)
        if (scratch_.inCheck()) {
            return false;
        }
        const chess::Square king_sq(base + king_file);
        const chess::Square rook_sq(base + rf);
        chess::Movelist legal;
        chess::movegen::legalmoves(legal, scratch_);
        for (const chess::Move m : legal) {
            if (m.typeOf() == chess::Move::CASTLING && m.from() == king_sq && m.to() == rook_sq) {
                return false;
            }
        }
        return true;
    }

    // A position in which the side to move has no legal move: a position with a heavily armed side plus one
    // mating (or stalemating) move for it. Mates and stalemates live near the edges, so the defending king
    // is often placed there and the attacking king close by.
    bool build_terminal() {
        Grid g;
        const bool white = rng_.chance(0.5);  // the side that delivers
        auto lower       = [](char ch) { return static_cast<char>(ch - 'A' + 'a'); };

        int dk = static_cast<int>(rng_.below(64));
        if (rng_.chance(terminal_edge_p)) {
            const int e = static_cast<int>(rng_.below(28));  // the 28 edge squares
            const int t = e % 7;
            dk          = e < 7 ? t : (e < 14 ? 56 + t : (e < 21 ? (t + 1) * 8 : (t + 1) * 8 + 7));
        }
        g.put(dk, white ? 'k' : 'K');

        int ak = -1;
        for (int t = 0; t < 50 && ak < 0; ++t) {
            const int sq = rng_.chance(0.6) ? near_square(dk, 3) : static_cast<int>(rng_.below(64));
            if (g.empty(sq) && chebyshev(sq, dk) >= 2) {
                ak = sq;
            }
        }
        if (ak < 0) {
            return false;
        }
        g.put(ak, white ? 'K' : 'k');

        const int heavy = rng_.range(1, 2);
        for (int i = 0; i < heavy; ++i) {
            const char ch = "QQRRBN"[rng_.below(6)];
            for (int t = 0; t < 20; ++t) {
                const int sq = static_cast<int>(rng_.below(64));
                if (g.empty(sq)) {
                    g.put(sq, white ? ch : lower(ch));
                    break;
                }
            }
        }
        const int more = rng_.range(0, 3);
        for (int i = 0; i < more; ++i) {
            place_random_piece(g, rng_.chance(terminal_defender_p) ? !white : white);
        }
        if (!load(g, white)) {
            return false;
        }

        chess::Movelist moves, replies;
        chess::movegen::legalmoves(moves, scratch_);
        std::array<chess::Move, 64> terminal;
        int count = 0;
        for (const chess::Move m : moves) {
            scratch_.makeMove(m);
            chess::movegen::legalmoves(replies, scratch_);
            const bool none = replies.empty();
            scratch_.unmakeMove(m);
            if (none && count < 64) {
                terminal[count++] = m;
            }
        }
        if (!count) {
            return false;
        }
        const chess::Move m = terminal[rng_.below(count)];
        ep_file_            = double_push_file(scratch_, m);
        scratch_.makeMove(m);
        // see build_ep_hard: a move allowed in an impossible double check leaves the mover's king attacked
        return !scratch_.isAttacked(scratch_.kingSq(~scratch_.sideToMove()), scratch_.sideToMove());
    }

    double terminal_edge_p     = 0.75;
    double terminal_defender_p = 0.45;
};

// ---------------------------------------------------------------------------------------------
// A whole dataset, split into a fixed number of partitions that the threads take from a queue.
//
// The partitions depend only on the job, not on the number of threads, so the output is byte-identical with any
// number of threads: with fewer threads the partitions simply run one after another. Every partition is a Shard with
// its own seed and its own share of every legal kind. A record that an earlier partition (in partition order) already
// made is taken back and the partition makes a replacement, until no record occurs twice.
// ---------------------------------------------------------------------------------------------
constexpr int MAX_PARTITIONS = 64;

struct Dataset {
    std::vector<Example> examples;  // partition after partition, not shuffled
    Stats stats;
    int partitions = 0;
};

// `job` describes the whole dataset: kind_quota (or kind_target and the weights) is the total of all partitions, and
// job.seed the seed of the whole. Uses at most `threads` threads.
inline Dataset generate_dataset(const Config& job, const int threads) {
    const bool explicit_quota =
        std::any_of(job.kind_quota.begin(), job.kind_quota.end(), [](const std::uint64_t n) { return n > 0; });
    const KindQuota quota = explicit_quota ? job.kind_quota : job.weights.quota(job.kind_target);
    std::uint64_t total   = 0;
    for (const std::uint64_t n : quota) {
        total += n;
    }
    if (total == 0) {
        throw std::invalid_argument("the weights leave no examples");
    }
    const int parts = static_cast<int>(std::min<std::uint64_t>(MAX_PARTITIONS, total));  // every partition gets work

    // One calibration and one fit of the cells for the whole dataset. Fitting every partition on its own would round
    // every small partition the same way and could leave whole reasons out of a small dataset.
    std::vector<double> supply;
    std::vector<std::uint64_t> cells(static_cast<std::size_t>(NUM_KINDS) * NUM_REASONS);
    {
        Config probe     = job;
        probe.kind_quota = quota;
        probe.verbose    = false;
        probe.seed       = job.seed ^ 0x5DEECE66Dull;
        const Shard whole(probe);
        supply = whole.supply_;
        for (int k = 0; k < NUM_KINDS; ++k) {
            std::uint64_t row = 0;
            for (int r = 0; r < NUM_REASONS; ++r) {
                cells[k * NUM_REASONS + r] = whole.quota_[k][r];
                row += whole.quota_[k][r];
            }
            if (row != quota[k]) {
                throw std::runtime_error(std::string("no source can supply legal kind ") + kind_name(k));
            }
        }
    }

    // Every cell is shared out evenly; what does not divide goes round robin over the partitions, continuing from
    // cell to cell, so that the partitions differ by at most one example in all.
    const auto n = static_cast<std::uint64_t>(parts);
    std::vector<std::vector<std::uint64_t>> part_cells(parts, std::vector<std::uint64_t>(cells.size()));
    std::uint64_t turn = 0;
    for (std::size_t c = 0; c < cells.size(); ++c) {
        for (int p = 0; p < parts; ++p) {
            part_cells[p][c] = cells[c] / n;
        }
        for (std::uint64_t extra = 0; extra < cells[c] % n; ++extra, ++turn) {
            ++part_cells[turn % n][c];
        }
    }

    auto partition_config = [&](const int p) {
        Config cfg     = job;
        cfg.cell_quota = part_cells[p];
        cfg.seed       = job.seed * 0x9E3779B97F4A7C15ull + static_cast<std::uint64_t>(p) * 0xD1B54A32D192ED03ull + 1;
        cfg.verbose    = job.verbose && p == 0;
        cfg.supply     = supply;
        return cfg;
    };

    std::vector<std::unique_ptr<Shard>> shards(parts);
    std::vector<std::vector<Example>> out(parts);

    auto run_partitions = [&](const std::vector<int>& todo) {
        std::atomic<std::size_t> next{0};
        auto work = [&] {
            for (std::size_t i; (i = next++) < todo.size();) {
                const int p = todo[i];
                if (!shards[p]) {
                    shards[p] = std::make_unique<Shard>(partition_config(p));
                }
                shards[p]->run(out[p]);
            }
        };
        const int n = std::max(1, std::min(threads, static_cast<int>(todo.size())));
        std::vector<std::thread> pool;
        for (int t = 1; t < n; ++t) {
            pool.emplace_back(work);
        }
        work();
        for (auto& th : pool) {
            th.join();
        }
    };

    std::vector<int> todo(parts);
    std::iota(todo.begin(), todo.end(), 0);
    std::unordered_set<std::uint64_t> kept;      // hashes of the records kept so far, from all partitions
    std::vector<std::size_t> checked(parts, 0);  // records of out[p] already compared with `kept`
    while (!todo.empty()) {
        run_partitions(todo);
        todo.clear();
        for (int p = 0; p < parts; ++p) {  // in partition order, whatever order the threads finished in
            std::vector<Example>& examples     = out[p];
            std::vector<std::uint8_t>& sources = shards[p]->sources_;
            std::size_t write                  = checked[p];
            for (std::size_t read = checked[p]; read < examples.size(); ++read) {
                if (kept.insert(Shard::hash_example(examples[read])).second) {
                    examples[write] = examples[read];
                    sources[write]  = sources[read];
                    ++write;
                } else {
                    shards[p]->forget(examples[read], sources[read]);
                }
            }
            if (write < examples.size()) {
                examples.resize(write);
                sources.resize(write);
                todo.push_back(p);
            }
            checked[p] = write;
        }
    }

    Dataset d;
    d.partitions = parts;
    d.examples.reserve(total);
    for (int p = 0; p < parts; ++p) {
        d.examples.insert(d.examples.end(), out[p].begin(), out[p].end());
        std::vector<Example>().swap(out[p]);
        d.stats.merge(shards[p]->stats());
    }
    return d;
}

}  // namespace cr
