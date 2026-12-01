#pragma once
#include <array>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>

#include "chess-rules/rules.hpp"

namespace cr {

template <std::size_t N>
constexpr std::array<double, N> ones() {
    std::array<double, N> a{};
    for (auto& x : a) {
        x = 1.0;
    }
    return a;
}

using KindQuota = std::array<std::uint64_t, NUM_KINDS>;

// How large each bucket is, relative to the others. A legal kind of weight 2 gets twice the examples of a kind of
// weight 1 (samples-per-kind is the size of a bucket of weight 1), a weight of 0 removes the bucket. The weights of
// the illegal reasons are shares of the total: a reason of weight 3 gets three times as many examples as one of
// weight 1, as far as the sources can supply them (the generator reports what it could not).
struct Weights {
    std::array<double, NUM_KINDS> kinds     = ones<NUM_KINDS>();
    std::array<double, NUM_REASONS> reasons = ones<NUM_REASONS>();

    // Sets one weight by name, for example set("kind", "pawn_double", 2). Throws std::invalid_argument for a name that
    // does not exist (the message lists the valid ones) and for a weight that is negative or not a finite number.
    void set(const std::string& group, const std::string& name, double value) {
        if (!std::isfinite(value) || value < 0) {
            throw std::invalid_argument("the weight of " + name + " must be a number >= 0");
        }
        const bool kind = group == "kind";
        if (!kind && group != "reason") {
            throw std::invalid_argument("expected kind or reason, got " + group);
        }
        const int n = kind ? static_cast<int>(NUM_KINDS) : static_cast<int>(NUM_REASONS);
        for (int i = 0; i < n; ++i) {
            if (name == (kind ? kind_name(i) : reason_name(i))) {
                (kind ? kinds[i] : reasons[i]) = value;
                return;
            }
        }
        std::string valid;
        for (int i = 0; i < n; ++i) {
            valid += std::string(valid.empty() ? "" : ", ") + (kind ? kind_name(i) : reason_name(i));
        }
        throw std::invalid_argument("unknown " + group + " '" + name + "', valid: " + valid);
    }

    // "pawn_double=2,castle_queen=0.5": several assignments of the same group, as given on the command line.
    void set_list(const std::string& group, const std::string& list) {
        std::istringstream in(list);
        std::string item;
        while (std::getline(in, item, ',')) {
            const auto eq = item.find('=');
            if (eq == std::string::npos || eq == 0 || eq + 1 == item.size()) {
                throw std::invalid_argument("expected NAME=WEIGHT, got '" + item + "'");
            }
            set(group, item.substr(0, eq), parse_number(item.substr(eq + 1)));
        }
    }

    // One weight per line: `kind pawn_double 2` or `reason ks_pinned 4`. Empty lines and # comments are ignored.
    void load(const std::string& path) {
        std::ifstream in(path);
        if (!in) {
            throw std::invalid_argument("cannot open " + path);
        }
        std::string line;
        for (int number = 1; std::getline(in, line); ++number) {
            line = line.substr(0, line.find('#'));
            std::istringstream words(line);
            std::string group, name, value, extra;
            if (!(words >> group)) {
                continue;
            }
            try {
                if (!(words >> name >> value) || (words >> extra)) {
                    throw std::invalid_argument("expected: kind|reason NAME WEIGHT");
                }
                set(group, name, parse_number(value));
            } catch (const std::invalid_argument& e) {
                throw std::invalid_argument(path + ":" + std::to_string(number) + ": " + e.what());
            }
        }
    }

    // At least one bucket of each kind of bucket must remain.
    void validate() const {
        double kind_sum = 0, reason_sum = 0;
        for (const double w : kinds) {
            kind_sum += w;
        }
        for (const double w : reasons) {
            reason_sum += w;
        }
        if (!(kind_sum > 0) || !(reason_sum > 0)) {
            throw std::invalid_argument("not every weight can be zero");
        }
    }

    bool uniform() const { return kinds == ones<NUM_KINDS>() && reasons == ones<NUM_REASONS>(); }

    // Examples per legal kind: `per_kind` times the weight of the kind, rounded to an integer.
    KindQuota quota(std::uint64_t per_kind) const {
        KindQuota q{};
        for (int k = 0; k < NUM_KINDS; ++k) {
            q[k] = static_cast<std::uint64_t>(std::llround(static_cast<double>(per_kind) * kinds[k]));
        }
        return q;
    }

   private:
    static double parse_number(const std::string& text) {
        std::size_t used = 0;
        double value     = 0;
        try {
            value = std::stod(text, &used);
        } catch (const std::exception&) {
            used = 0;
        }
        if (used == 0 || used != text.size()) {
            throw std::invalid_argument("'" + text + "' is not a number");
        }
        return value;
    }
};

}  // namespace cr
