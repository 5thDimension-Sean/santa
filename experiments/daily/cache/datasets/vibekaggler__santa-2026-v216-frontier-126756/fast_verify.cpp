// Ultra-fast strict C++17 validator for Santa 2026 (The Elf Calculator).
// Uses __int128 arithmetic with explicit overflow guards to match Python exact ints.

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace {

using i128 = __int128;

constexpr size_t kMaxInstructions = 4096;
constexpr size_t kMaxCellBytes = 131072;

struct Puzzle {
    std::string id;
    std::vector<i128> starting_values;
    std::vector<i128> sorted_targets;
    i128 value_limit = 0;
    int registers = 48;
    int lower_bound = 0;
};

struct ErrorInfo {
    std::string puzzle_id;
    int row = 0;
    int step = -1;
    std::string message;
};

std::string i128_to_str(i128 v) {
    if (v == 0) return "0";
    bool neg = v < 0;
    unsigned __int128 uv = neg ? static_cast<unsigned __int128>(-v)
                               : static_cast<unsigned __int128>(v);
    std::string s;
    while (uv > 0) {
        s.push_back(static_cast<char>('0' + (uv % 10)));
        uv /= 10;
    }
    if (neg) s.push_back('-');
    std::reverse(s.begin(), s.end());
    return s;
}

std::string json_escape(const std::string& s) {
    std::string out = "\"";
    for (unsigned char c : s) {
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", c);
                    out += buf;
                } else {
                    out.push_back(static_cast<char>(c));
                }
        }
    }
    out.push_back('"');
    return out;
}

inline void skip_ws(const char*& p, const char* end) {
    while (p < end && (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r')) {
        ++p;
    }
}

bool parse_strict_i128(const char*& p, const char* end, i128& out) {
    if (p >= end) return false;
    bool neg = false;
    if (*p == '-') {
        neg = true;
        ++p;
        if (p >= end) return false;
    }
    if (*p == '0') {
        ++p;
        if (p < end && *p >= '0' && *p <= '9') return false;
        if (p < end && (*p == '.' || *p == 'e' || *p == 'E')) return false;
        out = 0;
        return true;
    }
    if (*p < '1' || *p > '9') return false;
    unsigned __int128 acc = 0;
    const unsigned __int128 max_pos = static_cast<unsigned __int128>(1) << 126;
    while (p < end && *p >= '0' && *p <= '9') {
        unsigned digit = static_cast<unsigned>(*p - '0');
        if (acc > (max_pos - digit) / 10) return false;
        acc = acc * 10 + digit;
        ++p;
    }
    if (p < end && (*p == '.' || *p == 'e' || *p == 'E')) return false;
    out = neg ? -static_cast<i128>(acc) : static_cast<i128>(acc);
    return true;
}

bool parse_strict_nonneg_int(const char*& p, const char* end, int& out) {
    if (p >= end) return false;
    if (*p == '0') {
        ++p;
        if (p < end && ((*p >= '0' && *p <= '9') || *p == '.' || *p == 'e' || *p == 'E')) {
            return false;
        }
        out = 0;
        return true;
    }
    if (*p < '1' || *p > '9') return false;
    long long acc = 0;
    while (p < end && *p >= '0' && *p <= '9') {
        acc = acc * 10 + (*p - '0');
        if (acc > 1000000000LL) return false;
        ++p;
    }
    if (p < end && (*p == '.' || *p == 'e' || *p == 'E')) return false;
    out = static_cast<int>(acc);
    return true;
}

bool parse_int_array(const std::string& s, std::vector<i128>& out, std::string& err) {
    out.clear();
    const char* p = s.data();
    const char* end = p + s.size();
    skip_ws(p, end);
    if (p >= end || *p != '[') {
        err = "expected '[' in integer list";
        return false;
    }
    ++p;
    skip_ws(p, end);
    if (p < end && *p == ']') {
        ++p;
        skip_ws(p, end);
        return p == end;
    }
    while (true) {
        skip_ws(p, end);
        i128 val = 0;
        if (!parse_strict_i128(p, end, val)) {
            err = "invalid integer in list";
            return false;
        }
        out.push_back(val);
        skip_ws(p, end);
        if (p >= end) {
            err = "unterminated integer list";
            return false;
        }
        if (*p == ',') {
            ++p;
            continue;
        }
        if (*p == ']') {
            ++p;
            break;
        }
        err = "unexpected character in integer list";
        return false;
    }
    skip_ws(p, end);
    if (p != end) {
        err = "trailing characters after integer list";
        return false;
    }
    return true;
}

bool parse_op_string(const char*& p, const char* end, char& op_out) {
    if (p >= end || *p != '"') return false;
    ++p;
    if (p >= end) return false;
    char ch = *p++;
    if (ch == '\\') {
        if (p >= end) return false;
        char esc = *p++;
        if (esc == '/') {
            ch = '/';
        } else {
            return false;
        }
    }
    if (ch != '+' && ch != '-' && ch != '*' && ch != '/') return false;
    if (p >= end || *p != '"') return false;
    ++p;
    op_out = ch;
    return true;
}

// Fast RFC 4180 CSV reader over an in-memory file buffer.
class CsvReader {
public:
    explicit CsvReader(std::string data) : data_(std::move(data)) {
        // Strip UTF-8 BOM if present.
        if (data_.size() >= 3 &&
            static_cast<unsigned char>(data_[0]) == 0xEF &&
            static_cast<unsigned char>(data_[1]) == 0xBB &&
            static_cast<unsigned char>(data_[2]) == 0xBF) {
            pos_ = 3;
        }
    }

    bool next_row(std::vector<std::string>& fields, std::string& err) {
        fields.clear();
        if (pos_ >= data_.size()) return false;

        while (true) {
            std::string field;
            if (pos_ < data_.size() && data_[pos_] == '"') {
                ++pos_;
                while (true) {
                    size_t q = data_.find('"', pos_);
                    if (q == std::string::npos) {
                        err = "unterminated quoted CSV field";
                        return false;
                    }
                    field.append(data_, pos_, q - pos_);
                    pos_ = q + 1;
                    if (pos_ < data_.size() && data_[pos_] == '"') {
                        field.push_back('"');
                        ++pos_;
                    } else {
                        break;
                    }
                }
                if (pos_ < data_.size() && data_[pos_] != ',' &&
                    data_[pos_] != '\n' && data_[pos_] != '\r') {
                    err = "unexpected character after closing quote in CSV";
                    return false;
                }
            } else {
                size_t start = pos_;
                while (pos_ < data_.size() && data_[pos_] != ',' &&
                       data_[pos_] != '\n' && data_[pos_] != '\r') {
                    if (data_[pos_] == '"') {
                        err = "unescaped quote in CSV field";
                        return false;
                    }
                    ++pos_;
                }
                field.assign(data_, start, pos_ - start);
            }

            fields.push_back(std::move(field));

            if (pos_ >= data_.size()) {
                return true;
            }
            if (data_[pos_] == ',') {
                ++pos_;
                continue;
            }
            if (data_[pos_] == '\r') {
                ++pos_;
                if (pos_ < data_.size() && data_[pos_] == '\n') ++pos_;
                return true;
            }
            if (data_[pos_] == '\n') {
                ++pos_;
                return true;
            }
        }
    }

private:
    std::string data_;
    size_t pos_ = 0;
};

bool read_file_bytes(const std::string& path, std::string& out, std::string& err) {
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs) {
        err = "cannot open file: " + path;
        return false;
    }
    std::streamsize sz = ifs.tellg();
    if (sz < 0) {
        err = "failed to stat file: " + path;
        return false;
    }
    out.resize(static_cast<size_t>(sz));
    ifs.seekg(0, std::ios::beg);
    if (sz > 0 && !ifs.read(&out[0], sz)) {
        err = "failed reading file: " + path;
        return false;
    }
    return true;
}

bool load_puzzles(const std::string& path,
                  std::vector<Puzzle>& puzzles,
                  std::unordered_map<std::string, size_t>& id_to_idx,
                  std::string& err) {
    std::string bytes;
    if (!read_file_bytes(path, bytes, err)) return false;

    CsvReader reader(std::move(bytes));
    std::vector<std::string> header;
    if (!reader.next_row(header, err)) {
        if (err.empty()) err = "empty puzzles CSV";
        return false;
    }

    int id_col = -1, sv_col = -1, tg_col = -1, vl_col = -1, reg_col = -1;
    for (int i = 0; i < static_cast<int>(header.size()); ++i) {
        if (header[i] == "id") id_col = i;
        else if (header[i] == "starting_values") sv_col = i;
        else if (header[i] == "targets") tg_col = i;
        else if (header[i] == "value_limit") vl_col = i;
        else if (header[i] == "registers") reg_col = i;
    }
    if (id_col < 0 || sv_col < 0 || tg_col < 0 || vl_col < 0 || reg_col < 0) {
        err = "missing required columns in puzzles CSV";
        return false;
    }

    std::vector<std::string> row;
    int row_num = 1;
    while (reader.next_row(row, err)) {
        ++row_num;
        if (row.size() != header.size()) {
            err = "column count mismatch at puzzles row " + std::to_string(row_num);
            return false;
        }
        Puzzle p;
        p.id = row[id_col];
        if (id_to_idx.count(p.id)) {
            err = "duplicate puzzle id in puzzles CSV: " + p.id;
            return false;
        }

        const std::string& vl_str = row[vl_col];
        const char* vp = vl_str.data();
        if (!parse_strict_i128(vp, vp + vl_str.size(), p.value_limit) ||
            vp != vl_str.data() + vl_str.size() || p.value_limit <= 0) {
            err = "invalid value_limit for puzzle " + p.id;
            return false;
        }

        const std::string& reg_str = row[reg_col];
        const char* rp = reg_str.data();
        if (!parse_strict_nonneg_int(rp, rp + reg_str.size(), p.registers) ||
            rp != reg_str.data() + reg_str.size() || p.registers <= 0) {
            err = "invalid registers for puzzle " + p.id;
            return false;
        }

        if (!parse_int_array(row[sv_col], p.starting_values, err)) {
            err = "invalid starting_values for " + p.id + ": " + err;
            return false;
        }
        std::vector<i128> targets;
        if (!parse_int_array(row[tg_col], targets, err)) {
            err = "invalid targets for " + p.id + ": " + err;
            return false;
        }
        std::sort(targets.begin(), targets.end());
        targets.erase(std::unique(targets.begin(), targets.end()), targets.end());

        std::vector<i128> sv_sorted = p.starting_values;
        std::sort(sv_sorted.begin(), sv_sorted.end());
        int lb = 0;
        for (i128 t : targets) {
            if (!std::binary_search(sv_sorted.begin(), sv_sorted.end(), t)) {
                ++lb;
            }
        }
        p.lower_bound = lb;
        p.sorted_targets = std::move(targets);

        id_to_idx[p.id] = puzzles.size();
        puzzles.push_back(std::move(p));
    }
    return err.empty();
}

bool validate_one_program(const Puzzle& p,
                          const std::string& cell,
                          std::vector<i128>& regs,
                          std::vector<uint8_t>& defined,
                          std::vector<uint8_t>& hit,
                          size_t& out_instrs,
                          int& err_step,
                          std::string& err_msg) {
    out_instrs = 0;
    err_step = -1;

    if (cell.size() > kMaxCellBytes) {
        err_msg = "program cell is " + std::to_string(cell.size()) +
                  " bytes, exceeds limit " + std::to_string(kMaxCellBytes);
        return false;
    }

    if (static_cast<int>(p.starting_values.size()) > p.registers) {
        err_msg = "starting_values count exceeds registers";
        return false;
    }

    const int nreg = p.registers;
    regs.assign(static_cast<size_t>(nreg), 0);
    defined.assign(static_cast<size_t>(nreg), 0);

    const size_t ntargets = p.sorted_targets.size();
    hit.assign(ntargets, 0);
    size_t remaining = ntargets;

    const i128 limit = p.value_limit;
    const i128 min_t = ntargets > 0 ? p.sorted_targets.front() : 0;
    const i128 max_t = ntargets > 0 ? p.sorted_targets.back() : -1;

    for (size_t k = 0; k < p.starting_values.size(); ++k) {
        i128 v = p.starting_values[k];
        if (v <= 0 || v > limit) {
            err_msg = "invalid starting value";
            return false;
        }
        regs[k] = v;
        defined[k] = 1;
        if (remaining > 0 && v >= min_t && v <= max_t) {
            auto it = std::lower_bound(p.sorted_targets.begin(), p.sorted_targets.end(), v);
            if (it != p.sorted_targets.end() && *it == v) {
                size_t tidx = static_cast<size_t>(it - p.sorted_targets.begin());
                if (!hit[tidx]) {
                    hit[tidx] = 1;
                    --remaining;
                }
            }
        }
    }

    const char* cur = cell.data();
    const char* end = cur + cell.size();
    skip_ws(cur, end);
    if (cur >= end || *cur != '[') {
        err_msg = "program JSON must start with '['";
        return false;
    }
    ++cur;
    skip_ws(cur, end);

    size_t step = 0;
    if (cur < end && *cur == ']') {
        ++cur;
    } else {
        while (true) {
            skip_ws(cur, end);
            if (step >= kMaxInstructions) {
                err_step = static_cast<int>(step);
                err_msg = "program exceeds 4096 instructions";
                return false;
            }
            if (cur >= end || *cur != '[') {
                err_step = static_cast<int>(step);
                err_msg = "expected '[' for instruction";
                return false;
            }
            ++cur;
            skip_ws(cur, end);

            char op = 0;
            if (!parse_op_string(cur, end, op)) {
                err_step = static_cast<int>(step);
                err_msg = "invalid operator in instruction";
                return false;
            }

            int idx[3] = {0, 0, 0};
            for (int arg = 0; arg < 3; ++arg) {
                skip_ws(cur, end);
                if (cur >= end || *cur != ',') {
                    err_step = static_cast<int>(step);
                    err_msg = "expected ',' in instruction";
                    return false;
                }
                ++cur;
                skip_ws(cur, end);
                if (!parse_strict_nonneg_int(cur, end, idx[arg])) {
                    err_step = static_cast<int>(step);
                    err_msg = "invalid register index integer";
                    return false;
                }
                if (idx[arg] < 0 || idx[arg] >= nreg) {
                    err_step = static_cast<int>(step);
                    err_msg = "register index out of range";
                    return false;
                }
            }

            skip_ws(cur, end);
            if (cur >= end || *cur != ']') {
                err_step = static_cast<int>(step);
                err_msg = "expected ']' closing instruction";
                return false;
            }
            ++cur;

            const int ri = idx[0];
            const int rj = idx[1];
            const int rd = idx[2];
            if (!defined[static_cast<size_t>(ri)]) {
                err_step = static_cast<int>(step);
                err_msg = "reads undefined register " + std::to_string(ri);
                return false;
            }
            if (!defined[static_cast<size_t>(rj)]) {
                err_step = static_cast<int>(step);
                err_msg = "reads undefined register " + std::to_string(rj);
                return false;
            }

            const i128 a = regs[static_cast<size_t>(ri)];
            const i128 b = regs[static_cast<size_t>(rj)];
            i128 val = 0;
            if (op == '+') {
                if (a > limit - b) {
                    err_step = static_cast<int>(step);
                    err_msg = "addition " + i128_to_str(a) + " + " + i128_to_str(b) +
                              " exceeds value_limit";
                    return false;
                }
                val = a + b;
            } else if (op == '-') {
                if (a <= b) {
                    err_step = static_cast<int>(step);
                    err_msg = "non-positive subtraction " + i128_to_str(a) + " - " + i128_to_str(b);
                    return false;
                }
                val = a - b;
                if (val > limit) {
                    err_step = static_cast<int>(step);
                    err_msg = "subtraction exceeds value_limit";
                    return false;
                }
            } else if (op == '*') {
                if (b > 0 && a > limit / b) {
                    err_step = static_cast<int>(step);
                    err_msg = "multiplication " + i128_to_str(a) + " * " + i128_to_str(b) +
                              " exceeds value_limit";
                    return false;
                }
                val = a * b;
                if (val <= 0 || val > limit) {
                    err_step = static_cast<int>(step);
                    err_msg = "multiplication out of bounds";
                    return false;
                }
            } else {
                if (b <= 0 || a % b != 0) {
                    err_step = static_cast<int>(step);
                    err_msg = "inexact division " + i128_to_str(a) + " / " + i128_to_str(b);
                    return false;
                }
                val = a / b;
                if (val <= 0 || val > limit) {
                    err_step = static_cast<int>(step);
                    err_msg = "division result out of bounds";
                    return false;
                }
            }

            regs[static_cast<size_t>(rd)] = val;
            defined[static_cast<size_t>(rd)] = 1;
            ++step;

            if (remaining > 0 && val >= min_t && val <= max_t) {
                auto it = std::lower_bound(p.sorted_targets.begin(),
                                           p.sorted_targets.end(), val);
                if (it != p.sorted_targets.end() && *it == val) {
                    size_t tidx = static_cast<size_t>(it - p.sorted_targets.begin());
                    if (!hit[tidx]) {
                        hit[tidx] = 1;
                        --remaining;
                    }
                }
            }

            skip_ws(cur, end);
            if (cur >= end) {
                err_step = static_cast<int>(step);
                err_msg = "unterminated program array";
                return false;
            }
            if (*cur == ',') {
                ++cur;
                continue;
            }
            if (*cur == ']') {
                ++cur;
                break;
            }
            err_step = static_cast<int>(step);
            err_msg = "expected ',' or ']' after instruction";
            return false;
        }
    }

    skip_ws(cur, end);
    if (cur != end) {
        err_msg = "trailing characters after program array";
        return false;
    }

    out_instrs = step;
    if (remaining > 0) {
        err_msg = "missing " + std::to_string(remaining) + " target(s)";
        return false;
    }
    return true;
}

struct SubmissionSummary {
    std::string path;
    bool valid = false;
    size_t total_puzzles = 0;
    size_t valid_puzzles = 0;
    size_t invalid_puzzles = 0;
    size_t missing_puzzles = 0;
    size_t extra_puzzles = 0;
    size_t duplicate_puzzles = 0;
    uint64_t total_instructions = 0;
    uint64_t lower_bound_total = 0;
    double elapsed_ms = 0.0;
    std::vector<ErrorInfo> errors;
};

SubmissionSummary validate_submission(
    const std::string& sub_path,
    const std::vector<Puzzle>& puzzles,
    const std::unordered_map<std::string, size_t>& id_to_idx,
    bool allow_extra_cols,
    const std::string& id_col_name,
    const std::string& prog_col_name,
    bool per_puzzle_json) {
    auto t0 = std::chrono::steady_clock::now();
    SubmissionSummary res;
    res.path = sub_path;
    res.total_puzzles = puzzles.size();
    for (const auto& p : puzzles) res.lower_bound_total += static_cast<uint64_t>(p.lower_bound);

    std::string bytes;
    std::string err;
    if (!read_file_bytes(sub_path, bytes, err)) {
        res.errors.push_back({"", 0, -1, err});
        return res;
    }

    CsvReader reader(std::move(bytes));
    std::vector<std::string> header;
    if (!reader.next_row(header, err)) {
        res.errors.push_back({"", 1, -1, err.empty() ? "empty submission CSV" : err});
        return res;
    }

    int id_col = -1;
    int prog_col = -1;
    for (int i = 0; i < static_cast<int>(header.size()); ++i) {
        if (header[i] == id_col_name) id_col = i;
        else if (header[i] == prog_col_name) prog_col = i;
    }
    if (id_col < 0 || prog_col < 0 || id_col == prog_col) {
        res.errors.push_back({"", 1, -1, "missing id or program column in header"});
        return res;
    }
    if (!allow_extra_cols && header.size() != 2) {
        res.errors.push_back({"", 1, -1, "strict header requires exactly 2 columns"});
        return res;
    }

    std::vector<uint8_t> seen(puzzles.size(), 0);
    std::unordered_set<std::string> seen_extra;
    std::vector<std::string> row;
    std::vector<i128> regs;
    std::vector<uint8_t> defined;
    std::vector<uint8_t> hit;

    int row_num = 1;
    while (reader.next_row(row, err)) {
        ++row_num;
        if (row.size() != header.size()) {
            res.invalid_puzzles++;
            res.errors.push_back({"", row_num, -1, "column count mismatch"});
            continue;
        }
        const std::string& pid = row[static_cast<size_t>(id_col)];
        const std::string& cell = row[static_cast<size_t>(prog_col)];
        auto it = id_to_idx.find(pid);
        if (it == id_to_idx.end()) {
            if (!seen_extra.insert(pid).second) {
                res.duplicate_puzzles++;
            }
            res.extra_puzzles++;
            res.errors.push_back({pid, row_num, -1, "unknown puzzle id"});
            continue;
        }
        size_t pidx = it->second;
        if (seen[pidx]) {
            res.duplicate_puzzles++;
            res.errors.push_back({pid, row_num, -1, "duplicate puzzle id"});
            continue;
        }
        seen[pidx] = 1;

        size_t instrs = 0;
        int err_step = -1;
        std::string err_msg;
        bool ok = validate_one_program(puzzles[pidx], cell, regs, defined, hit,
                                       instrs, err_step, err_msg);
        if (ok) {
            res.valid_puzzles++;
            res.total_instructions += instrs;
            if (per_puzzle_json) {
                std::cout << "{\"id\":" << json_escape(pid)
                          << ",\"valid\":true,\"instructions\":" << instrs
                          << ",\"bytes\":" << cell.size() << "}\n";
            }
        } else {
            res.invalid_puzzles++;
            res.errors.push_back({pid, row_num, err_step, err_msg});
            if (per_puzzle_json) {
                std::cout << "{\"id\":" << json_escape(pid)
                          << ",\"valid\":false,\"instructions\":" << instrs
                          << ",\"bytes\":" << cell.size()
                          << ",\"step\":" << err_step
                          << ",\"error\":" << json_escape(err_msg) << "}\n";
            }
        }
    }
    if (!err.empty()) {
        res.errors.push_back({"", row_num + 1, -1, err});
    }

    for (size_t i = 0; i < puzzles.size(); ++i) {
        if (!seen[i]) {
            res.missing_puzzles++;
            if (res.errors.size() < 20) {
                res.errors.push_back({puzzles[i].id, 0, -1, "missing puzzle id"});
            }
        }
    }

    res.valid = (res.errors.empty() &&
                 res.invalid_puzzles == 0 &&
                 res.missing_puzzles == 0 &&
                 res.extra_puzzles == 0 &&
                 res.duplicate_puzzles == 0 &&
                 res.valid_puzzles == puzzles.size());

    auto t1 = std::chrono::steady_clock::now();
    res.elapsed_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    return res;
}

void print_usage(const char* argv0) {
    std::cerr << "Usage: " << argv0
              << " [--puzzles data/puzzles.csv] [--allow-extra-cols]"
              << " [--id-col id] [--program-col program]"
              << " [--json] [--per-puzzle] <submission.csv> [...]\n";
}

}  // namespace

int main(int argc, char** argv) {
    std::ios::sync_with_stdio(false);
    std::cin.tie(nullptr);

    std::string puzzles_path = "data/puzzles.csv";
    std::string id_col = "id";
    std::string prog_col = "program";
    bool allow_extra_cols = false;
    bool json_out = false;
    bool per_puzzle = false;
    std::vector<std::string> sub_paths;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--puzzles" && i + 1 < argc) {
            puzzles_path = argv[++i];
        } else if (arg == "--id-col" && i + 1 < argc) {
            id_col = argv[++i];
        } else if (arg == "--program-col" && i + 1 < argc) {
            prog_col = argv[++i];
        } else if (arg == "--allow-extra-cols") {
            allow_extra_cols = true;
        } else if (arg == "--json") {
            json_out = true;
        } else if (arg == "--per-puzzle") {
            per_puzzle = true;
        } else if (arg == "--help" || arg == "-h") {
            print_usage(argv[0]);
            return 0;
        } else if (!arg.empty() && arg[0] == '-') {
            std::cerr << "Unknown option: " << arg << "\n";
            print_usage(argv[0]);
            return 2;
        } else {
            sub_paths.push_back(arg);
        }
    }

    if (sub_paths.empty()) {
        print_usage(argv[0]);
        return 2;
    }

    std::vector<Puzzle> puzzles;
    std::unordered_map<std::string, size_t> id_to_idx;
    std::string err;
    if (!load_puzzles(puzzles_path, puzzles, id_to_idx, err)) {
        std::cerr << "Failed loading puzzles from " << puzzles_path << ": " << err << "\n";
        return 2;
    }

    bool all_valid = true;
    if (json_out && !per_puzzle) std::cout << "[\n";
    for (size_t k = 0; k < sub_paths.size(); ++k) {
        SubmissionSummary s = validate_submission(
            sub_paths[k], puzzles, id_to_idx, allow_extra_cols, id_col, prog_col, per_puzzle);
        if (!s.valid) all_valid = false;
        if (per_puzzle) continue;
        if (json_out) {
            std::cout << "  {\"path\":" << json_escape(s.path)
                      << ",\"valid\":" << (s.valid ? "true" : "false")
                      << ",\"total_instructions\":" << s.total_instructions
                      << ",\"valid_puzzles\":" << s.valid_puzzles
                      << ",\"total_puzzles\":" << s.total_puzzles
                      << ",\"invalid_puzzles\":" << s.invalid_puzzles
                      << ",\"missing_puzzles\":" << s.missing_puzzles
                      << ",\"extra_puzzles\":" << s.extra_puzzles
                      << ",\"duplicate_puzzles\":" << s.duplicate_puzzles
                      << ",\"lower_bound_total\":" << s.lower_bound_total
                      << ",\"elapsed_ms\":" << s.elapsed_ms;
            if (!s.errors.empty()) {
                std::cout << ",\"first_error\":{\"id\":" << json_escape(s.errors[0].puzzle_id)
                          << ",\"row\":" << s.errors[0].row
                          << ",\"step\":" << s.errors[0].step
                          << ",\"message\":" << json_escape(s.errors[0].message) << "}";
            }
            std::cout << "}" << (k + 1 < sub_paths.size() ? "," : "") << "\n";
        } else {
            std::cout << (s.valid ? "[VALID] " : "[INVALID] ")
                      << s.path << ": total=" << s.total_instructions
                      << " valid=" << s.valid_puzzles << "/" << s.total_puzzles
                      << " invalid=" << s.invalid_puzzles
                      << " missing=" << s.missing_puzzles
                      << " extra=" << s.extra_puzzles
                      << " dup=" << s.duplicate_puzzles
                      << " lb=" << s.lower_bound_total
                      << " (" << s.elapsed_ms << " ms)\n";
            for (size_t e = 0; e < std::min<size_t>(5, s.errors.size()); ++e) {
                std::cerr << "  ERR id=" << s.errors[e].puzzle_id
                          << " row=" << s.errors[e].row
                          << " step=" << s.errors[e].step
                          << ": " << s.errors[e].message << "\n";
            }
        }
    }
    if (json_out && !per_puzzle) std::cout << "]\n";
    return all_valid ? 0 : 1;
}
