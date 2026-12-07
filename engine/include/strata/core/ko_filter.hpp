// SPDX-License-Identifier: MIT
// include/strata/core/ko_filter.hpp - Eke-Hive 2-stage Korean code-switching logit filter
// (host-only, zero CUDA/HIP dependency; mirrors yepapa-nest/eke-hive token_mask.h + <tool_call> guard).
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <limits>
#include <string>
#include <vector>

namespace strata::core {

constexpr uint8_t kKoBitUncond = 1;
constexpr uint8_t kKoBitKor    = 2;
constexpr uint8_t kKoBitGlue   = 4;
constexpr uint8_t kKoBitEng    = 8;

// Eke-Hive context class bits (matches tools/build_ko_filter_table.py & eke-hive token_mask.h)
constexpr uint8_t kKoCtxKor     = 1;
constexpr uint8_t kKoCtxEnd     = 2;
constexpr uint8_t kKoCtxForeign = 3;
constexpr uint8_t kKoCtxGlue    = 4;
constexpr uint8_t kKoCtxHan     = 8;
constexpr uint8_t kKoCtxLatin   = 16;
constexpr uint8_t kKoCtxOpen    = 32;
constexpr uint8_t kKoCtxClose   = 64;
constexpr uint8_t kKoCtxLine    = 128;

constexpr float kKoDefaultDelta     = 5.0f;
constexpr float kKoDefaultParaDelta = 3.5f;

enum class KoFilterMode : uint8_t {
    off = 0,
    static_only = 1, // unconditional list only (multi-ideograph + kana)
    context = 2,     // full Eke-Hive 2-stage state machine (uncond + kor + glue + eng + para3.5)
};

inline bool parse_ko_filter_mode(const std::string& s, KoFilterMode& out) {
    if (s == "off" || s == "0" || s == "false" || s == "none") { out = KoFilterMode::off; return true; }
    if (s == "static" || s == "static_only" || s == "1") { out = KoFilterMode::static_only; return true; }
    if (s == "context" || s == "auto" || s == "2" || s == "true") { out = KoFilterMode::context; return true; }
    return false;
}

inline const char* ko_filter_mode_name(KoFilterMode m) {
    switch (m) {
        case KoFilterMode::off: return "off";
        case KoFilterMode::static_only: return "static";
        case KoFilterMode::context: return "context";
    }
    return "off";
}

struct KoFilterTable {
    int32_t vocab_size = 0;
    uint32_t vocab_fp32 = 0;   // optional ID-order FNV-1a 32-bit tokenizer fingerprint (header offset 12; 0 = unchecked)
    uint32_t uncond_count = 0;
    uint32_t kor_count = 0;
    uint32_t glue_count = 0;
    uint32_t eng_count = 0;
    std::vector<uint8_t> list_mask; // [vocab_size]: bit0=uncond, bit1=kor, bit2=glue, bit3=eng
    std::vector<uint8_t> ctx_class; // [vocab_size]: Eke-Hive context class bits

    bool loaded() const { return vocab_size > 0 && (int32_t) list_mask.size() == vocab_size && (int32_t) ctx_class.size() == vocab_size; }

    void clear() {
        vocab_size = 0;
        vocab_fp32 = 0;
        uncond_count = kor_count = glue_count = eng_count = 0;
        list_mask.clear();
        ctx_class.clear();
    }

    bool load_file(const std::string& path, int32_t expected_vocab, std::string& err) {
        clear();
        std::ifstream f(path, std::ios::binary);
        if (!f) { err = "ko_filter: cannot open table file: " + path; return false; }
        uint8_t hdr[32];
        if (!f.read(reinterpret_cast<char*>(hdr), sizeof(hdr))) {
            err = "ko_filter: truncated header in " + path;
            return false;
        }
        if (std::memcmp(hdr, "KOFT", 4) != 0) {
            err = "ko_filter: invalid magic (expected KOFT) in " + path;
            return false;
        }
        auto rd32 = [&](size_t off) -> uint32_t {
            uint32_t v = 0;
            std::memcpy(&v, hdr + off, 4);
            return v;
        };
        const uint32_t version = rd32(4);
        const uint32_t file_vocab = rd32(8);
        if (version != 1 || file_vocab == 0 || file_vocab > 2000000u) {
            err = "ko_filter: unsupported version/vocab (" + std::to_string(version) + "/" + std::to_string(file_vocab) + ")";
            return false;
        }
        if (expected_vocab > 0 && (int32_t) file_vocab != expected_vocab) {
            err = "ko_filter: vocab mismatch (table=" + std::to_string(file_vocab) + ", model=" + std::to_string(expected_vocab) + ")";
            return false;
        }
        vocab_fp32 = rd32(12);
        uncond_count = rd32(16);
        kor_count = rd32(20);
        glue_count = rd32(24);
        eng_count = rd32(28);
        list_mask.resize(file_vocab);
        ctx_class.resize(file_vocab);
        if (!f.read(reinterpret_cast<char*>(list_mask.data()), file_vocab) ||
            !f.read(reinterpret_cast<char*>(ctx_class.data()), file_vocab)) {
            clear();
            err = "ko_filter: truncated payload in " + path;
            return false;
        }
        vocab_size = (int32_t) file_vocab;
        return true;
    }
};

struct KoFilterState {
    KoFilterMode mode = KoFilterMode::off;
    float penalty = kKoDefaultDelta;       // Δ for uncond/kor/glue/eng (INFINITY = hard ban on uncond)
    float eng_cap = kKoDefaultDelta;       // shift cap for eng list (0 = off)
    float para_cap = kKoDefaultParaDelta;  // paragraph-start shift cap after Korean prose (0 = off)

    bool in_think = false;
    bool in_tool_call = false;
    int32_t think_start = -1;
    int32_t think_end = -1;
    int32_t tool_start = -1;
    int32_t tool_end = -1;

    const uint8_t* cls = nullptr;
    int32_t n_cls = 0;

    bool kor = false;
    bool kor_eng = false;
    bool kor_prompt = false;
    bool kor_seen = false;
    bool para_eng = false;
    bool para_kor = false;
    bool in_code = false;
    bool foreign = false;
    bool foreign0 = false;
    uint8_t depth = 0;
    uint8_t saved = 0;

    bool enabled() const { return mode != KoFilterMode::off && cls != nullptr && n_cls > 0; }
    bool active() const { return enabled() && !in_think && !in_tool_call; }

    void reset_for_request(KoFilterMode req_mode, const KoFilterTable* table,
                           float req_delta, float req_para_delta,
                           bool req_kor_prompt, bool req_foreign_start,
                           bool starts_in_think,
                           int32_t id_think_start, int32_t id_think_end,
                           int32_t id_tool_start, int32_t id_tool_end) {
        *this = KoFilterState{};
        if (req_mode == KoFilterMode::off || table == nullptr || !table->loaded()) return;
        mode = req_mode;
        penalty = req_delta;
        eng_cap = req_mode == KoFilterMode::context ? std::min(req_delta, kKoDefaultDelta) : 0.0f;
        para_cap = req_mode == KoFilterMode::context ? std::max(0.0f, req_para_delta) : 0.0f;
        cls = table->ctx_class.data();
        n_cls = table->vocab_size;
        think_start = id_think_start;
        think_end = id_think_end;
        tool_start = id_tool_start;
        tool_end = id_tool_end;
        kor_prompt = req_kor_prompt;
        foreign0 = req_foreign_start;
        in_think = starts_in_think;
        in_tool_call = false;
        foreign = starts_in_think ? false : req_foreign_start;
    }

    void feed(int32_t t) {
        if (!enabled()) return;

        // Track <tool_call>...</tool_call> protection span only when both delimiters are known
        if (in_tool_call) {
            if (tool_end >= 0 && t == tool_end) {
                in_tool_call = false;
                kor = kor_eng = para_eng = para_kor = false;
                depth = 0;
            }
            return;
        }
        if (!in_think && tool_start >= 0 && tool_end >= 0 && t == tool_start) {
            in_tool_call = true;
            kor = kor_eng = para_eng = para_kor = false;
            depth = 0;
            return;
        }

        if (mode == KoFilterMode::context && !in_think && t >= 0 && t < n_cls) {
            const uint8_t c = cls[t];
            const uint8_t e = c & 3u;
            const bool is_fence = (e == kKoCtxEnd) && ((c & kKoCtxHan) != 0);
            const bool is_quote = (e == kKoCtxEnd) && ((c & kKoCtxGlue) != 0) && !is_fence;
            const bool was_kor = kor || para_kor;
            if (c & kKoCtxLine) depth = 0;
            if ((c & kKoCtxClose) && depth > 0 && --depth == 0) {
                kor = (saved & 1u) != 0;
                kor_eng = (saved & 2u) != 0;
                foreign = (saved & 4u) != 0;
                para_eng = para_kor = false;
            }
            if (c & kKoCtxOpen) {
                if (depth == 0) saved = (uint8_t) ((kor ? 1u : 0u) | (kor_eng ? 2u : 0u) | (foreign ? 4u : 0u));
                if (depth < 255) ++depth;
            }
            if (is_fence) {
                in_code = !in_code;
                kor = kor_eng = para_eng = para_kor = false;
            } else if (e == kKoCtxKor) {
                kor = true;
                kor_seen = true;
                foreign = false;
                para_eng = para_kor = false;
                kor_eng = (c & kKoCtxLatin) == 0;
            } else if (is_quote) {
                kor_eng = false;
                if (c & kKoCtxLatin) para_eng = false;
            } else {
                if (e == kKoCtxEnd) {
                    kor = kor_eng = false;
                    if ((c & kKoCtxLine) && kor_prompt && kor_seen && was_kor && !foreign && !in_code && depth == 0) {
                        para_eng = true;
                        para_kor = true;
                    } else {
                        para_eng = para_kor = false;
                    }
                } else if (e == kKoCtxForeign) {
                    kor = kor_eng = para_eng = para_kor = false;
                    foreign = true;
                } else if ((c & kKoCtxHan) && !kor && !para_kor) {
                    foreign = true;
                }
                if (c & kKoCtxLatin) {
                    kor_eng = false;
                    para_eng = false;
                }
            }
        }

        if (in_think) {
            if (think_end >= 0 && t == think_end) {
                in_think = false;
                kor = kor_eng = kor_seen = para_eng = para_kor = in_code = false;
                foreign = foreign0;
                depth = 0;
            }
        } else if (think_start >= 0 && t == think_start) {
            in_think = true;
        }
    }

    float ctx_shift(float cap = kKoDefaultDelta) const { return penalty < cap ? penalty : cap; }

    float shift_uncond() const {
        if (!active()) return 0.0f;
        if (mode == KoFilterMode::context && foreign && std::isfinite(penalty)) return 0.0f;
        return penalty;
    }

    float shift_kor() const {
        if (!active() || mode != KoFilterMode::context) return 0.0f;
        return (kor || para_kor) ? ctx_shift() : 0.0f;
    }

    float shift_glue() const {
        if (!active() || mode != KoFilterMode::context) return 0.0f;
        if (kor_eng) return ctx_shift();
        if (para_eng && para_cap > 0.0f) return ctx_shift(para_cap);
        return 0.0f;
    }

    float shift_eng() const {
        if (!active() || mode != KoFilterMode::context) return 0.0f;
        if (kor_eng && eng_cap > 0.0f) return ctx_shift(eng_cap);
        if (para_eng && para_cap > 0.0f && eng_cap > 0.0f) return ctx_shift(std::min(para_cap, eng_cap));
        return 0.0f;
    }

    void write_shifts4(float out4[4]) const {
        out4[0] = shift_uncond();
        out4[1] = shift_kor();
        out4[2] = shift_glue();
        out4[3] = shift_eng();
    }
};

// Fill `out_4n` ([n][4] floats) for a verify window whose inputs are `inputs[0..n-1]`:
// row 0 predicts the token after `inputs[0]` (already fed into `s`), row i predicts after `inputs[i]`.
inline void ko_verify_row_shifts(KoFilterState s, const int32_t* inputs, int n, float* out_4n) {
    for (int i = 0; i < n; ++i) {
        if (i > 0) s.feed(inputs[i]);
        s.write_shifts4(out_4n + (size_t) i * 4);
    }
}

// Inspect a prompt token slice using the loaded table to infer kor_prompt and foreign_start
// when the caller does not pass explicit flags (scans the last turn if turn_token >= 0).
inline void ko_infer_prompt_flags(const KoFilterTable& tab, const int32_t* ids, size_t n,
                                  int32_t turn_token, bool& out_kor_prompt, bool& out_foreign_start) {
    out_kor_prompt = false;
    out_foreign_start = false;
    if (!tab.loaded() || ids == nullptr || n == 0) return;
    // Narrow to the last user-ish segment (second-to-last turn_token if ending in assistant header)
    size_t start = 0;
    if (turn_token >= 0) {
        std::vector<size_t> turns;
        for (size_t i = 0; i < n; ++i) if (ids[i] == turn_token) turns.push_back(i);
        if (turns.size() >= 2) start = turns[turns.size() - 2];
        else if (turns.size() == 1) start = turns[0];
    }
    bool has_kor = false, has_cjk_or_kana = false;
    for (size_t i = start; i < n; ++i) {
        const int32_t id = ids[i];
        if (id < 0 || id >= tab.vocab_size) continue;
        const uint8_t c = tab.ctx_class[(size_t) id];
        const uint8_t lm = tab.list_mask[(size_t) id];
        if ((c & 3u) == kKoCtxKor) has_kor = true;
        if ((lm & (kKoBitUncond | kKoBitKor)) != 0 || (c & 3u) == kKoCtxForeign) has_cjk_or_kana = true;
    }
    out_kor_prompt = has_kor;
    out_foreign_start = (!has_kor && has_cjk_or_kana);
}

// Header-only GGUF v3 vocabulary inspector (works in both loop and non-loop builds):
// looks up `texts` in `tokenizer.ggml.tokens` and computes the ID-order FNV-1a 32-bit fingerprint
// matching tools/build_ko_filter_table.py (each token's UTF-8 bytes followed by a 0x00 separator; 0 mapped to 1).
inline bool ko_gguf_inspect_vocab(const std::string& gguf_path, const std::vector<std::string>& texts,
                                  std::vector<int32_t>& ids, int64_t& n_vocab, uint32_t& vocab_fp32, std::string& err) {
    ids.assign(texts.size(), -1);
    n_vocab = 0;
    vocab_fp32 = 0;
    std::ifstream f(gguf_path, std::ios::binary);
    if (!f) { err = "cannot open " + gguf_path; return false; }
    auto rd = [&](void* dst, size_t n) { f.read(static_cast<char*>(dst), (std::streamsize) n); return (bool) f; };
    auto u32 = [&](uint32_t& v) { return rd(&v, 4); };
    auto u64 = [&](uint64_t& v) { return rd(&v, 8); };
    auto skip = [&](uint64_t n) { f.seekg((std::streamoff) n, std::ios::cur); return (bool) f; };
    constexpr uint64_t kMaxStr = 1ull << 30;
    static constexpr int kScalar[13] = {1, 1, 2, 2, 4, 4, 4, 1, -1, -1, 8, 8, 8};
    auto skip_value = [&](uint32_t type, auto& self, int depth) -> bool {
        if (type < 13 && kScalar[type] > 0) return skip((uint64_t) kScalar[type]);
        if (type == 8) {
            uint64_t n = 0;
            return u64(n) && n <= kMaxStr && skip(n);
        }
        if (type == 9 && depth < 2) {
            uint32_t et = 0;
            uint64_t cnt = 0;
            if (!u32(et) || !u64(cnt) || cnt > (1ull << 26)) return false;
            if (et < 13 && kScalar[et] > 0) return skip(cnt * (uint64_t) kScalar[et]);
            for (uint64_t i = 0; i < cnt; ++i)
                if (!self(et, self, depth + 1)) return false;
            return true;
        }
        return false;
    };
    uint32_t magic = 0, version = 0;
    uint64_t n_tensors = 0, n_kv = 0;
    if (!u32(magic) || magic != 0x46554747u || !u32(version) || version != 3 || !u64(n_tensors) || !u64(n_kv)) {
        err = gguf_path + " is not a GGUF v3 file";
        return false;
    }
    std::string key, s;
    for (uint64_t k = 0; k < n_kv; ++k) {
        uint64_t kl = 0;
        uint32_t type = 0;
        if (!u64(kl) || kl > 65536) break;
        key.resize((size_t) kl);
        if (!rd(key.data(), (size_t) kl) || !u32(type)) break;
        if (key != "tokenizer.ggml.tokens") {
            if (!skip_value(type, skip_value, 0)) break;
            continue;
        }
        uint32_t et = 0;
        uint64_t cnt = 0;
        if (type != 9 || !u32(et) || et != 8 || !u64(cnt) || cnt == 0 || cnt > (1ull << 26)) {
            err = "tokenizer.ggml.tokens in " + gguf_path + " is not a list of strings";
            return false;
        }
        uint32_t h = 2166136261u;
        auto mix_byte = [&](uint8_t b) { h ^= b; h *= 16777619u; };
        for (uint64_t i = 0; i < cnt; ++i) {
            uint64_t n = 0;
            if (!u64(n) || n > kMaxStr) { err = "truncated token list in " + gguf_path; return false; }
            s.resize((size_t) n);
            if (n > 0 && !rd(s.data(), (size_t) n)) { err = "truncated token list in " + gguf_path; return false; }
            for (unsigned char c : s) mix_byte(c);
            mix_byte(0u);
            for (size_t j = 0; j < texts.size(); ++j)
                if (ids[j] < 0 && s == texts[j]) ids[j] = (int32_t) i;
        }
        n_vocab = (int64_t) cnt;
        vocab_fp32 = h ? h : 1u;
        return true;
    }
    err = "no tokenizer.ggml.tokens in " + gguf_path;
    return false;
}

} // namespace strata::core
