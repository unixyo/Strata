// src/core/ko_filter_test.cpp - the Korean code-switching filter's table loader and state machine (strata/core/ko_filter.hpp).
// Host only: a synthetic KOFT v1 table whose classes are what tools/build_ko_filter_table.py gives the same texts, and the
// real Qwen4 table when it is on this machine.
#include "strata/core/ko_filter.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#if defined(_WIN32)
#include <process.h>
#define KO_GETPID _getpid
#else
#include <unistd.h>
#define KO_GETPID getpid
#endif

using namespace strata::core;

static int g_fail = 0;
#define CHECK(c)                                                                  \
    do {                                                                          \
        if (!(c)) {                                                               \
            std::fprintf(stderr, "%s:%d: CHECK failed: %s\n", __FILE__, __LINE__, #c); \
            ++g_fail;                                                             \
        }                                                                         \
    } while (0)

namespace {

constexpr float kInf = INFINITY;

// Token ids of the synthetic vocabulary; ctx classes are the builder's context_class() of the text in the comment.
enum : int32_t {
    T_HAN1 = 1,       // "漢"      Han, lone ideograph            list kor     class 8
    T_HAN2 = 2,       // "漢字"    two ideographs                 list uncond  class 8
    T_KANA = 3,       // "の"      kana                           list uncond  class 3 (foreign)
    T_KOR = 4,        // "한국어"  Hangul, ends in Hangul         list -       class 1|4
    T_ENG = 5,        // " the"    English function word          list eng     class 16
    T_GLUE = 6,       // "ing"     Latin piece                    list glue    class 16
    T_NL = 7,         // "\n"      line break                     list -       class 2|128
    T_OPEN = 8,       // "("                                      list -       class 2|32
    T_CLOSE = 9,      // ")"                                      list -       class 64
    T_QUOTE = 10,     // "\""      a lone double quote            list -       class 2|4
    T_FENCE = 11,     // "```"     code fence                     list -       class 2|8
    T_KOR_LAT = 12,   // "한a"     Hangul then Latin              list -       class 1|16
    T_CYR = 13,       // "привет"  another script                 list kor     class 3
    T_TURN = 59,      // <|im_start|>
    T_THINK = 60, T_THINK_END = 61, T_TOOL = 62, T_TOOL_END = 63,
    kVocab = 64,
};

struct Shifts { float u, k, g, e; };

bool same(float a, float b) { return a == b || (std::isinf(a) && std::isinf(b) && (a > 0) == (b > 0)); }

bool shifts_are(const KoFilterState& s, Shifts want) {
    float o[4];
    s.write_shifts4(o);
    const bool ok = same(o[0], want.u) && same(o[1], want.k) && same(o[2], want.g) && same(o[3], want.e);
    if (!ok)
        std::fprintf(stderr, "  shifts [%g %g %g %g], want [%g %g %g %g]\n", o[0], o[1], o[2], o[3], want.u, want.k, want.g, want.e);
    return ok;
}

bool row_is(const float* r, Shifts want) {
    const bool ok = same(r[0], want.u) && same(r[1], want.k) && same(r[2], want.g) && same(r[3], want.e);
    if (!ok)
        std::fprintf(stderr, "  row [%g %g %g %g], want [%g %g %g %g]\n", r[0], r[1], r[2], r[3], want.u, want.k, want.g, want.e);
    return ok;
}

std::vector<uint8_t> synthetic_bytes(uint32_t vocab, std::vector<uint8_t>* list_out = nullptr, std::vector<uint8_t>* cls_out = nullptr) {
    std::vector<uint8_t> list(vocab, 0), cls(vocab, 0);
    list[T_HAN1] = kKoBitKor;     cls[T_HAN1] = kKoCtxHan;
    list[T_HAN2] = kKoBitUncond;  cls[T_HAN2] = kKoCtxHan;
    list[T_KANA] = kKoBitUncond;  cls[T_KANA] = kKoCtxForeign;
    cls[T_KOR] = kKoCtxKor | kKoCtxGlue;
    list[T_ENG] = kKoBitEng;      cls[T_ENG] = kKoCtxLatin;
    list[T_GLUE] = kKoBitGlue;    cls[T_GLUE] = kKoCtxLatin;
    cls[T_NL] = kKoCtxEnd | kKoCtxLine;
    cls[T_OPEN] = kKoCtxEnd | kKoCtxOpen;
    cls[T_CLOSE] = kKoCtxClose;
    cls[T_QUOTE] = kKoCtxEnd | kKoCtxGlue;
    cls[T_FENCE] = kKoCtxEnd | kKoCtxHan;
    cls[T_KOR_LAT] = kKoCtxKor | kKoCtxLatin;
    list[T_CYR] = kKoBitKor;      cls[T_CYR] = kKoCtxForeign;
    uint32_t counts[4] = {};
    for (uint8_t b : list)
        for (int k = 0; k < 4; ++k) counts[k] += (b >> k) & 1u;
    std::vector<uint8_t> out(32, 0);
    auto put32 = [&](size_t off, uint32_t v) { std::memcpy(out.data() + off, &v, 4); };
    std::memcpy(out.data(), "KOFT", 4);
    put32(4, 1);
    put32(8, vocab);
    put32(12, 0);
    for (int k = 0; k < 4; ++k) put32(16 + 4 * (size_t) k, counts[k]);
    out.insert(out.end(), list.begin(), list.end());
    out.insert(out.end(), cls.begin(), cls.end());
    if (list_out) *list_out = list;
    if (cls_out) *cls_out = cls;
    return out;
}

std::string write_tmp(const std::string& tag, const std::vector<uint8_t>& bytes) {
    const auto p = std::filesystem::temp_directory_path() / ("ko_filter_test_" + std::to_string((long long) KO_GETPID()) + "_" + tag + ".bin");
    std::ofstream f(p, std::ios::binary | std::ios::trunc);
    f.write(reinterpret_cast<const char*>(bytes.data()), (std::streamsize) bytes.size());
    return p.string();
}

KoFilterState fresh(const KoFilterTable& tab, KoFilterMode mode = KoFilterMode::context, float delta = kKoDefaultDelta,
                    bool kor_prompt = true, bool foreign_start = false, bool in_think = false) {
    KoFilterState s;
    s.reset_for_request(mode, &tab, delta, kKoDefaultParaDelta, kor_prompt, foreign_start, in_think, T_THINK, T_THINK_END,
                        T_TOOL, T_TOOL_END);
    return s;
}

void test_loader(KoFilterTable& tab) {
    std::string err;
    std::vector<uint8_t> list, cls;
    const std::vector<uint8_t> good = synthetic_bytes(kVocab, &list, &cls);
    const std::string path = write_tmp("good", good);
    CHECK(tab.load_file(path, kVocab, err));
    CHECK(tab.loaded());
    CHECK(tab.vocab_size == kVocab);
    CHECK(tab.list_mask == list);
    CHECK(tab.ctx_class == cls);
    CHECK(tab.uncond_count == 2 && tab.kor_count == 2 && tab.glue_count == 1 && tab.eng_count == 1);

    KoFilterTable t2;
    CHECK(!t2.load_file(path, kVocab + 1, err));   // the model's vocabulary differs
    CHECK(!t2.loaded());
    CHECK(err.find("vocab mismatch") != std::string::npos);
    CHECK(t2.load_file(path, 0, err));             // 0: no expectation

    std::vector<uint8_t> bad = good;
    bad[0] = 'X';
    CHECK(!t2.load_file(write_tmp("magic", bad), kVocab, err));
    CHECK(!t2.loaded());
    bad = good;
    bad[4] = 2;   // version 2
    CHECK(!t2.load_file(write_tmp("version", bad), kVocab, err));
    bad = good;
    bad.resize(bad.size() - 1);   // one class byte short
    CHECK(!t2.load_file(write_tmp("short", bad), kVocab, err));
    CHECK(!t2.loaded());
    CHECK(!t2.load_file(write_tmp("tiny", std::vector<uint8_t>(good.begin(), good.begin() + 20)), kVocab, err));
    CHECK(!t2.load_file((std::filesystem::temp_directory_path() / "ko_filter_test_absent.bin").string(), kVocab, err));
    for (const char* tag : {"good", "magic", "version", "short", "tiny"})
        std::filesystem::remove(std::filesystem::temp_directory_path() /
                                ("ko_filter_test_" + std::to_string((long long) KO_GETPID()) + "_" + tag + ".bin"));
}

void test_modes() {
    KoFilterMode m = KoFilterMode::off;
    CHECK(parse_ko_filter_mode("context", m) && m == KoFilterMode::context);
    CHECK(parse_ko_filter_mode("static", m) && m == KoFilterMode::static_only);
    CHECK(parse_ko_filter_mode("off", m) && m == KoFilterMode::off);
    CHECK(parse_ko_filter_mode("auto", m) && m == KoFilterMode::context);
    CHECK(!parse_ko_filter_mode("strict", m) && m == KoFilterMode::context);   // unchanged on failure
    CHECK(std::string(ko_filter_mode_name(KoFilterMode::static_only)) == "static");
}

void test_state(const KoFilterTable& tab) {
    // off and a missing table: no shift, feeding is a no-op
    {
        KoFilterState s = fresh(tab, KoFilterMode::off);
        CHECK(!s.enabled());
        s.feed(T_KOR);
        CHECK(shifts_are(s, {0, 0, 0, 0}));
        KoFilterState n;
        n.reset_for_request(KoFilterMode::context, nullptr, 5.0f, 3.5f, true, false, false, -1, -1, -1, -1);
        CHECK(!n.enabled());
    }
    // static: the unconditional list only, whatever was written
    {
        KoFilterState s = fresh(tab, KoFilterMode::static_only);
        CHECK(shifts_are(s, {5, 0, 0, 0}));
        s.feed(T_KOR);
        CHECK(shifts_are(s, {5, 0, 0, 0}));
        s.feed(T_NL);
        CHECK(shifts_are(s, {5, 0, 0, 0}));
    }
    // entering Korean prose: the kor, glue and eng lists join the unconditional one
    {
        KoFilterState s = fresh(tab);
        CHECK(shifts_are(s, {5, 0, 0, 0}));
        s.feed(T_KOR);
        CHECK(shifts_are(s, {5, 5, 5, 5}));
        s.feed(T_ENG);   // an English word was written: glue / eng free, kor still held
        CHECK(shifts_are(s, {5, 5, 0, 0}));
        s.feed(T_KOR_LAT);   // Hangul ending in Latin: Korean, but the next Latin piece is free
        CHECK(shifts_are(s, {5, 5, 0, 0}));
    }
    // parentheses: (漢字) is allowed after Korean, and ")" restores the state before "("
    {
        KoFilterState s = fresh(tab);
        s.feed(T_KOR);
        s.feed(T_OPEN);
        CHECK(shifts_are(s, {5, 0, 0, 0}));   // a lone ideograph (kor list) is free, a multi-ideograph token not yet
        s.feed(T_HAN1);
        CHECK(shifts_are(s, {0, 0, 0, 0}));   // a foreign run: the multi-ideograph token too
        s.feed(T_HAN2);
        CHECK(shifts_are(s, {0, 0, 0, 0}));
        s.feed(T_CLOSE);
        CHECK(shifts_are(s, {5, 5, 5, 5}));
    }
    // double quotes: "English" frees glue / eng, kor stays
    {
        KoFilterState s = fresh(tab);
        s.feed(T_KOR);
        s.feed(T_QUOTE);
        CHECK(shifts_are(s, {5, 5, 0, 0}));
        s.feed(T_ENG);
        CHECK(shifts_are(s, {5, 5, 0, 0}));
    }
    // a paragraph start after Korean prose: kor at delta, glue / eng at the paragraph's 3.5 - only for a Korean prompt
    {
        KoFilterState s = fresh(tab);
        s.feed(T_KOR);
        s.feed(T_NL);
        CHECK(shifts_are(s, {5, 5, 3.5f, 3.5f}));
        s.feed(T_ENG);
        CHECK(shifts_are(s, {5, 5, 0, 0}));
        KoFilterState e = fresh(tab, KoFilterMode::context, kKoDefaultDelta, false);
        e.feed(T_KOR);
        e.feed(T_NL);
        CHECK(shifts_are(e, {5, 0, 0, 0}));
    }
    // a code fence: no Korean context inside, and a line break there starts no paragraph
    {
        KoFilterState s = fresh(tab);
        s.feed(T_KOR);
        s.feed(T_FENCE);
        CHECK(shifts_are(s, {5, 0, 0, 0}));
        s.feed(T_KOR);
        s.feed(T_NL);
        CHECK(shifts_are(s, {5, 0, 0, 0}));
        s.feed(T_FENCE);   // closed: the next Korean line counts again
        s.feed(T_KOR);
        s.feed(T_NL);
        CHECK(shifts_are(s, {5, 5, 3.5f, 3.5f}));
    }
    // a prompt that starts foreign (kana / Chinese, no Hangul): the unconditional list is free until Korean is written
    {
        KoFilterState s = fresh(tab, KoFilterMode::context, kKoDefaultDelta, false, true);
        CHECK(shifts_are(s, {0, 0, 0, 0}));
        s.feed(T_KOR);
        CHECK(shifts_are(s, {5, 5, 5, 5}));
        s.feed(T_KANA);   // kana: foreign again
        CHECK(shifts_are(s, {0, 0, 0, 0}));
        KoFilterState h = fresh(tab, KoFilterMode::context, kInf, false, true);   // a hard ban ignores the exemption
        CHECK(shifts_are(h, {kInf, 0, 0, 0}));
        h.feed(T_KOR);
        CHECK(shifts_are(h, {kInf, 5, 5, 5}));   // the context lists stay at most 5
        KoFilterState low = fresh(tab, KoFilterMode::context, 2.0f);
        low.feed(T_KOR);
        CHECK(shifts_are(low, {2, 2, 2, 2}));
        low.feed(T_NL);
        CHECK(shifts_are(low, {2, 2, 2, 2}));   // the paragraph's 3.5 is above the request's delta
    }
    // <think> ... </think>: no shift inside, nothing inside changes the state
    {
        KoFilterState s = fresh(tab, KoFilterMode::context, kKoDefaultDelta, true, false, true);
        CHECK(!s.active());
        CHECK(shifts_are(s, {0, 0, 0, 0}));
        s.feed(T_KOR);
        s.feed(T_OPEN);
        CHECK(shifts_are(s, {0, 0, 0, 0}));
        s.feed(T_THINK_END);
        CHECK(shifts_are(s, {5, 0, 0, 0}));   // the answer starts clean: no Korean seen, no open bracket
        s.feed(T_KOR);
        s.feed(T_NL);
        CHECK(shifts_are(s, {5, 5, 3.5f, 3.5f}));
        s.feed(T_THINK);   // a new <think>
        CHECK(shifts_are(s, {0, 0, 0, 0}));
    }
    // <tool_call> ... </tool_call>: the call's JSON is never shifted
    {
        KoFilterState s = fresh(tab);
        s.feed(T_KOR);
        s.feed(T_TOOL);
        CHECK(!s.active());
        CHECK(shifts_are(s, {0, 0, 0, 0}));
        s.feed(T_KOR);
        s.feed(T_THINK);   // inside the call a <think> token is text
        s.feed(T_TOOL_END);
        CHECK(shifts_are(s, {5, 0, 0, 0}));
        CHECK(!s.in_think);
        KoFilterState t = fresh(tab, KoFilterMode::context, kKoDefaultDelta, true, false, true);   // inside <think>: no guard
        t.feed(T_TOOL);
        CHECK(!t.in_tool_call);
        // unknown </tool_call> (-1): must NOT enter in_tool_call (otherwise the filter stays permanently muted)
        KoFilterState u;
        u.reset_for_request(KoFilterMode::context, &tab, kKoDefaultDelta, kKoDefaultParaDelta, true, false, false,
                            T_THINK, T_THINK_END, T_TOOL, -1);
        u.feed(T_TOOL);
        CHECK(!u.in_tool_call && u.active());
    }
}

void test_window(const KoFilterTable& tab) {
    // a 16-row verify window: row i is the shift after inputs[0..i], inputs[0] (the last committed token) fed already
    KoFilterState s = fresh(tab);
    s.feed(T_KOR);
    const int32_t win[16] = {T_KOR, T_ENG, T_NL, T_KOR, T_OPEN, T_HAN1, T_CLOSE, T_QUOTE,
                             T_ENG, T_FENCE, T_KOR, T_NL, T_FENCE, T_THINK, T_KOR, T_THINK_END};
    const Shifts want[16] = {{5, 5, 5, 5}, {5, 5, 0, 0}, {5, 5, 3.5f, 3.5f}, {5, 5, 5, 5}, {5, 0, 0, 0}, {0, 0, 0, 0},
                             {5, 5, 5, 5}, {5, 5, 0, 0}, {5, 5, 0, 0}, {5, 0, 0, 0}, {5, 5, 5, 5}, {5, 0, 0, 0},
                             {5, 0, 0, 0}, {0, 0, 0, 0}, {0, 0, 0, 0}, {5, 0, 0, 0}};
    float rows[16 * 4];
    ko_verify_row_shifts(s, win, 16, rows);
    for (int i = 0; i < 16; ++i) {
        if (!row_is(rows + 4 * i, want[i])) std::fprintf(stderr, "  (window row %d)\n", i);
        CHECK(row_is(rows + 4 * i, want[i]));
    }
    CHECK(shifts_are(s, {5, 5, 5, 5}));   // the window works on a copy: the state is still after inputs[0]

    // the verifier accepts 4 drafts and its bonus token differs from draft 5: only the committed tokens are fed
    const int a = 4;
    for (int i = 1; i <= a; ++i) s.feed(win[i]);
    CHECK(shifts_are(s, want[a]));   // exactly the window's row a: the rows past it never reached the state
    s.feed(T_KOR_LAT);               // the bonus (the rejected T_HAN1 would have freed everything)
    CHECK(shifts_are(s, {5, 5, 0, 0}));
    s.feed(T_CLOSE);                 // the accepted "(" is still open: ")" restores the Korean state before it
    CHECK(shifts_are(s, {5, 5, 5, 5}));
    float next[4 * 3];
    const int32_t win2[3] = {T_CLOSE, T_THINK, T_KOR};
    ko_verify_row_shifts(s, win2, 3, next);
    CHECK(row_is(next, {5, 5, 5, 5}));
    CHECK(row_is(next + 4, {0, 0, 0, 0}));
    CHECK(row_is(next + 8, {0, 0, 0, 0}));
    s.feed(T_KOR);   // the second window rejected its <think> draft: the state never entered the span
    CHECK(shifts_are(s, {5, 5, 5, 5}));
}

void test_prompt_flags(const KoFilterTable& tab) {
    bool kor = true, foreign = true;
    // system turn in Korean, user turn in English, the assistant header open: the user turn decides
    const int32_t p1[] = {T_TURN, T_KOR, T_KOR, T_TURN, T_ENG, T_GLUE, T_TURN, T_GLUE};
    ko_infer_prompt_flags(tab, p1, sizeof p1 / sizeof p1[0], T_TURN, kor, foreign);
    CHECK(!kor && !foreign);
    const int32_t p2[] = {T_TURN, T_ENG, T_TURN, T_ENG, T_KOR, T_TURN, T_GLUE};
    ko_infer_prompt_flags(tab, p2, sizeof p2 / sizeof p2[0], T_TURN, kor, foreign);
    CHECK(kor && !foreign);
    const int32_t p3[] = {T_TURN, T_KOR, T_TURN, T_HAN2, T_KANA, T_TURN, T_GLUE};   // Chinese / Japanese, no Hangul
    ko_infer_prompt_flags(tab, p3, sizeof p3 / sizeof p3[0], T_TURN, kor, foreign);
    CHECK(!kor && foreign);
    const int32_t p4[] = {T_TURN, T_HAN1, T_KOR, T_TURN, T_GLUE};   // Hangul with a Chinese character: Korean
    ko_infer_prompt_flags(tab, p4, sizeof p4 / sizeof p4[0], T_TURN, kor, foreign);
    CHECK(kor && !foreign);
    ko_infer_prompt_flags(tab, p3, sizeof p3 / sizeof p3[0], -1, kor, foreign);   // no turn token: the whole prompt
    CHECK(kor && !foreign);
    KoFilterTable empty;
    ko_infer_prompt_flags(empty, p3, sizeof p3 / sizeof p3[0], T_TURN, kor, foreign);
    CHECK(!kor && !foreign);
}

void test_real_table() {
    const char* p_env = std::getenv("STRATA_TEST_KO_FILTER_PATH");
    const char* gguf_env = std::getenv("STRATA_TEST_GGUF_PATH");
    const bool has_p = p_env != nullptr && p_env[0] != '\0';
    const bool has_gguf = gguf_env != nullptr && gguf_env[0] != '\0';
    if (!has_p) {
        if (has_gguf) {
            CHECK(std::filesystem::exists(gguf_env));
            CHECK(false);
            std::fprintf(stderr, "ko_filter_test: STRATA_TEST_GGUF_PATH is set (%s) without STRATA_TEST_KO_FILTER_PATH\n", gguf_env);
            return;
        }
        std::puts("ko_filter_test: STRATA_TEST_KO_FILTER_PATH not set: the real table is not checked");
        return;
    }
    const std::string p = p_env;
    CHECK(std::filesystem::exists(p));
    if (!std::filesystem::exists(p)) {
        std::fprintf(stderr, "ko_filter_test: STRATA_TEST_KO_FILTER_PATH not found: %s\n", p.c_str());
        return;
    }
    KoFilterTable tab;
    std::string err;
    CHECK(tab.load_file(p, 248320, err));
    if (!tab.loaded()) { std::fprintf(stderr, "  %s\n", err.c_str()); return; }
    // the builder gives every token at most one list: each count in the header is the number of tokens with that bit alone
    uint32_t by_bit[4] = {}, other = 0;
    for (uint8_t b : tab.list_mask) {
        if (b == kKoBitUncond) ++by_bit[0];
        else if (b == kKoBitKor) ++by_bit[1];
        else if (b == kKoBitGlue) ++by_bit[2];
        else if (b == kKoBitEng) ++by_bit[3];
        else if (b != 0) ++other;
    }
    CHECK(other == 0);
    CHECK(by_bit[0] == tab.uncond_count && by_bit[1] == tab.kor_count && by_bit[2] == tab.glue_count && by_bit[3] == tab.eng_count);
    for (int32_t id : {248068, 248069, 248058, 248059}) CHECK(tab.list_mask[(size_t) id] == 0 && tab.ctx_class[(size_t) id] == 0);
    // verify ID-order tokenizer fingerprint matches the real Qwen4 GGUF when requested
    if (has_gguf) {
        const std::string gguf = gguf_env;
        CHECK(std::filesystem::exists(gguf));
        CHECK(tab.vocab_fp32 != 0);
        if (std::filesystem::exists(gguf) && tab.vocab_fp32 != 0) {
            std::vector<int32_t> found;
            int64_t nv = 0;
            uint32_t fp = 0;
            CHECK(ko_gguf_inspect_vocab(gguf, {"<think>", "</think>", "<tool_call>", "</tool_call>"}, found, nv, fp, err));
            CHECK(nv == 248320);
            CHECK(fp == tab.vocab_fp32);
            CHECK(found.size() == 4 && found[0] == 248068 && found[1] == 248069 && found[2] == 248058 && found[3] == 248059);
        }
    }
    KoFilterTable wrong;
    CHECK(!wrong.load_file(p, 151936, err));
    std::printf("ko_filter_test: real table %s: uncond %u, kor %u, glue %u, eng %u, fp 0x%08x\n", p.c_str(), tab.uncond_count, tab.kor_count,
                tab.glue_count, tab.eng_count, tab.vocab_fp32);
}

}  // namespace

int main() {
    KoFilterTable tab;
    test_loader(tab);
    test_modes();
    test_state(tab);
    test_window(tab);
    test_prompt_flags(tab);
    test_real_table();
    if (g_fail != 0) {
        std::fprintf(stderr, "ko_filter_test: %d check(s) failed\n", g_fail);
        return 1;
    }
    std::puts("ko_filter_test: passed");
    return 0;
}
