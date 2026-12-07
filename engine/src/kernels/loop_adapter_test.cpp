// src/kernels/loop_adapter_test.cpp - host unit tests of the looped-core adapter: the three checkpoint families' metadata
// (Sol62-v1, alesha_v3, dual coda), the 40-layer schedule with sparse mixers, state slots, the cyclic itinerary,
// LoopCD-Hidden <think> gating, --loop-think-only, the vocabulary's <think> IDs, loop cache keys, and T=1 / T=N /
// think-only isolation of the conversation cache, the SSD spill and the session file.
#include "strata/core/conversation_cache.hpp"
#include "strata/core/conversation_file.hpp"
#include "strata/core/conversation_spill.hpp"
#include "strata/kernels/loop_adapter.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <map>
#include <string>
#include <vector>

namespace {

int g_checks = 0;
int g_failed = 0;
int g_skipped = 0;

#define CHECK(cond)                                                                                  \
    do {                                                                                             \
        ++g_checks;                                                                                  \
        if (!(cond)) {                                                                               \
            ++g_failed;                                                                              \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);                     \
        }                                                                                            \
    } while (0)

namespace fs = std::filesystem;
using namespace strata::kernels;

constexpr int32_t TS = 248068;
constexpr int32_t TE = 248069;

// The local checkpoints of the two gated-workspace families (absent on another machine: those checks are skipped).
// Optional local checkpoints of the two gated-workspace families (supplied via env vars; absent checks are skipped).
std::string env_path_or_empty(const char* var) {
    const char* v = std::getenv(var);
    return v ? std::string(v) : std::string();
}

// Verbatim copies of the two sidecars (loop_adapter_sol62_v1.json, ckpt_best_alesha_v3.json), so the parser is checked
// on their exact shapes everywhere.
const char* kSol62Sidecar = R"({
  "format": "mlx_serve_looped_qwen4_exp_v1",
  "source_ckpt": "ckpt_best.safetensors",
  "source_schema": "looped_qwen4_exp_v1",
  "sha256": "d0b1290d63a9a7111d5603eccf9a86e353cf871d1921afc5ae5d814189f86dc7",
  "num_passes": 3,
  "core_start": 12,
  "core_end": 28,
  "hc_count": 4,
  "hidden_size": 2048,
  "mixer_layers": [
    15,
    19,
    23,
    27
  ],
  "mixer_source": "core_exit",
  "s_hat_mode": "rms_match",
  "delta_rms_match": true,
  "sushi_compat": false,
  "strip_zero_loras": true,
  "max_trained_passes": 3,
  "coda_lora_layers": 0,
  "gate_lora_rank": 16,
  "coda_gate_lora_rank": 0,
  "loop_cd_omega": 0.0,
  "loop_cd_ref": "first",
  "loop_cd_rms_mode": "per_stream",
  "loop_cd_rms_match": true,
  "has_dflash_bridges": false,
  "dtype": "bfloat16",
  "tensor_count": 54
})";

const char* kAleshaSidecar = R"({
  "version": 3,
  "step": 40,
  "sha256": "cd1328a223cf9e8b30da5f44c8b051d909de5a1e7e6abf6f1cc3fb963c968494",
  "T_max": 3,
  "num_tensors": 730,
  "num_parameters": 26133120,
  "loop_config": {
    "mode": "gated_workspace",
    "core_start": 12,
    "core_end": 28,
    "num_passes": 3,
    "max_passes": 8,
    "max_trained_passes": 3,
    "hc_count": 4,
    "hidden_size": 2048,
    "entry_rank": 128,
    "mixer_rank": 128,
    "lora_rank": 16,
    "lora_alpha": 32.0,
    "coda_lora_rank": 16,
    "coda_lora_layers": 8,
    "lora_moe_router": true,
    "router_lora_rank": 16,
    "coda_router_lora_rank": 0,
    "per_pass_conditioning": true,
    "delta_rms_match": true,
    "loop_cd_omega": 0.0,
    "loop_cd_ref": "first",
    "loop_cd_rms_match": true,
    "loop_cd_rms_mode": "per_stream",
    "mixer_layers": [
      15,
      19,
      23,
      27
    ],
    "mixer_source": "core_exit",
    "s_hat_mode": "rms_match"
  },
  "val": {
    "nll_base_t1": 0.16205420740264612,
    "nll_t2": 0.15473904841742353
  }
})";

fs::path g_tmp;

fs::path tmp_dir() {
    if (g_tmp.empty()) {
        g_tmp = fs::temp_directory_path() / ("strata_loop_adapter_test_" + std::to_string((long long) std::rand()) + "_" +
                                             std::to_string((long long) std::time(nullptr)));
        fs::create_directories(g_tmp);
    }
    return g_tmp;
}

void write_text(const fs::path& p, const std::string& s) {
    std::ofstream f(p, std::ios::binary);
    f << s;
}

// A safetensors file holding one 4-byte F32 tensor per name, with the given __metadata__ strings.
void write_safetensors(const fs::path& p, const std::vector<std::string>& names,
                       const std::map<std::string, std::string>& meta = {}) {
    std::string hdr = "{";
    bool first = true;
    if (!meta.empty()) {
        hdr += "\"__metadata__\":{";
        bool f2 = true;
        for (const auto& [k, v] : meta) {
            hdr += (f2 ? "" : ",") + ("\"" + k + "\":\"" + v + "\"");
            f2 = false;
        }
        hdr += "}";
        first = false;
    }
    for (size_t i = 0; i < names.size(); ++i) {
        hdr += (first ? "" : ",") + ("\"" + names[i] + "\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[" +
                                     std::to_string(4 * i) + "," + std::to_string(4 * i + 4) + "]}");
        first = false;
    }
    hdr += "}";
    std::ofstream f(p, std::ios::binary);
    const uint64_t n = hdr.size();
    f.write(reinterpret_cast<const char*>(&n), 8);
    f << hdr;
    const std::vector<char> data(4 * names.size(), 0);
    f.write(data.data(), (std::streamsize) data.size());
}

// The mixer tensors of a gated-workspace checkpoint: core_steps.<step>.mixer.* (alesha_v3 and the original files).
std::vector<std::string> workspace_tensors(const std::vector<int>& mixer_steps) {
    std::vector<std::string> n = {"workspace_entry.norm_s.weight", "workspace_entry.norm_a.weight"};
    for (int s : mixer_steps) {
        n.push_back("core_steps." + std::to_string(s) + ".mixer.norm.weight");
        n.push_back("core_steps." + std::to_string(s) + ".mixer.gamma");
    }
    return n;
}

LoopAdapterOptions options_for(const fs::path& p, int passes = 2) {
    LoopAdapterOptions o;
    o.path = p.string();
    o.num_passes = passes;
    o.n_layers = 40;
    o.n_embd = 2048;
    o.hc = 4;
    return o;
}

LoopAdapter loaded_40l(int passes, const std::vector<int>& mixer_layers = {}) {
    LoopAdapter la;
    la.is_loaded = true;
    la.num_passes = passes;
    CHECK(loop_adapter_layer_defaults(la, 40));
    if (!mixer_layers.empty()) {
        la.has_mixer.assign((size_t) la.core_len(), false);
        for (int l : mixer_layers) la.has_mixer[(size_t) (l - la.core_start)] = true;
    }
    return la;
}

strata::core::SavedConversation make_saved(std::vector<int32_t> ids, uint64_t loop_key, bool cvec = true,
                                           size_t kv_bytes = 64) {
    strata::core::SavedConversation s;
    s.cvec = cvec;
    s.loop_key = loop_key;
    s.live.ids = ids;
    s.live.gdn.resize(16, uint8_t(loop_key & 0xffu));
    strata::core::ConversationKv kv;
    kv.cells = (int64_t) ids.size();
    kv.k.resize(kv_bytes, uint8_t(loop_key & 0xffu));
    kv.v.resize(kv_bytes, uint8_t((loop_key >> 8) & 0xffu));
    s.kv.push_back(std::move(kv));
    return s;
}

void test_think_mask_semantics() {
    constexpr float W = 0.75f;

    // Outside -> <think> (on) -> inside (on) -> </think> (off) -> answer (off)
    // Matches vllm_looped_qwen38 compute_thinking_token_mask(default_thinking=False, include_end_token=False).
    const std::vector<int64_t> seq = {10, 20, TS, 30, 40, TE, 50, 60, TE, TS, 70, TS, 80, TE, 90};
    const std::vector<float> want = {0.0f, 0.0f, W, W, W, 0.0f, 0.0f, 0.0f, 0.0f, W, W, W, W, 0.0f, 0.0f};
    std::vector<float> got(seq.size(), -1.0f);

    const bool end_state = loop_cd_fill_omega(seq.data(), (int64_t) seq.size(), W, true, TS, TE, false, got.data());
    CHECK(!end_state);
    for (size_t i = 0; i < seq.size(); ++i) CHECK(got[i] == want[i]);
    CHECK(loop_think_state_after(seq.data(), (int64_t) seq.size(), TS, TE, false) == false);
    CHECK(loop_think_state_after(seq.data(), 4, TS, TE, false) == true);   // after [10, 20, TS, 30]
    CHECK(loop_think_state_after(seq.data(), 6, TS, TE, false) == false);  // after [..., TE]

    // Chunked prefill boundary equivalence across every chunk size 1..seq.size().
    for (size_t chunk = 1; chunk <= seq.size(); ++chunk) {
        std::vector<float> chunked(seq.size(), -1.0f);
        bool st = false;
        for (size_t pos = 0; pos < seq.size(); pos += chunk) {
            const int64_t len = (int64_t) std::min(chunk, seq.size() - pos);
            st = loop_cd_fill_omega(seq.data() + pos, len, W, true, TS, TE, st, chunked.data() + pos);
        }
        CHECK(st == end_state);
        for (size_t i = 0; i < seq.size(); ++i) CHECK(chunked[i] == want[i]);
    }

    // Speculative decode verify window accept/reject rollback semantics.
    const int32_t win[4] = {101, TE, 102, 103};
    float w_om[4] = {-1, -1, -1, -1};
    CHECK(!loop_cd_fill_omega(win, 4, W, true, TS, TE, true, w_om));
    CHECK(w_om[0] == W);
    CHECK(w_om[1] == 0.0f);
    CHECK(w_om[2] == 0.0f);
    CHECK(w_om[3] == 0.0f);
    CHECK(loop_think_state_after(win, 1, TS, TE, true) == true);    // the verifier rejects the drafted </think>
    CHECK(loop_think_state_after(win, 2, TS, TE, true) == false);   // it accepts it

    // A non-thinking prompt ending with <think>\n\n</think>\n\n: every answer token gets 0.
    const std::vector<int64_t> direct_prompt = {1, 2, TS, 271, TE, 271};
    const bool after_direct = loop_think_state_after(direct_prompt.data(), (int64_t) direct_prompt.size(), TS, TE, false);
    CHECK(!after_direct);
    const int32_t answer_toks[3] = {500, 501, 502};
    float ans_om[3] = {-1, -1, -1};
    CHECK(!loop_cd_fill_omega(answer_toks, 3, W, true, TS, TE, after_direct, ans_om));
    for (float v : ans_om) CHECK(v == 0.0f);

    // Unconditional legacy mode (cd_thinking=false): every token receives W.
    std::vector<float> uncond(seq.size(), -1.0f);
    CHECK(loop_cd_fill_omega(seq.data(), (int64_t) seq.size(), W, false, TS, TE, false, uncond.data()) == false);
    for (float v : uncond) CHECK(v == W);

    // Invalid think IDs (equal or negative) fall back to unconditional / no transition.
    std::vector<float> bad(seq.size(), -1.0f);
    CHECK(loop_cd_fill_omega(seq.data(), (int64_t) seq.size(), W, true, TS, TS, false, bad.data()) == false);
    for (float v : bad) CHECK(v == W);
    CHECK(loop_think_state_after(seq.data(), (int64_t) seq.size(), -1, TE, false) == false);

    // Dual coda (sticky close): on from the first </think> for good.
    const int64_t sticky[5] = {7, TE, 8, TS, 9};
    float st_om[5] = {-1, -1, -1, -1, -1};
    CHECK(loop_cd_fill_omega(sticky, 5, 1.0f, true, kLoopStickyClose, TE, false, st_om));
    CHECK(st_om[0] == 0.0f && st_om[1] == 1.0f && st_om[2] == 1.0f && st_om[3] == 1.0f && st_om[4] == 1.0f);
}

void test_think_only_cut() {
    // --loop-think-only: a looped window commits up to and including its first </think>
    const int32_t a[5] = {11, 12, TE, 13, TE};
    CHECK(loop_think_end_index(a, 5, TE) == 2);
    CHECK(loop_think_end_index(a, 2, TE) == -1);   // not within the accepted rows
    CHECK(loop_think_end_index(a, 5, -1) == -1);   // no </think> known
    const int32_t b[3] = {TE, 1, 2};
    CHECK(loop_think_end_index(b, 3, TE) == 0);
}

void test_loop_cache_keys() {
    // Unloaded adapter always produces key 0.
    CHECK(loop_cache_key_for(false, 1, 0.0f, false, TS, TE) == 0);
    CHECK(loop_cache_key_for(false, 2, 1.0f, true, TS, TE, true) == 0);

    // Loaded adapter with T=1 bypass always produces key 1, invariant to the other knobs.
    CHECK(loop_cache_key_for(true, 1, 0.0f, false, TS, TE) == 1);
    CHECK(loop_cache_key_for(true, 1, 1.5f, true, TS, TE) == 1);
    CHECK(loop_cache_key_for(true, 1, 0.5f, false, 10, 11, true) == 1);

    // Loaded adapter with T >= 2 produces keys >= 2, distinguishing passes, omega, gating, think IDs and think-only.
    const uint64_t k_t2_0_off = loop_cache_key_for(true, 2, 0.0f, false, TS, TE);
    const uint64_t k_t2_0_on = loop_cache_key_for(true, 2, 0.0f, true, TS, TE);
    const uint64_t k_t2_neg0 = loop_cache_key_for(true, 2, -0.0f, false, TS, TE);
    const uint64_t k_t2_cd_off = loop_cache_key_for(true, 2, 0.5f, false, TS, TE);
    const uint64_t k_t2_cd_on = loop_cache_key_for(true, 2, 0.5f, true, TS, TE);
    const uint64_t k_t2_cd_other_ids = loop_cache_key_for(true, 2, 0.5f, true, 100, 101);
    const uint64_t k_t2_cd1_on = loop_cache_key_for(true, 2, 1.0f, true, TS, TE);
    const uint64_t k_t3_0 = loop_cache_key_for(true, 3, 0.0f, false, TS, TE);
    const uint64_t k_t2_only = loop_cache_key_for(true, 2, 0.0f, false, TS, TE, true);
    const uint64_t k_t2_only_other_end = loop_cache_key_for(true, 2, 0.0f, false, TS, 7, true);
    const uint64_t k_t3_only = loop_cache_key_for(true, 3, 0.0f, false, TS, TE, true);

    CHECK(k_t2_0_off >= 2);
    CHECK(k_t2_0_off == k_t2_0_on);   // omega == 0 makes cd_thinking a no-op
    CHECK(k_t2_0_off == k_t2_neg0);   // -0.0f == +0.0f
    CHECK(k_t2_0_off != k_t2_cd_off);
    CHECK(k_t2_cd_off != k_t2_cd_on);
    CHECK(k_t2_cd_on != k_t2_cd_other_ids);
    CHECK(k_t2_cd_on != k_t2_cd1_on);
    CHECK(k_t2_0_off != k_t3_0);
    CHECK(k_t2_only >= 2);
    CHECK(k_t2_only != k_t2_0_off);   // think-only never shares a T=2 state
    CHECK(k_t2_only != k_t2_only_other_end);
    CHECK(k_t2_only != k_t3_only);
    CHECK(loop_cache_key_for(true, 2, 0.0f, false, 1, TE, true) == k_t2_only);   // <think> plays no part in think-only
}

void test_layer_defaults() {
    LoopAdapter a;
    CHECK(loop_adapter_layer_defaults(a, 40));
    CHECK(a.core_start == 12 && a.core_end == 28);
    LoopAdapter b;
    CHECK(loop_adapter_layer_defaults(b, 48));
    CHECK(b.core_start == 16 && b.core_end == 32);
    LoopAdapter c;
    CHECK(!loop_adapter_layer_defaults(c, 36));
    CHECK(c.core_start < 0 && c.core_end < 0);
}

// 40 layers, a QSA layer every 4th (3, 7, ... 39): 10 QSA and 30 GDN layers; the core [12, 28) holds 12 GDN layers and
// the QSA layers 15, 19, 23, 27.
void test_schedule_40l() {
    constexpr int64_t L = 40, I = 4;
    const LoopAdapter off;
    const auto stock = build_loop_schedule_for(off, L, I, 0, L);
    CHECK(stock.size() == 40);
    for (const auto& s : stock) CHECK(s.pass == 0 && !s.run_cross_pass_mixer && !s.run_workspace_entry);
    CHECK(stock[3].qsa_slot == 0 && stock[3].gdn_slot == -1);
    CHECK(stock[4].gdn_slot == 3);

    const LoopAdapter dense = loaded_40l(2);
    CHECK(loop_extra_gdn_slots_for(dense, 0, L, I) == 12);
    CHECK(loop_extra_qsa_slots_for(dense, 0, L, I) == 4);
    CHECK(loop_extra_gdn_slots_for(loaded_40l(3), 0, L, I) == 24);
    CHECK(loop_extra_qsa_slots_for(loaded_40l(3), 0, L, I) == 8);
    CHECK(loop_extra_gdn_slots_for(dense, 0, 20, I) == 6);   // a stage [0, 20) holds the core's 12..19
    CHECK(loop_extra_qsa_slots_for(dense, 20, L, I) == 2);   // and [20, 40) the rest: 23, 27
    CHECK(loop_extra_gdn_slots_for(off, 0, L, I) == 0);

    // bypass (per-request loop_passes=1) is the stock schedule
    const auto byp = build_loop_schedule_for(dense, L, I, 0, L, true);
    CHECK(byp.size() == 40);
    for (size_t i = 0; i < byp.size(); ++i) CHECK(byp[i].layer == stock[i].layer && byp[i].gdn_slot == stock[i].gdn_slot);

    const auto d = build_loop_schedule_for(dense, L, I, 0, L);
    CHECK(d.size() == 56);   // 40 + 16 core steps of pass 1
    int64_t next_g = 30, next_q = 10;   // the extra slots follow the 30 GDN / 10 QSA base ordinals
    for (size_t i = 28; i < 44; ++i) {
        const auto& s = d[i];
        CHECK(s.pass == 1 && s.core_step == (int) (i - 28) && s.layer == 12 + (int64_t) (i - 28));
        if (s.layer % 4 == 3) CHECK(s.qsa_slot == next_q++ && s.gdn_slot == -1);
        else CHECK(s.gdn_slot == next_g++ && s.qsa_slot == -1);
        CHECK(s.run_cross_pass_mixer);           // dense: every core step mixes
        CHECK(!s.pending_before);                // so every step before it materializes R
    }
    CHECK(next_g == 42 && next_q == 14);
    CHECK(d[11].save_anchor_after && d[11].materialize_after);   // L11 ends the prelude
    CHECK(d[27].save_mprev_after && d[27].materialize_after);    // L27 pass 0
    CHECK(d[28].run_workspace_entry);
    CHECK(d[43].save_mprev_after && d[43].materialize_after);    // L27 pass 1
    CHECK(d[44].layer == 28 && d[44].pass == 0 && !d[44].pending_before);
    CHECK(d[55].layer == 39 && d[55].materialize_after);

    // Sol62 / alesha: mixers before 15, 19, 23, 27 only
    const LoopAdapter sparse = loaded_40l(2, {15, 19, 23, 27});
    const auto sp = build_loop_schedule_for(sparse, L, I, 0, L);
    CHECK(sp.size() == 56);
    int pending = 0, mixers = 0;
    for (size_t i = 28; i < 44; ++i) {
        const auto& s = sp[i];
        const bool mixer_layer = s.layer == 15 || s.layer == 19 || s.layer == 23 || s.layer == 27;
        CHECK(s.run_cross_pass_mixer == mixer_layer);
        mixers += s.run_cross_pass_mixer ? 1 : 0;
        pending += s.pending_before ? 1 : 0;
        // a step before a mixer step materializes R; the others keep the FFN write fused (except the pass end)
        const bool next_mixer = s.layer == 14 || s.layer == 18 || s.layer == 22 || s.layer == 26;
        CHECK(s.materialize_after == (next_mixer || s.layer == 27));
        CHECK(s.pending_before == !(s.layer == 12 || mixer_layer));
    }
    CHECK(mixers == 4);
    CHECK(pending == 11);   // 16 core steps less the workspace entry and the 4 mixer steps
    for (size_t i = 0; i < 28; ++i) CHECK(sp[i].materialize_after == d[i].materialize_after);   // pass 0 is unchanged
    CHECK(sparse.mixer_at(3) && !sparse.mixer_at(0) && !sparse.mixer_at(16) && !sparse.mixer_at(-1));

    // a stage that does not hold the whole core runs no extra pass in a plain schedule
    const auto half = build_loop_schedule_for(dense, L, I, 0, 20);
    CHECK(half.size() == 20);
    CHECK(half.back().materialize_after);
}

void test_itinerary() {
    constexpr int64_t L = 40, I = 4;
    const LoopAdapter la = loaded_40l(2, {15, 19, 23, 27});
    CHECK(loop_split_cyclic_for(la, {0, 20}));
    CHECK(!loop_split_cyclic_for(la, {0, 12}));
    CHECK(!loop_split_cyclic_for(la, {0, 28}));
    CHECK(!loop_split_cyclic_for(LoopAdapter{}, {0, 20}));
    CHECK(build_loop_itinerary_for(LoopAdapter{}, L, I, {0, 20}).empty());

    // [0, 20) and [20, 40): L0..19 (stage 0), L20..27 (stage 1), pass 1 L12..19 (stage 0), pass 1 L20..27 + coda (stage 1)
    const auto v = build_loop_itinerary_for(la, L, I, {0, 20});
    CHECK(v.size() == 4);
    if (v.size() == 4) {
        CHECK(v[0].owner == 0 && v[1].owner == 1 && v[2].owner == 0 && v[3].owner == 1);
        CHECK(v[0].embed && !v[0].head && v[3].head);
        CHECK(v[0].steps.size() == 20 && v[1].steps.size() == 8 && v[2].steps.size() == 8 && v[3].steps.size() == 20);
        CHECK(v[0].owner_first && v[1].owner_first && !v[2].owner_first && !v[3].owner_first);
        CHECK(!v[0].owner_last && !v[1].owner_last && v[2].owner_last && v[3].owner_last);
        CHECK(v[2].mprev_in == 1);   // pass 1 starts with the workspace entry on the wrap
        CHECK(v[3].mprev_in == 0);   // stage 1 keeps the core's exit itself
        CHECK(v[0].ple);
        // stage 0's extra slots follow its 15 GDN / 5 QSA layers; stage 1's its 30 / 10
        CHECK(v[2].steps[0].layer == 12 && v[2].steps[0].gdn_slot == 15);
        CHECK(v[2].steps[3].layer == 15 && v[2].steps[3].qsa_slot == 5 && v[2].steps[3].run_cross_pass_mixer);
        CHECK(v[3].steps[0].layer == 20 && v[3].steps[0].gdn_slot == 30 && !v[3].steps[0].run_cross_pass_mixer);
        CHECK(v[3].steps[3].layer == 23 && v[3].steps[3].qsa_slot == 10 && v[3].steps[3].run_cross_pass_mixer);
    }
}

void check_sol62(const LoopAdapter& c) {
    CHECK(c.format == kLoopFormatSol62);
    CHECK(c.core_start == 12 && c.core_end == 28);
    CHECK(c.t_max == 3);
    CHECK(c.s_hat_rms_match);
    CHECK(c.delta_rms_match);
    CHECK(c.zero_centered_norm);
    CHECK(c.strip_zero_loras);
    CHECK(c.coda_lora_layers == 0);
    CHECK(c.mode == "gated_workspace");
    CHECK(c.has_mixer.size() == 16);
    for (int s = 0; s < 16; ++s) CHECK(c.mixer_at(s) == (s == 3 || s == 7 || s == 11 || s == 15));
}

void check_alesha(const LoopAdapter& c) {
    CHECK(c.format.empty());
    CHECK(c.core_start == 12 && c.core_end == 28);
    CHECK(c.t_max == 3);
    CHECK(c.lora_alpha == 32.0f);
    CHECK(c.per_pass_conditioning);
    CHECK(c.s_hat_rms_match);
    CHECK(c.delta_rms_match);
    CHECK(!c.zero_centered_norm);
    CHECK(c.coda_lora_layers == 8);
    CHECK(c.mode == "gated_workspace");
    CHECK(c.has_mixer.size() == 16);
    for (int s = 0; s < 16; ++s) CHECK(c.mixer_at(s) == (s == 3 || s == 7 || s == 11 || s == 15));
}

void test_sidecars_inline() {
    std::string err;
    LoopAdapter sol;
    sol.core_start = sol.core_end = -1;
    int passes = 0;
    CHECK(parse_loop_meta_json(kSol62Sidecar, sol, err, &passes));
    CHECK(passes == 3);
    check_sol62(sol);

    LoopAdapter al;
    al.core_start = al.core_end = -1;
    CHECK(parse_loop_meta_json(kAleshaSidecar, al, err, &passes));
    CHECK(passes == 3);
    check_alesha(al);

    // the original flat sidecar: lower-case t_max, 1-centred norms, every core step mixes
    LoopAdapter flat;
    CHECK(parse_loop_meta_json(R"({"core_start": 12, "core_end": 28, "t_max": 2, "lora_alpha": 16, "mode": "gated_workspace",
                                  "per_pass_conditioning": false})", flat, err));
    CHECK(flat.t_max == 2 && flat.lora_alpha == 16.0f && !flat.per_pass_conditioning && flat.has_mixer.empty() &&
          !flat.zero_centered_norm && !flat.s_hat_rms_match);

    auto fails = [&](const std::string& j, const char* why) {
        LoopAdapter x;
        std::string e;
        const bool ok = parse_loop_meta_json(j, x, e);
        CHECK(!ok);
        CHECK(e.find(why) != std::string::npos);
    };
    fails(R"({"format": "something_else"})", "unsupported sidecar format");
    fails(R"({"s_hat_mode": "cubic"})", "unsupported s_hat_mode");
    fails(R"({"hidden_size": 2560})", "hidden_size 2560");
    fails(R"({"hc_count": 2})", "hc_count 2");
    fails(R"({"core_start": 12.5})", "\"core_start\" is not an integer");
    fails(R"({"delta_rms_match": 1})", "\"delta_rms_match\" is not true or false");
    fails(R"({"core_start": 12, "core_end": 28, "mixer_layers": [11]})", "mixer layer 11 is outside");
    fails(R"({"loop_config": [1]})", "loop_config is not an object");
    fails(R"([1, 2])", "not a JSON object");
}

void test_parse_config_files() {
    std::string err, summary;
    const fs::path dir = tmp_dir();

    // alesha_v3's shape: nested sidecar beside a checkpoint whose mixers are core_steps.{3,7,11,15}
    const fs::path a = dir / "ckpt_alesha_like.safetensors";
    write_safetensors(a, workspace_tensors({3, 7, 11, 15}), {{"format", "alesha-v3"}});
    write_text(dir / "ckpt_alesha_like.json", kAleshaSidecar);
    LoopAdapter cfg;
    CHECK(loop_adapter_parse_config(options_for(a), cfg, err));
    check_alesha(cfg);
    CHECK(!cfg.is_loaded && !cfg.loaded());
    CHECK(cfg.num_passes == 2);

    // Sol62-v1's shape: flat sidecar, mixer.<layer>.* tensors; T=3 is its trained maximum, T=4 is refused
    const fs::path s = dir / "sol_like.safetensors";
    write_safetensors(s, {"mixer.15.norm.weight", "mixer.19.norm.weight", "mixer.23.norm.weight", "mixer.27.norm.weight",
                          "pass.1.mixer.15.gamma", "workspace_entry.norm_s.weight"});
    write_text(dir / "sol_like.json", kSol62Sidecar);
    CHECK(loop_adapter_parse_config(options_for(s, 3), cfg, err));
    check_sol62(cfg);
    CHECK(!loop_adapter_parse_config(options_for(s, 4), cfg, err));
    CHECK(err.find("up to T=3") != std::string::npos);

    // a sidecar whose mixer list disagrees with the checkpoint
    const fs::path m = dir / "mismatch.safetensors";
    write_safetensors(m, workspace_tensors({3, 7, 11}));
    write_text(dir / "mismatch.json", R"({"mixer_layers": [15, 19, 23, 27]})");
    CHECK(!loop_adapter_parse_config(options_for(m), cfg, err));
    CHECK(err.find("disagree at layer 27") != std::string::npos);

    // no sidecar: a 40-layer model gets [12, 28) and the mixers the checkpoint holds; a dense checkpoint mixes everywhere
    const fs::path n = dir / "nosidecar.safetensors";
    write_safetensors(n, workspace_tensors({1, 5}));
    CHECK(loop_adapter_parse_config(options_for(n), cfg, err));
    CHECK(cfg.core_start == 12 && cfg.core_end == 28 && cfg.mixer_at(1) && cfg.mixer_at(5) && !cfg.mixer_at(0));
    std::vector<int> all;
    for (int i = 0; i < 16; ++i) all.push_back(i);
    const fs::path dn = dir / "dense.safetensors";
    write_safetensors(dn, workspace_tensors(all));
    CHECK(loop_adapter_parse_config(options_for(dn), cfg, err));
    CHECK(cfg.has_mixer.empty() && cfg.mixer_at(0) && cfg.mixer_at(15));
    // a 36-layer model has no default core range
    LoopAdapterOptions o36 = options_for(dn);
    o36.n_layers = 36;
    CHECK(!loop_adapter_parse_config(o36, cfg, err));
    CHECK(err.find("no default core range for a 36-layer model") != std::string::npos);
    // a mixer outside the core
    const fs::path out = dir / "outside.safetensors";
    write_safetensors(out, {"mixer.11.norm.weight"});
    CHECK(!loop_adapter_parse_config(options_for(out), cfg, err));
    CHECK(err.find("outside the core") != std::string::npos);

    // the options
    LoopAdapterOptions bad = options_for(dn, 1);
    CHECK(!loop_adapter_parse_config(bad, cfg, err) && err.find("must be >= 2") != std::string::npos);
    bad = options_for(dn, 9);
    CHECK(!loop_adapter_parse_config(bad, cfg, err) && err.find("> 8") != std::string::npos);
    bad = options_for(dn);
    bad.cd_omega = std::nanf("");
    CHECK(!loop_adapter_parse_config(bad, cfg, err) && err.find("finite") != std::string::npos);
    bad = options_for(dn);
    bad.cd_thinking = true;
    bad.think_start_id = -1;
    CHECK(!loop_adapter_parse_config(bad, cfg, err) && err.find("--loop-cd-think-ids") != std::string::npos);
    bad = options_for(dn);
    bad.think_only = true;
    bad.think_end_id = -1;
    CHECK(!loop_adapter_parse_config(bad, cfg, err) && err.find("--loop-think-only") != std::string::npos);
    LoopAdapterOptions good = options_for(dn);
    good.think_only = true;
    good.cd_omega = 0.5f;
    good.cd_thinking = true;
    good.think_start_id = 11;
    good.think_end_id = 12;
    CHECK(loop_adapter_parse_config(good, cfg, err));
    CHECK(cfg.think_only && cfg.cd_thinking && cfg.cd_omega == 0.5f && cfg.think_start_id == 11 && cfg.think_end_id == 12);
    CHECK(!loop_adapter_parse_config(options_for(dir / "missing.safetensors"), cfg, err));
    CHECK(err.find("cannot open") != std::string::npos);

    // the backend without kernels reads the file and refuses it, naming what it read
    CHECK(!loop_adapter_load(options_for(a), summary, err));
    CHECK(err.find("no loop kernels") != std::string::npos);
    CHECK(summary.find("core=[12,28)") != std::string::npos && summary.find("mixers=4/16") != std::string::npos);
    CHECK(!loop_adapter().loaded());
    CHECK(loop_extra_gdn_slots(0, 40, 4) == 0);
    CHECK(build_loop_schedule(40, 4, 0, 40).size() == 40);
}

void test_dual_coda() {
    std::string err;
    std::map<std::string, std::string> meta = {{"format", kLoopFormatDualCoda}, {"core_layers", "12..27"}, {"coda_layers", "28..35"}};
    LoopAdapter c;
    c.num_passes = 2;
    c.think_end_id = 777;
    CHECK(parse_loop_dual_coda_meta(meta, c, err));
    CHECK(c.dual_coda && c.core_start == 12 && c.core_end == 28 && c.coda_lora_layers == 8 && c.coda_sel == "universal");
    CHECK(c.think_start_id == kLoopStickyClose && c.think_end_id == 777 && c.cd_thinking && c.cd_omega == 1.0f);
    CHECK(c.zero_centered_norm && c.mode == "dual_coda" && c.t_max == 3);

    LoopAdapter k;
    k.num_passes = 3;
    k.coda_sel = "compact";
    CHECK(parse_loop_dual_coda_meta(meta, k, err) && k.coda_sel == "compact");
    LoopAdapter x;
    x.coda_sel = "wide";
    CHECK(!parse_loop_dual_coda_meta(meta, x, err) && err.find("universal' or 'compact'") != std::string::npos);
    LoopAdapter t4;
    t4.num_passes = 4;
    CHECK(!parse_loop_dual_coda_meta(meta, t4, err) && err.find("2 or 3") != std::string::npos);
    LoopAdapter gap;
    gap.num_passes = 2;
    CHECK(!parse_loop_dual_coda_meta({{"core_layers", "12..27"}, {"coda_layers", "29..35"}}, gap, err));
    CHECK(err.find("not adjacent") != std::string::npos);
    LoopAdapter noend;
    noend.num_passes = 2;
    noend.think_end_id = -1;
    CHECK(!parse_loop_dual_coda_meta(meta, noend, err) && err.find("</think>") != std::string::npos);

    // through a file: the metadata decides, the mixers.<layer>.* tensors are checked against the core
    const fs::path p = tmp_dir() / "dual.safetensors";
    std::vector<std::string> names;
    for (int l = 12; l < 28; ++l) names.push_back("mixers." + std::to_string(l) + ".norm.weight");
    write_safetensors(p, names, meta);
    LoopAdapterOptions o = options_for(p);
    o.coda_sel = "compact";
    CHECK(loop_adapter_parse_config(o, c, err));
    CHECK(c.dual_coda && c.coda_sel == "compact" && c.has_mixer.empty() && c.think_end_id == TE);
}

// A restart with another adapter (or another dual-coda selection) on the same base must not take the last one's states.
void test_adapter_identity_keys() {
    std::string err;
    const fs::path dir = tmp_dir() / "identity";
    fs::create_directories(dir);
    const std::vector<std::string> sol_tensors = {"mixer.15.norm.weight", "mixer.19.norm.weight", "mixer.23.norm.weight",
                                                  "mixer.27.norm.weight", "pass.1.mixer.15.gamma",
                                                  "workspace_entry.norm_s.weight"};
    const fs::path sol = dir / "sol62_v1.safetensors";
    write_safetensors(sol, sol_tensors);
    write_text(dir / "sol62_v1.json", kSol62Sidecar);
    const fs::path ale = dir / "alesha_v3.safetensors";
    write_safetensors(ale, workspace_tensors({3, 7, 11, 15}), {{"format", "alesha-v3"}});
    write_text(dir / "alesha_v3.json", kAleshaSidecar);
    const fs::path dual = dir / "dual.safetensors";
    std::vector<std::string> dual_tensors;
    for (int l = 12; l < 28; ++l) dual_tensors.push_back("mixers." + std::to_string(l) + ".norm.weight");
    write_safetensors(dual, dual_tensors, {{"format", kLoopFormatDualCoda}, {"core_layers", "12..27"}, {"coda_layers", "28..35"}});

    LoopAdapter s, s_again, a, du, dc;
    CHECK(loop_adapter_parse_config(options_for(sol), s, err));
    CHECK(loop_adapter_parse_config(options_for(sol), s_again, err));
    CHECK(loop_adapter_parse_config(options_for(ale), a, err));
    LoopAdapterOptions ou = options_for(dual);
    ou.coda_sel = "universal";
    CHECK(loop_adapter_parse_config(ou, du, err));
    LoopAdapterOptions oc = options_for(dual);
    oc.coda_sel = "compact";
    CHECK(loop_adapter_parse_config(oc, dc, err));

    // the same looped mode (T=2, no LoopCD, no think-only): only the adapter differs
    auto key = [](const LoopAdapter& la) { return loop_cache_key_for(true, 2, 0.0f, false, TS, TE, false, la.adapter_id); };
    CHECK(s.adapter_id != 0 && a.adapter_id != 0 && du.adapter_id != 0 && dc.adapter_id != 0);
    CHECK(key(s) == key(s_again));   // the same file read twice is the same adapter
    CHECK(key(s) != key(a));         // Sol62-v1 vs alesha_v3
    CHECK(key(du) != key(dc));       // dual coda universal vs compact
    CHECK(key(s) != key(du) && key(a) != key(du));
    CHECK(key(s) != loop_cache_key_for(true, 2, 0.0f, false, TS, TE));   // a key with no adapter named

    // alesha_v3 copied over Sol62-v1's path (file and sidecar): a new adapter at the old name
    write_safetensors(sol, workspace_tensors({3, 7, 11, 15}), {{"format", "alesha-v3"}});
    write_text(dir / "sol62_v1.json", kAleshaSidecar);
    LoopAdapter swapped;
    CHECK(loop_adapter_parse_config(options_for(sol), swapped, err));
    CHECK(key(swapped) != key(s));

    // the stock bypass and an unloaded adapter keep their fixed keys whatever the adapter
    CHECK(loop_cache_key_for(true, 1, 0.0f, false, TS, TE, false, s.adapter_id) == 1);
    CHECK(loop_cache_key_for(true, 1, 0.0f, false, TS, TE, false, a.adapter_id) == 1);
    CHECK(loop_cache_key_for(false, 2, 0.0f, false, TS, TE, false, s.adapter_id) == 0);
}

void put_str(std::string& b, const std::string& s) {
    const uint64_t n = s.size();
    b.append(reinterpret_cast<const char*>(&n), 8);
    b += s;
}
template <class T> void put(std::string& b, T v) { b.append(reinterpret_cast<const char*>(&v), sizeof v); }

void test_gguf_token_ids() {
    const fs::path p = tmp_dir() / "vocab.gguf";
    std::string b;
    put<uint32_t>(b, 0x46554747u);
    put<uint32_t>(b, 3);
    put<uint64_t>(b, 0);   // tensors
    put<uint64_t>(b, 5);   // key/value pairs
    put_str(b, "general.architecture"); put<uint32_t>(b, 8); put_str(b, "qwen4exp");
    put_str(b, "test.u32"); put<uint32_t>(b, 4); put<uint32_t>(b, 7);
    put_str(b, "test.arr"); put<uint32_t>(b, 9); put<uint32_t>(b, 4); put<uint64_t>(b, 3);
    for (uint32_t v : {1u, 2u, 3u}) put<uint32_t>(b, v);
    put_str(b, "test.strarr"); put<uint32_t>(b, 9); put<uint32_t>(b, 8); put<uint64_t>(b, 2); put_str(b, "x"); put_str(b, "yy");
    const std::vector<std::string> vocab = {"<|endoftext|>", "a", "<think>x", "<think>", "</think>", "b"};
    put_str(b, "tokenizer.ggml.tokens"); put<uint32_t>(b, 9); put<uint32_t>(b, 8); put<uint64_t>(b, vocab.size());
    for (const auto& t : vocab) put_str(b, t);
    write_text(p, b);

    std::vector<int32_t> ids;
    int64_t n = 0;
    std::string err;
    CHECK(loop_gguf_token_ids(p.string(), {"<think>", "</think>", "<nope>"}, ids, n, err));
    CHECK(n == 6);
    CHECK(ids.size() == 3 && ids[0] == 3 && ids[1] == 4 && ids[2] == -1);

    const fs::path q = tmp_dir() / "not.gguf";
    write_text(q, "GGML????");
    CHECK(!loop_gguf_token_ids(q.string(), {"<think>"}, ids, n, err));
    CHECK(!loop_gguf_token_ids((tmp_dir() / "absent.gguf").string(), {"<think>"}, ids, n, err));

    int32_t s = 0, e = 0;
    CHECK(loop_think_ids_from_vocab(3, 4, 6, s, e) && s == 3 && e == 4);   // the vocabulary's own
    CHECK(loop_think_ids_from_vocab(-1, -1, 248320, s, e) && s == TS && e == TE);   // the Qwen4 fallback
    CHECK(loop_think_ids_from_vocab(5, -1, 248320, s, e) && s == TS && e == TE);
    CHECK(!loop_think_ids_from_vocab(-1, -1, 151936, s, e) && s == -1 && e == -1);
}

void test_real_checkpoints() {
    std::string err;
    LoopAdapter cfg;
    const std::string sol62_path = env_path_or_empty("STRATA_TEST_SOL62_PATH");
    if (sol62_path.empty()) {
        ++g_skipped;
        std::puts("loop_adapter_test: SKIP the Sol62-v1 checkpoint (STRATA_TEST_SOL62_PATH unset)");
    } else if (!fs::exists(sol62_path)) {
        CHECK(false);
        std::fprintf(stderr, "loop_adapter_test: STRATA_TEST_SOL62_PATH not found: %s\n", sol62_path.c_str());
    } else {
        const bool ok = loop_adapter_parse_config(options_for(sol62_path, 2), cfg, err);
        CHECK(ok);
        if (!ok) std::fprintf(stderr, "Sol62-v1: %s\n", err.c_str());
        check_sol62(cfg);
        std::map<std::string, std::string> meta;
        std::vector<LoopTensorEntry> t;
        CHECK(loop_safetensors_header(sol62_path, meta, &t, nullptr, err));
        CHECK(t.size() == 54);   // the sidecar's tensor_count
        std::printf("loop_adapter_test: Sol62-v1 %s\n", loop_adapter_summary(cfg).c_str());
    }
    const std::string alesha_path = env_path_or_empty("STRATA_TEST_ALESHA_PATH");
    if (alesha_path.empty()) {
        ++g_skipped;
        std::puts("loop_adapter_test: SKIP the alesha_v3 checkpoint (STRATA_TEST_ALESHA_PATH unset)");
    } else if (!fs::exists(alesha_path)) {
        CHECK(false);
        std::fprintf(stderr, "loop_adapter_test: STRATA_TEST_ALESHA_PATH not found: %s\n", alesha_path.c_str());
    } else {
        const bool ok = loop_adapter_parse_config(options_for(alesha_path, 2), cfg, err);
        CHECK(ok);
        if (!ok) std::fprintf(stderr, "alesha_v3: %s\n", err.c_str());
        check_alesha(cfg);
        std::map<std::string, std::string> meta;
        std::vector<LoopTensorEntry> t;
        CHECK(loop_safetensors_header(alesha_path, meta, &t, nullptr, err));
        CHECK(t.size() == 730);   // the sidecar's num_tensors
        CHECK(meta["format"] == "alesha-v3");
        std::printf("loop_adapter_test: alesha_v3 %s\n", loop_adapter_summary(cfg).c_str());
    }
}

void test_cache_and_spill_isolation() {
    using namespace strata::core;

    const uint64_t k1 = loop_cache_key_for(true, 1, 0.0f, false, TS, TE);
    const uint64_t k2 = loop_cache_key_for(true, 2, 0.5f, true, TS, TE);
    const uint64_t k3 = loop_cache_key_for(true, 2, 0.5f, true, TS, TE, true);   // the same, think-only
    CHECK(k1 == 1);
    CHECK(k2 >= 2 && k3 >= 2 && k2 != k3);

    const std::vector<int32_t> prompt = {10, 20, 30, 40, 50, 60, 70, 80};
    std::vector<int32_t> extended = prompt;
    extended.push_back(90);
    const std::vector<int64_t> extended64(extended.begin(), extended.end());

    // 1. ConversationCache RAM tier isolation.
    ConversationCache cache(4 * 1024 * 1024, 4);
    CHECK(cache.put(make_saved(prompt, k1)));
    CHECK(cache.put(make_saved(prompt, k2)));
    CHECK(cache.put(make_saved(prompt, k3)));
    CHECK(cache.size() == 3);

    const auto m1 = cache.best(extended64, {}, true, k1);
    const auto m2 = cache.best(extended64, {}, true, k2);
    const auto m3 = cache.best(extended64, {}, true, k3);
    const auto m0 = cache.best(extended64, {}, true, 0);
    CHECK(m1.tokens == (int64_t) prompt.size());
    CHECK(m2.tokens == (int64_t) prompt.size());
    CHECK(m3.tokens == (int64_t) prompt.size());
    CHECK(m1.serial != m2.serial && m2.serial != m3.serial);
    CHECK(m0.tokens == 0);
    CHECK(cache.holds(prompt, {}, true, k3) && !cache.holds(prompt, {}, true, 0));

    // Dropping superseded entries for k1 must NOT drop k2 or k3.
    CHECK(cache.drop_superseded(extended, {}, {}, true, nullptr, k1) == 1);
    CHECK(cache.size() == 2);
    CHECK(cache.best(extended64, {}, true, k1).tokens == 0);
    CHECK(cache.best(extended64, {}, true, k2).tokens == (int64_t) prompt.size());
    CHECK(cache.best(extended64, {}, true, k3).tokens == (int64_t) prompt.size());

    // Retained KV reuse must NOT cross loop_key boundaries.
    auto make_kvs = [&]() {
        std::vector<ConversationKv> kvs(1);
        kvs[0].cells = (int64_t) prompt.size();
        kvs[0].k.resize(32, 0xaa);
        kvs[0].v.resize(32, 0xbb);
        return kvs;
    };
    cache.retain(make_kvs(), (int64_t) prompt.size(), {}, prompt, k1);
    CHECK(cache.has_reuse_for(prompt, k1));
    CHECK(!cache.has_reuse_for(prompt, k2));
    CHECK(cache.take_reuse_for(prompt, k2).kv.empty());
    cache.retain(make_kvs(), (int64_t) prompt.size(), {}, prompt, k1);
    CHECK(!cache.take_reuse_for(prompt, k1).kv.empty());

    // 2. Session file round-trip (legacy loop_key=0 vs LOOPKEY1 tail for loop_key!=0).
    const fs::path root = tmp_dir() / "files";
    fs::create_directories(root);
    SessionFileIdentity id;
    id.model = 0x1111222233334444ull;
    id.config = 0x5555666677778888ull;
    SessionReadLimits lim;
    lim.max_file_bytes = 64ull << 20;
    for (uint64_t lk : {uint64_t(0), k1, k2, k3}) {
        const fs::path p = root / ("sess_" + std::to_string(lk) + ".strata");
        SavedConversation out = make_saved(prompt, lk);
        std::string err;
        size_t nbytes = 0;
        CHECK(session_file_write(p.string(), out, id, nbytes, err));
        SavedConversation in;
        size_t rbytes = 0;
        CHECK(session_file_read(p.string(), id, in, rbytes, err, lim));
        CHECK(in.loop_key == lk);
        CHECK(in.live.ids == prompt);
        CHECK(in.kv.size() == 1 && in.kv[0].k == out.kv[0].k && in.kv[0].v == out.kv[0].v);
    }
    // a key-0 file is exactly the size it always was: the LOOPKEY1 tail is 16 bytes on top, only when a key is set
    CHECK(fs::file_size(root / "sess_1.strata") == fs::file_size(root / "sess_0.strata") + 16);

    // 3. ConversationSpill SSD tier isolation + persistence reopen.
    const fs::path spill_dir = root / "spill";
    std::string serr;
    {
        ConversationSpill spill;
        CHECK(spill.open(spill_dir, 16ull << 20, serr, nullptr, &id));
        CHECK(spill.put(make_saved(prompt, k1), id, serr));
        CHECK(spill.put(make_saved(prompt, k2), id, serr));
        CHECK(spill.put(make_saved(prompt, k3), id, serr));
        CHECK(spill.size() == 3);

        const auto b1 = spill.best(extended64, {}, true, k1);
        const auto b2 = spill.best(extended64, {}, true, k2);
        const auto b3 = spill.best(extended64, {}, true, k3);
        const auto b0 = spill.best(extended64, {}, true, 0);
        CHECK(b1.tokens == (int64_t) prompt.size());
        CHECK(b2.tokens == (int64_t) prompt.size());
        CHECK(b3.tokens == (int64_t) prompt.size());
        CHECK(b1.serial != b2.serial && b2.serial != b3.serial);
        CHECK(b0.tokens == 0);
        spill.close();
    }
    {
        // Reopen persistent spill directory and confirm loop_key metadata survived SPM2 reload.
        ConversationSpill spill;
        size_t adopted = 0;
        CHECK(spill.open(spill_dir, 16ull << 20, serr, nullptr, &id, &adopted));
        CHECK(adopted == 3);
        CHECK(spill.best(extended64, {}, true, k1).tokens == (int64_t) prompt.size());
        CHECK(spill.best(extended64, {}, true, k2).tokens == (int64_t) prompt.size());
        CHECK(spill.best(extended64, {}, true, k3).tokens == (int64_t) prompt.size());
        CHECK(spill.best(extended64, {}, true, 0).tokens == 0);
        // Supersede k1 only; k2 and k3 must remain on SSD.
        CHECK(spill.drop_superseded(extended, {}, true, k1).size() == 1);
        CHECK(spill.best(extended64, {}, true, k1).tokens == 0);
        CHECK(spill.best(extended64, {}, true, k2).tokens == (int64_t) prompt.size());
        CHECK(spill.best(extended64, {}, true, k3).tokens == (int64_t) prompt.size());
        spill.close();
    }
    // the images the writer still holds in RAM follow the same rule
    const SavedConversation held = make_saved(prompt, k3);
    CHECK(conversation_image_prefix(held, extended64, {}, true, k3).first == (int64_t) prompt.size());
    CHECK(conversation_image_prefix(held, extended64, {}, true, k2).first == 0);
}

}  // namespace

int main() {
    test_think_mask_semantics();
    test_think_only_cut();
    test_loop_cache_keys();
    test_layer_defaults();
    test_schedule_40l();
    test_itinerary();
    test_sidecars_inline();
    test_parse_config_files();
    test_dual_coda();
    test_adapter_identity_keys();
    test_gguf_token_ids();
    test_real_checkpoints();
    test_cache_and_spill_isolation();
    std::error_code ec;
    if (!g_tmp.empty()) fs::remove_all(g_tmp, ec);
    std::printf("loop_adapter_test: %d checks, %d failed, %d skipped\n", g_checks, g_failed, g_skipped);
    return g_failed == 0 ? 0 : 1;
}
