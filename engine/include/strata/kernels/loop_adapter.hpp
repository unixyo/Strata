// include/strata/kernels/loop_adapter.hpp - the looped recurrent-core adapter of Qwen4-35B-A3B (q4_lite, STRATA_WITH_LOOP).
//
// Opt-in (--loop-adapter <ckpt.safetensors> [--loop-passes N]): when unloaded, zero overhead and byte-identical to stock
// Strata.  When loaded, a window runs T passes over the core layers [core_start, core_end): an anchor-grounded 4-stream
// workspace entry before the first core step of every extra pass, a 4-stream cross-pass mixer before each core step that
// has one (LoopAdapter::mixer_at), per-pass core LoRAs, coda LoRAs on [core_end, core_end + coda_lora_layers), and
// distinct GDN / QSA state slots per extra pass while every base weight and routed expert is shared.
//
// Three checkpoint families describe themselves differently; loop_adapter_parse_config reads each into one LoopAdapter:
//   * Sol62-v1   sidecar "format": "mlx_serve_looped_qwen4_exp_v1", flat keys, sparse mixers ("mixer_layers"),
//                "s_hat_mode": "rms_match", "delta_rms_match", norm weights stored 0-centred (effective weight 1 + w)
//   * alesha_v3  sidecar with a nested "loop_config" and a root "T_max"; norm weights stored 1-centred
//   * dual coda  safetensors __metadata__ "format": "strata_dual_coda_loop_v1" (coda LoRA set universal | compact)
// The host side (parsing, schedules, state-slot counts, <think> gating, cache keys, the vocabulary lookup) is
// src/core/loop_adapter_host.cpp, shared by strata_kernels and loop_adapter_test.  The device store and the kernels are
// the backend's: src/kernels/loop_adapter_stub.cpp refuses every load until the HIP kernels exist.
#pragma once

#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace strata::kernels {

enum class LoopTarget : int {
    kGdnQkv = 0,
    kGdnZ = 1,
    kGdnA = 2,
    kGdnB = 3,
    kGdnOut = 4,
    kQsaQ = 5,
    kQsaK = 6,
    kQsaV = 7,
    kQsaO = 8,
    kMoeGate = 9,
    kShGate = 10,
    kShUp = 11,
    kShDown = 12,
    kAttn = 13,   ///< strata_dual_coda_loop_v1: hidden -> r -> hidden delta on the token-mixer block's output (input: the HC-mixed block input)
    kMlp = 14,    ///< same, on the MoE block's output (input: the HC-mixed MoE input)
    kCount = 15,
};

/// think_start_id value that selects the "sticky close" gate of the dual-coda format: the per-token flag is 1 from the
/// first `</think>` token (inclusive) to the end of the sequence (the trainer's `cumsum(ids == </think>) > 0`).
constexpr int32_t kLoopStickyClose = -2;
/// Qwen4-35B-A3B's <think> and </think>: the fallback when the model's vocabulary does not name them.
constexpr int32_t kLoopThinkStartQwen4 = 248068;
constexpr int32_t kLoopThinkEndQwen4 = 248069;
/// A vocabulary at least this large is the Qwen4 one (248320 entries), where the fallback IDs above hold.
constexpr int64_t kLoopQwen4MinVocab = 248000;
inline constexpr const char* kLoopFormatSol62 = "mlx_serve_looped_qwen4_exp_v1";
inline constexpr const char* kLoopFormatDualCoda = "strata_dual_coda_loop_v1";

struct LoopLoraPair {
    const float* a = nullptr;      ///< device [rank, in_dim] FP32 row-major
    const float* b_eff = nullptr;  ///< device [out_dim, rank] FP32 row-major (alpha/rank * pass_gate pre-folded)
    int in_dim = 0;
    int out_dim = 0;
    int rank = 0;
    bool valid() const { return a != nullptr && b_eff != nullptr && rank > 0; }
};

struct LoopStep {
    int64_t layer = 0;                 ///< physical layer 0..n_layers-1 (base weights & routed experts)
    int pass = 0;                      ///< 0 = prelude / core pass 0 / coda; 1..T-1 = extra core passes
    int core_step = -1;                ///< 0..(core_end-core_start-1) on pass >= 1, else -1
    int64_t gdn_slot = -1;             ///< GDN state ordinal (allocated in SessionState::gdn_state)
    int64_t qsa_slot = -1;             ///< QSA state ordinal (allocated in SessionState::qsa_states)
    bool save_anchor_before = false;   ///< true before core_start on pass 0 when stage starts at core_start
    bool save_anchor_after = false;    ///< true after prelude end (layer == core_start - 1)
    bool save_mprev_after = false;     ///< true after core_end - 1 on every pass
    bool run_workspace_entry = false;  ///< true before core_step == 0 on pass >= 1
    bool run_cross_pass_mixer = false; ///< true before a core step on pass >= 1 that has a mixer (LoopAdapter::mixer_at)
    bool materialize_after = false;    ///< true if R must be materialized at end of this step
    bool pending_before = false;       ///< true if previous step left a deferred FFN write
};

struct LoopAdapter {
    bool is_loaded = false;
    int num_passes = 1;            ///< T (1 = off, 2+ = looped)
    int core_start = 12;           ///< inclusive (loop_adapter_layer_defaults: 12 on 40 layers, 16 on 48)
    int core_end = 28;             ///< exclusive (28 on 40 layers, 32 on 48)
    int coda_lora_layers = 8;      ///< layers [core_end, core_end + coda_lora_layers)
    int t_max = 3;                 ///< checkpoint trained T_max (for slot clamping)
    float lora_alpha = 32.0f;
    float cd_omega = 0.0f;
    bool cd_thinking = false;      ///< --loop-cd-thinking: gate LoopCD-Hidden to active <think>...</think> spans
    bool think_only = false;       ///< --loop-think-only: T passes until a generated </think> is committed, then T = 1
    int32_t think_start_id = kLoopThinkStartQwen4;  ///< <think> (the model's vocabulary, else the Qwen4 fallback)
    int32_t think_end_id = kLoopThinkEndQwen4;      ///< </think>
    int64_t n_layers = 40;
    int64_t n_embd = 2048;
    int64_t hc = 4;
    int64_t hc_dim = 8192;
    int entry_rank = 128;
    int mixer_rank = 128;
    int total_lora_hooks = 0;
    bool per_pass_conditioning = true;  ///< "per_pass_conditioning": fold pass_delta / rem_delta into the gates
    bool s_hat_rms_match = false;  ///< "s_hat_mode": "rms_match": the entry's normalized state is rescaled to the anchor's RMS
    bool delta_rms_match = false;  ///< "delta_rms_match": true
    bool zero_centered_norm = false;  ///< norm weights stored 0-centred, effective weight 1 + w (Sol62-v1, dual coda)
    bool strip_zero_loras = false; ///< "strip_zero_loras": a LoRA pair whose B is all zero is skipped at upload
    std::vector<bool> has_mixer;   ///< per core step (length core_len()); empty: every core step has a mixer
    std::string mode = "gated_workspace";
    std::string format;            ///< the sidecar's or the safetensors metadata's "format" ("" for the original sidecars)
    std::string ckpt_path;
    // strata_dual_coda_loop_v1 (the owner's Qwen4-35B-A3B-Loop.safetensors), trainer 03_train_dual_coda_loop.py:
    bool dual_coda = false;        ///< true: mixer = anchor + sigmoid(gate) * up(silu(down(rms(exit - x)))), entry = the anchor,
                                   ///< LoRAs on the block outputs (scale 0.25), coda LoRA delta * (after </think> ? cd_omega[l] : 1)
    std::string coda_sel = "universal";  ///< "universal" | "compact" (coda_lora.<sel>.*)
    std::vector<float> coda_cd;    ///< meta.cd_omega, one per coda layer (host copy)
    uint64_t adapter_id = 0;       ///< loop_adapter_identity of the parsed checkpoint (0: none parsed)

    bool loaded() const { return is_loaded && num_passes >= 2; }
    int core_len() const { return core_end - core_start; }
    int extra_passes() const { return loaded() ? (num_passes - 1) : 0; }
    /// Does core step `core_step` (0 .. core_len() - 1) run the cross-pass mixer on an extra pass?
    bool mixer_at(int core_step) const {
        if (core_step < 0 || core_step >= core_len()) return false;
        return has_mixer.empty() || (core_step < (int) has_mixer.size() && has_mixer[(size_t) core_step]);
    }

    /// Lookup pre-folded LoRA for `(pass, physical_layer, target)`. Returns null if absent.
    const LoopLoraPair* lora(int pass, int64_t layer, LoopTarget target) const;

    /// True if any LoRA is attached for `(pass, physical_layer)` on the given target.
    bool has_lora(int pass, int64_t layer, LoopTarget target) const { return lora(pass, layer, target) != nullptr; }

    /// True if any GDN LoRA (qkv/z/a/b/out) is active on `(pass, layer)`.
    bool has_gdn_lora(int pass, int64_t layer) const {
        return has_lora(pass, layer, LoopTarget::kGdnQkv) || has_lora(pass, layer, LoopTarget::kGdnZ) ||
               has_lora(pass, layer, LoopTarget::kGdnA) || has_lora(pass, layer, LoopTarget::kGdnB) ||
               has_lora(pass, layer, LoopTarget::kGdnOut);
    }

    /// True if any shared-expert LoRA (gate/up/down) is active on `(pass, layer)`.
    bool has_sh_lora(int pass, int64_t layer) const {
        return has_lora(pass, layer, LoopTarget::kShGate) || has_lora(pass, layer, LoopTarget::kShUp) ||
               has_lora(pass, layer, LoopTarget::kShDown);
    }
};

/// What a load is asked for: the start-up flags and the model's shape.
struct LoopAdapterOptions {
    std::string path;                       ///< --loop-adapter (.safetensors; the sidecar is <stem>.json beside it)
    int num_passes = 2;                     ///< --loop-passes
    float cd_omega = 0.0f;                  ///< --loop-cd-omega
    bool cd_thinking = false;               ///< --loop-cd-thinking
    bool think_only = false;                ///< --loop-think-only
    int32_t think_start_id = kLoopThinkStartQwen4;
    int32_t think_end_id = kLoopThinkEndQwen4;
    std::string coda_sel = "universal";     ///< --loop-coda (the dual-coda file only)
    int64_t n_layers = 40;
    int64_t n_embd = 2048;
    int64_t hc = 4;
};

// ---- the backend (src/kernels/loop_adapter_stub.cpp; the device kernels in stage 2) ----

/// Global loaded loop adapter (unloaded by default).
const LoopAdapter& loop_adapter();

/// Load the checkpoint (loop_adapter_parse_config, then the device upload of every pre-folded weight and the fixed
/// scratch buffers on the current device).  `summary`: one line for the start-up log.
bool loop_adapter_load(const LoopAdapterOptions& opt, std::string& summary, std::string& err);

/// loop_lora_add for the dual-coda hooks (kAttn / kMlp): on a coda layer the LoRA delta of row t is scaled by
/// `flag[t] > 0.5 ? cd_omega[layer - core_end] : 1` (flag = the after-</think> per-token vector, device, [n_tok]).
void loop_lora_add_gated(const float* x, int x_ld, float* y, int y_ld, int pass, int64_t layer, LoopTarget target,
                         int n_tok, void* stream, const float* flag);

/// Replicate the loaded loop adapter onto the current device (for `--layer-split` multi-GPU stages).
/// No-op if unloaded or already present on the current device.
bool loop_adapter_replicate(std::string& err);

/// Free GPU memory held by the global loop adapter (safe to call on shutdown).
void loop_adapter_free();

/// Anchor-grounded 4-stream HCWorkspaceEntry for `pass_idx = pass - 1` (`0 .. T-2`).
/// `anchor`, `m_prev`, `R_out` are `[n_tok, hc_dim]` contiguous FP32 on device (`R_out` may alias `m_prev`).
void loop_workspace_entry(const float* anchor, const float* m_prev, float* R_out, int pass_idx, int n_tok,
                          void* stream);

/// 4-stream HCCrossPassMixer for `pass_idx = pass - 1`, `core_step = 0 .. core_len - 1` (a step with a mixer).
/// `x`, `m_prev`, `R_out` are `[n_tok, hc_dim]` contiguous FP32 on device (`R_out` may alias `x`).
void loop_cross_pass_mixer(const float* x, const float* m_prev, float* R_out, int pass_idx, int core_step, int n_tok,
                           void* stream);

/// Add LoRA delta `y += (x @ A^T) @ B_eff^T` for `n_tok` rows with arbitrary input/output row strides.
/// No-op if no LoRA is registered for `(pass, layer, target)`.
void loop_lora_add(const float* x, int x_ld, float* y, int y_ld, int pass, int64_t layer, LoopTarget target,
                   int n_tok, void* stream);

/// Same as `loop_lora_add`, reading IEEE FP16 (`uint16_t`) activations `x_f16` (used by prefill GEMM path).
void loop_lora_add_f16(const uint16_t* x_f16, int x_ld, float* y, int y_ld, int pass, int64_t layer,
                       LoopTarget target, int n_tok, void* stream);

/// Batched GDN alpha/beta epilogue for `n_tok` rows:
///   gate_out[t, h] = softplus(alpha[t, h] + dt[h]) * ssm_a[h]
///   beta_out[t, h] = sigmoid(beta[t, h])
void loop_gdn_ab_epilogue(const float* alpha, const float* beta, const float* dt, const float* ssm_a,
                          float* gate_out, float* beta_out, int hv, int n_tok, void* stream);

/// Optional ratio-preserving LoopCD-Hidden on `[n_tok, hc_dim]` when `omega != 0.0f`.
void loop_cd_hidden(const float* m_cur, const float* m_ref, float* R_out, float omega, int n_tok, void* stream);

/// Graph-safe per-token ratio-preserving LoopCD-Hidden on `[n_tok, hc_dim]`.
/// Reads `omega_per_tok[t]` from device memory; tokens with `omega == 0.0f` leave `R_out` bit-identical to `m_cur`.
void loop_cd_hidden_per_tok(const float* m_cur, const float* m_ref, float* R_out, const float* omega_per_tok,
                            int n_tok, void* stream);

// ---- the host side (src/core/loop_adapter_host.cpp) ----

/// One tensor of a safetensors header (no data read).
struct LoopTensorEntry {
    std::string name;
    std::string dtype;
    std::vector<int64_t> shape;
    uint64_t begin = 0;   ///< data_offsets[0], relative to the data section
    uint64_t end = 0;     ///< data_offsets[1]
};

/// Read a safetensors file's header: the `__metadata__` strings and (optional) the tensor entries, checked against the
/// file's size.  `data_base` (optional): where the data section starts.
bool loop_safetensors_header(const std::string& path, std::map<std::string, std::string>& meta,
                             std::vector<LoopTensorEntry>* tensors, uint64_t* data_base, std::string& err);

/// The sidecar of a checkpoint: `<stem>.json` beside `<stem>.safetensors`.
std::string loop_sidecar_path(const std::string& safetensors_path);

/// The core range of an `n_layers` trunk before any sidecar key: 40 layers (Qwen4-35B-A3B) [12, 28), 48 layers [16, 32).
/// False (core range set to -1) for any other trunk: its sidecar has to name core_start and core_end.
bool loop_adapter_layer_defaults(LoopAdapter& cfg, int64_t n_layers);

/// Parse one sidecar JSON text into `cfg`: the flat keys of Sol62-v1 and of the original sidecars, or alesha_v3's nested
/// "loop_config" (with "T_max" at the root).  An absent key keeps cfg's value; a key of the wrong type, an unknown
/// "format" or "s_hat_mode", a "hidden_size" / "hc_count" other than cfg.n_embd / cfg.hc, or a mixer layer outside the
/// core fails.  `file_passes` (optional): the file's own "num_passes" (0 when absent); --loop-passes decides T.
bool parse_loop_meta_json(const std::string& text, LoopAdapter& cfg, std::string& err, int* file_passes = nullptr);

/// strata_dual_coda_loop_v1 metadata ("core_layers" / "coda_layers" as "a..b", inclusive and adjacent) into `cfg`, which
/// carries the request's num_passes (2 or 3), coda_sel ("universal" | "compact") and think_end_id.
bool parse_loop_dual_coda_meta(const std::map<std::string, std::string>& meta, LoopAdapter& cfg, std::string& err);

/// The checkpoint's mixer tensors against cfg.has_mixer (core_steps.<i>.mixer.*, mixer.<layer>.*, mixers.<layer>.*): a
/// sidecar list must match them exactly; without one, a checkpoint holding mixers on some core steps only sets has_mixer.
bool loop_adapter_check_mixers(const std::vector<LoopTensorEntry>& tensors, LoopAdapter& cfg, std::string& err);

/// Everything loop_adapter_load does before the device upload: the options checked, the layer defaults, the sidecar, the
/// safetensors header (dual-coda metadata, mixer tensors), the ranges validated.  `cfg.is_loaded` stays false.
bool loop_adapter_parse_config(const LoopAdapterOptions& opt, LoopAdapter& cfg, std::string& err);

/// Which checkpoint `cfg` is (never 0): its normalized path, the sizes of the file and of its sidecar, its format, mode,
/// coda selection and core range.  Cache keys and session files of one adapter never pass for another's.
uint64_t loop_adapter_identity(const LoopAdapter& cfg);

/// One start-up line for a parsed or loaded adapter.
std::string loop_adapter_summary(const LoopAdapter& cfg);

/// Scan a GGUF file's `tokenizer.ggml.tokens` for each of `texts`: `ids[i]` is its index, or -1 when absent.
/// `n_vocab`: the list's length.  False only when the file cannot be read as GGUF v3 or has no token list.
bool loop_gguf_token_ids(const std::string& gguf_path, const std::vector<std::string>& texts, std::vector<int32_t>& ids,
                         int64_t& n_vocab, std::string& err);

/// The <think> / </think> IDs a model uses: the ones its vocabulary names, else the Qwen4 ones for a vocabulary of at
/// least kLoopQwen4MinVocab entries.  False (both -1) when neither applies.
bool loop_think_ids_from_vocab(int32_t found_start, int32_t found_end, int64_t n_vocab, int32_t& start, int32_t& end);

/// Number of extra GDN / QSA state slots needed for `[layer_lo, layer_hi)` by adapter `la` (0 when it is unloaded).
int64_t loop_extra_gdn_slots_for(const LoopAdapter& la, int64_t layer_lo, int64_t layer_hi, int64_t qsa_interval);
int64_t loop_extra_qsa_slots_for(const LoopAdapter& la, int64_t layer_lo, int64_t layer_hi, int64_t qsa_interval);
/// The same for the global adapter.
int64_t loop_extra_gdn_slots(int64_t layer_lo, int64_t layer_hi, int64_t qsa_interval);
int64_t loop_extra_qsa_slots(int64_t layer_lo, int64_t layer_hi, int64_t qsa_interval);

/// The ordered execution schedule of `[layer_lo, layer_hi)` under adapter `la`.
/// When unloaded or `bypass == true` (per-request `loop_passes=1`), returns `[layer_lo, ..., layer_hi - 1]` with
/// `pass = 0` and standard state ordinals.  The extra passes' state ordinals follow the stage's base range (the order
/// session_init carves the extra slots in).  A core step without a mixer leaves R pending (no forced materialize).
std::vector<LoopStep> build_loop_schedule_for(const LoopAdapter& la, int64_t n_layers, int64_t qsa_interval,
                                              int64_t layer_lo, int64_t layer_hi, bool bypass = false);
/// The same for the global adapter.
std::vector<LoopStep> build_loop_schedule(int64_t n_layers, int64_t qsa_interval, int64_t layer_lo, int64_t layer_hi,
                                          bool bypass = false);

/// One visit of a cyclic layer split: a run of consecutive steps of the whole model's looped order that one physical
/// stage executes before the residual moves to another stage.  The global order is [0, core_end) on pass 0, then
/// [core_start, core_end) on every pass 1..T-1, then the coda [core_end, n_layers) on pass 0.
struct LoopVisit {
    int owner = 0;                  ///< physical stage index (the owner of every step's layer)
    std::vector<LoopStep> steps;    ///< state ordinals are the owner's (its session carve: base range, then extras)
    bool embed = false;             ///< the first visit: embeds the tokens (no hand-in)
    bool head = false;              ///< the final visit: runs the head (no hand-out)
    int mprev_in = 0;               ///< 0: none; 1: m_prev is the handed-in residual (the wrap); 2: relayed beside it
    bool mprev_out = false;         ///< the next visit takes m_prev relayed (mprev_in == 2)
    bool owner_first = false;       ///< the owner's first visit of a window / chunk
    bool owner_last = false;        ///< the owner's last visit of a window / chunk
    bool ple = false;               ///< holds layer 1 on pass 0 (the PLE block)
};

/// True when `la` is loaded and a stage boundary in `stage_begin` (the first layer of each stage, [0] == 0) lies
/// strictly inside the recurrent core: the stages then run a cyclic itinerary (build_loop_itinerary).
bool loop_split_cyclic_for(const LoopAdapter& la, const std::vector<int64_t>& stage_begin);
bool loop_split_cyclic(const std::vector<int64_t>& stage_begin);

/// The cyclic itinerary of a layer split (empty when unloaded).  Visits are in execution order; each physical stage
/// owns several.  Pass-0 steps use the whole-model state ordinals; a pass p >= 1 step on a stage [u, v) uses
/// F(v) + (p - 1) * h + r, where F counts the layers of its type before v, h is the stage's core layers of that type
/// and r the layer's rank among them - the order session_init carves the stage's extra slots in.
std::vector<LoopVisit> build_loop_itinerary_for(const LoopAdapter& la, int64_t n_layers, int64_t qsa_interval,
                                                const std::vector<int64_t>& stage_begin);
std::vector<LoopVisit> build_loop_itinerary(int64_t n_layers, int64_t qsa_interval, const std::vector<int64_t>& stage_begin);

/// Does a step's output feed a DFlash2 tap?  Outside the core only pass 0 runs; inside it the last pass is final.
inline bool loop_tap_pass(const LoopStep& s, const LoopAdapter& la, bool bypass = false) {
    if (!la.loaded() || bypass) return true;
    const bool core = s.layer >= la.core_start && s.layer < la.core_end;
    return core ? s.pass == la.num_passes - 1 : s.pass == 0;
}

/// Advance thinking-span state by one token (vllm_looped_qwen38 `compute_thinking_token_mask` semantics with
/// `default_thinking=False, include_end_token=False`): entering `<think>` turns gating on (inclusive of `<think>`),
/// seeing `</think>` turns gating off immediately (exclusive of `</think>`).  `think_start_id == kLoopStickyClose`:
/// on from the first `</think>` (inclusive) for good.
bool loop_think_step(bool in_thinking, int64_t token, int32_t think_start_id, int32_t think_end_id);

/// Thinking-span state after consuming `tokens[0 .. n-1]` from initial state `in_thinking`.
bool loop_think_state_after(const int32_t* tokens, int64_t n, int32_t think_start_id, int32_t think_end_id,
                            bool in_thinking = false);
bool loop_think_state_after(const int64_t* tokens, int64_t n, int32_t think_start_id, int32_t think_end_id,
                            bool in_thinking = false);

/// Fill `omega_out[0 .. n-1]` with per-token effective LoopCD-Hidden weights for `tokens[0 .. n-1]`,
/// returning the updated thinking-span state after `tokens[n-1]`.
/// When `cd_thinking` is false, fills every entry with `omega` (unconditional legacy behavior).
/// When `cd_thinking` is true, sets `omega_out[i] = omega` iff token `i` is inside an active `<think>` span.
bool loop_cd_fill_omega(const int32_t* tokens, int64_t n, float omega, bool cd_thinking, int32_t think_start_id,
                        int32_t think_end_id, bool in_thinking, float* omega_out);
bool loop_cd_fill_omega(const int64_t* tokens, int64_t n, float omega, bool cd_thinking, int32_t think_start_id,
                        int32_t think_end_id, bool in_thinking, float* omega_out);

/// --loop-think-only: the index of the first `</think>` among `tokens[0 .. n-1]` (the last token a looped window may
/// commit), or -1.
int loop_think_end_index(const int32_t* tokens, int n, int32_t think_end_id);

/// Conversation-cache / checkpoint compatibility key for the active loop execution mode.
/// Returns 0 when no loop adapter is loaded, 1 for stock T=1 single-pass bypass (invariant to the other knobs),
/// and a non-zero hash >= 2 encoding `(active_passes, cd_omega, cd_thinking, think_ids, think_only)` for looped T >= 2
/// requests (think_only off hashes exactly as before think_only existed).  `adapter_id` (loop_adapter_identity) is mixed
/// into the looped keys when non-zero, so two adapters' looped states never share a key.
uint64_t loop_cache_key_for(bool loaded, int active_passes, float cd_omega, bool cd_thinking, int32_t think_start_id,
                            int32_t think_end_id, bool think_only = false, uint64_t adapter_id = 0);

inline uint64_t loop_cache_key(int active_passes, float cd_omega, bool cd_thinking, bool think_only = false) {
    const LoopAdapter& la = loop_adapter();
    return loop_cache_key_for(la.loaded(), active_passes, cd_omega, cd_thinking, la.think_start_id, la.think_end_id,
                              think_only, la.adapter_id);
}

}  // namespace strata::kernels
