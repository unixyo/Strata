// src/core/loop_adapter_host.cpp - the host side of the looped-core adapter (strata/kernels/loop_adapter.hpp): checkpoint
// metadata, the vocabulary's <think> IDs, schedules, state-slot counts, <think> gating and cache keys.  No device code:
// strata_kernels links it beside the backend (loop_adapter_stub.cpp), loop_adapter_test beside the stub.
#include "strata/kernels/loop_adapter.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <utility>

namespace strata::kernels {
namespace {

// Minimal, zero-dependency JSON parser for the safetensors header and the sidecar.
struct JsonVal {
    enum Type { kNull, kBool, kNum, kStr, kArr, kObj } type = kNull;
    bool b = false;
    double num = 0.0;
    std::string str;
    std::vector<JsonVal> arr;
    std::map<std::string, JsonVal> obj;
};

struct JsonParser {
    const char* p = nullptr;
    const char* end = nullptr;
    int depth = 0;

    void skip_ws() {
        while (p < end && (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r')) ++p;
    }

    bool parse_str(std::string& out) {
        skip_ws();
        if (p >= end || *p != '"') return false;
        ++p;
        out.clear();
        while (p < end && *p != '"') {
            if (*p == '\\') {
                ++p;
                if (p >= end) return false;
                switch (*p) {
                    case '"': out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/': out.push_back('/'); break;
                    case 'n': out.push_back('\n'); break;
                    case 'r': out.push_back('\r'); break;
                    case 't': out.push_back('\t'); break;
                    default: out.push_back(*p); break;
                }
                ++p;
            } else {
                out.push_back(*p++);
            }
        }
        if (p >= end || *p != '"') return false;
        ++p;
        return true;
    }

    bool parse_val(JsonVal& out) {
        skip_ws();
        if (p >= end || depth > 64) return false;
        if (*p == '"') {
            out.type = JsonVal::kStr;
            return parse_str(out.str);
        }
        if (*p == '{' || *p == '[') {
            const bool is_obj = *p == '{';
            out.type = is_obj ? JsonVal::kObj : JsonVal::kArr;
            ++p;
            skip_ws();
            if (p < end && *p == (is_obj ? '}' : ']')) { ++p; return true; }
            ++depth;
            for (;;) {
                JsonVal v;
                if (is_obj) {
                    std::string k;
                    if (!parse_str(k)) return false;
                    skip_ws();
                    if (p >= end || *p != ':') return false;
                    ++p;
                    if (!parse_val(v)) return false;
                    out.obj[std::move(k)] = std::move(v);
                } else {
                    if (!parse_val(v)) return false;
                    out.arr.push_back(std::move(v));
                }
                skip_ws();
                if (p < end && *p == ',') { ++p; continue; }
                if (p < end && *p == (is_obj ? '}' : ']')) { ++p; --depth; return true; }
                return false;
            }
        }
        if (end - p >= 4 && std::memcmp(p, "true", 4) == 0) { out.type = JsonVal::kBool; out.b = true; p += 4; return true; }
        if (end - p >= 5 && std::memcmp(p, "false", 5) == 0) { out.type = JsonVal::kBool; out.b = false; p += 5; return true; }
        if (end - p >= 4 && std::memcmp(p, "null", 4) == 0) { out.type = JsonVal::kNull; p += 4; return true; }
        // strtod would read past `end` on an unterminated buffer: copy the number's characters first
        const char* q = p;
        while (q < end && (std::strchr("+-.eE", *q) != nullptr || (*q >= '0' && *q <= '9'))) ++q;
        if (q == p) return false;
        const std::string digits(p, q);
        char* ep = nullptr;
        out.type = JsonVal::kNum;
        out.num = std::strtod(digits.c_str(), &ep);
        if (ep != digits.c_str() + digits.size()) return false;
        p = q;
        return true;
    }
};

bool parse_json(const std::string& text, JsonVal& root) {
    JsonParser jp{text.data(), text.data() + text.size()};
    if (!jp.parse_val(root)) return false;
    jp.skip_ws();
    return jp.p == jp.end;
}

const JsonVal* member(const JsonVal& o, const char* key) {
    if (o.type != JsonVal::kObj) return nullptr;
    const auto it = o.obj.find(key);
    return it == o.obj.end() ? nullptr : &it->second;
}

bool json_int(const JsonVal& v, int& out) {
    if (v.type != JsonVal::kNum || !std::isfinite(v.num) || v.num != std::floor(v.num) || v.num < -2147483648.0 ||
        v.num > 2147483647.0)
        return false;
    out = (int) v.num;
    return true;
}

bool ends_with(const std::string& s, const char* suffix) {
    const size_t n = std::strlen(suffix);
    return s.size() >= n && s.compare(s.size() - n, n, suffix) == 0;
}

bool parse_range(const std::map<std::string, std::string>& meta, const char* key, int& lo, int& hi_excl) {
    const auto it = meta.find(key);   // "12..27" (inclusive)
    int a = 0, b = 0;
    char tail = 0;
    if (it == meta.end() || std::sscanf(it->second.c_str(), "%d..%d%c", &a, &b, &tail) != 2 || b < a) return false;
    lo = a;
    hi_excl = b + 1;
    return true;
}

template <class Token>
bool think_state_after(const Token* tokens, int64_t n, int32_t think_start_id, int32_t think_end_id, bool in_thinking) {
    if (tokens == nullptr || n <= 0 || (think_start_id < 0 && think_start_id != kLoopStickyClose) || think_end_id < 0 ||
        think_start_id == think_end_id)
        return in_thinking;
    bool s = in_thinking;
    for (int64_t i = 0; i < n; ++i) s = loop_think_step(s, (int64_t) tokens[i], think_start_id, think_end_id);
    return s;
}

template <class Token>
bool cd_fill_omega(const Token* tokens, int64_t n, float omega, bool cd_thinking, int32_t think_start_id,
                   int32_t think_end_id, bool in_thinking, float* omega_out) {
    if (n <= 0 || omega_out == nullptr) return in_thinking;
    bool s = in_thinking;
    if (think_start_id == kLoopStickyClose && think_end_id >= 0) {   // dual-coda: flag = 1 from </think> on (omega unused)
        for (int64_t i = 0; i < n; ++i) {
            s = loop_think_step(s, (int64_t) tokens[i], think_start_id, think_end_id);
            omega_out[i] = s ? 1.0f : 0.0f;
        }
        return s;
    }
    if (!cd_thinking || think_start_id < 0 || think_end_id < 0 || think_start_id == think_end_id) {
        for (int64_t i = 0; i < n; ++i) omega_out[i] = omega;
        return s;
    }
    for (int64_t i = 0; i < n; ++i) {
        s = loop_think_step(s, (int64_t) tokens[i], think_start_id, think_end_id);
        omega_out[i] = s ? omega : 0.0f;
    }
    return s;
}

// Is `name` a mixer's norm tensor, and of which core step: core_steps.<i>.mixer.* (step i), mixer.<layer>.* (Sol62-v1)
// and mixers.<layer>.* (dual coda), both physical layers.
bool mixer_norm_step(const std::string& name, int core_start, int& step) {
    auto num_between = [&](const char* prefix, const char* rest, long& v) {
        const size_t n = std::strlen(prefix);
        if (name.compare(0, n, prefix) != 0) return false;
        size_t i = n;
        v = 0;
        if (i >= name.size() || name[i] < '0' || name[i] > '9') return false;
        while (i < name.size() && name[i] >= '0' && name[i] <= '9' && v < 100000) v = v * 10 + (name[i++] - '0');
        return name.compare(i, std::string::npos, rest) == 0;
    };
    long v = 0;
    if (num_between("core_steps.", ".mixer.norm.weight", v)) { step = (int) v; return true; }
    if (num_between("mixer.", ".norm.weight", v) || num_between("mixers.", ".norm.weight", v)) {
        step = (int) v - core_start;
        return true;
    }
    return false;
}

}  // namespace

// ---- checkpoint metadata ----

bool loop_safetensors_header(const std::string& path, std::map<std::string, std::string>& meta,
                             std::vector<LoopTensorEntry>* tensors, uint64_t* data_base, std::string& err) {
    std::ifstream f(path, std::ios::binary);
    if (!f) { err = "loop_adapter: cannot open " + path; return false; }
    f.seekg(0, std::ios::end);
    const uint64_t file_size = (uint64_t) f.tellg();
    f.seekg(0, std::ios::beg);
    uint64_t hdr_len = 0;
    f.read(reinterpret_cast<char*>(&hdr_len), 8);
    if (!f || hdr_len == 0 || hdr_len > (128ull << 20) || 8ull + hdr_len > file_size) {
        err = "loop_adapter: invalid safetensors header length in " + path;
        return false;
    }
    std::string hdr((size_t) hdr_len, '\0');
    f.read(hdr.data(), (std::streamsize) hdr_len);
    if (!f) { err = "loop_adapter: truncated safetensors header in " + path; return false; }
    JsonVal root;
    if (!parse_json(hdr, root) || root.type != JsonVal::kObj) {
        err = "loop_adapter: failed to parse safetensors JSON header in " + path;
        return false;
    }
    const uint64_t base = 8ull + hdr_len;
    if (data_base != nullptr) *data_base = base;
    meta.clear();
    if (tensors != nullptr) tensors->clear();
    for (const auto& [name, val] : root.obj) {
        if (name == "__metadata__") {
            if (val.type == JsonVal::kObj)
                for (const auto& [mk, mv] : val.obj)
                    if (mv.type == JsonVal::kStr) meta[mk] = mv.str;
            continue;
        }
        const JsonVal* dt = member(val, "dtype");
        const JsonVal* sh = member(val, "shape");
        const JsonVal* of = member(val, "data_offsets");
        if (dt == nullptr || dt->type != JsonVal::kStr || sh == nullptr || sh->type != JsonVal::kArr || of == nullptr ||
            of->type != JsonVal::kArr || of->arr.size() != 2 || of->arr[0].type != JsonVal::kNum ||
            of->arr[1].type != JsonVal::kNum) {
            err = "loop_adapter: malformed tensor entry '" + name + "' in " + path;
            return false;
        }
        LoopTensorEntry e;
        e.name = name;
        e.dtype = dt->str;
        e.begin = (uint64_t) of->arr[0].num;
        e.end = (uint64_t) of->arr[1].num;
        for (const JsonVal& d : sh->arr) {
            int v = 0;
            if (!json_int(d, v) || v < 0) { err = "loop_adapter: invalid shape for '" + name + "' in " + path; return false; }
            e.shape.push_back(v);
        }
        if (e.end < e.begin || e.end > file_size - base) {
            err = "loop_adapter: tensor '" + name + "' lies outside " + path;
            return false;
        }
        if (tensors != nullptr) tensors->push_back(std::move(e));
    }
    return true;
}

std::string loop_sidecar_path(const std::string& safetensors_path) {
    if (!ends_with(safetensors_path, ".safetensors")) return {};
    return safetensors_path.substr(0, safetensors_path.size() - 12) + ".json";
}

bool loop_adapter_layer_defaults(LoopAdapter& cfg, int64_t n_layers) {
    if (n_layers == 40) { cfg.core_start = 12; cfg.core_end = 28; return true; }
    if (n_layers == 48) { cfg.core_start = 16; cfg.core_end = 32; return true; }
    cfg.core_start = -1;
    cfg.core_end = -1;
    return false;
}

bool parse_loop_meta_json(const std::string& text, LoopAdapter& cfg, std::string& err, int* file_passes) {
    if (file_passes != nullptr) *file_passes = 0;
    JsonVal root;
    if (!parse_json(text, root) || root.type != JsonVal::kObj) {
        err = "loop_adapter: the sidecar is not a JSON object";
        return false;
    }
    const JsonVal* nested = member(root, "loop_config");   // alesha_v3
    if (nested != nullptr && nested->type != JsonVal::kObj) { err = "loop_adapter: sidecar loop_config is not an object"; return false; }
    auto find = [&](const char* k) -> const JsonVal* {
        if (nested != nullptr)
            if (const JsonVal* v = member(*nested, k)) return v;
        return member(root, k);
    };
    auto bad = [&](const char* k, const char* want) {
        err = std::string("loop_adapter: sidecar key \"") + k + "\" is not " + want;
        return false;
    };
    auto get_int = [&](const char* k, int& dst) {
        const JsonVal* v = find(k);
        return v == nullptr || json_int(*v, dst) || bad(k, "an integer");
    };
    auto get_bool = [&](const char* k, bool& dst) {
        const JsonVal* v = find(k);
        if (v == nullptr) return true;
        if (v->type != JsonVal::kBool) return bad(k, "true or false");
        dst = v->b;
        return true;
    };
    auto get_str = [&](const char* k, std::string& dst) {
        const JsonVal* v = find(k);
        if (v == nullptr) return true;
        if (v->type != JsonVal::kStr) return bad(k, "a string");
        dst = v->str;
        return true;
    };

    std::string format = cfg.format;
    if (const JsonVal* v = member(root, "format")) {
        if (v->type != JsonVal::kStr) return bad("format", "a string");
        format = v->str;
    }
    if (!format.empty() && format != kLoopFormatSol62) {
        err = "loop_adapter: unsupported sidecar format \"" + format + "\" (known: " + kLoopFormatSol62 +
              ", or none for the gated-workspace sidecars)";
        return false;
    }
    int t_max = cfg.t_max, passes = 0, hidden = 0, hc_count = 0;
    std::string s_hat_mode;
    bool have_t_max = false;
    for (const char* k : {"t_max", "T_max"})
        if (find(k) != nullptr) {
            if (!get_int(k, t_max)) return false;
            have_t_max = true;
            break;
        }
    if (!have_t_max && !get_int("max_trained_passes", t_max)) return false;
    if (!get_int("core_start", cfg.core_start) || !get_int("core_end", cfg.core_end) ||
        !get_int("coda_lora_layers", cfg.coda_lora_layers) || !get_int("num_passes", passes) ||
        !get_int("hidden_size", hidden) || !get_int("hc_count", hc_count) ||
        !get_bool("per_pass_conditioning", cfg.per_pass_conditioning) ||
        !get_bool("delta_rms_match", cfg.delta_rms_match) || !get_bool("strip_zero_loras", cfg.strip_zero_loras) ||
        !get_str("mode", cfg.mode) || !get_str("s_hat_mode", s_hat_mode))
        return false;
    if (const JsonVal* v = find("lora_alpha")) {
        if (v->type != JsonVal::kNum || !std::isfinite(v->num)) return bad("lora_alpha", "a finite number");
        cfg.lora_alpha = (float) v->num;
    }
    if (t_max < 1) { err = "loop_adapter: sidecar t_max must be >= 1"; return false; }
    cfg.t_max = t_max;
    if (hidden != 0 && hidden != cfg.n_embd) {
        err = "loop_adapter: the sidecar's hidden_size " + std::to_string(hidden) + " is not the model's " +
              std::to_string(cfg.n_embd);
        return false;
    }
    if (hc_count != 0 && hc_count != cfg.hc) {
        err = "loop_adapter: the sidecar's hc_count " + std::to_string(hc_count) + " is not the model's " +
              std::to_string(cfg.hc);
        return false;
    }
    if (!s_hat_mode.empty()) {
        if (s_hat_mode == "rms_match") cfg.s_hat_rms_match = true;
        else if (s_hat_mode == "none" || s_hat_mode == "raw") cfg.s_hat_rms_match = false;
        else { err = "loop_adapter: unsupported s_hat_mode \"" + s_hat_mode + "\" (rms_match, none)"; return false; }
    }
    cfg.format = format;
    cfg.zero_centered_norm = format == kLoopFormatSol62;
    if (const JsonVal* v = find("mixer_layers")) {
        if (v->type != JsonVal::kArr) return bad("mixer_layers", "a list of layers");
        if (cfg.core_start < 0 || cfg.core_end <= cfg.core_start) {
            err = "loop_adapter: sidecar mixer_layers needs a core range";
            return false;
        }
        cfg.has_mixer.assign((size_t) cfg.core_len(), false);
        for (const JsonVal& e : v->arr) {
            int l = 0;
            if (!json_int(e, l)) return bad("mixer_layers", "a list of integer layers");
            if (l < cfg.core_start || l >= cfg.core_end) {
                err = "loop_adapter: sidecar mixer layer " + std::to_string(l) + " is outside the core [" +
                      std::to_string(cfg.core_start) + ", " + std::to_string(cfg.core_end) + ")";
                return false;
            }
            cfg.has_mixer[(size_t) (l - cfg.core_start)] = true;
        }
    }
    if (file_passes != nullptr) *file_passes = passes;
    return true;
}

bool parse_loop_dual_coda_meta(const std::map<std::string, std::string>& meta, LoopAdapter& cfg, std::string& err) {
    int cs = 0, ce = 0, ds = 0, de = 0;
    if (!parse_range(meta, "core_layers", cs, ce) || !parse_range(meta, "coda_layers", ds, de) || ds != ce) {
        err = "loop_adapter: dual-coda metadata core_layers / coda_layers missing or not adjacent";
        return false;
    }
    if (cfg.coda_sel != "universal" && cfg.coda_sel != "compact") {
        err = "loop_adapter: coda selection must be 'universal' or 'compact' (got '" + cfg.coda_sel + "')";
        return false;
    }
    if (cfg.num_passes > 3) {
        err = "loop_adapter: the dual-coda file supports --loop-passes 2 or 3";
        return false;
    }
    if (cfg.think_end_id < 0) {
        err = "loop_adapter: the dual-coda file gates its coda on </think>, which this model's vocabulary does not name "
              "(give --loop-cd-think-ids)";
        return false;
    }
    cfg.dual_coda = true;
    cfg.format = kLoopFormatDualCoda;
    cfg.core_start = cs;
    cfg.core_end = ce;
    cfg.coda_lora_layers = de - ds;
    cfg.mode = "dual_coda";
    cfg.t_max = 3;
    cfg.zero_centered_norm = true;   // rms_norm_f32(delta, 1 + mix_norm)
    cfg.has_mixer.clear();
    // LoopCD-Hidden is not part of this format; the per-token flag is "seen </think>" (sticky).  cd_omega stays non-zero
    // so the callers' "LoopCD on" test uploads the per-token flag vector; the cd-hidden kernels are no-ops here.
    cfg.cd_omega = 1.0f;
    cfg.cd_thinking = true;
    cfg.think_start_id = kLoopStickyClose;
    return true;
}

bool loop_adapter_check_mixers(const std::vector<LoopTensorEntry>& tensors, LoopAdapter& cfg, std::string& err) {
    const int n = cfg.core_len();
    std::vector<bool> held((size_t) std::max(n, 0), false);
    bool any = false;
    for (const LoopTensorEntry& t : tensors) {
        int s = 0;
        if (!mixer_norm_step(t.name, cfg.core_start, s)) continue;
        if (s < 0 || s >= n) {
            err = "loop_adapter: mixer tensor '" + t.name + "' lies outside the core [" + std::to_string(cfg.core_start) +
                  ", " + std::to_string(cfg.core_end) + ")";
            return false;
        }
        held[(size_t) s] = true;
        any = true;
    }
    if (!any) return true;
    if (!cfg.has_mixer.empty()) {
        for (int s = 0; s < n; ++s)
            if (cfg.has_mixer[(size_t) s] != held[(size_t) s]) {
                err = "loop_adapter: the sidecar's mixer_layers and the checkpoint's mixer tensors disagree at layer " +
                      std::to_string(cfg.core_start + s) + " (sidecar " + (cfg.has_mixer[(size_t) s] ? "has" : "has no") +
                      " mixer there, the checkpoint " + (held[(size_t) s] ? "does" : "does not") + ")";
                return false;
            }
        return true;
    }
    if (std::find(held.begin(), held.end(), false) != held.end()) cfg.has_mixer = held;
    return true;
}

bool loop_adapter_parse_config(const LoopAdapterOptions& opt, LoopAdapter& cfg, std::string& err) {
    cfg = LoopAdapter{};
    if (opt.num_passes < 2) {
        err = "loop_adapter: --loop-passes must be >= 2 (got " + std::to_string(opt.num_passes) + ")";
        return false;
    }
    if (opt.num_passes > 8) {
        err = "loop_adapter: --loop-passes > 8 is not supported";
        return false;
    }
    if (!std::isfinite(opt.cd_omega)) {
        err = "loop_adapter: --loop-cd-omega must be finite";
        return false;
    }
    if (opt.cd_thinking &&
        (opt.think_start_id < 0 || opt.think_end_id < 0 || opt.think_start_id == opt.think_end_id)) {
        err = "loop_adapter: --loop-cd-thinking needs two distinct non-negative <think> / </think> IDs "
              "(this model's vocabulary does not name them: give --loop-cd-think-ids)";
        return false;
    }
    if (opt.think_only && opt.think_end_id < 0) {
        err = "loop_adapter: --loop-think-only needs the </think> ID (this model's vocabulary does not name it: give "
              "--loop-cd-think-ids)";
        return false;
    }
    if (opt.n_layers <= 0 || opt.n_embd <= 0 || opt.hc <= 0) {
        err = "loop_adapter: invalid model shape";
        return false;
    }
    cfg.num_passes = opt.num_passes;
    cfg.cd_omega = opt.cd_omega;
    cfg.cd_thinking = opt.cd_thinking;
    cfg.think_only = opt.think_only;
    cfg.think_start_id = opt.think_start_id;
    cfg.think_end_id = opt.think_end_id;
    cfg.coda_sel = opt.coda_sel;
    cfg.n_layers = opt.n_layers;
    cfg.n_embd = opt.n_embd;
    cfg.hc = opt.hc;
    cfg.hc_dim = opt.n_embd * opt.hc;
    cfg.ckpt_path = opt.path;
    const bool layer_defaults = loop_adapter_layer_defaults(cfg, opt.n_layers);

    const std::string jpath = loop_sidecar_path(opt.path);
    if (!jpath.empty()) {
        std::ifstream jf(jpath, std::ios::binary);
        if (jf) {
            const std::string jtxt((std::istreambuf_iterator<char>(jf)), std::istreambuf_iterator<char>());
            if (!parse_loop_meta_json(jtxt, cfg, err)) {
                err += " (" + jpath + ")";
                return false;
            }
        }
    }

    std::map<std::string, std::string> meta;
    std::vector<LoopTensorEntry> tensors;
    if (!loop_safetensors_header(opt.path, meta, &tensors, nullptr, err)) return false;
    const auto fmt = meta.find("format");
    if (fmt != meta.end() && fmt->second == kLoopFormatDualCoda && !parse_loop_dual_coda_meta(meta, cfg, err)) return false;

    if (cfg.core_start < 0 && !layer_defaults) {
        err = "loop_adapter: no default core range for a " + std::to_string(opt.n_layers) +
              "-layer model: the sidecar must give core_start and core_end";
        return false;
    }
    if (cfg.core_start < 0 || cfg.core_end <= cfg.core_start || cfg.core_end > opt.n_layers) {
        err = "loop_adapter: invalid core range [" + std::to_string(cfg.core_start) + ", " + std::to_string(cfg.core_end) +
              ") for n_layers=" + std::to_string(opt.n_layers);
        return false;
    }
    if (!cfg.has_mixer.empty() && (int) cfg.has_mixer.size() != cfg.core_len()) {
        err = "loop_adapter: mixer_layers were given for another core range";
        return false;
    }
    if (cfg.mode != "gated_workspace" && !cfg.dual_coda) {
        err = "loop_adapter: only mode='gated_workspace' is currently implemented (got '" + cfg.mode + "')";
        return false;
    }
    if (cfg.format == kLoopFormatSol62 && opt.num_passes > cfg.t_max) {
        err = "loop_adapter: this Sol62-v1 checkpoint holds pass tensors up to T=" + std::to_string(cfg.t_max) +
              " (got --loop-passes " + std::to_string(opt.num_passes) + ")";
        return false;
    }
    cfg.coda_lora_layers = std::max(0, std::min(cfg.coda_lora_layers, (int) (opt.n_layers - cfg.core_end)));
    if (!loop_adapter_check_mixers(tensors, cfg, err)) return false;
    cfg.adapter_id = loop_adapter_identity(cfg);
    return true;
}

uint64_t loop_adapter_identity(const LoopAdapter& cfg) {
    namespace fs = std::filesystem;
    uint64_t h = 1469598103934665603ull;
    auto bytes = [&](const std::string& s) {
        for (unsigned char c : s) {
            h ^= c;
            h *= 1099511628211ull;
        }
        h ^= 0xffu;   // (a separator: "ab" + "c" never hashes as "a" + "bc")
        h *= 1099511628211ull;
    };
    auto num = [&](int64_t v) { bytes(std::to_string(v)); };
    std::error_code ec;
    fs::path p = fs::weakly_canonical(fs::path(cfg.ckpt_path), ec);
    if (ec) p = fs::path(cfg.ckpt_path).lexically_normal();
    bytes(p.generic_string());
    const uintmax_t size = fs::file_size(cfg.ckpt_path, ec);
    num(ec ? -1 : (int64_t) size);
    const std::string side = loop_sidecar_path(cfg.ckpt_path);
    const uintmax_t side_size = side.empty() ? 0 : fs::file_size(side, ec);
    num(side.empty() || ec ? -1 : (int64_t) side_size);
    bytes(cfg.format);
    bytes(cfg.mode);
    bytes(cfg.dual_coda ? cfg.coda_sel : std::string());
    num(cfg.core_start);
    num(cfg.core_end);
    return h == 0 ? 1 : h;
}

std::string loop_adapter_summary(const LoopAdapter& cfg) {
    int mixers = 0;
    for (int s = 0; s < cfg.core_len(); ++s) mixers += cfg.mixer_at(s) ? 1 : 0;
    char buf[512];
    std::snprintf(buf, sizeof buf,
                  "T=%d core=[%d,%d) mixers=%d/%d coda=%d hooks=%d mode=%s format=%s s_hat=%s delta_rms_match=%d "
                  "norm=%s cd_omega=%.3f cd_thinking=%d think_only=%d think_ids=(%d,%d)",
                  cfg.num_passes, cfg.core_start, cfg.core_end, mixers, cfg.core_len(), cfg.coda_lora_layers,
                  cfg.total_lora_hooks, cfg.mode.c_str(), cfg.format.empty() ? "-" : cfg.format.c_str(),
                  cfg.s_hat_rms_match ? "rms_match" : "plain", cfg.delta_rms_match ? 1 : 0,
                  cfg.zero_centered_norm ? "1+w" : "w", cfg.cd_omega, cfg.cd_thinking ? 1 : 0, cfg.think_only ? 1 : 0,
                  (int) cfg.think_start_id, (int) cfg.think_end_id);
    return buf;
}

// ---- the vocabulary ----

bool loop_gguf_token_ids(const std::string& gguf_path, const std::vector<std::string>& texts, std::vector<int32_t>& ids,
                         int64_t& n_vocab, std::string& err) {
    ids.assign(texts.size(), -1);
    n_vocab = 0;
    std::ifstream f(gguf_path, std::ios::binary);
    if (!f) { err = "cannot open " + gguf_path; return false; }
    auto rd = [&](void* dst, size_t n) { f.read(static_cast<char*>(dst), (std::streamsize) n); return (bool) f; };
    auto u32 = [&](uint32_t& v) { return rd(&v, 4); };
    auto u64 = [&](uint64_t& v) { return rd(&v, 8); };
    auto skip = [&](uint64_t n) { f.seekg((std::streamoff) n, std::ios::cur); return (bool) f; };
    constexpr uint64_t kMaxStr = 1ull << 30;
    // value sizes by GGUF type: U8 I8 U16 I16 U32 I32 F32 BOOL STRING ARRAY U64 I64 F64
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
        size_t longest = 0;
        for (const std::string& t : texts) longest = std::max(longest, t.size());
        size_t left = texts.size();
        for (uint64_t i = 0; i < cnt; ++i) {
            uint64_t n = 0;
            if (!u64(n) || n > kMaxStr) { err = "truncated token list in " + gguf_path; return false; }
            if (left == 0 || n > longest) {
                if (!skip(n)) { err = "truncated token list in " + gguf_path; return false; }
                continue;
            }
            s.resize((size_t) n);
            if (n > 0 && !rd(s.data(), (size_t) n)) { err = "truncated token list in " + gguf_path; return false; }
            for (size_t j = 0; j < texts.size(); ++j)
                if (ids[j] < 0 && s == texts[j]) { ids[j] = (int32_t) i; --left; }
        }
        n_vocab = (int64_t) cnt;
        return true;
    }
    err = "no tokenizer.ggml.tokens in " + gguf_path;
    return false;
}

bool loop_think_ids_from_vocab(int32_t found_start, int32_t found_end, int64_t n_vocab, int32_t& start, int32_t& end) {
    if (found_start >= 0 && found_end >= 0 && found_start != found_end) {
        start = found_start;
        end = found_end;
        return true;
    }
    if (n_vocab >= kLoopQwen4MinVocab) {
        start = kLoopThinkStartQwen4;
        end = kLoopThinkEndQwen4;
        return true;
    }
    start = end = -1;
    return false;
}

// ---- schedules and state slots ----

int64_t loop_extra_gdn_slots_for(const LoopAdapter& la, int64_t layer_lo, int64_t layer_hi, int64_t qsa_interval) {
    if (!la.loaded()) return 0;
    const int64_t I = std::max<int64_t>(qsa_interval, 1);
    int64_t n_core_gdn = 0;
    for (int64_t l = std::max<int64_t>(layer_lo, la.core_start); l < std::min<int64_t>(layer_hi, la.core_end); ++l)
        if ((l % I) != (I - 1)) ++n_core_gdn;
    return n_core_gdn * (int64_t) la.extra_passes();
}

int64_t loop_extra_qsa_slots_for(const LoopAdapter& la, int64_t layer_lo, int64_t layer_hi, int64_t qsa_interval) {
    if (!la.loaded()) return 0;
    const int64_t I = std::max<int64_t>(qsa_interval, 1);
    int64_t n_core_qsa = 0;
    for (int64_t l = std::max<int64_t>(layer_lo, la.core_start); l < std::min<int64_t>(layer_hi, la.core_end); ++l)
        if ((l % I) == (I - 1)) ++n_core_qsa;
    return n_core_qsa * (int64_t) la.extra_passes();
}

int64_t loop_extra_gdn_slots(int64_t layer_lo, int64_t layer_hi, int64_t qsa_interval) {
    return loop_extra_gdn_slots_for(loop_adapter(), layer_lo, layer_hi, qsa_interval);
}

int64_t loop_extra_qsa_slots(int64_t layer_lo, int64_t layer_hi, int64_t qsa_interval) {
    return loop_extra_qsa_slots_for(loop_adapter(), layer_lo, layer_hi, qsa_interval);
}

std::vector<LoopStep> build_loop_schedule_for(const LoopAdapter& la, int64_t n_layers, int64_t qsa_interval,
                                              int64_t layer_lo, int64_t layer_hi, bool bypass) {
    const int64_t I = std::max<int64_t>(qsa_interval, 1);
    if (layer_hi < 0 || layer_hi > n_layers) layer_hi = n_layers;
    if (layer_lo < 0) layer_lo = 0;

    std::vector<int64_t> base_gdn((size_t) n_layers, -1);
    std::vector<int64_t> base_qsa((size_t) n_layers, -1);
    int64_t gi = 0, qi = 0;
    for (int64_t l = 0; l < n_layers; ++l) {
        if ((l % I) == (I - 1)) base_qsa[(size_t) l] = qi++;
        else base_gdn[(size_t) l] = gi++;
    }

    std::vector<LoopStep> out;
    if (!la.loaded() || bypass) {
        out.reserve((size_t) std::max<int64_t>(layer_hi - layer_lo, 0));
        for (int64_t l = layer_lo; l < layer_hi; ++l) {
            LoopStep s;
            s.layer = l;
            s.pass = 0;
            s.gdn_slot = base_gdn[(size_t) l];
            s.qsa_slot = base_qsa[(size_t) l];
            s.materialize_after = (l == n_layers - 1) || (l == layer_hi - 1 && layer_hi < n_layers);
            s.pending_before = (l > layer_lo);
            out.push_back(s);
        }
        return out;
    }

    // Extra slots in SessionState immediately follow this stage's base range [ord0, ord0 + base_range).
    int64_t next_extra_gdn = layer_hi - layer_hi / I;
    int64_t next_extra_qsa = layer_hi / I;
    // Prelude + Core pass 0
    for (int64_t l = layer_lo; l < std::min<int64_t>(layer_hi, (int64_t) la.core_end); ++l) {
        LoopStep s;
        s.layer = l;
        s.pass = 0;
        s.gdn_slot = base_gdn[(size_t) l];
        s.qsa_slot = base_qsa[(size_t) l];
        s.save_anchor_before = (layer_lo == la.core_start && l == la.core_start);
        s.save_anchor_after = (l == la.core_start - 1 && layer_hi >= la.core_end);
        s.save_mprev_after = (l == la.core_end - 1 && layer_lo <= la.core_start);
        out.push_back(s);
    }
    // Extra passes p = 1..T-1 over [core_start, core_end)
    if (layer_lo <= la.core_start && layer_hi >= la.core_end) {
        for (int p = 1; p < la.num_passes; ++p) {
            for (int i = 0; i < la.core_len(); ++i) {
                const int64_t l = la.core_start + i;
                LoopStep s;
                s.layer = l;
                s.pass = p;
                s.core_step = i;
                if ((l % I) == (I - 1)) s.qsa_slot = next_extra_qsa++;
                else s.gdn_slot = next_extra_gdn++;
                s.run_workspace_entry = (i == 0);
                s.run_cross_pass_mixer = la.mixer_at(i);
                s.save_mprev_after = (i == la.core_len() - 1);
                out.push_back(s);
            }
        }
    }
    // Coda [core_end, layer_hi)
    for (int64_t l = std::max<int64_t>(layer_lo, (int64_t) la.core_end); l < layer_hi; ++l) {
        LoopStep s;
        s.layer = l;
        s.pass = 0;
        s.gdn_slot = base_gdn[(size_t) l];
        s.qsa_slot = base_qsa[(size_t) l];
        out.push_back(s);
    }

    // R is materialized only where the next step reads it whole (workspace entry, a mixer, the anchor) or a pass /
    // stage ends: a core step without a mixer keeps the previous step's deferred FFN write fused.
    for (size_t idx = 0; idx < out.size(); ++idx) {
        LoopStep& cur = out[idx];
        const bool next_needs_r =
            (idx + 1 < out.size()) &&
            (out[idx + 1].run_workspace_entry || out[idx + 1].run_cross_pass_mixer || out[idx + 1].save_anchor_before);
        const bool stage_exit = (idx + 1 == out.size() && layer_hi < n_layers);
        cur.materialize_after = (cur.layer == n_layers - 1 && cur.pass == 0) || stage_exit || cur.save_anchor_after ||
                                cur.save_mprev_after || next_needs_r;
        cur.pending_before = (idx > 0) && !out[idx - 1].materialize_after;
    }
    return out;
}

std::vector<LoopStep> build_loop_schedule(int64_t n_layers, int64_t qsa_interval, int64_t layer_lo, int64_t layer_hi,
                                          bool bypass) {
    return build_loop_schedule_for(loop_adapter(), n_layers, qsa_interval, layer_lo, layer_hi, bypass);
}

bool loop_split_cyclic_for(const LoopAdapter& la, const std::vector<int64_t>& stage_begin) {
    if (!la.loaded()) return false;
    for (size_t i = 1; i < stage_begin.size(); ++i)
        if (stage_begin[i] > la.core_start && stage_begin[i] < la.core_end) return true;
    return false;
}

bool loop_split_cyclic(const std::vector<int64_t>& stage_begin) { return loop_split_cyclic_for(loop_adapter(), stage_begin); }

std::vector<LoopVisit> build_loop_itinerary_for(const LoopAdapter& la, int64_t n_layers, int64_t qsa_interval,
                                                const std::vector<int64_t>& stage_begin) {
    std::vector<LoopVisit> visits;
    if (!la.loaded() || stage_begin.empty() || stage_begin[0] != 0) return visits;
    const int64_t I = std::max<int64_t>(qsa_interval, 1);
    const int64_t A = la.core_start, B = la.core_end;
    const int P = la.num_passes;
    const int S = (int) stage_begin.size();
    auto is_q = [&](int64_t l) { return (l % I) == (I - 1); };
    auto owner_of = [&](int64_t l) {
        int o = 0;
        while (o + 1 < S && l >= stage_begin[(size_t) o + 1]) ++o;
        return o;
    };
    auto stage_end = [&](int o) { return o + 1 < S ? stage_begin[(size_t) o + 1] : n_layers; };
    auto F = [&](bool q, int64_t x) { return q ? x / I : x - x / I; };   // layers of the type in [0, x)
    // per owner and type: the core layers it holds (h) and each one's rank (r)
    std::vector<int64_t> rank((size_t) n_layers, 0), h_g((size_t) S, 0), h_q((size_t) S, 0);
    for (int64_t l = A; l < B; ++l) {
        const int o = owner_of(l);
        rank[(size_t) l] = is_q(l) ? h_q[(size_t) o]++ : h_g[(size_t) o]++;
    }
    auto base_step = [&](int64_t l) {
        LoopStep s;
        s.layer = l;
        s.pass = 0;
        if (is_q(l)) s.qsa_slot = F(true, l);
        else s.gdn_slot = F(false, l);
        return s;
    };
    std::vector<LoopStep> order;
    for (int64_t l = 0; l < B; ++l) order.push_back(base_step(l));
    for (int p = 1; p < P; ++p)
        for (int64_t l = A; l < B; ++l) {
            const int o = owner_of(l);
            const bool q = is_q(l);
            LoopStep s;
            s.layer = l;
            s.pass = p;
            s.core_step = (int) (l - A);
            const int64_t slot = F(q, stage_end(o)) + (int64_t) (p - 1) * (q ? h_q[(size_t) o] : h_g[(size_t) o]) + rank[(size_t) l];
            if (q) s.qsa_slot = slot;
            else s.gdn_slot = slot;
            s.run_workspace_entry = l == A;
            s.run_cross_pass_mixer = la.mixer_at(s.core_step);
            order.push_back(s);
        }
    for (int64_t l = B; l < n_layers; ++l) order.push_back(base_step(l));
    // the anchor is the core's materialized input on pass 0, kept by the core's first owner
    if (A > 0 && owner_of(A - 1) == owner_of(A)) order[(size_t) A - 1].save_anchor_after = true;
    else order[(size_t) A].save_anchor_before = true;
    for (LoopStep& s : order)
        if (s.layer == B - 1) s.save_mprev_after = true;   // every pass: the next pass's m_prev, and LoopCD on the last
    // coalesce consecutive steps of one owner
    for (const LoopStep& s : order) {
        const int o = owner_of(s.layer);
        if (visits.empty() || visits.back().owner != o) {
            visits.emplace_back();
            visits.back().owner = o;
        }
        visits.back().steps.push_back(s);
    }
    const int last_core_owner = owner_of(B - 1);
    std::vector<bool> seen((size_t) S, false);
    for (size_t j = 0; j < visits.size(); ++j) {
        LoopVisit& v = visits[j];
        v.embed = j == 0;
        v.head = j + 1 == visits.size();
        v.owner_first = !seen[(size_t) v.owner];
        seen[(size_t) v.owner] = true;
        const LoopStep& first = v.steps.front();
        if (first.pass >= 1) {
            if (first.run_workspace_entry) v.mprev_in = 1;
            else if (v.owner != last_core_owner) {
                v.mprev_in = 2;
                visits[j - 1].mprev_out = true;
            }
        }
        for (const LoopStep& s : v.steps) v.ple = v.ple || (s.layer == 1 && s.pass == 0);
        for (size_t i = 0; i < v.steps.size(); ++i) {
            LoopStep& cur = v.steps[i];
            const bool next_needs_r = i + 1 < v.steps.size() &&
                                      (v.steps[i + 1].run_workspace_entry || v.steps[i + 1].run_cross_pass_mixer ||
                                       v.steps[i + 1].save_anchor_before);
            const bool exit = i + 1 == v.steps.size() && !v.head;
            cur.materialize_after = (cur.layer == n_layers - 1 && cur.pass == 0) || exit || cur.save_anchor_after ||
                                    cur.save_mprev_after || next_needs_r;
            cur.pending_before = i > 0 && !v.steps[i - 1].materialize_after;
        }
    }
    std::fill(seen.begin(), seen.end(), false);
    for (size_t j = visits.size(); j-- > 0;) {
        visits[j].owner_last = !seen[(size_t) visits[j].owner];
        seen[(size_t) visits[j].owner] = true;
    }
    return visits;
}

std::vector<LoopVisit> build_loop_itinerary(int64_t n_layers, int64_t qsa_interval, const std::vector<int64_t>& stage_begin) {
    return build_loop_itinerary_for(loop_adapter(), n_layers, qsa_interval, stage_begin);
}

// ---- <think> gating and cache keys ----

bool loop_think_step(bool in_thinking, int64_t token, int32_t think_start_id, int32_t think_end_id) {
    if (think_start_id == kLoopStickyClose) return in_thinking || token == (int64_t) think_end_id;   // dual-coda: seen </think>
    if (token == (int64_t) think_start_id) return true;
    if (token == (int64_t) think_end_id) return false;
    return in_thinking;
}

bool loop_think_state_after(const int32_t* tokens, int64_t n, int32_t think_start_id, int32_t think_end_id,
                            bool in_thinking) {
    return think_state_after(tokens, n, think_start_id, think_end_id, in_thinking);
}

bool loop_think_state_after(const int64_t* tokens, int64_t n, int32_t think_start_id, int32_t think_end_id,
                            bool in_thinking) {
    return think_state_after(tokens, n, think_start_id, think_end_id, in_thinking);
}

bool loop_cd_fill_omega(const int32_t* tokens, int64_t n, float omega, bool cd_thinking, int32_t think_start_id,
                        int32_t think_end_id, bool in_thinking, float* omega_out) {
    return cd_fill_omega(tokens, n, omega, cd_thinking, think_start_id, think_end_id, in_thinking, omega_out);
}

bool loop_cd_fill_omega(const int64_t* tokens, int64_t n, float omega, bool cd_thinking, int32_t think_start_id,
                        int32_t think_end_id, bool in_thinking, float* omega_out) {
    return cd_fill_omega(tokens, n, omega, cd_thinking, think_start_id, think_end_id, in_thinking, omega_out);
}

int loop_think_end_index(const int32_t* tokens, int n, int32_t think_end_id) {
    if (tokens == nullptr || think_end_id < 0) return -1;
    for (int i = 0; i < n; ++i)
        if (tokens[i] == think_end_id) return i;
    return -1;
}

uint64_t loop_cache_key_for(bool loaded, int active_passes, float cd_omega, bool cd_thinking, int32_t think_start_id,
                            int32_t think_end_id, bool think_only, uint64_t adapter_id) {
    if (!loaded) return 0;
    if (active_passes <= 1) return 1;
    uint32_t obits = 0;
    if (cd_omega != 0.0f) std::memcpy(&obits, &cd_omega, sizeof obits);
    const bool th = (obits != 0) && cd_thinking;
    uint64_t h = 1469598103934665603ull;
    auto mix = [&](uint64_t v) {
        for (int i = 0; i < 8; ++i) {
            h ^= (v >> (i * 8)) & 0xffu;
            h *= 1099511628211ull;
        }
    };
    mix((uint64_t) active_passes);
    mix((uint64_t) obits);
    mix(th ? 1ull : 0ull);
    if (th) {
        mix((uint64_t) (uint32_t) think_start_id);
        mix((uint64_t) (uint32_t) think_end_id);
    }
    if (think_only) {   // the T = 1 tail starts at a committed </think>: which token that is belongs to the mode
        mix(0x594c4e4f4b4e4854ull);   // "THNKONLY"
        mix((uint64_t) (uint32_t) think_end_id);
    }
    if (adapter_id != 0) {   // which checkpoint: two adapters' looped states never share a key
        mix(0x52455450414441ull);   // "ADAPTER"
        mix(adapter_id);
    }
    return h < 2 ? h + 2 : h;
}

}  // namespace strata::kernels
