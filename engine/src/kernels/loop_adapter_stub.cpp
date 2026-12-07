// src/kernels/loop_adapter_stub.cpp - the unloaded backend of loop_adapter.hpp: no device store, no kernels.  A load
// reads and checks the checkpoint (loop_adapter_parse_config) and is then refused, so a wrong file still says what is
// wrong with it; nothing ever runs looped.  Replaced by the device implementation once its kernels exist.
#include "strata/kernels/loop_adapter.hpp"

#include <stdexcept>

namespace strata::kernels {

const LoopLoraPair* LoopAdapter::lora(int, int64_t, LoopTarget) const { return nullptr; }

const LoopAdapter& loop_adapter() {
    static const LoopAdapter none{};
    return none;
}

bool loop_adapter_load(const LoopAdapterOptions& opt, std::string& summary, std::string& err) {
    LoopAdapter cfg;
    if (!loop_adapter_parse_config(opt, cfg, err)) return false;
    summary = loop_adapter_summary(cfg);
    err = "loop_adapter: " + opt.path + " reads as " + summary +
          ", but this build has no loop kernels (the looped Verifier / Prefill passes are not compiled in)";
    return false;
}

bool loop_adapter_replicate(std::string&) { return true; }

void loop_adapter_free() {}

void loop_workspace_entry(const float*, const float*, float*, int, int, void*) {
    throw std::runtime_error("loop_workspace_entry: this build has no loop kernels");
}

void loop_cross_pass_mixer(const float*, const float*, float*, int, int, int, void*) {
    throw std::runtime_error("loop_cross_pass_mixer: this build has no loop kernels");
}

void loop_lora_add(const float*, int, float*, int, int, int64_t, LoopTarget, int, void*) {
    throw std::runtime_error("loop_lora_add: this build has no loop kernels");
}

void loop_lora_add_gated(const float*, int, float*, int, int, int64_t, LoopTarget, int, void*, const float*) {
    throw std::runtime_error("loop_lora_add_gated: this build has no loop kernels");
}

void loop_lora_add_f16(const uint16_t*, int, float*, int, int, int64_t, LoopTarget, int, void*) {
    throw std::runtime_error("loop_lora_add_f16: this build has no loop kernels");
}

void loop_gdn_ab_epilogue(const float*, const float*, const float*, const float*, float*, float*, int, int, void*) {
    throw std::runtime_error("loop_gdn_ab_epilogue: this build has no loop kernels");
}

void loop_cd_hidden(const float*, const float*, float*, float, int, void*) {
    throw std::runtime_error("loop_cd_hidden: this build has no loop kernels");
}

void loop_cd_hidden_per_tok(const float*, const float*, float*, const float*, int, void*) {
    throw std::runtime_error("loop_cd_hidden_per_tok: this build has no loop kernels");
}

}  // namespace strata::kernels
