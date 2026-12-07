// src/core/qsa_slot_topk_test.cpp - unit tests for per-QSA-slot idx_top_k parser & runtime (strata/kernels/qsa.hpp).
#include "strata/kernels/qsa.hpp"

#include <cstdio>
#include <string>

using namespace strata::kernels;

static int g_fail = 0;
#define CHECK(c)                                                                       \
    do {                                                                               \
        if (!(c)) {                                                                    \
            std::fprintf(stderr, "%s:%d: CHECK failed: %s\n", __FILE__, __LINE__, #c); \
            ++g_fail;                                                                  \
        }                                                                              \
    } while (0)

int main() {
    // 1. Parser valid cases
    {
        QsaSlotTopkConfig cfg;
        std::string err;
        CHECK(qsa_slot_topk_parse("", cfg, err));
        CHECK(!cfg.any && !cfg.dynamic && cfg.cap == 0);
        CHECK(qsa_slot_topk_parse("off", cfg, err));
        CHECK(!cfg.any);
        CHECK(qsa_slot_topk_parse("cap:4096", cfg, err));
        CHECK(cfg.any && cfg.dynamic && cfg.cap == 4096);
        CHECK(cfg.slot[0] == 0 && cfg.slot[10] == 0);

        CHECK(qsa_slot_topk_parse("p1:4096", cfg, err));
        CHECK(cfg.any && !cfg.dynamic);
        for (int qi = 0; qi < kQsaMaxSlots; ++qi)
            CHECK(cfg.slot[(size_t) qi] == ((qi >= 10 && qi <= 13) ? 4096 : 0));

        CHECK(qsa_slot_topk_parse("cap:8192, 3:4096, 10-12:8192", cfg, err));
        CHECK(cfg.any && cfg.dynamic && cfg.cap == 8192);
        CHECK(cfg.slot[2] == 0 && cfg.slot[3] == 4096 && cfg.slot[9] == 0);
        CHECK(cfg.slot[10] == 8192 && cfg.slot[11] == 8192 && cfg.slot[12] == 8192 && cfg.slot[13] == 0);

        CHECK(qsa_slot_topk_parse("all:4096", cfg, err));
        for (int qi = 0; qi < kQsaMaxSlots; ++qi) CHECK(cfg.slot[(size_t) qi] == 4096);
    }

    // 2. Parser invalid cases
    {
        QsaSlotTopkConfig cfg;
        std::string err;
        CHECK(!qsa_slot_topk_parse("badtoken", cfg, err));
        CHECK(!qsa_slot_topk_parse("10:2050", cfg, err));    // not multiple of 4
        CHECK(!qsa_slot_topk_parse("10:128", cfg, err));     // below 256
        CHECK(!qsa_slot_topk_parse("10:32768", cfg, err));   // above 16384
        CHECK(!qsa_slot_topk_parse("64:4096", cfg, err));    // slot out of range
        CHECK(!qsa_slot_topk_parse("13-10:4096", cfg, err)); // reversed range
        CHECK(!qsa_slot_topk_parse("cap:4096", cfg, err, /*allow_cap=*/false));
    }

    // 3. Runtime override & safety bounds (dynamic cap:4096)
    {
        auto& rt = qsa_slot_topk_runtime();
        rt = QsaSlotTopkRuntime{};
        std::string err;
        CHECK(qsa_slot_topk_parse("cap:4096", rt.env_cfg, err, true));
        CHECK(qsa_slot_topk_dynamic());
        CHECK(qsa_max_slot_top_k(2048) == 4096);
        CHECK(qsa_slot_topk_cache_hash(2048) == 0ull);

        CHECK(qsa_slot_topk_set_override("p1:4096", 2048, err));
        CHECK(qsa_slot_top_k(9, 2048) == 2048);
        CHECK(qsa_slot_top_k(10, 2048) == 4096);
        CHECK(qsa_slot_top_k(13, 2048) == 4096);
        const uint64_t h_p1 = qsa_slot_topk_cache_hash(2048);
        CHECK(h_p1 != 0ull);

        CHECK(qsa_slot_topk_set_override("3-6:4096", 2048, err));
        const uint64_t h_c0 = qsa_slot_topk_cache_hash(2048);
        CHECK(h_c0 != 0ull && h_c0 != h_p1);

        // Exceeds reserved cap:4096 -> must fail and preserve previous state
        CHECK(!qsa_slot_topk_set_override("10:8192", 2048, err));
        CHECK(qsa_slot_top_k(3, 2048) == 4096);

        // STRATA_QSA_TOPK_AT gating
        rt.topk_at = 16384;
        CHECK(qsa_slot_top_k(3, 2048, 4096) == 2048);
        CHECK(qsa_slot_top_k(3, 2048, 16384) == 4096);
        rt.topk_at = 0;

        qsa_slot_topk_clear_override();
        CHECK(qsa_slot_top_k(3, 2048) == 2048);
        CHECK(qsa_slot_topk_cache_hash(2048) == 0ull);
    }

    // 4. Static startup slot cap (no cap:K): widening an unreserved slot at request time must be refused,
    //    and narrowing a slot at request time must NEVER shrink qsa_slot_top_k_startup() (graph stride safety).
    {
        auto& rt = qsa_slot_topk_runtime();
        rt = QsaSlotTopkRuntime{};
        std::string err;
        CHECK(qsa_slot_topk_parse("10:4096,11:4096", rt.env_cfg, err, true));
        CHECK(!qsa_slot_topk_dynamic());
        CHECK(qsa_max_slot_top_k(2048) == 4096);
        CHECK(qsa_slot_topk_set_override("10:4096", 2048, err));
        CHECK(qsa_slot_topk_set_override("off", 2048, err));
        CHECK(qsa_slot_topk_set_override("all:1024", 2048, err));
        CHECK(qsa_slot_top_k(10, 2048) == 1024);
        CHECK(qsa_slot_top_k_startup(10, 2048) == 4096);   // startup cap untouched!
        CHECK(qsa_slot_top_k_startup(0, 2048) == 2048);    // default slot startup cap untouched!
        CHECK(!qsa_slot_topk_set_override("12:4096", 2048, err));
        qsa_slot_topk_clear_override();
    }

    // 5. Unconfigured stock engine: non-default per-request override must be refused; resident-slots floor enforced
    {
        auto& rt = qsa_slot_topk_runtime();
        rt = QsaSlotTopkRuntime{};
        std::string err;
        CHECK(!qsa_slot_topk_configured());
        CHECK(!qsa_slot_topk_set_override("all:1024", 2048, err));   // stock engine has step_slots_==1
        CHECK(qsa_slot_topk_set_override("off", 2048, err));         // explicit "off" stays allowed
        qsa_slot_topk_clear_override();

        // Single-row resident pool overflow guard (e.g. K=16384 needs 4098 pages > 1024 slots from --kv-resident 4096)
        CHECK(qsa_slot_topk_parse("cap:16384", rt.env_cfg, err, true));
        CHECK(!qsa_slot_topk_set_override("10:16384", 2048, err, /*resident_slots=*/1024, /*page_size=*/4, /*idx_block=*/4));
        CHECK(qsa_slot_topk_set_override("10:4096", 2048, err, /*resident_slots=*/2048, /*page_size=*/4, /*idx_block=*/4));
        qsa_slot_topk_clear_override();
    }

    if (g_fail == 0) {
        std::printf("qsa_slot_topk_test: passed\n");
        return 0;
    }
    std::fprintf(stderr, "qsa_slot_topk_test: %d failures\n", g_fail);
    return 1;
}
