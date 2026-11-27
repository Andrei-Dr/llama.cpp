#pragma once

#include "ggml-backend.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

struct llama_model;
struct llama_moe_cache_layer;
struct llm_graph_context;

// Mid-batch MoE hybrid: a prompt ubatch that is too large for the MoE cache and too small to be offloaded computes the
// experts of its host-resident layers on the CPU, while the device waits. The hybrid splits the experts of each layer:
// the ones routed few tokens stay on the CPU, the others run on the device at the same time (the scheduler uploads the
// experts the device ids select, and copies the ones the MoE cache holds inside the device), and the outputs are summed.
//
// A CPU op reads the routing of the ubatch and splits the experts with a cost model, in microseconds per layer:
//   CPU    = us_assign per routed (token, expert) + us_cpu_expert per distinct expert on the CPU
//   device = us_gpu_expert per uploaded expert + us_gpu_cached per expert copied from the MoE cache
// The experts in the MoE cache go to the device. Of the others, the ones routed at most c tokens go to the CPU, with the
// c that minimizes the longer of the two sides.
//
// Environment: LLAMA_MOE_HYBRID=1 enables it, LLAMA_MOE_HYBRID_MIN / LLAMA_MOE_HYBRID_MAX set the ubatch sizes (default
// 33..127 tokens), LLAMA_MOE_HYBRID_COSTS="assign,cpu_expert,gpu_expert,gpu_cached" the cost model.
// LLAMA_MOE_HYBRID_OVER_OFFLOAD=1: a ubatch inside the sizes is split also when the device would offload it whole from
// host weights (GGML_OP_OFFLOAD_MIN_BATCH); the CPU part is then pinned to the CPU. Not in MoE prefill mode, where the
// MoE cache is suspended and the hybrid stands back: there the offload threshold decides as before.

// diag: time per section of the graph build, in us (reset and printed by llama_context::sched_reserve)
// 0 build_moe_ffn | 1 before the lookups | 2 the MoE cache's lookup | 3 the hybrid's lookup | 4 .. 7 inside the hybrid's
// lookup: the checks and the device, the supports_op probes, the offload probe, the ids and their split
extern int64_t llama_diag_us[8];
struct llama_diag_scope {
    int i; int64_t t0;
    llama_diag_scope(int i) : i(i), t0(ggml_time_us()) {}
    ~llama_diag_scope() { llama_diag_us[i] += ggml_time_us() - t0; }
};

struct llama_moe_hybrid_params {
    int64_t n_min         = 33;
    int64_t n_max         = 127;
    float   us_assign     = 27.0f;
    float   us_cpu_expert = 10.0f;
    float   us_gpu_expert = 95.0f;
    float   us_gpu_cached = 10.0f;
    bool    over_offload  = false; // split also the ubatches the device would offload whole
};

// the split of the selected experts of a layer, see llama_moe_hybrid::build_lookup
struct llama_moe_hybrid_lookup {
    ggml_backend_t backend = nullptr; // the device that computes dev_ids, nullptr if the layer is not split
    ggml_backend_t cpu_backend = nullptr; // the CPU backend the matmuls of cpu_ids are pinned to, nullptr where the scheduler leaves them on the CPU anyway
    ggml_tensor *  dev_ids = nullptr; // I32 [n_expert_used, n_tokens] the experts the device computes, a stand-in expert where the CPU computes
    ggml_tensor *  cpu_ids = nullptr; // I32 [n_expert_used, n_tokens] the experts the CPU computes, -1 where the device computes
    ggml_tensor *  mask    = nullptr; // F32 [1, n_expert_used, n_tokens] 1 where the device computes, 0 on the stand-in rows
};

// the experts of one layer as the split sees them
struct llama_moe_hybrid_split {
    int32_t c          = 0; // experts outside the MoE cache routed at most c tokens are computed on the CPU
    int64_t n_cpu      = 0; // experts on the CPU
    int64_t n_upload   = 0; // experts uploaded to the device
    int64_t n_cached   = 0; // experts the device reads from the MoE cache
    int64_t n_assign_cpu = 0; // routed (token, expert) pairs on the CPU
};

class llama_moe_hybrid {
public:
    // nullptr unless LLAMA_MOE_HYBRID is set to a non-zero value
    static std::unique_ptr<llama_moe_hybrid> init_from_env(const llama_model & model);

    llama_moe_hybrid(const llama_model & model, const llama_moe_hybrid_params & params);
    ~llama_moe_hybrid();

    const llama_moe_hybrid_params & get_params() const { return params; }

    // the split of the selected experts of a layer for this ubatch, built after the expert input and before the expert
    // matmuls; no backend if the layer is not split (ubatch size, experts not in plain host memory, no GPU, ...)
    // the three tensors are computed by one CPU split, added to the graph here
    llama_moe_hybrid_lookup build_lookup(const llm_graph_context & g, const llama_moe_cache_layer & layer, ggml_tensor * selected_experts) const;

    // whether a ubatch of n_tokens is one the hybrid splits, device_offloads: the device would take it whole from host weights
    static bool splits_size(const llama_moe_hybrid_params & params, int64_t n_tokens, bool device_offloads) {
        return n_tokens >= params.n_min && n_tokens <= params.n_max && (params.over_offload || !device_offloads);
    }

    // the cost model: counts[e] = tokens routed to expert e, cached[e] != 0 if the MoE cache holds it (cached may be nullptr)
    static llama_moe_hybrid_split choose_split(const int32_t * counts, const uint8_t * cached, int64_t n_expert, const llama_moe_hybrid_params & params);

    // the device ids of one ubatch: ids [n_used, n_tokens] row by row, on_cpu[e] != 0 for the experts the CPU computes
    // an expert on the CPU is replaced by a stand-in the device computes anyway where possible; the ids of a token stay distinct
    static void fill_dev_ids(const int32_t * ids, int64_t n_used, int64_t n_tokens, const uint8_t * on_cpu, int64_t n_expert, int32_t * dev_ids);

    // the routing split of one layer, written by the split op (opaque)
    struct layer_state;

private:
    llama_moe_hybrid_params params;
    mutable std::vector<layer_state> layers;
};

using llama_moe_hybrid_ptr = std::unique_ptr<llama_moe_hybrid>;
