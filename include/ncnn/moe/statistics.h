#ifndef NCNN_MOE_STATISTICS_H
#define NCNN_MOE_STATISTICS_H

#include <stdint.h>
#include <string.h>

// maximum route ranks for adaptive prefetching
#define NCNN_MOE_MAX_EXPERT_ROUTE_RANKS 16
// maximum layers tracked by per-layer profiling
#define NCNN_MOE_PROFILE_MAX_LAYERS 128

namespace ncnn {
namespace moe {

static const uint32_t maximum_expert_route_ranks = NCNN_MOE_MAX_EXPERT_ROUTE_RANKS;

// Tracks route-rank history used to drive adaptive expert prefetching.
struct RoutingState
{
    RoutingState()
    {
        clear();
    }

    // Resets all per-rank routing counters to zero.
    void clear()
    {
        memset(this, 0, sizeof(*this));
    }

    uint64_t expert_route_rank_predictions[NCNN_MOE_MAX_EXPERT_ROUTE_RANKS];
    uint64_t expert_route_rank_matches[NCNN_MOE_MAX_EXPERT_ROUTE_RANKS];
    uint64_t expert_route_rank_demands[NCNN_MOE_MAX_EXPERT_ROUTE_RANKS];
    uint64_t expert_route_rank_demand_queue_time_microseconds[NCNN_MOE_MAX_EXPERT_ROUTE_RANKS];
};

// per-layer timing counters under OptionProfileExpertTime
struct LayerProfileTiming
{
    LayerProfileTiming()
    {
        memset(this, 0, sizeof(*this));
    }

    uint64_t attention_microseconds;
    uint64_t gated_delta_microseconds;
    uint64_t expert_microseconds;
    uint64_t router_microseconds;
    uint64_t dense_ffn_microseconds;
    uint64_t combine_microseconds;
    uint64_t attention_dispatches;
    uint64_t gated_delta_dispatches;
    uint64_t expert_dispatches;
};

// Stores raw execution and cache counters for one session.
struct SessionStatistics
{
    SessionStatistics()
    {
        memset(this, 0, sizeof(*this));
    }

    uint64_t prefill_tokens;
    uint64_t decode_tokens;
    uint64_t expert_assignments;
    uint64_t expert_batches;
    uint64_t expert_cpu_batches;
    uint64_t expert_cpu_routes;
    uint64_t expert_gpu_routes;
    uint64_t expert_cpu_fallbacks;
    // wall-clock expert layer timing under OptionProfileExpertTime
    uint64_t expert_host_layer_microseconds;
    uint64_t expert_device_layer_microseconds;
    uint64_t attention_microseconds;
    uint64_t gated_delta_microseconds;
    // vulkan dispatch counts under OptionProfileExpertTime
    uint64_t attention_dispatches;
    uint64_t gated_delta_dispatches;
    uint64_t expert_dispatches;
    uint64_t other_dispatches;
    uint64_t router_microseconds;
    uint64_t dense_ffn_microseconds;
    uint64_t combine_microseconds;
    LayerProfileTiming layer_profile[NCNN_MOE_PROFILE_MAX_LAYERS];
    uint64_t expert_batch_weight_bytes;
    uint64_t expert_route_weight_bytes;
    RoutingState routing;
    uint64_t expert_cache_hits;
    uint64_t expert_cache_misses;
    uint64_t expert_cache_bytes_read;
    uint64_t expert_cache_resident_size;
    uint64_t expert_gpu_cache_hits;
    uint64_t expert_gpu_cache_misses;
    uint64_t expert_gpu_cache_stores;
    uint64_t expert_gpu_cache_evictions;
    uint64_t expert_gpu_cache_resident_size;
    uint64_t expert_gpu_cache_pending_size;
    uint64_t expert_gpu_executions;
    uint64_t expert_gpu_execution_failures;
    uint64_t vulkan_linear_dispatches;
    uint64_t vulkan_int4_dispatches;
    uint64_t vulkan_attention_blocks;
    uint64_t vulkan_compute_submissions;
    uint64_t vulkan_batch_uploads;
    uint64_t vulkan_batch_downloads;
    uint64_t vulkan_attention_qkv_rope_fusions;
    uint64_t vulkan_attention_device_rope_fusions;
    uint64_t vulkan_attention_qkv_ring_fusions;
    uint64_t vulkan_attention_decode_sdpa_fusions;
    uint64_t vulkan_attention_cpu_fallbacks;
    uint64_t vulkan_kv_ring_appends;
    uint64_t vulkan_kv_ring_resizes;
    uint64_t vulkan_kv_ring_wrapped_views;
    // Device submissions of a recurrent mixer (Gated DeltaNet or Mamba2).
    uint64_t vulkan_recurrent_submissions;
    uint64_t speculative_proposals;
    uint64_t speculative_draft_tokens;
    uint64_t speculative_accepted_tokens;
    uint64_t kv_cache_logical_size;
    uint64_t kv_cache_allocated_size;
};

// Captures runtime counter snapshots for generation and cumulative reporting.
struct RuntimeMetricCounters
{
    RuntimeMetricCounters()
    {
        memset(this, 0, sizeof(*this));
    }

    uint64_t prefill_tokens;
    uint64_t decode_tokens;
    uint64_t expert_assignments;
    uint64_t expert_batches;
    uint64_t expert_cpu_batches;
    uint64_t expert_cpu_routes;
    uint64_t expert_gpu_routes;
    uint64_t expert_cpu_fallbacks;
    uint64_t expert_host_layer_microseconds;
    uint64_t expert_device_layer_microseconds;
    uint64_t attention_microseconds;
    uint64_t gated_delta_microseconds;
    uint64_t attention_dispatches;
    uint64_t gated_delta_dispatches;
    uint64_t expert_dispatches;
    uint64_t other_dispatches;
    uint64_t router_microseconds;
    uint64_t dense_ffn_microseconds;
    uint64_t combine_microseconds;
    uint64_t speculative_proposals;
    uint64_t speculative_draft_tokens;
    uint64_t speculative_accepted_tokens;
    uint64_t expert_cache_hits;
    uint64_t expert_cache_misses;
    uint64_t expert_io_bytes;
    uint64_t expert_cache_resident_size;
    uint64_t expert_gpu_cache_hits;
    uint64_t expert_gpu_cache_misses;
    uint64_t expert_gpu_cache_stores;
    uint64_t expert_gpu_cache_evictions;
    uint64_t expert_gpu_cache_resident_size;
    uint64_t expert_gpu_cache_pending_size;
    uint64_t expert_gpu_executions;
    uint64_t expert_gpu_execution_failures;
    uint64_t gpu_submit_count;
    uint64_t vulkan_linear_dispatches;
    uint64_t vulkan_int4_dispatches;
    uint64_t vulkan_attention_blocks;
    uint64_t vulkan_batch_uploads;
    uint64_t vulkan_batch_downloads;
    uint64_t vulkan_attention_qkv_rope_fusions;
    uint64_t vulkan_attention_device_rope_fusions;
    uint64_t vulkan_attention_qkv_ring_fusions;
    uint64_t vulkan_attention_cpu_fallbacks;
    // Device submissions of a recurrent mixer (Gated DeltaNet or Mamba2).
    uint64_t vulkan_recurrent_submissions;
    uint64_t kv_cache_logical_size;
    uint64_t kv_cache_allocated_size;
};

// Summarizes generation latency and throughput with explicit validity flags.
struct GenerationTimingMetrics
{
    GenerationTimingMetrics()
        : active(false),
          input_tokens(0),
          output_tokens(0),
          elapsed_microseconds(0),
          has_prompt_elapsed(false),
          prompt_elapsed_microseconds(0),
          has_generation_elapsed(false),
          generation_elapsed_microseconds(0),
          has_prompt_tokens_per_second(false),
          prompt_tokens_per_second(0.0),
          has_generation_tokens_per_second(false),
          generation_tokens_per_second(0.0),
          has_ttft(false),
          ttft_microseconds(0),
          has_tpot(false),
          tpot_microseconds(0.0),
          has_decode_tokens_per_second(false),
          decode_tokens_per_second(0.0)
    {
    }

    bool active;
    uint64_t input_tokens;
    uint64_t output_tokens;
    uint64_t elapsed_microseconds;
    bool has_prompt_elapsed;
    uint64_t prompt_elapsed_microseconds;
    bool has_generation_elapsed;
    uint64_t generation_elapsed_microseconds;
    bool has_prompt_tokens_per_second;
    double prompt_tokens_per_second;
    bool has_generation_tokens_per_second;
    double generation_tokens_per_second;
    bool has_ttft;
    uint64_t ttft_microseconds;
    bool has_tpot;
    double tpot_microseconds;
    // Compatibility alias for generation_tokens_per_second.
    bool has_decode_tokens_per_second;
    double decode_tokens_per_second;
};

// Aggregates generation-scoped and cumulative session metrics.
struct SessionMetrics
{
    SessionMetrics()
        : gpu_available(false)
    {
    }

    RuntimeMetricCounters generation;
    RuntimeMetricCounters cumulative;
    GenerationTimingMetrics timing;
    bool gpu_available;
};

} // namespace moe
} // namespace ncnn

#endif // NCNN_MOE_STATISTICS_H
