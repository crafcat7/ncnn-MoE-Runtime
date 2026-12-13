#ifndef NCNN_MOE_STATISTICS_H
#define NCNN_MOE_STATISTICS_H

#include <array>
#include <cstdint>
#include <optional>

namespace ncnn {
namespace moe {

static constexpr uint32_t maximum_expert_route_ranks = 16;

// Route-rank history drives adaptive prefetch, so it is execution state rather
// than a pure diagnostic counter.
struct RoutingState
{
    std::array<uint64_t, maximum_expert_route_ranks> expert_route_rank_predictions{};
    std::array<uint64_t, maximum_expert_route_ranks> expert_route_rank_matches{};
    std::array<uint64_t, maximum_expert_route_ranks> expert_route_rank_demands{};
    std::array<uint64_t, maximum_expert_route_ranks> expert_route_rank_demand_queue_time_microseconds{};
};

// Raw per-session counters.
struct SessionStatistics
{
    uint64_t prefill_tokens = 0;
    uint64_t decode_tokens = 0;
    uint64_t expert_assignments = 0;
    uint64_t expert_batches = 0;
    uint64_t expert_cpu_batches = 0;
    uint64_t expert_cpu_routes = 0;
    uint64_t expert_gpu_routes = 0;
    uint64_t expert_cpu_fallbacks = 0;
    uint64_t expert_batch_weight_bytes = 0;
    uint64_t expert_route_weight_bytes = 0;
    RoutingState routing;
    uint64_t expert_cache_hits = 0;
    uint64_t expert_cache_misses = 0;
    uint64_t expert_cache_bytes_read = 0;
    uint64_t expert_cache_resident_size = 0;
    uint64_t expert_gpu_cache_hits = 0;
    uint64_t expert_gpu_cache_misses = 0;
    uint64_t expert_gpu_cache_stores = 0;
    uint64_t expert_gpu_cache_evictions = 0;
    uint64_t expert_gpu_cache_resident_size = 0;
    uint64_t expert_gpu_cache_pending_size = 0;
    uint64_t expert_gpu_executions = 0;
    uint64_t expert_gpu_execution_failures = 0;
    uint64_t vulkan_linear_dispatches = 0;
    uint64_t vulkan_int4_dispatches = 0;
    uint64_t vulkan_attention_blocks = 0;
    uint64_t vulkan_compute_submissions = 0;
    uint64_t vulkan_batch_uploads = 0;
    uint64_t vulkan_batch_downloads = 0;
    uint64_t vulkan_attention_qkv_rope_fusions = 0;
    uint64_t vulkan_attention_device_rope_fusions = 0;
    uint64_t vulkan_attention_qkv_ring_fusions = 0;
    uint64_t vulkan_attention_decode_sdpa_fusions = 0;
    uint64_t vulkan_attention_cpu_fallbacks = 0;
    uint64_t vulkan_kv_ring_appends = 0;
    uint64_t vulkan_kv_ring_resizes = 0;
    uint64_t vulkan_kv_ring_wrapped_views = 0;
    // Device submissions of a recurrent mixer (Gated DeltaNet or Mamba2).
    uint64_t vulkan_recurrent_submissions = 0;
    uint64_t speculative_proposals = 0;
    uint64_t speculative_draft_tokens = 0;
    uint64_t speculative_accepted_tokens = 0;
    uint64_t kv_cache_logical_size = 0;
    uint64_t kv_cache_allocated_size = 0;
};

// Runtime counter snapshot used for generation and cumulative reporting.
struct RuntimeMetricCounters
{
    uint64_t prefill_tokens = 0;
    uint64_t decode_tokens = 0;
    uint64_t expert_assignments = 0;
    uint64_t expert_batches = 0;
    uint64_t expert_cpu_batches = 0;
    uint64_t expert_cpu_routes = 0;
    uint64_t expert_gpu_routes = 0;
    uint64_t expert_cpu_fallbacks = 0;
    uint64_t speculative_proposals = 0;
    uint64_t speculative_draft_tokens = 0;
    uint64_t speculative_accepted_tokens = 0;
    uint64_t expert_cache_hits = 0;
    uint64_t expert_cache_misses = 0;
    uint64_t expert_io_bytes = 0;
    uint64_t expert_cache_resident_size = 0;
    uint64_t expert_gpu_cache_hits = 0;
    uint64_t expert_gpu_cache_misses = 0;
    uint64_t expert_gpu_cache_stores = 0;
    uint64_t expert_gpu_cache_evictions = 0;
    uint64_t expert_gpu_cache_resident_size = 0;
    uint64_t expert_gpu_cache_pending_size = 0;
    uint64_t expert_gpu_executions = 0;
    uint64_t expert_gpu_execution_failures = 0;
    uint64_t gpu_submit_count = 0;
    uint64_t vulkan_linear_dispatches = 0;
    uint64_t vulkan_int4_dispatches = 0;
    uint64_t vulkan_attention_blocks = 0;
    uint64_t vulkan_batch_uploads = 0;
    uint64_t vulkan_batch_downloads = 0;
    uint64_t vulkan_attention_qkv_rope_fusions = 0;
    uint64_t vulkan_attention_device_rope_fusions = 0;
    uint64_t vulkan_attention_qkv_ring_fusions = 0;
    uint64_t vulkan_attention_cpu_fallbacks = 0;
    // Device submissions of a recurrent mixer (Gated DeltaNet or Mamba2).
    uint64_t vulkan_recurrent_submissions = 0;
    uint64_t kv_cache_logical_size = 0;
    uint64_t kv_cache_allocated_size = 0;
};

struct GenerationTimingMetrics
{
    bool active = false;
    uint64_t input_tokens = 0;
    uint64_t output_tokens = 0;
    uint64_t elapsed_microseconds = 0;
    std::optional<uint64_t> prompt_elapsed_microseconds;
    std::optional<uint64_t> generation_elapsed_microseconds;
    std::optional<double> prompt_tokens_per_second;
    std::optional<double> generation_tokens_per_second;
    std::optional<uint64_t> ttft_microseconds;
    std::optional<double> tpot_microseconds;
    // Compatibility alias.
    std::optional<double> decode_tokens_per_second;
};

struct SessionMetrics
{
    RuntimeMetricCounters generation;
    RuntimeMetricCounters cumulative;
    GenerationTimingMetrics timing;
    bool gpu_available = false;
};

} // namespace moe
} // namespace ncnn

#endif // NCNN_MOE_STATISTICS_H
