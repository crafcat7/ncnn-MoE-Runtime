#include "test_runtime_decls.h"
#include "test_runtime_support.h"

#include <string_view>

namespace ncnn {
namespace moe {

struct TestCase
{
    const char* suite;
    const char* name;
    void (*fn)();
};

static void run_mapped_file_range_and_shared_buffer()
{
    test_mapped_file_range_and_shared_buffer(false);
}

static const TestCase k_test_cases[] = {
    {"cpu_kernels", "norm_kernels", test_norm_kernels},
    {"cpu_kernels", "softmax_kernels", test_softmax_kernels},
    {"cpu_kernels", "f32_linear_ncnn_pack", test_f32_linear_ncnn_pack},
    {"cpu_kernels", "vector_scale_add", test_vector_scale_add},
    {"cpu_kernels", "float_dot", test_float_dot},
    {"cpu_kernels", "dense_gemm_tails", test_dense_gemm_tails},
    {"cpu_kernels", "float_exp", test_float_exp},
    {"cpu_kernels", "int8_float_dot", test_int8_float_dot},
    {"cpu_kernels", "hyper_connection_vector_kernels", test_hyper_connection_vector_kernels},
    {"cpu_kernels", "float_rope_kernel", test_float_rope_kernel},
    {"cpu_kernels", "mrope_coefficients", test_mrope_coefficients},
    {"cpu_kernels", "float_silu_mul", test_float_silu_mul},
    {"cpu_kernels", "float_sigmoid_mul", test_float_sigmoid_mul},
    {"cpu_kernels", "dense_expert_thread_budget", test_dense_expert_thread_budget},
    {"cpu_kernels", "bfloat16_vector_kernels", test_bfloat16_vector_kernels},
    {"cpu_kernels", "activation_buffer_reset", test_activation_buffer_reset},
    {"cpu_kernels", "bfloat16_batched_linear_kernel", test_bfloat16_batched_linear_kernel},
    {"cpu_kernels", "cpu_resource_coordination", test_cpu_resource_coordination},

    {"quant_cpu", "gguf_mxfp4_row_unpack", test_gguf_mxfp4_row_unpack},
    {"quant_cpu", "mxfp4_weight_storage_padding", test_mxfp4_weight_storage_padding},
    {"quant_cpu", "weightstore_finalize", test_weightstore_finalize},
    {"quant_cpu", "mxfp4_cpu_kernel_and_fused_gate_up", test_mxfp4_cpu_kernel_and_fused_gate_up},
    {"quant_cpu", "qnk_cpu_kernel", test_qnk_cpu_kernel},
    {"quant_cpu", "qnk_q8k_activation_cpu", test_qnk_q8k_activation_cpu},
    {"quant_cpu", "qnk_int8_dtype_coverage_cpu", test_qnk_int8_dtype_coverage_cpu},
    {"quant_cpu", "qnk_repack_gemm_cpu", test_qnk_repack_gemm_cpu},
    {"quant_cpu", "qnk_graph_cpu_projections", test_qnk_graph_cpu_projections},
    {"quant_cpu", "qnk_extended_gguf_cpu", test_qnk_extended_gguf_cpu},
    {"quant_cpu", "qnk_iq_q8k_dot", test_qnk_iq_q8k_dot},

    {"linear_vulkan", "linear_operator", test_linear_operator},
    {"linear_vulkan", "vulkan_device_tensor_residency", test_vulkan_device_tensor_residency},
    {"linear_vulkan", "dense_mxn_tiles", test_dense_mxn_tiles},
    {"linear_vulkan", "released_dense_host_storage_guard", test_released_dense_host_storage_guard},
    {"linear_vulkan", "ncnn_vulkan_bfloat16_operator", test_ncnn_vulkan_bfloat16_operator},
    {"linear_vulkan", "ncnn_vulkan_float8_operator", test_ncnn_vulkan_float8_operator},
    {"linear_vulkan", "ncnn_vulkan_float8_expert", test_ncnn_vulkan_float8_expert},
    {"linear_vulkan", "ncnn_vulkan_expert_bank_dtypes", test_ncnn_vulkan_expert_bank_dtypes},
    {"linear_vulkan", "ncnn_vulkan_int8_operator", test_ncnn_vulkan_int8_operator},
    {"linear_vulkan", "ncnn_vulkan_qnk_expert_operator", test_ncnn_vulkan_qnk_expert_operator},
    {"linear_vulkan", "ncnn_vulkan_qnk_expert_prefill_batch", test_ncnn_vulkan_qnk_expert_prefill_batch},
    {"linear_vulkan", "qnk_dtype_matrix", test_ncnn_vulkan_qnk_dtype_matrix},
    {"linear_vulkan", "qnk_expert_dtype_matrix", test_ncnn_vulkan_qnk_expert_dtype_matrix},
    {"linear_vulkan", "qnk_expert_bank_extended", test_ncnn_vulkan_qnk_expert_bank_extended},
    {"linear_vulkan", "qnk_expert_mixed_dtype", test_ncnn_vulkan_qnk_expert_mixed_dtype},
    {"linear_vulkan", "host_offload_multiwave", test_ncnn_vulkan_host_offload_multiwave},
    {"qwen", "ple_row_decode_dtypes", test_ncnn_vulkan_ple_row_decode_dtypes},

    {"storage_cache", "adaptive_cache_wait_policy", test_adaptive_cache_wait_policy},
    {"storage_cache", "sharded_expert_victim_cache", test_sharded_expert_victim_cache},
    {"storage_cache", "mapped_file_range_and_shared_buffer", run_mapped_file_range_and_shared_buffer},
    {"storage_cache", "safetensors_dense_mmap", test_safetensors_dense_mmap},
    {"storage_cache", "safetensors_packed_mxfp4_expert", test_safetensors_packed_mxfp4_expert},
    {"storage_cache", "safetensors_qnk_source_binding", test_safetensors_qnk_source_binding},
    {"storage_cache", "expert_residency_coordinator", test_expert_residency_coordinator},
    {"storage_cache", "file_backed_bfloat16_expert_cache", test_file_backed_bfloat16_expert_cache},
    {"storage_cache", "file_backed_qnk_expert_cache", test_file_backed_qnk_expert_cache},
    {"storage_cache", "file_backed_mxfp4_expert_cache", test_file_backed_mxfp4_expert_cache},
    {"storage_cache", "expert_host_layer_placement", test_expert_host_layer_placement},

    {"prefill_session", "prefill_decode_and_reset", test_prefill_decode_and_reset},
    {"prefill_session", "layered_prefill_decode_roles", test_layered_prefill_decode_roles},
    {"prefill_session", "non_raii_runtime_model_session_flow", test_non_raii_runtime_model_session_flow},
    {"prefill_session", "cross_session_batch_scheduler", test_cross_session_batch_scheduler},
    {"prefill_session", "batch_scheduler_submission_contract", test_batch_scheduler_submission_contract},
    {"prefill_session", "independent_batch_scheduler", test_independent_batch_scheduler},
    {"prefill_session", "staged_bfloat16_dispatch_telemetry", test_staged_bfloat16_dispatch_telemetry},
    {"prefill_session", "chunked_prefill_statistics_commit_on_success", test_chunked_prefill_statistics_commit_on_success},
    {"prefill_session", "chunked_prefill_invalid_token_preserves_attention_state", test_chunked_prefill_invalid_token_preserves_attention_state},
    {"prefill_session", "staged_invalid_token_preserves_attention_state", test_staged_invalid_token_preserves_attention_state},
    {"prefill_session", "session_execution_failure_requires_reset", test_session_execution_failure_requires_reset},
    {"prefill_session", "staged_execution_failure_requires_reset", test_staged_execution_failure_requires_reset},
    {"prefill_session", "speculative_generation", test_speculative_generation},
    {"prefill_session", "invalid_token_is_transactional", test_invalid_token_is_transactional},
    {"prefill_session", "chunked_prefill_matches_single_batch", test_chunked_prefill_matches_single_batch},
    {"prefill_session", "topk_selected_weight_normalization_and_combine", test_topk_selected_weight_normalization_and_combine},
    {"prefill_session", "int8_expert_linear", test_int8_expert_linear},
    {"prefill_session", "invalid_int8_scale_is_rejected", test_invalid_int8_scale_is_rejected},
    {"prefill_session", "attention_kv_cache_and_reset", test_attention_kv_cache_and_reset},
    {"prefill_session", "bfloat16_ring_kv_cache", test_bfloat16_ring_kv_cache},
    {"prefill_session", "generic_mtp_int4_cache_key", test_generic_mtp_int4_cache_key},
    {"prefill_session", "host_layer_expert_execution", test_host_layer_expert_execution},

    {"graph_adapter", "attn_split_range", test_attn_split_range},
    {"graph_adapter", "flag_defaults", test_flag_defaults},
    {"graph_adapter", "cpu_task_worker", test_cpu_task_worker},
    {"graph_adapter", "attention_graph_without_bias_or_sink", test_attention_graph_without_bias_or_sink},
    {"graph_adapter", "shared_expert_descriptor", test_shared_expert_descriptor},
    {"graph_adapter", "execution_graph_and_scheduler", test_execution_graph_and_scheduler},
    {"graph_adapter", "manifest_readers", test_manifest_readers},
    {"graph_adapter", "model_adapter_scopes", test_model_adapter_scopes},
    {"graph_adapter", "loader_reports_adapter_and_weight_errors", test_loader_reports_adapter_and_weight_errors},
    {"graph_adapter", "backend_capabilities_and_hybrid_execution", test_backend_capabilities_and_hybrid_execution},

    {"deepseek", "expert_dispatcher_groups_routes", test_expert_dispatcher_groups_routes},
    {"deepseek", "deepseek_router_and_hyper_connection_kernels", test_deepseek_router_and_hyper_connection_kernels},
    {"deepseek", "deepseek_v4_descriptors", test_deepseek_v4_descriptors},

    {"qwen", "latent_attention_scratch_reuse", test_latent_attention_scratch_reuse},
    {"qwen", "qwen3_5_moe_descriptors", test_qwen3_5_moe_descriptors},
    {"qwen", "model_neutral_expert_storage", test_model_neutral_expert_storage},
    {"qwen", "qwen4_exp_descriptors", test_qwen4_exp_descriptors},
    {"qwen", "qwen4_exp_compile_and_execute", test_qwen4_exp_compile_and_execute},
    {"qwen", "qwen4_exp_vulkan_projections", test_qwen4_exp_vulkan_projections},
    {"qwen", "qwen4_moe_hybrid_mxfp4_and_mtp", test_qwen4_moe_hybrid_mxfp4_and_mtp},
    {"qwen", "qwen4_moe_mrope_vulkan", test_qwen4_moe_mrope_vulkan},
    {"qwen", "qwen4_fp8_architecture_projections", test_qwen4_fp8_architecture_projections},
    {"qwen", "ple_shard_row_decode", test_ple_shard_row_decode},

    {"continuation", "gated_delta_vulkan_budget_admission", test_gated_delta_vulkan_budget_admission},
    {"continuation", "gated_residual_kernels", test_gated_residual_kernels},
    {"continuation", "ple_prefill_decode_continuation", test_ple_prefill_decode_continuation},
    {"continuation", "quantized_attention_scratch_reuse", test_quantized_attention_scratch_reuse},
    {"continuation", "attention_output_aliases", test_attention_output_aliases},
    {"continuation", "qsa_prefill_decode_continuation", test_qsa_prefill_decode_continuation},
    {"continuation", "gated_delta_net_continuation", test_gated_delta_net_continuation},

    {"generation", "automatic_expert_memory_planning", test_automatic_expert_memory_planning},
    {"generation", "sampling_and_streaming_generation", test_sampling_and_streaming_generation},
    {"generation", "batch_workspace_reuse", test_batch_workspace_reuse},
    {"generation", "generation_logits_ownership", test_generation_logits_ownership},
    {"generation", "generation_callback_errors", test_generation_callback_errors},

    {"operators", "batch_combine_backend", test_batch_combine_backend},
    {"operators", "dense_ffn", test_dense_ffn},
    {"operators", "int4", test_int4},
    {"operators", "quant_archive", test_quant_archive},
    {"operators", "native_awq", test_native_awq},

    {"nemotronh", "mamba2_prefill_decode_and_reference", test_mamba2_prefill_decode_and_reference},
    {"nemotronh", "hybrid_compile_and_execute", test_nemotronh_hybrid_compile_and_execute},
    {"nemotronh", "tokenizer_and_vision_tokens", test_nemotronh_tokenizer_and_vision_tokens},
    {"nemotronh", "vulkan_experts_and_deferred_bf16", test_nemotronh_vulkan_experts_and_deferred_bf16},

    {"multimodal", "bmp_and_wav", test_mm_bmp_and_wav},
    {"multimodal", "adapters", test_mm_adapters},
    {"multimodal", "bmp_discrete_roundtrip", test_mm_bmp_discrete_roundtrip},
    {"multimodal", "audio_conformer", test_mm_audio_conformer},
    {"multimodal", "multispan_prefill", test_mm_multispan_prefill},
    {"multimodal", "vit_forward", test_mm_vit_forward},
};

static bool matches_case_filter(const TestCase& tc, std::string_view filter) noexcept
{
    if (filter == tc.name)
        return true;
    const size_t slash = filter.find('/');
    return slash != std::string_view::npos && filter.substr(0, slash) == tc.suite && filter.substr(slash + 1) == tc.name;
}

static bool parse_filter_arg(int argc, char** argv, std::string_view flag, std::string_view& value) noexcept
{
    const std::string_view arg(argv[1]);
    if (arg == flag && argc == 3)
    {
        value = argv[2];
        return true;
    }
    if (arg.size() > flag.size() + 1 && arg.substr(0, flag.size()) == flag && arg[flag.size()] == '=' && argc == 2)
    {
        value = arg.substr(flag.size() + 1);
        return true;
    }
    return false;
}

static int run_tests(int argc, char** argv)
{
    if (argc == 2 && std::string_view(argv[1]) == "--list")
    {
        for (const TestCase& tc : k_test_cases)
            std::cout << tc.suite << '/' << tc.name << '\n';
        return 0;
    }

    if (argc == 2 && std::string_view(argv[1]) == "--mapped-file")
    {
#if !defined(_WIN32)
        struct rlimit limits{};
        if (getrlimit(RLIMIT_NOFILE, &limits) != 0 || limits.rlim_max < 16)
        {
            std::cerr << "cannot set mapped-file test descriptor limit\n";
            return 3;
        }
        limits.rlim_cur = 16;
        if (setrlimit(RLIMIT_NOFILE, &limits) != 0)
        {
            std::cerr << "cannot set mapped-file test descriptor limit\n";
            return 3;
        }
        try
        {
            test_mapped_file_range_and_shared_buffer(true);
            return 0;
        }
        catch (const std::exception& error)
        {
            std::cerr << "[FAIL] storage_cache/mapped_file_low_fd: " << error.what() << '\n';
            return 1;
        }
#else
        std::cerr << "mapped-file descriptor test requires POSIX\n";
        return 3;
#endif
    }

    std::string_view suite_filter;
    std::string_view case_filter;
    if (argc > 1 && !parse_filter_arg(argc, argv, "--suite", suite_filter) && !parse_filter_arg(argc, argv, "--case", case_filter))
    {
        std::cerr << "usage: ncnn_moe_tests [--list | --suite <name> | --case <name|suite/name> | --mapped-file]\n";
        return 2;
    }

    size_t ran = 0;
    for (const TestCase& tc : k_test_cases)
    {
        if (!suite_filter.empty() && suite_filter != tc.suite)
            continue;
        if (!case_filter.empty() && !matches_case_filter(tc, case_filter))
            continue;
        try
        {
            tc.fn();
            ++ran;
        }
        catch (const std::exception& error)
        {
            std::cerr << "[FAIL] " << tc.suite << '/' << tc.name << ": " << error.what() << '\n';
            return 1;
        }
    }

    if (ran == 0)
    {
        std::cerr << "no matching test found\n";
        return 2;
    }

    std::cout << "passed " << ran << " ncnn_moe test(s)\n";
    return 0;
}

} // namespace moe
} // namespace ncnn

int main(int argc, char** argv)
{
    return ncnn::moe::run_tests(argc, argv);
}
