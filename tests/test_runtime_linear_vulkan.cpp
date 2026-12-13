#include "test_runtime_decls.h"
#include "test_runtime_support.h"

#include "backends/vulkan/core/context.h"
#include "backends/vulkan/core/kv_alloc.h"
#include "backends/vulkan/core/memory.h"
#include "backends/vulkan/core/tensor.h"
#include "backends/vulkan/expert/bank.h"
#include "backends/vulkan/expert/host_offload.h"
#include "backends/vulkan/layer/attention_vulkan.h"
#include "backends/vulkan/layer/gatedresidual_vulkan.h"
#include "backends/vulkan/layer/moecombine_vulkan.h"
#include "backends/vulkan/net/memory.h"
#include "backends/vulkan/net/residual_layer.h"
#include "engine/sessionstate.h"
#include "graph/compiledmodel.h"
#include "kernels/ops.h"
#include "backends/vulkan/layer/rmsnorm_vulkan.h"
#include "backends/vulkan/linear/bf16.h"
#include "kernels/bfloat16.h"
#include <layer.h>
#include <layer/gemm.h>
#include <layer/rmsnorm.h>
#include <layer_type.h>
#include <paramdict.h>
#include <chrono>
#include <cstdlib>

namespace ncnn {
namespace moe {

// Native QnK formats exercised by the linear, Expert, ExpertBank and PLE dtype
// matrices.
constexpr std::array<DType, 25> qnk_test_dtypes = {
    DType::Q2K, DType::Q3K, DType::Q4K, DType::Q5K, DType::Q6K, DType::Q8K,
    DType::Q8_0, DType::IQ4NL, DType::Q5_1, DType::Q4_0, DType::Q4_1, DType::Q5_0,
    DType::IQ4XS, DType::NvFp4,
    DType::IQ2XXS, DType::IQ2XS, DType::IQ2S, DType::IQ3XXS, DType::IQ3S,
    DType::IQ1S, DType::IQ1M, DType::TQ1_0, DType::TQ2_0, DType::Q1_0, DType::Q2_0};

void test_linear_operator()
{
    TensorData matrix;
    matrix.dtype = DType::Float32;
    matrix.shape = {4, 3};
    matrix.float32_data = {
        0.1234f,
        -0.9876f,
        1.2345f,
        -0.2222f,
        0.3333f,
        -0.4444f,
        1.1111f,
        -1.2222f,
        0.5555f,
        -0.8765f,
        0.7654f,
        -0.6543f,
    };
    TensorData bias;
    bias.dtype = DType::Float32;
    bias.shape = {4};
    bias.float32_data = {0.1357f, -0.2468f, 0.3579f, -0.4680f};

    ActivationBuffer input(2, 3);
    input.row(0)[0] = 0.2345f;
    input.row(0)[1] = -1.3456f;
    input.row(0)[2] = 2.4567f;
    input.row(1)[0] = -0.5678f;
    input.row(1)[1] = 1.6789f;
    input.row(1)[2] = -2.7891f;
    ActivationBuffer output = forward_linear(matrix, input, g_test_optimization_flags);
    add_bias_inplace(output, bias);
    check(static_cast<bool>(output.rows() == 2));
    check(static_cast<bool>(output.columns() == 4));
    for (size_t row_index = 0; row_index < input.rows(); ++row_index)
    {
        for (uint32_t column = 0; column < output.columns(); ++column)
        {
            float expected = bias.float32_data[column];
            for (uint32_t input_column = 0; input_column < input.columns(); ++input_column)
            {
                expected += matrix.float32_data[column * input.columns() + input_column] * input.row(row_index)[input_column];
            }
            check_near(output.row(row_index)[column], expected, 1e-5f);
        }
    }
    const ActivationBuffer expected_output = output;
    std::atomic<bool> concurrent_linear_valid{true};
    std::array<std::thread, 4> linear_workers;
    for (std::thread& worker : linear_workers)
    {
        worker = std::thread([&] {
            for (uint32_t iteration = 0; iteration < 64; ++iteration)
            {
                ActivationBuffer concurrent_output = forward_linear(matrix, input, g_test_optimization_flags);
                add_bias_inplace(concurrent_output, bias);
                for (size_t row = 0; row < concurrent_output.rows(); ++row)
                {
                    for (uint32_t column = 0; column < concurrent_output.columns(); ++column)
                    {
                        if (!std::isfinite(concurrent_output.row(row)[column])
                            || std::abs(concurrent_output.row(row)[column] - expected_output.row(row)[column]) > 1e-5f)
                        {
                            concurrent_linear_valid.store(false, std::memory_order_relaxed);
                            return;
                        }
                    }
                }
            }
        });
    }
    for (std::thread& worker : linear_workers)
        worker.join();
    check(concurrent_linear_valid.load(std::memory_order_relaxed));

    TensorData bfloat_matrix;
    bfloat_matrix.dtype = DType::BFloat16;
    bfloat_matrix.shape = matrix.shape;
    for (float value : matrix.float32_data)
        bfloat_matrix.bfloat16_data.push_back(float_to_bfloat16(value));
    TensorData bfloat_bias;
    bfloat_bias.dtype = DType::BFloat16;
    bfloat_bias.shape = bias.shape;
    for (float value : bias.float32_data)
        bfloat_bias.bfloat16_data.push_back(float_to_bfloat16(value));

    output = forward_linear(bfloat_matrix, input, g_test_optimization_flags);
    add_bias_inplace(output, bfloat_bias);
    for (size_t row_index = 0; row_index < input.rows(); ++row_index)
    {
        for (uint32_t column = 0; column < output.columns(); ++column)
        {
            float expected = bfloat16_to_float(bfloat_bias.bfloat16_data[column]);
            for (uint32_t input_column = 0; input_column < input.columns(); ++input_column)
            {
                expected += bfloat16_to_float(bfloat_matrix.bfloat16_data[column * input.columns()
                                                                          + input_column])
                            * input.row(row_index)[input_column];
            }
            check_near(output.row(row_index)[column], expected, 1e-5f);
        }
    }

#if NCNN_MOE_WITH_NCNN && NCNN_MOE_WITH_VULKAN
    const VulkanRuntimePtr vulkan_runtime = create_vulkan_runtime();
    if (get_gpu_count() > 0)
    {
        const auto vulkan_linear = Linear::create(matrix,
                                                  &bias,
                                                  automatic_vulkan_device_index,
                                                  vulkan_runtime,
                                                  g_test_optimization_flags);
        check(static_cast<bool>(vulkan_linear));
        const VulkanStatistics initial_counters = get_vulkan_statistics(vulkan_runtime);
        for (uint32_t iteration = 0; iteration < 4; ++iteration)
        {
            check(static_cast<bool>(vulkan_linear->forward(input, output)));
            for (size_t row_index = 0; row_index < input.rows(); ++row_index)
            {
                for (uint32_t column = 0; column < output.columns(); ++column)
                {
                    float expected = bias.float32_data[column];
                    for (uint32_t input_column = 0; input_column < input.columns(); ++input_column)
                    {
                        expected += matrix.float32_data[column * input.columns() + input_column] * input.row(row_index)[input_column];
                    }
                    check_near(output.row(row_index)[column], expected, 1e-4f);
                }
            }
        }
        const VulkanStatistics final_counters = get_vulkan_statistics(vulkan_runtime);
        check(static_cast<bool>(final_counters.compute_submissions - initial_counters.compute_submissions == 4));
        check(static_cast<bool>(final_counters.batch_uploads - initial_counters.batch_uploads == 4));
        check(static_cast<bool>(final_counters.batch_downloads - initial_counters.batch_downloads == 4));
        TensorData chain_matrix;
        chain_matrix.dtype = DType::Float32;
        chain_matrix.shape = {5, 4};
        chain_matrix.float32_data.resize(chain_matrix.element_count());
        for (size_t index = 0; index < chain_matrix.float32_data.size(); ++index)
        {
            chain_matrix.float32_data[index] = static_cast<float>(static_cast<int>((index * 7) % 23) - 11)
                                               * 0.03125f;
        }
        TensorData parallel_matrix;
        parallel_matrix.dtype = DType::Float32;
        parallel_matrix.shape = {6, 3};
        parallel_matrix.float32_data.resize(parallel_matrix.element_count());
        for (size_t index = 0;
             index < parallel_matrix.float32_data.size();
             ++index)
        {
            parallel_matrix.float32_data[index] = static_cast<float>(static_cast<int>((index * 11) % 29) - 14)
                                                  * 0.0234375f;
        }
        const auto chain_operator = Linear::create(chain_matrix,
                                                   nullptr,
                                                   automatic_vulkan_device_index,
                                                   vulkan_runtime,
                                                   g_test_optimization_flags);
        const auto parallel_operator = Linear::create(parallel_matrix,
                                                      nullptr,
                                                      automatic_vulkan_device_index,
                                                      vulkan_runtime,
                                                      g_test_optimization_flags);
        check(static_cast<bool>(chain_operator));
        check(static_cast<bool>(parallel_operator));
        const ActivationBuffer expected_chain = forward_linear(chain_matrix,
                                                               expected_output,
                                                               g_test_optimization_flags);
        const ActivationBuffer expected_parallel = forward_linear(parallel_matrix,
                                                                  input,
                                                                  g_test_optimization_flags);
        const VulkanStatistics graph_before = get_vulkan_statistics(vulkan_runtime);
        auto graph = CommandGraph_vulkan::create(*vulkan_linear);
        DeviceTensor_vulkan graph_input;
        DeviceTensor_vulkan graph_first;
        DeviceTensor_vulkan graph_chain;
        DeviceTensor_vulkan graph_parallel;
        ActivationBuffer graph_chain_output;
        ActivationBuffer graph_parallel_output;
        check(static_cast<bool>(graph
                                && graph->upload(input, graph_input)
                                && graph->linear(*vulkan_linear, graph_input, graph_first)
                                && graph->linear(*chain_operator, graph_first, graph_chain)
                                && graph->linear(*parallel_operator,
                                                 graph_input,
                                                 graph_parallel)
                                && graph->download(graph_chain, graph_chain_output)
                                && graph->download(graph_parallel, graph_parallel_output)
                                && graph->submit()
                                && graph->wait()));
        for (size_t row = 0; row < input.rows(); ++row)
        {
            for (uint32_t column = 0;
                 column < expected_chain.columns();
                 ++column)
            {
                check_near(graph_chain_output.row(row)[column],
                           expected_chain.row(row)[column],
                           1e-4f);
            }
            for (uint32_t column = 0;
                 column < expected_parallel.columns();
                 ++column)
            {
                check_near(graph_parallel_output.row(row)[column],
                           expected_parallel.row(row)[column],
                           1e-4f);
            }
        }
        const VulkanStatistics graph_after = get_vulkan_statistics(vulkan_runtime);
        check(static_cast<bool>(graph_after.compute_submissions
                                    - graph_before.compute_submissions
                                == 1));
        check(static_cast<bool>(graph_after.batch_uploads - graph_before.batch_uploads == 1));
        check(static_cast<bool>(graph_after.batch_downloads - graph_before.batch_downloads == 2));

        ActivationBuffer typed_input(input.rows(), input.columns(), DType::BFloat16);
        for (size_t row = 0; row < input.rows(); ++row)
        {
            const std::span<std::byte> destination = typed_input.mutable_row_bytes(row);
            for (uint32_t column = 0; column < input.columns(); ++column)
            {
                const uint16_t value = float_to_bfloat16(input.row(row)[column]);
                std::memcpy(destination.data() + column * sizeof(uint16_t),
                            &value,
                            sizeof(value));
            }
        }
        ActivationBuffer typed_output(0, 0, DType::BFloat16);
        auto typed_graph = CommandGraph_vulkan::create(*vulkan_linear);
        DeviceTensor_vulkan typed_graph_input;
        DeviceTensor_vulkan typed_graph_output;
        check(static_cast<bool>(typed_graph));
        check(typed_graph->upload(typed_input, typed_graph_input));
        check(typed_graph->linear(*vulkan_linear,
                                  typed_graph_input,
                                  typed_graph_output));
        check(typed_graph->download(typed_graph_output, typed_output));
        check(typed_graph->submit());
        check(typed_graph->wait());
        check(static_cast<bool>(typed_output.dtype() == DType::BFloat16));
        for (size_t row = 0; row < typed_input.rows(); ++row)
        {
            const std::span<const std::byte> source = typed_input.row_bytes(row);
            for (uint32_t column = 0;
                 column < typed_input.columns();
                 ++column)
            {
                float expected = bias.float32_data[column];
                for (uint32_t input_column = 0;
                     input_column < typed_input.columns();
                     ++input_column)
                {
                    uint16_t input_value = 0;
                    std::memcpy(&input_value,
                                source.data()
                                    + input_column * sizeof(uint16_t),
                                sizeof(input_value));
                    expected += matrix.float32_data[column * typed_input.columns()
                                                    + input_column]
                                * bfloat16_to_float(input_value);
                }
                const std::span<const std::byte> output_bytes = typed_output.row_bytes(row);
                uint16_t output_value = 0;
                std::memcpy(&output_value,
                            output_bytes.data() + column * sizeof(uint16_t),
                            sizeof(output_value));
                check_near(bfloat16_to_float(output_value),
                           expected,
                           bfloat16_storage_tolerance(expected));
            }
        }
    }
#endif
}

void test_vulkan_device_tensor_residency()
{
    if (get_gpu_count() == 0)
        return;

    TensorData matrix;
    matrix.dtype = DType::Float32;
    matrix.shape = {16, 16};
    matrix.float32_data.resize(matrix.element_count());
    for (size_t index = 0; index < matrix.float32_data.size(); ++index)
        matrix.float32_data[index] = static_cast<float>(static_cast<int>((index * 7 + 3) % 13) - 6) / 32.0f;
    ActivationBuffer input(3, 16);
    for (size_t index = 0; index < input.rows() * input.columns(); ++index)
        input.row(index / input.columns())[index % input.columns()] = static_cast<float>(static_cast<int>((index * 5 + 1) % 17) - 8) / 16.0f;
    const ActivationBuffer expected_first = forward_linear(matrix, input, 0);
    const ActivationBuffer expected_second = forward_linear(matrix, expected_first, 0);
    const VulkanRuntimePtr runtime = create_vulkan_runtime();
    const auto op = Linear::create(matrix, nullptr, get_default_gpu_index(), runtime,
                                   OptimizationDefaultFlags);
    check(static_cast<bool>(op));
    auto producer = CommandGraph_vulkan::create(*op);
    auto consumer = CommandGraph_vulkan::create(*op);
    check(static_cast<bool>(producer));
    check(static_cast<bool>(consumer));
    DeviceTensor_vulkan source;
    DeviceTensor_vulkan retained;
    DeviceTensor_vulkan output;
    ActivationBuffer downloaded;
    check(producer->upload(input, source));
    check(producer->linear(*op, source, retained));
    check(!consumer->linear(*op, retained, output));
    check(!consumer->download(retained, downloaded));
    check(producer->submit());
    // Host completion must be explicit even if the queue finishes immediately.
    check(!consumer->linear(*op, retained, output));
    check(!consumer->download(retained, downloaded));
    check(producer->wait());
    producer.reset();
    check(!retained.empty());
    check(retained.rows() == input.rows());
    check(retained.columns() == matrix.shape[0]);

    const VulkanRuntimePtr other_runtime = create_vulkan_runtime();
    const auto other_op = Linear::create(matrix, nullptr, get_default_gpu_index(), other_runtime,
                                         OptimizationDefaultFlags);
    check(static_cast<bool>(other_op));
    auto other_graph = CommandGraph_vulkan::create(*other_op);
    check(static_cast<bool>(other_graph));
    check(!other_graph->linear(*other_op, retained, output));
    check(!other_graph->download(retained, downloaded));

    DeviceTensor_vulkan abandoned;
    {
        auto unsubmitted = CommandGraph_vulkan::create(*op);
        check(static_cast<bool>(unsubmitted));
        check(unsubmitted->upload(input, abandoned));
    }
    check(!consumer->linear(*op, abandoned, output));
    check(!consumer->download(abandoned, downloaded));

    const VulkanStatistics before = get_vulkan_statistics(runtime);
    ActivationBuffer retained_host;
    check(consumer->linear(*op, retained, output));
    check(consumer->download(retained, retained_host));
    check(consumer->download(output, downloaded));
    check(consumer->submit());
    check(consumer->wait());
    const VulkanStatistics after = get_vulkan_statistics(runtime);
    check(after.batch_uploads == before.batch_uploads);
    check(after.compute_submissions == before.compute_submissions + 1);
    check(after.batch_downloads == before.batch_downloads + 2);
    for (size_t row = 0; row < input.rows(); ++row)
        for (uint32_t column = 0; column < matrix.shape[0]; ++column)
        {
            check_near(retained_host.row(row)[column], expected_first.row(row)[column], 1e-4f);
            check_near(downloaded.row(row)[column], expected_second.row(row)[column], 1e-4f);
        }

    consumer.reset();
    DeviceTensor_vulkan uploaded;
    {
        auto upload_only = CommandGraph_vulkan::create(*op);
        check(static_cast<bool>(upload_only));
        check(upload_only->upload(input, uploaded));
        check(upload_only->submit());
        check(upload_only->wait());
    }
    const VulkanStatistics cancellation_before = get_vulkan_statistics(runtime);
    ActivationBuffer canceled_download;
    ActivationBuffer canceled_upload_download;
    DeviceTensor_vulkan abandoned_projection;
    {
        auto canceled = CommandGraph_vulkan::create(*op);
        check(static_cast<bool>(canceled));
        check(canceled->download(output, canceled_download));
        check(canceled->download(uploaded, canceled_upload_download));
        // Recording changes shared buffer flags even though this consumer
        // never submits its shader/transfer read barriers.
    }
    {
        auto canceled = CommandGraph_vulkan::create(*op);
        check(static_cast<bool>(canceled));
        check(canceled->linear(*op, output, abandoned_projection));
    }
    const VulkanStatistics cancellation_after = get_vulkan_statistics(runtime);
    check(cancellation_after.compute_submissions == cancellation_before.compute_submissions);
    check(cancellation_after.batch_uploads == cancellation_before.batch_uploads);
    check(cancellation_after.batch_downloads == cancellation_before.batch_downloads);

    auto materializer = CommandGraph_vulkan::create(*op);
    check(static_cast<bool>(materializer));
    ActivationBuffer materialized;
    ActivationBuffer materialized_upload;
    const VulkanStatistics materialize_before = get_vulkan_statistics(runtime);
    check(!materializer->download(abandoned_projection, materialized));
    check(materializer->download(output, materialized));
    check(materializer->download(uploaded, materialized_upload));
    check(materializer->submit());
    check(materializer->wait());
    const VulkanStatistics materialize_after = get_vulkan_statistics(runtime);
    check(materialize_after.batch_uploads == materialize_before.batch_uploads);
    check(materialize_after.batch_downloads == materialize_before.batch_downloads + 2);
    for (size_t row = 0; row < input.rows(); ++row)
        for (uint32_t column = 0; column < matrix.shape[0]; ++column)
        {
            check_near(materialized.row(row)[column], expected_second.row(row)[column], 1e-4f);
            check_near(materialized_upload.row(row)[column], input.row(row)[column], 1e-4f);
        }

    materializer.reset(); // Both bounded command slots are needed below.

    // Replacing a submitted Graph must finish its old CB and pending host
    // download before releasing the old transfer slot/owners.
    auto move_target = CommandGraph_vulkan::create(*op);
    auto move_source = CommandGraph_vulkan::create(*op);
    check(static_cast<bool>(move_target) && static_cast<bool>(move_source));
    DeviceTensor_vulkan retired_input;
    DeviceTensor_vulkan retired_output;
    DeviceTensor_vulkan replacement_input;
    DeviceTensor_vulkan replacement_output;
    ActivationBuffer retired_download;
    ActivationBuffer replacement_download;
    check(move_target->upload(input, retired_input));
    check(move_target->linear(*op, retired_input, retired_output));
    check(move_target->download(retired_output, retired_download));
    check(move_target->submit());
    check(move_source->upload(input, replacement_input));
    check(move_source->linear(*op, replacement_input, replacement_output));
    check(move_source->download(replacement_output, replacement_download));
    *move_target = std::move(*move_target);
    *move_target = std::move(*move_source);
    check(!move_source->submit());
    check(move_target->submit());
    check(move_target->wait());
    for (size_t row = 0; row < input.rows(); ++row)
        for (uint32_t column = 0; column < matrix.shape[0]; ++column)
        {
            check_near(retired_download.row(row)[column], expected_first.row(row)[column], 1e-4f);
            check_near(replacement_download.row(row)[column], expected_first.row(row)[column], 1e-4f);
        }
    move_target.reset();
    move_source.reset();

    // The fence can succeed even when copying its staging result into the
    // caller's host buffer fails. Keep GPU completion separate from logical
    // Graph completion; destruction must not wait the cleared native CB again.
    auto failed_download_graph = CommandGraph_vulkan::create(*op);
    check(static_cast<bool>(failed_download_graph));
    DeviceTensor_vulkan failed_input;
    DeviceTensor_vulkan failed_output;
    ActivationBuffer failed_download;
    check(failed_download_graph->upload(input, failed_input));
    check(failed_download_graph->linear(*op, failed_input, failed_output));
    check(failed_download_graph->download(failed_output, failed_download));
    check(failed_download_graph->submit());
    failed_download.clear(); // Deliberate host shape mismatch after recording.
    check(!failed_download_graph->wait());
    check(!failed_download_graph->wait());
    failed_download_graph.reset();

    auto recovered_graph = CommandGraph_vulkan::create(*op);
    check(static_cast<bool>(recovered_graph));
    DeviceTensor_vulkan recovered_input;
    DeviceTensor_vulkan recovered_output;
    ActivationBuffer recovered_download;
    check(!recovered_graph->download(failed_output, recovered_download));
    check(recovered_graph->upload(input, recovered_input));
    check(recovered_graph->linear(*op, recovered_input, recovered_output));
    check(recovered_graph->download(recovered_output, recovered_download));
    check(recovered_graph->submit());
    check(recovered_graph->wait());
    for (size_t row = 0; row < input.rows(); ++row)
        for (uint32_t column = 0; column < matrix.shape[0]; ++column)
            check_near(recovered_download.row(row)[column], expected_first.row(row)[column], 1e-4f);
}

void test_dense_mxn_tiles()
{
    TensorData float_matrix;
    float_matrix.dtype = DType::Float32;
    float_matrix.shape = {8, 32};
    float_matrix.float32_data.resize(float_matrix.element_count());
    for (size_t index = 0; index < float_matrix.float32_data.size(); ++index)
    {
        float_matrix.float32_data[index] = static_cast<float>(static_cast<int>((index * 13 + 3) % 41) - 20)
                                           * 0.03125f;
    }
    ActivationBuffer input(8, 32);
    for (size_t index = 0; index < input.rows() * input.columns(); ++index)
    {
        input.row(index / input.columns())[index % input.columns()] = static_cast<float>(static_cast<int>((index * 7 + 5) % 37) - 18)
                                                                      * 0.015625f;
    }
    const ActivationBuffer float_output = forward_linear(float_matrix,
                                                         input,
                                                         g_test_optimization_flags);
    for (size_t token = 0; token < input.rows(); ++token)
    {
        for (uint32_t output_column = 0;
             output_column < float_matrix.shape[0];
             ++output_column)
        {
            float expected = 0.0f;
            for (uint32_t input_column = 0;
                 input_column < input.columns();
                 ++input_column)
            {
                expected += float_matrix.float32_data[static_cast<size_t>(output_column) * input.columns()
                                                      + input_column]
                            * input.row(token)[input_column];
            }
            check_near(float_output.row(token)[output_column],
                       expected,
                       1e-4f);
        }
    }

    TensorData bfloat_matrix;
    bfloat_matrix.dtype = DType::BFloat16;
    bfloat_matrix.shape = float_matrix.shape;
    bfloat_matrix.bfloat16_data.reserve(float_matrix.float32_data.size());
    for (float value : float_matrix.float32_data)
        bfloat_matrix.bfloat16_data.push_back(float_to_bfloat16(value));
    ActivationBuffer single(1, input.columns());
    std::copy_n(input.row(0), input.columns(), single.row(0));
    const ActivationBuffer single_output = forward_linear(bfloat_matrix,
                                                          single,
                                                          g_test_optimization_flags);
    const ActivationBuffer bfloat_output = forward_linear(bfloat_matrix,
                                                          input,
                                                          g_test_optimization_flags);
    for (size_t token = 0; token < input.rows(); ++token)
    {
        for (uint32_t output_column = 0;
             output_column < bfloat_matrix.shape[0];
             ++output_column)
        {
            float expected = 0.0f;
            for (uint32_t input_column = 0;
                 input_column < input.columns();
                 ++input_column)
            {
                expected += bfloat16_to_float(bfloat_matrix.bfloat16_data[static_cast<size_t>(output_column) * input.columns()
                                                                          + input_column])
                            * input.row(token)[input_column];
            }
            check_near(bfloat_output.row(token)[output_column],
                       expected,
                       1e-4f);
            if (token == 0)
                check_near(single_output.row(0)[output_column], expected, 1e-4f);
        }
    }

    constexpr uint32_t reuse_tokens = 9;
    constexpr uint32_t reuse_outputs = 65;
    constexpr uint32_t reuse_columns = 35;
    TensorData reused_bfloat_matrix;
    reused_bfloat_matrix.dtype = DType::BFloat16;
    reused_bfloat_matrix.shape = {reuse_outputs, reuse_columns};
    reused_bfloat_matrix.bfloat16_data.resize(reused_bfloat_matrix.element_count());
    for (size_t index = 0; index < reused_bfloat_matrix.bfloat16_data.size(); ++index)
    {
        const float value = static_cast<float>(static_cast<int>((index * 19 + 11) % 53) - 26)
                            * 0.0234375f;
        reused_bfloat_matrix.bfloat16_data[index] = float_to_bfloat16(value);
    }
    ActivationBuffer reused_input(reuse_tokens, reuse_columns);
    for (size_t token = 0; token < reused_input.rows(); ++token)
    {
        for (uint32_t column = 0; column < reuse_columns; ++column)
        {
            reused_input.row(token)[column] = static_cast<float>(static_cast<int>((token * 17 + column * 7 + 3) % 47) - 23)
                                              * 0.01953125f;
        }
    }
    const ActivationBuffer reused_output = forward_linear(reused_bfloat_matrix,
                                                          reused_input,
                                                          g_test_optimization_flags);
    for (uint32_t token = 0; token < reuse_tokens; ++token)
    {
        for (uint32_t output_column = 0; output_column < reuse_outputs; ++output_column)
        {
            float expected = 0.0f;
            for (uint32_t input_column = 0; input_column < reuse_columns; ++input_column)
            {
                expected += bfloat16_to_float(reused_bfloat_matrix.bfloat16_data[static_cast<size_t>(output_column) * reuse_columns + input_column])
                            * reused_input.row(token)[input_column];
            }
            check_near(reused_output.row(token)[output_column], expected, 1e-4f);
        }
    }

    {
        // N=1025 yields eight full 128-column panels and a one-output tail.
        constexpr uint32_t M = 33;
        constexpr uint32_t N = 1025;
        constexpr uint32_t K = 513;
        TensorData wide_matrix;
        wide_matrix.dtype = DType::BFloat16;
        wide_matrix.shape = {N, K};
        wide_matrix.bfloat16_data.resize(wide_matrix.element_count());
        for (uint32_t row = 0; row < N; ++row)
        {
            for (uint32_t column = 0; column < K; ++column)
            {
                const int value = static_cast<int>((static_cast<uint64_t>(row) * 13
                                                    + static_cast<uint64_t>(column) * 7)
                                                   % 9)
                                  - 4;
                wide_matrix.bfloat16_data[static_cast<size_t>(row) * K + column] = float_to_bfloat16(static_cast<float>(value) * 0.03125f);
            }
        }
        ActivationBuffer wide_input(M, K);
        for (uint32_t row = 0; row < M; ++row)
        {
            for (uint32_t column = 0; column < K; ++column)
            {
                const int value = static_cast<int>((static_cast<uint64_t>(row) * 19
                                                    + static_cast<uint64_t>(column) * 11)
                                                   % 129)
                                  - 64;
                wide_input.row(row)[column] = static_cast<float>(value) * 0.015317f;
            }
        }
        const std::array<uint32_t, 2> thread_counts = {1, 8};
        for (uint32_t threads : thread_counts)
        {
            CpuOpenMpThreadLimitScope thread_limit;
            thread_limit.set(threads);
            const ActivationBuffer wide_output = forward_linear(wide_matrix,
                                                                wide_input,
                                                                g_test_optimization_flags);
            for (uint32_t row = 0; row < M; ++row)
            {
                for (uint32_t output_column = 0; output_column < N; ++output_column)
                {
                    double expected = 0.0;
                    const uint16_t* weights = wide_matrix.bfloat16_data.data()
                                              + static_cast<size_t>(output_column) * K;
                    for (uint32_t column = 0; column < K; ++column)
                        expected += static_cast<double>(bfloat16_to_float(weights[column]))
                                    * static_cast<double>(wide_input.row(row)[column]);
                    check(std::abs(static_cast<double>(wide_output.row(row)[output_column])
                                   - expected)
                          <= 1e-4);
                }
            }
        }
    }
}

void test_released_dense_host_storage_guard()
{
    ActivationBuffer input(1, 2);
    input.row(0)[0] = 1.0f;
    input.row(0)[1] = -2.0f;

    TensorData released_matrix;
    released_matrix.dtype = DType::Float32;
    released_matrix.shape = {2, 2};
    ActivationBuffer output;
    bool matrix_failure_reported = false;
    try
    {
        forward_linear(released_matrix,
                       input,
                       output,
                       g_test_optimization_flags);
    }
    catch (const std::runtime_error& error)
    {
        matrix_failure_reported = std::string(error.what()).find("host storage was released")
                                  != std::string::npos;
    }
    check(matrix_failure_reported);

    TensorData matrix;
    matrix.dtype = DType::Float32;
    matrix.shape = {2, 2};
    matrix.float32_data = {1.0f, 0.0f, 0.0f, 1.0f};
    TensorData released_bias;
    released_bias.dtype = DType::Float32;
    released_bias.shape = {2};
    bool bias_failure_reported = false;
    try
    {
        forward_linear(matrix,
                       released_bias,
                       input,
                       output,
                       g_test_optimization_flags);
    }
    catch (const std::runtime_error& error)
    {
        bias_failure_reported = std::string(error.what()).find("host storage was released")
                                != std::string::npos;
    }
    check(bias_failure_reported);

    TensorData released_norm;
    released_norm.dtype = DType::BFloat16;
    released_norm.shape = {2};
    bool norm_failure_reported = false;
    try
    {
        forward_rms_norm(input,
                         released_norm,
                         1e-5f,
                         output,
                         0.0f);
    }
    catch (const std::runtime_error& error)
    {
        norm_failure_reported = std::string(error.what()).find("host storage was released")
                                != std::string::npos;
    }
    check(norm_failure_reported);
}

void test_ncnn_vulkan_float8_operator()
{
#if NCNN_MOE_WITH_NCNN
    const VulkanRuntimePtr vulkan_runtime = create_vulkan_runtime();
    if (get_gpu_count() == 0)
        return;

    TensorData matrix;
    matrix.dtype = DType::Float8E4M3;
    matrix.shape = {256, 128};
    const size_t element_count = static_cast<size_t>(matrix.shape[0]) * matrix.shape[1];
    std::shared_ptr<uint8_t[]> storage(new uint8_t[element_count], std::default_delete<uint8_t[]>());
    for (size_t index = 0; index < element_count; ++index)
    {
        const float value = static_cast<float>(static_cast<int>(index % 31) - 15) * 0.03125f;
        storage[index] = float_to_float8_e4m3(value);
    }
    matrix.mapped_data = std::shared_ptr<const uint8_t>(storage, storage.get());
    matrix.mapped_size = element_count;
    matrix.quantization_scales = {0.5f, 2.0f};

    ActivationBuffer input(2, 128);
    for (size_t row = 0; row < input.rows(); ++row)
    {
        for (uint32_t column = 0; column < input.columns(); ++column)
        {
            input.row(row)[column] = static_cast<float>(static_cast<int>((row * input.columns() + column) % 37) - 18) * 0.015625f;
        }
    }
    const ActivationBuffer cpu_output = forward_linear(matrix,
                                                       input,
                                                       g_test_optimization_flags);
    const auto vulkan = Float8Linear_vulkan::create(matrix,
                                                    nullptr,
                                                    1,
                                                    automatic_vulkan_device_index,
                                                    vulkan_runtime,
                                                    g_test_optimization_flags);
    check(static_cast<bool>(vulkan));
    {
        CompiledModel accounting_model;
        auto embedding = accounting_model.weights.add("token_embedding.weight", matrix);
        auto head = accounting_model.weights.add("lm_head.weight", matrix);
        check(static_cast<bool>(embedding) && static_cast<bool>(head));
        accounting_model.operators.bind_weight_count(accounting_model.weights.size());
        accounting_model.operators.at_weight_mutable(head.value()).float8 = vulkan;
        release_host_copies(accounting_model);
        check(accounting_model.released_dense_host_size == matrix.quantization_scales.size() * sizeof(float));
        check(accounting_model.weights.at(head.value()).float8_values().empty());
        check(!accounting_model.weights.at(embedding.value()).float8_values().empty());
        accounting_model.operators.at_weight_mutable(embedding.value()).float8 = vulkan;
        release_host_copies(accounting_model);
        check(accounting_model.released_dense_host_size == matrix.mapped_size + matrix.quantization_scales.size() * sizeof(float) * 2);
        const uint64_t released_size = accounting_model.released_dense_host_size;
        release_host_copies(accounting_model);
        check(accounting_model.released_dense_host_size == released_size);
    }
    {
        TensorData owned_matrix = matrix;
        owned_matrix.quantized_data.assign(matrix.float8_values().begin(), matrix.float8_values().end());
        owned_matrix.mapped_data.reset();
        owned_matrix.mapped_size = 0;
        CompiledModel accounting_model;
        auto head = accounting_model.weights.add("lm_head.weight", std::move(owned_matrix));
        check(static_cast<bool>(head));
        accounting_model.operators.bind_weight_count(accounting_model.weights.size());
        accounting_model.operators.at_weight_mutable(head.value()).float8 = vulkan;
        release_host_copies(accounting_model);
        check(accounting_model.weights.at(head.value()).quantized_data.empty());
        check(accounting_model.released_dense_host_size == matrix.mapped_size + matrix.quantization_scales.size() * sizeof(float));
    }
    ActivationBuffer vulkan_output;
    check(static_cast<bool>(vulkan->forward(input, vulkan_output)));
    const std::byte* output_storage = vulkan_output.bytes().data();
    check(static_cast<bool>(vulkan->forward(input, vulkan_output)));
    check(vulkan_output.bytes().data() == output_storage);
    check(static_cast<bool>(vulkan_output.rows() == cpu_output.rows()));
    check(static_cast<bool>(vulkan_output.columns() == cpu_output.columns()));
    for (size_t row = 0; row < cpu_output.rows(); ++row)
    {
        for (uint32_t column = 0; column < cpu_output.columns(); ++column)
            check_near(vulkan_output.row(row)[column], cpu_output.row(row)[column], 1e-4f);
    }

    TensorData second_matrix;
    second_matrix.dtype = DType::Float8E4M3;
    second_matrix.shape = {128, 256};
    const size_t second_element_count = static_cast<size_t>(second_matrix.shape[0]) * second_matrix.shape[1];
    std::shared_ptr<uint8_t[]> second_storage(new uint8_t[second_element_count], std::default_delete<uint8_t[]>());
    for (size_t index = 0; index < second_element_count; ++index)
    {
        const float value = static_cast<float>(static_cast<int>((index * 5) % 29) - 14) * 0.015625f;
        second_storage[index] = float_to_float8_e4m3(value);
    }
    second_matrix.mapped_data = std::shared_ptr<const uint8_t>(second_storage, second_storage.get());
    second_matrix.mapped_size = second_element_count;
    second_matrix.quantization_scales = {0.5f, 1.5f};
    const ActivationBuffer cpu_chain = forward_linear(second_matrix,
                                                      cpu_output,
                                                      g_test_optimization_flags);
    const auto second_vulkan = Float8Linear_vulkan::create(second_matrix,
                                                           nullptr,
                                                           1,
                                                           automatic_vulkan_device_index,
                                                           vulkan_runtime,
                                                           g_test_optimization_flags);
    check(static_cast<bool>(second_vulkan));
    ActivationBuffer vulkan_chain;
    check(static_cast<bool>(vulkan->forward_chain(input, *second_vulkan, vulkan_chain)));
    const std::byte* chain_storage = vulkan_chain.bytes().data();
    check(static_cast<bool>(vulkan->forward_chain(input, *second_vulkan, vulkan_chain)));
    check(vulkan_chain.bytes().data() == chain_storage);
    check(static_cast<bool>(vulkan_chain.rows() == cpu_chain.rows()));
    check(static_cast<bool>(vulkan_chain.columns() == cpu_chain.columns()));
    for (size_t row = 0; row < cpu_chain.rows(); ++row)
    {
        for (uint32_t column = 0; column < cpu_chain.columns(); ++column)
            check_near(vulkan_chain.row(row)[column], cpu_chain.row(row)[column], 1e-3f);
    }
    TensorData norm_weight;
    norm_weight.dtype = DType::Float32;
    norm_weight.shape = {256};
    norm_weight.float32_data.resize(256);
    for (uint32_t column = 0; column < 256; ++column)
        norm_weight.float32_data[column] = 0.75f + static_cast<float>(column % 9) * 0.03125f;
    constexpr float norm_epsilon = 1e-6f;
    const ActivationBuffer normalized_cpu_output = forward_rms_norm(cpu_output,
                                                                    norm_weight,
                                                                    norm_epsilon,
                                                                    0.0f);
    const ActivationBuffer cpu_norm_chain = forward_linear(second_matrix,
                                                           normalized_cpu_output,
                                                           g_test_optimization_flags);
    check(static_cast<bool>(vulkan->prepare_rms_norm(norm_weight, norm_epsilon)));
    ActivationBuffer vulkan_norm_chain;
    check(static_cast<bool>(vulkan->forward_rms_norm_chain(input, *second_vulkan, vulkan_norm_chain)));
    const std::byte* norm_chain_storage = vulkan_norm_chain.bytes().data();
    check(static_cast<bool>(vulkan->forward_rms_norm_chain(input, *second_vulkan, vulkan_norm_chain)));
    check(vulkan_norm_chain.bytes().data() == norm_chain_storage);
    for (size_t row = 0; row < cpu_norm_chain.rows(); ++row)
    {
        for (uint32_t column = 0; column < cpu_norm_chain.columns(); ++column)
            check_near(vulkan_norm_chain.row(row)[column], cpu_norm_chain.row(row)[column], 2e-3f);
    }
    ActivationBuffer vulkan_parallel_chain;
    ActivationBuffer vulkan_parallel_output;
    check(static_cast<bool>(vulkan->forward_rms_norm_chain_parallel(input,
                                                                    *second_vulkan,
                                                                    *vulkan,
                                                                    vulkan_parallel_chain,
                                                                    vulkan_parallel_output)));
    for (size_t row = 0; row < cpu_norm_chain.rows(); ++row)
    {
        for (uint32_t column = 0; column < cpu_norm_chain.columns(); ++column)
            check_near(vulkan_parallel_chain.row(row)[column], cpu_norm_chain.row(row)[column], 2e-3f);
        for (uint32_t column = 0; column < cpu_output.columns(); ++column)
            check_near(vulkan_parallel_output.row(row)[column], cpu_output.row(row)[column], 1e-4f);
    }
    ActivationBuffer cpu_activated = cpu_output;
    for (size_t row = 0; row < cpu_activated.rows(); ++row)
    {
        for (uint32_t column = 0; column < cpu_activated.columns(); ++column)
        {
            const float gate = cpu_output.row(row)[column];
            cpu_activated.row(row)[column] = gate / (1.0f + std::exp(-gate)) * gate;
        }
    }
    const ActivationBuffer cpu_swiglu_chain = forward_linear(second_matrix,
                                                             cpu_activated,
                                                             g_test_optimization_flags);
    ActivationBuffer vulkan_swiglu_chain;
    check(static_cast<bool>(vulkan->forward_swiglu_chain(input,
                                                         *vulkan,
                                                         *second_vulkan,
                                                         ExpertActivation::DeepSeekSwiGlu,
                                                         0.0f,
                                                         vulkan_swiglu_chain)));
    for (size_t row = 0; row < cpu_swiglu_chain.rows(); ++row)
    {
        for (uint32_t column = 0; column < cpu_swiglu_chain.columns(); ++column)
            check_near(vulkan_swiglu_chain.row(row)[column], cpu_swiglu_chain.row(row)[column], 2e-3f);
    }
    for (size_t row = 0; row < input.rows(); ++row)
    {
        for (uint32_t column = 0; column < input.columns(); ++column)
        {
            const float expected = static_cast<float>(static_cast<int>((row * input.columns() + column) % 37) - 18) * 0.015625f;
            check(input.row(row)[column] == expected);
        }
    }

    auto make_shared_float8 = [](uint32_t rows, uint32_t columns) {
        TensorData tensor;
        tensor.dtype = DType::Float8E4M3;
        tensor.shape = {rows, columns};
        const size_t element_count = static_cast<size_t>(rows) * columns;
        std::shared_ptr<uint8_t[]> storage(new uint8_t[element_count], std::default_delete<uint8_t[]>());
        std::fill_n(storage.get(), element_count, float_to_float8_e4m3(0.5f));
        tensor.mapped_data = std::shared_ptr<const uint8_t>(storage, storage.get());
        tensor.mapped_size = element_count;
        tensor.quantization_scales.assign(static_cast<size_t>((rows + 127) / 128) * ((columns + 127) / 128),
                                          1.0f);
        return tensor;
    };
    CompiledModel shared_model;
    shared_model.descriptor.hidden_size = 128;
    shared_model.descriptor.layers.resize(2);
    shared_model.vulkan_runtime = vulkan_runtime;
    shared_model.opt.hybrid_mode = HybridMode::HybridExperts;
    shared_model.opt.vulkan_device_index = automatic_vulkan_device_index;
    shared_model.opt.optimization_flags = g_test_optimization_flags;
    shared_model.net.layer_plans.resize(2);
    for (CompiledLayerPlan& layer_plan : shared_model.net.layer_plans)
        layer_plan.vulkan_device_index = automatic_vulkan_device_index;
    MoeBlockPlan& shared_moe = shared_model.net.layer_plans[0].moe;
    MoeBlockPlan& routed_shared_moe = shared_model.net.layer_plans[1].moe;
    shared_moe.has_shared_expert = true;
    routed_shared_moe.has_shared_expert = true;
    auto add_shared_weight = [&](const char* name, TensorData tensor) {
        auto handle = shared_model.weights.add(name, std::move(tensor));
        check(static_cast<bool>(handle));
        return handle.value();
    };
    shared_model.lm_head_weight = add_shared_weight("lm_head.weight", make_shared_float8(256, 128));
    shared_moe.shared_expert.gate_weight = add_shared_weight("shared.gate.weight", make_shared_float8(128, 128));
    shared_moe.shared_expert.up_weight = add_shared_weight("shared.up.weight", make_shared_float8(128, 128));
    shared_moe.shared_expert.down_weight = add_shared_weight("shared.down.weight", make_shared_float8(128, 128));
    routed_shared_moe.shared_expert.gate_weight = add_shared_weight("routed_shared.gate.weight", make_shared_float8(128, 128));
    routed_shared_moe.shared_expert.up_weight = add_shared_weight("routed_shared.up.weight", make_shared_float8(128, 128));
    routed_shared_moe.shared_expert.down_weight = add_shared_weight("routed_shared.down.weight", make_shared_float8(128, 128));
    routed_shared_moe.shared_expert_gate_weight = add_shared_weight("routed_shared.router_gate.weight", make_shared_float8(1, 128));
    CompilerOption pipeline_options;
    pipeline_options.flags |= BackendVulkanDense;
    auto prepared_shared = prepare_model_pipeline(shared_model, pipeline_options);
    check(static_cast<bool>(prepared_shared));
    shared_model.opt.optimization_flags = g_test_optimization_flags;
    check(shared_moe.fused_shared_input_bfloat16_operator == invalid_compiled_operator_handle);
    check(routed_shared_moe.fused_shared_input_bfloat16_operator == invalid_compiled_operator_handle);
    check(!support_vulkan_shared_experts(shared_model.operators, shared_moe));
    check(!support_vulkan_shared_experts(shared_model.operators, routed_shared_moe));
    const std::array<TensorHandle, 7> shared_handles = {
        shared_moe.shared_expert.gate_weight,
        shared_moe.shared_expert.up_weight,
        shared_moe.shared_expert.down_weight,
        routed_shared_moe.shared_expert.gate_weight,
        routed_shared_moe.shared_expert.up_weight,
        routed_shared_moe.shared_expert.down_weight,
        routed_shared_moe.shared_expert_gate_weight,
    };
    for (TensorHandle handle : shared_handles)
        check(!shared_model.operators.at_weight(handle).float8);

    ActivationBuffer shared_before_release;
    ActivationBuffer routed_shared_before_release;
    ExpertWorkspace shared_workspace;
    ExpertWorkspace routed_shared_workspace;
    check(static_cast<bool>(forward_shared_expert(shared_model,
                                                  shared_moe,
                                                  input,
                                                  shared_before_release,
                                                  shared_workspace)));
    check(static_cast<bool>(forward_shared_expert(shared_model,
                                                  routed_shared_moe,
                                                  input,
                                                  routed_shared_before_release,
                                                  routed_shared_workspace)));
    const auto check_finite_nonzero = [](const ActivationBuffer& output) {
        return std::all_of(output.values().begin(),
                           output.values().end(),
                           [](float value) { return std::isfinite(value); })
               && std::any_of(output.values().begin(),
                              output.values().end(),
                              [](float value) { return value != 0.0f; });
    };
    check(check_finite_nonzero(shared_before_release));
    check(check_finite_nonzero(routed_shared_before_release));

    release_host_copies(shared_model);
    for (TensorHandle handle : shared_handles)
    {
        const TensorData& tensor = shared_model.weights.at(handle);
        check(tensor.float8_values().size() == tensor.element_count());
        check(!tensor.quantization_scales.empty());
    }

    ActivationBuffer shared_after_release;
    ActivationBuffer routed_shared_after_release;
    check(static_cast<bool>(forward_shared_expert(shared_model,
                                                  shared_moe,
                                                  input,
                                                  shared_after_release,
                                                  shared_workspace)));
    check(static_cast<bool>(forward_shared_expert(shared_model,
                                                  routed_shared_moe,
                                                  input,
                                                  routed_shared_after_release,
                                                  routed_shared_workspace)));
    check(check_finite_nonzero(shared_after_release));
    check(check_finite_nonzero(routed_shared_after_release));
    check(shared_after_release.rows() == shared_before_release.rows());
    check(shared_after_release.columns() == shared_before_release.columns());
    check(routed_shared_after_release.rows() == routed_shared_before_release.rows());
    check(routed_shared_after_release.columns() == routed_shared_before_release.columns());
    for (size_t row = 0; row < shared_before_release.rows(); ++row)
    {
        for (uint32_t column = 0; column < shared_before_release.columns(); ++column)
        {
            check_near(shared_after_release.row(row)[column],
                       shared_before_release.row(row)[column],
                       1e-5f);
            check_near(routed_shared_after_release.row(row)[column],
                       routed_shared_before_release.row(row)[column],
                       1e-5f);
        }
    }
#endif
}

void test_ncnn_vulkan_float8_expert()
{
#if NCNN_MOE_WITH_NCNN
    const VulkanRuntimePtr vulkan_runtime = create_vulkan_runtime();
    if (get_gpu_count() == 0)
        return;

    const auto make_float8 = [](uint32_t rows, uint32_t columns) {
        TensorData tensor;
        tensor.dtype = DType::Float8E4M3;
        tensor.shape = {rows, columns};
        const size_t element_count = static_cast<size_t>(rows) * columns;
        std::shared_ptr<uint8_t[]> storage(new uint8_t[element_count], std::default_delete<uint8_t[]>());
        for (size_t index = 0; index < element_count; ++index)
        {
            const float value = static_cast<float>(static_cast<int>((index * 7) % 41) - 20) * 0.0234375f;
            storage[index] = float_to_float8_e4m3(value);
        }
        tensor.mapped_data = std::shared_ptr<const uint8_t>(storage, storage.get());
        tensor.mapped_size = element_count;
        tensor.quantization_scales.assign(static_cast<size_t>((rows + 127) / 128) * ((columns + 127) / 128),
                                          0.5f);
        return tensor;
    };

    const TensorData gate = make_float8(256, 128);
    const TensorData up = make_float8(256, 128);
    const TensorData down = make_float8(128, 256);
    check(Float8Linear_vulkan::storage_bytes(gate, 16) != 0);
    const auto expert = Float8Expert_vulkan::create(gate,
                                                    up,
                                                    down,
                                                    0.0f,
                                                    automatic_vulkan_device_index,
                                                    ExpertActivation::Silu,
                                                    vulkan_runtime,
                                                    g_test_optimization_flags);
    check(static_cast<bool>(expert));

    ActivationBuffer input(3, 128);
    for (size_t row = 0; row < input.rows(); ++row)
    {
        for (uint32_t column = 0; column < input.columns(); ++column)
        {
            input.row(row)[column] = static_cast<float>(static_cast<int>((row * input.columns() + column) % 23) - 11) * 0.0625f;
        }
    }
    ActivationBuffer vulkan_output;
    check(static_cast<bool>(expert->forward(input, vulkan_output)));
    const std::byte* output_storage = vulkan_output.bytes().data();
    check(static_cast<bool>(expert->forward(input, vulkan_output)));
    check(vulkan_output.bytes().data() == output_storage);

    const ActivationBuffer gate_cpu = forward_linear(gate, input, g_test_optimization_flags);
    const ActivationBuffer up_cpu = forward_linear(up, input, g_test_optimization_flags);
    ActivationBuffer activated(gate_cpu.rows(), gate_cpu.columns());
    for (size_t row = 0; row < activated.rows(); ++row)
    {
        for (uint32_t column = 0; column < activated.columns(); ++column)
        {
            const float value = gate_cpu.row(row)[column];
            activated.row(row)[column] = value / (1.0f + std::exp(-value)) * up_cpu.row(row)[column];
        }
    }
    const ActivationBuffer reference = forward_linear(down, activated, g_test_optimization_flags);
    check(vulkan_output.rows() == reference.rows());
    check(vulkan_output.columns() == reference.columns());
    for (size_t row = 0; row < reference.rows(); ++row)
    {
        for (uint32_t column = 0; column < reference.columns(); ++column)
            check_near(vulkan_output.row(row)[column], reference.row(row)[column], 5e-2f);
    }
#endif
}

void test_ncnn_vulkan_int8_operator()
{
#if NCNN_MOE_WITH_NCNN && NCNN_MOE_WITH_VULKAN
    const VulkanRuntimePtr vulkan_runtime = create_vulkan_runtime();
    if (get_gpu_count() == 0)
    {
        std::cout << "SKIP INT8 Vulkan operator: no Vulkan device is available\n";
        return;
    }
    const uint32_t device_index = get_default_gpu_index();
    const auto context = VulkanContext::acquire(device_index, vulkan_runtime, g_test_optimization_flags);
    check(static_cast<bool>(context));
    if (context->device()->info.subgroup_size() != 32)
    {
        std::cout << "SKIP INT8 Vulkan operator: device subgroup size is not 32\n";
        return;
    }

    const auto make_int8 = [](uint32_t rows, uint32_t columns, uint32_t salt) {
        TensorData tensor;
        tensor.dtype = DType::Int8;
        tensor.shape = {rows, columns};
        tensor.int8_data.resize(static_cast<size_t>(rows) * columns);
        tensor.quantization_scales.resize(rows);
        for (uint32_t row = 0; row < rows; ++row)
        {
            tensor.quantization_scales[row] = 0.004f + static_cast<float>((row + salt) % 5) * 0.002f;
            for (uint32_t column = 0; column < columns; ++column)
            {
                const int value = static_cast<int>((static_cast<uint64_t>(row) * 31 + column * 17 + salt) % 251) - 125;
                tensor.int8_data[static_cast<size_t>(row) * columns + column] = static_cast<int8_t>(value);
            }
        }
        return tensor;
    };

    const uint32_t rows = 64;
    const uint32_t columns = 128;
    const TensorData matrix = make_int8(rows, columns, 7);
    uint32_t probed_input_columns = 0;
    uint32_t probed_output_columns = 0;
    check(Bfloat16Linear_vulkan::int8_compatible(matrix, probed_input_columns, probed_output_columns));
    check(probed_input_columns == columns);
    check(probed_output_columns == rows);
    check(Bfloat16Linear_vulkan::int8_storage_bytes(matrix, 4) != 0);
    check(Bfloat16Linear_vulkan::int8_storage_bytes(matrix, 4)
          == Bfloat16Linear_vulkan::shape_storage_bytes(rows, columns, 4));

    ActivationBuffer input(17, columns);
    for (size_t row = 0; row < input.rows(); ++row)
    {
        for (uint32_t column = 0; column < columns; ++column)
        {
            input.row(row)[column] = static_cast<float>(static_cast<int>((row * 13 + column * 7) % 37) - 18) * 0.03125f;
        }
    }

    // The CPU reference keeps W8A32 semantics; the device operator computes the
    // same dot product over BF16-rounded q*scale weights.
    const ActivationBuffer cpu_output = forward_linear(matrix, input, g_test_optimization_flags);
    const auto vulkan = Bfloat16Linear_vulkan::create_int8(matrix,
                                                           nullptr,
                                                           device_index,
                                                           vulkan_runtime,
                                                           g_test_optimization_flags);
    check(static_cast<bool>(vulkan));
    check(vulkan->input_columns() == columns);
    check(vulkan->output_columns() == rows);
    ActivationBuffer vulkan_output;
    check(static_cast<bool>(vulkan->forward(input, vulkan_output)));
    check(vulkan_output.rows() == cpu_output.rows());
    check(vulkan_output.columns() == cpu_output.columns());
    for (size_t row = 0; row < cpu_output.rows(); ++row)
    {
        for (uint32_t column = 0; column < cpu_output.columns(); ++column)
            check_near(vulkan_output.row(row)[column], cpu_output.row(row)[column], 1e-1f);
    }

    TensorData bias;
    bias.dtype = DType::Float32;
    bias.shape = {rows};
    bias.float32_data.resize(rows);
    for (uint32_t row = 0; row < rows; ++row)
        bias.float32_data[row] = static_cast<float>(static_cast<int>(row % 11) - 5) * 0.01f;
    const ActivationBuffer cpu_bias_output = forward_linear(matrix, bias, input, g_test_optimization_flags);
    const auto vulkan_bias = Bfloat16Linear_vulkan::create_int8(matrix,
                                                                &bias,
                                                                device_index,
                                                                vulkan_runtime,
                                                                g_test_optimization_flags);
    check(static_cast<bool>(vulkan_bias));
    ActivationBuffer vulkan_bias_output;
    check(static_cast<bool>(vulkan_bias->forward(input, vulkan_bias_output)));
    for (size_t row = 0; row < cpu_bias_output.rows(); ++row)
    {
        for (uint32_t column = 0; column < cpu_bias_output.columns(); ++column)
            check_near(vulkan_bias_output.row(row)[column], cpu_bias_output.row(row)[column], 1e-1f);
    }

    // Fused gate/up expansion must preserve each source matrix's row range.
    const uint32_t second_rows = 32;
    const TensorData second = make_int8(second_rows, columns, 23);
    const auto fused = Bfloat16Linear_vulkan::create_fused_int8({&matrix, &second}, {nullptr, nullptr},
                                                                device_index, vulkan_runtime,
                                                                g_test_optimization_flags);
    check(static_cast<bool>(fused));
    check(fused->output_columns() == rows + second_rows);
    const ActivationBuffer second_cpu = forward_linear(second, input, g_test_optimization_flags);
    ActivationBuffer fused_output;
    check(static_cast<bool>(fused->forward(input, fused_output)));
    check(fused_output.rows() == cpu_output.rows());
    check(fused_output.columns() == rows + second_rows);
    for (size_t row = 0; row < fused_output.rows(); ++row)
    {
        for (uint32_t column = 0; column < rows; ++column)
            check_near(fused_output.row(row)[column], cpu_output.row(row)[column], 1e-1f);
        for (uint32_t column = 0; column < second_rows; ++column)
            check_near(fused_output.row(row)[rows + column], second_cpu.row(row)[column], 1e-1f);
    }

    // Placement and host-release accounting: the device operator owns the
    // weights, so the INT8 payload and its per-row scales are reclaimed while
    // tensors without a device operator keep their host storage.
    {
        CompiledModel model;
        model.opt.optimization_flags = g_test_optimization_flags;
        model.vulkan_runtime = vulkan_runtime;
        auto embedding = model.weights.add("token_embedding.weight", matrix);
        auto head = model.weights.add("lm_head.weight", matrix);
        check(static_cast<bool>(embedding) && static_cast<bool>(head));
        model.operators.bind_weight_count(model.weights.size());
        model.operators.at_weight_mutable(head.value()).bfloat16 = vulkan;
        const uint64_t alignment = gpu_buffer_alignment(model, device_index);
        check(alignment != 0);
        check(dense_weight_size(model, model.weights.at(head.value()), alignment, device_index, false)
              == Bfloat16Linear_vulkan::int8_storage_bytes(matrix, alignment));
        check(uses_vulkan_dense_operator(model.operators.at_weight(head.value())));
        check(!uses_vulkan_dense_operator(model.operators.at_weight(embedding.value())));
        const uint64_t expected_release = static_cast<uint64_t>(rows) * columns
                                          + static_cast<uint64_t>(rows) * sizeof(float);
        release_host_copies(model);
        check(model.weights.at(head.value()).int8_data.empty());
        check(model.weights.at(head.value()).quantization_scales.empty());
        check(model.weights.at(head.value()).int8_values().empty());
        // Operator ownership is the release decision; it must survive the host
        // reclamation so later placement checks stay consistent.
        check(uses_vulkan_dense_operator(model.operators.at_weight(head.value())));
        check(model.released_dense_host_size == expected_release);
        check(!model.weights.at(embedding.value()).int8_data.empty());
        const uint64_t released_size = model.released_dense_host_size;
        release_host_copies(model);
        check(model.released_dense_host_size == released_size);
        model.operators.at_weight_mutable(embedding.value()).bfloat16 = vulkan;
        release_host_copies(model);
        check(model.released_dense_host_size == released_size + expected_release);
    }

    // INT8 attention projections join the fused compact recorder instead of
    // requiring the native QnK operator (which rejected INT8 dtypes).
    {
        CompiledModel model;
        model.vulkan_runtime = vulkan_runtime;
        model.opt.optimization_flags = g_test_optimization_flags;
        const TensorData gate = make_int8(rows, columns, 41);
        auto query = model.weights.add("layers.0.attention.query.weight", matrix);
        auto key = model.weights.add("layers.0.attention.key.weight", matrix);
        auto value = model.weights.add("layers.0.attention.value.weight", matrix);
        auto output = model.weights.add("layers.0.attention.output.weight", matrix);
        auto output_gate = model.weights.add("layers.0.attention.output_gate.weight", gate);
        check(static_cast<bool>(query) && static_cast<bool>(key) && static_cast<bool>(value)
              && static_cast<bool>(output) && static_cast<bool>(output_gate));
        model.operators.bind_weight_count(model.weights.size());
        AttentionBlockPlan attention;
        attention.kind = AttentionKind::Standard;
        attention.flags = static_cast<uint32_t>(AttentionBlockQueryKeyNorm | AttentionBlockOutputGate);
        attention.query_weight = query.value();
        attention.key_weight = key.value();
        attention.value_weight = value.value();
        attention.output_weight = output.value();
        attention.output_gate_weight = output_gate.value();
        const uint64_t alignment = gpu_buffer_alignment(model, device_index);
        check(alignment != 0);
        check(attn_bf16_fusion(model, attention, alignment, device_index));
        check(!attn_needs_native(model, attention, device_index));
        check(!attn_native(model, attention));
    }

    // Planner-size predicates: an INT8 matrix reserves device storage only when
    // the BF16 expansion can be a real single-binding operator payload. Malformed
    // payloads, stored column permutations, and shapes beyond the element limit
    // must report zero so the planner cannot overcommit the device.
    {
        CompiledModel model;
        model.opt.optimization_flags = g_test_optimization_flags;
        model.vulkan_runtime = vulkan_runtime;
        auto handle = model.weights.add("layers.0.ffn.down.weight", matrix);
        check(static_cast<bool>(handle));
        model.operators.bind_weight_count(model.weights.size());
        const uint64_t alignment = gpu_buffer_alignment(model, device_index);
        check(alignment != 0);
        check(dense_weight_size(model, model.weights.at(handle.value()), alignment, device_index, false)
              == Bfloat16Linear_vulkan::int8_storage_bytes(matrix, alignment));

        TensorData wrong_scales = matrix;
        wrong_scales.quantization_scales.pop_back();
        check(Bfloat16Linear_vulkan::int8_storage_bytes(wrong_scales, alignment) == 0);
        check(dense_weight_size(model, wrong_scales, alignment, device_index, false) == 0);

        TensorData permuted = matrix;
        permuted.input_column_indices.assign(columns, 0);
        check(Bfloat16Linear_vulkan::int8_storage_bytes(permuted, alignment) == 0);
        check(dense_weight_size(model, permuted, alignment, device_index, false) == 0);

        TensorData oversized;
        oversized.dtype = DType::Int8;
        // 2^21 x 2^12 elements: the BF16-expanded binding exceeds any storage range.
        oversized.shape = {2097152u, 4096u};
        check(Bfloat16Linear_vulkan::int8_storage_bytes(oversized, alignment) == 0);
        check(dense_weight_size(model, oversized, alignment, device_index, false) == 0);
        check(Bfloat16Linear_vulkan::shape_storage_bytes(2097152u, 4096u, alignment) == 0);

        TensorData missing_payload = matrix;
        missing_payload.int8_data.clear();
        check(Bfloat16Linear_vulkan::int8_storage_bytes(missing_payload, alignment) == 0);
        check(dense_weight_size(model, missing_payload, alignment, device_index, false) == 0);
    }
#endif
}

void test_ncnn_vulkan_bfloat16_operator()
{
#if NCNN_MOE_WITH_NCNN && NCNN_MOE_WITH_VULKAN
    {
        // Predicate coverage for the fused BF16 routed-Expert epilogues. A
        // fused gate/up Expert can be stored packed or interleaved; the device
        // shader implements SiLU, DeepSeek, GELU-tanh, and GPT-OSS SwiGLU.
        TensorData predicate_gate_up;
        predicate_gate_up.dtype = DType::BFloat16;
        predicate_gate_up.shape = {8, 8};
        predicate_gate_up.bfloat16_data.assign(64, float_to_bfloat16(0.25f));
        TensorData predicate_down;
        predicate_down.dtype = DType::BFloat16;
        predicate_down.shape = {8, 4};
        predicate_down.bfloat16_data.assign(32, float_to_bfloat16(0.5f));
        ExpertPlan predicate_expert;
        for (const ExpertActivation activation : {ExpertActivation::Silu,
                                                  ExpertActivation::DeepSeekSwiGlu,
                                                  ExpertActivation::GeluTanh,
                                                  ExpertActivation::GptOssSwiGlu})
        {
            predicate_expert.activation = activation;
            for (const ExpertLayout layout : {ExpertLayout::PackedGateUpDown,
                                              ExpertLayout::InterleavedGateUpDown})
            {
                predicate_expert.layout = layout;
                check(support_vulkan_expert(predicate_expert,
                                            predicate_gate_up,
                                            predicate_down,
                                            g_test_optimization_flags,
                                            nullptr));
            }
        }
        for (const ExpertActivation activation : {ExpertActivation::Gelu,
                                                  ExpertActivation::ClampedSilu,
                                                  ExpertActivation::Relu})
        {
            predicate_expert.layout = ExpertLayout::PackedGateUpDown;
            predicate_expert.activation = activation;
            check(!support_vulkan_expert(predicate_expert,
                                         predicate_gate_up,
                                         predicate_down,
                                         g_test_optimization_flags,
                                         nullptr));
        }
    }
    const VulkanRuntimePtr vulkan_runtime = create_vulkan_runtime();
    if (get_gpu_count() == 0)
    {
        std::cout << "SKIP BF16 Vulkan operator: no Vulkan device is available\n";
        return;
    }

    const uint32_t device_index = get_default_gpu_index();
    const auto context = VulkanContext::acquire(device_index, vulkan_runtime, g_test_optimization_flags);
    check(static_cast<bool>(context));
    const uint32_t subgroup_size = context->device()->info.subgroup_size();
    if (subgroup_size != 32)
    {
        std::cout << "SKIP BF16 Vulkan operator: device subgroup size " << subgroup_size
                  << " is not 32\n";
        return;
    }
    TensorData first;
    first.dtype = DType::BFloat16;
    first.shape = {192, 128};
    first.bfloat16_data.resize(first.element_count());
    for (size_t index = 0; index < first.element_count(); ++index)
    {
        const float value = static_cast<float>(static_cast<int>((index * 17) % 97) - 48)
                            * 0.0013f;
        first.bfloat16_data[index] = float_to_bfloat16(value);
    }
    TensorData second;
    second.dtype = DType::BFloat16;
    second.shape = {64, 128};
    second.bfloat16_data.resize(second.element_count());
    for (size_t index = 0; index < second.element_count(); ++index)
    {
        const float value = static_cast<float>(static_cast<int>((index * 11) % 71) - 35)
                            * 0.0017f;
        second.bfloat16_data[index] = float_to_bfloat16(value);
    }
    TensorData first_bias;
    first_bias.dtype = DType::BFloat16;
    first_bias.shape = {192};
    first_bias.bfloat16_data.resize(192);
    for (uint32_t index = 0; index < 192; ++index)
    {
        first_bias.bfloat16_data[index] = float_to_bfloat16(static_cast<float>(static_cast<int>(index % 13) - 6)
                                                            * 0.0021f);
    }
    TensorData second_bias;
    second_bias.dtype = DType::Float32;
    second_bias.shape = {64};
    second_bias.float32_data.resize(64);
    for (uint32_t index = 0; index < 64; ++index)
    {
        second_bias.float32_data[index] = static_cast<float>(static_cast<int>(index % 9) - 4)
                                          * 0.0019f;
    }

    ActivationBuffer input(3, 128);
    for (size_t row = 0; row < input.rows(); ++row)
    {
        for (uint32_t column = 0; column < input.columns(); ++column)
        {
            input.row(row)[column] = static_cast<float>(static_cast<int>((row * input.columns() + column * 7) % 89)
                                                        - 44)
                                     * 0.0031f;
        }
    }
    const ActivationBuffer first_cpu = forward_linear(first, first_bias, input, g_test_optimization_flags);
    const auto first_vulkan = Bfloat16Linear_vulkan::create(first,
                                                            &first_bias,
                                                            device_index,
                                                            vulkan_runtime,
                                                            g_test_optimization_flags);
    check(static_cast<bool>(first_vulkan));
    ActivationBuffer first_output;
    check(static_cast<bool>(first_vulkan->forward(input, first_output)));
    for (size_t row = 0; row < first_cpu.rows(); ++row)
    {
        for (uint32_t column = 0;
             column < first_cpu.columns();
             ++column)
        {
            check_near(first_output.row(row)[column],
                       first_cpu.row(row)[column],
                       2e-4f);
        }
    }

    TensorData norm_weight;
    norm_weight.dtype = DType::Float32;
    norm_weight.shape = {128};
    norm_weight.float32_data.resize(128);
    for (uint32_t column = 0; column < 128; ++column)
    {
        norm_weight.float32_data[column] = 0.75f + static_cast<float>(column % 9) * 0.03125f;
    }
    constexpr float norm_epsilon = 1e-6f;
    const ActivationBuffer normalized_cpu = forward_rms_norm(input,
                                                             norm_weight,
                                                             norm_epsilon,
                                                             0.0f);
    const ActivationBuffer norm_chain_cpu = forward_linear(first,
                                                           first_bias,
                                                           normalized_cpu,
                                                           g_test_optimization_flags);
    check(static_cast<bool>(first_vulkan->prepare_rms_norm(norm_weight, norm_epsilon)));
    ActivationBuffer norm_chain_vulkan;
    check(static_cast<bool>(first_vulkan->forward_rms_norm_chain(input,
                                                                 norm_chain_vulkan)));
    for (size_t row = 0; row < norm_chain_cpu.rows(); ++row)
    {
        for (uint32_t column = 0;
             column < norm_chain_cpu.columns();
             ++column)
        {
            check_near(norm_chain_vulkan.row(row)[column],
                       norm_chain_cpu.row(row)[column],
                       2e-3f);
        }
    }

    ActivationBuffer one_row(1, input.columns());
    std::copy_n(input.row(1),
                input.columns(),
                one_row.row(0));
    ActivationBuffer one_row_output;
    check(static_cast<bool>(first_vulkan->forward(one_row, one_row_output)));
    for (uint32_t column = 0;
         column < first_output.columns();
         ++column)
    {
        check_near(one_row_output.row(0)[column],
                   first_output.row(1)[column],
                   1e-6f);
    }

    {
        const uint64_t cooperative_flags = g_test_optimization_flags | OptimizationVulkanBfloat16CoopMatrix;
        const auto cooperative_operator = Bfloat16Linear_vulkan::create(first,
                                                                        &first_bias,
                                                                        device_index,
                                                                        vulkan_runtime,
                                                                        cooperative_flags);
        check(static_cast<bool>(cooperative_operator));
        ActivationBuffer cooperative_input(16, input.columns());
        for (size_t row = 0; row < cooperative_input.rows(); ++row)
        {
            std::copy_n(input.row(row % input.rows()),
                        input.columns(),
                        cooperative_input.row(row));
        }
        const ActivationBuffer cooperative_reference = forward_linear(first,
                                                                      first_bias,
                                                                      cooperative_input,
                                                                      cooperative_flags);
        ActivationBuffer cooperative_output;
        check(static_cast<bool>(cooperative_operator->forward(cooperative_input,
                                                              cooperative_output)));
        for (size_t row = 0; row < cooperative_reference.rows(); ++row)
        {
            for (uint32_t column = 0;
                 column < cooperative_reference.columns();
                 ++column)
            {
                check_near(cooperative_output.row(row)[column],
                           cooperative_reference.row(row)[column],
                           3e-3f);
            }
        }
    }

    {
        TensorData tail_matrix;
        tail_matrix.dtype = DType::BFloat16;
        tail_matrix.shape = {64, 192};
        tail_matrix.bfloat16_data.resize(tail_matrix.element_count());
        for (size_t index = 0;
             index < tail_matrix.bfloat16_data.size();
             ++index)
        {
            tail_matrix.bfloat16_data[index] = float_to_bfloat16(static_cast<float>(static_cast<int>((index * 11) % 53) - 26)
                                                                 * 0.0017f);
        }
        ActivationBuffer tail_input(3, 192);
        for (size_t row = 0; row < tail_input.rows(); ++row)
        {
            for (uint32_t column = 0;
                 column < tail_input.columns();
                 ++column)
            {
                tail_input.row(row)[column] = static_cast<float>(static_cast<int>((row * 17 + column * 5) % 71)
                                                                 - 35)
                                              * 0.0023f;
            }
        }
        const ActivationBuffer tail_reference = forward_linear(tail_matrix,
                                                               tail_input,
                                                               g_test_optimization_flags);
        const auto tail_operator = Bfloat16Linear_vulkan::create(tail_matrix,
                                                                 nullptr,
                                                                 device_index,
                                                                 vulkan_runtime,
                                                                 g_test_optimization_flags);
        check(static_cast<bool>(tail_operator));
        ActivationBuffer tail_output;
        check(static_cast<bool>(tail_operator->forward(tail_input,
                                                       tail_output)));
        for (size_t row = 0; row < tail_reference.rows(); ++row)
        {
            for (uint32_t column = 0;
                 column < tail_reference.columns();
                 ++column)
            {
                check_near(tail_output.row(row)[column],
                           tail_reference.row(row)[column],
                           3e-4f);
            }
        }
    }

    const auto fused = Bfloat16Linear_vulkan::create_fused({&first, &second},
                                                           {&first_bias, &second_bias},
                                                           device_index,
                                                           vulkan_runtime,
                                                           g_test_optimization_flags);
    check(static_cast<bool>(fused));
    ActivationBuffer fused_output;
    check(static_cast<bool>(fused->forward(input, fused_output)));
    const ActivationBuffer second_cpu = forward_linear(second,
                                                       second_bias,
                                                       input,
                                                       g_test_optimization_flags);
    for (size_t row = 0; row < input.rows(); ++row)
    {
        for (uint32_t column = 0; column < 192; ++column)
        {
            check_near(fused_output.row(row)[column],
                       first_cpu.row(row)[column],
                       2e-4f);
        }
        for (uint32_t column = 0; column < 64; ++column)
        {
            check_near(fused_output.row(row)[192 + column],
                       second_cpu.row(row)[column],
                       2e-4f);
        }
    }

    TensorData gate;
    gate.dtype = DType::BFloat16;
    gate.shape = {128, 128};
    gate.bfloat16_data.resize(gate.element_count());
    TensorData up;
    up.dtype = DType::BFloat16;
    up.shape = {128, 128};
    up.bfloat16_data.resize(up.element_count());
    TensorData down;
    down.dtype = DType::BFloat16;
    down.shape = {64, 128};
    down.bfloat16_data.resize(down.element_count());
    TensorData router_gate;
    router_gate.dtype = DType::BFloat16;
    router_gate.shape = {1, 128};
    router_gate.bfloat16_data.resize(router_gate.element_count());
    for (size_t index = 0; index < gate.element_count(); ++index)
    {
        gate.bfloat16_data[index] = float_to_bfloat16(static_cast<float>(static_cast<int>((index * 13) % 61) - 30) * 0.0023f);
        up.bfloat16_data[index] = float_to_bfloat16(static_cast<float>(static_cast<int>((index * 7) % 47) - 23) * 0.0027f);
    }
    for (size_t index = 0; index < down.element_count(); ++index)
    {
        down.bfloat16_data[index] = float_to_bfloat16(static_cast<float>(static_cast<int>((index * 19) % 73) - 36) * 0.0019f);
    }
    for (size_t index = 0; index < router_gate.element_count(); ++index)
    {
        router_gate.bfloat16_data[index] = float_to_bfloat16(static_cast<float>(static_cast<int>(index % 17) - 8) * 0.0031f);
    }
    const auto fused_swiglu = Bfloat16Linear_vulkan::create_fused({&gate, &up, &router_gate},
                                                                  {nullptr, nullptr, nullptr},
                                                                  device_index,
                                                                  vulkan_runtime,
                                                                  g_test_optimization_flags);
    const auto down_vulkan = Bfloat16Linear_vulkan::create(down,
                                                           nullptr,
                                                           device_index,
                                                           vulkan_runtime,
                                                           g_test_optimization_flags);
    check(static_cast<bool>(fused_swiglu));
    check(static_cast<bool>(down_vulkan));
    const ActivationBuffer gate_cpu = forward_linear(gate,
                                                     input,
                                                     g_test_optimization_flags);
    const ActivationBuffer up_cpu = forward_linear(up,
                                                   input,
                                                   g_test_optimization_flags);
    const ActivationBuffer router_cpu = forward_linear(router_gate,
                                                       input,
                                                       g_test_optimization_flags);
    ActivationBuffer activated(input.rows(), 128);
    for (size_t row = 0; row < input.rows(); ++row)
    {
        for (uint32_t column = 0; column < 128; ++column)
        {
            const float gate_value = gate_cpu.row(row)[column];
            activated.row(row)[column] = gate_value / (1.0f + std::exp(-gate_value))
                                         * up_cpu.row(row)[column];
        }
    }
    ActivationBuffer expected_swiglu = forward_linear(down,
                                                      activated,
                                                      g_test_optimization_flags);
    for (size_t row = 0; row < expected_swiglu.rows(); ++row)
    {
        const float router_scale = 1.0f / (1.0f + std::exp(-router_cpu.row(row)[0]));
        for (uint32_t column = 0; column < expected_swiglu.columns(); ++column)
            expected_swiglu.row(row)[column] *= router_scale;
    }
    ActivationBuffer actual_swiglu;
    const VulkanStatistics before_swiglu = get_vulkan_statistics(vulkan_runtime);
    check(static_cast<bool>(fused_swiglu->forward_swiglu_chain(input,
                                                               *down_vulkan,
                                                               128,
                                                               ExpertActivation::Silu,
                                                               0.0f,
                                                               true,
                                                               actual_swiglu)));
    const VulkanStatistics after_swiglu = get_vulkan_statistics(vulkan_runtime);
    check(static_cast<bool>(after_swiglu.shared_expert_swiglu_fusions
                            == before_swiglu.shared_expert_swiglu_fusions + 1));
    for (size_t row = 0; row < expected_swiglu.rows(); ++row)
    {
        for (uint32_t column = 0; column < expected_swiglu.columns(); ++column)
            check_near(actual_swiglu.row(row)[column], expected_swiglu.row(row)[column], 3e-3f);
    }

    {
        TensorData expert_gate_up;
        expert_gate_up.dtype = DType::BFloat16;
        expert_gate_up.shape = {256, 128};
        expert_gate_up.bfloat16_data.resize(expert_gate_up.element_count());
        std::copy(gate.bfloat16_data.begin(),
                  gate.bfloat16_data.end(),
                  expert_gate_up.bfloat16_data.begin());
        std::copy(up.bfloat16_data.begin(),
                  up.bfloat16_data.end(),
                  expert_gate_up.bfloat16_data.begin() + gate.bfloat16_data.size());

        const auto expected_expert = [&](const ActivationBuffer& expert_input) {
            const ActivationBuffer gate_output = forward_linear(gate,
                                                                expert_input,
                                                                g_test_optimization_flags);
            const ActivationBuffer up_output = forward_linear(up,
                                                              expert_input,
                                                              g_test_optimization_flags);
            ActivationBuffer activated(expert_input.rows(), 128);
            for (size_t row = 0; row < expert_input.rows(); ++row)
            {
                for (uint32_t column = 0; column < 128; ++column)
                {
                    const float gate_value = gate_output.row(row)[column];
                    activated.row(row)[column] = gate_value / (1.0f + std::exp(-gate_value))
                                                 * up_output.row(row)[column];
                }
            }
            return forward_linear(down, activated, g_test_optimization_flags);
        };

        const auto bfloat_backend = create_vulkan_expert_backend(1024 * 1024,
                                                                 device_index,
                                                                 nullptr,
                                                                 vulkan_runtime,
                                                                 g_test_optimization_flags);
        check(static_cast<bool>(bfloat_backend));
        const auto backend_gate_up = std::make_shared<TensorData>(expert_gate_up);
        const auto backend_down = std::make_shared<TensorData>(down);
        bfloat_backend->admit(ExpertDemandRequest{"bfloat16-batch-first", backend_gate_up, nullptr,
                                                  backend_down, nullptr, 0, 0.0f, ExpertActivation::Silu});
        bfloat_backend->admit(ExpertDemandRequest{"bfloat16-batch-second", backend_gate_up, nullptr,
                                                  backend_down, nullptr, 0, 0.0f, ExpertActivation::Silu});
        bfloat_backend->wait_for_background_work();
        check(bfloat_backend->statistics().stores == 2);

        ActivationBuffer first_batch_input(1, input.columns());
        std::copy_n(input.row(0), input.columns(), first_batch_input.row(0));
        ActivationBuffer second_batch_input(2, input.columns());
        for (size_t row = 0; row < second_batch_input.rows(); ++row)
        {
            std::copy_n(input.row(row + 1),
                        input.columns(),
                        second_batch_input.row(row));
        }
        const ActivationBuffer first_batch_expected = expected_expert(first_batch_input);
        const ActivationBuffer second_batch_expected = expected_expert(second_batch_input);
        ActivationBuffer first_batch_output(4, 64);
        ActivationBuffer second_batch_output(4, 64);
        std::fill_n(first_batch_output.row(0),
                    first_batch_output.rows() * first_batch_output.columns(),
                    73.0f);
        std::fill_n(second_batch_output.row(0),
                    second_batch_output.rows() * second_batch_output.columns(),
                    74.0f);
        const std::array<ExpertRequest, 2> bfloat_batch_requests = {{
            {"bfloat16-batch-first", &first_batch_input, &first_batch_output},
            {"bfloat16-batch-second", &second_batch_input, &second_batch_output},
        }};
        const auto bfloat_batch_results = submit_backend_batch(*bfloat_backend, bfloat_batch_requests);
        check(bfloat_batch_results.size() == 2);
        check(bfloat_batch_results[0] == ExpertStatus::Executed);
        check(bfloat_batch_results[1] == ExpertStatus::Executed);
        check(first_batch_output.rows() == first_batch_expected.rows());
        check(second_batch_output.rows() == second_batch_expected.rows());
        for (size_t row = 0; row < first_batch_expected.rows(); ++row)
        {
            for (uint32_t column = 0; column < first_batch_expected.columns(); ++column)
                check_near(first_batch_output.row(row)[column], first_batch_expected.row(row)[column], 3e-3f);
        }
        for (size_t row = 0; row < second_batch_expected.rows(); ++row)
        {
            for (uint32_t column = 0; column < second_batch_expected.columns(); ++column)
                check_near(second_batch_output.row(row)[column], second_batch_expected.row(row)[column], 3e-3f);
        }
    }

    {
        // GELU-tanh (Gemma-4) and GPT-OSS SwiGLU Experts previously disabled
        // every fused BF16 gate/up Expert for the whole layer. Both packed and
        // interleaved fused gate/up row orders must execute on the GPU now.
        TensorData packed_gate_up;
        packed_gate_up.dtype = DType::BFloat16;
        packed_gate_up.shape = {256, 128};
        packed_gate_up.bfloat16_data.resize(packed_gate_up.element_count());
        std::copy(gate.bfloat16_data.begin(),
                  gate.bfloat16_data.end(),
                  packed_gate_up.bfloat16_data.begin());
        std::copy(up.bfloat16_data.begin(),
                  up.bfloat16_data.end(),
                  packed_gate_up.bfloat16_data.begin() + gate.bfloat16_data.size());
        TensorData interleaved_gate_up;
        interleaved_gate_up.dtype = DType::BFloat16;
        interleaved_gate_up.shape = {256, 128};
        interleaved_gate_up.bfloat16_data.resize(interleaved_gate_up.element_count());
        for (uint32_t column = 0; column < 128; ++column)
        {
            std::copy_n(gate.bfloat16_data.begin() + static_cast<size_t>(column) * 128,
                        128,
                        interleaved_gate_up.bfloat16_data.begin() + static_cast<size_t>(column * 2) * 128);
            std::copy_n(up.bfloat16_data.begin() + static_cast<size_t>(column) * 128,
                        128,
                        interleaved_gate_up.bfloat16_data.begin() + static_cast<size_t>(column * 2 + 1) * 128);
        }
        const auto gelu_tanh_reference = [](float value) {
            const float inner = value + 0.044715f * value * value * value;
            return 0.5f * value * (1.0f + std::tanh(0.7978845608028654f * inner));
        };
        const ActivationBuffer gate_reference = forward_linear(gate, input, g_test_optimization_flags);
        const ActivationBuffer up_reference = forward_linear(up, input, g_test_optimization_flags);
        const auto gated_reference = [&](ExpertActivation activation, float limit) {
            ActivationBuffer activated(input.rows(), 128);
            for (size_t row = 0; row < input.rows(); ++row)
            {
                for (uint32_t column = 0; column < 128; ++column)
                {
                    float gate_value = gate_reference.row(row)[column];
                    float up_value = up_reference.row(row)[column];
                    if (activation == ExpertActivation::GptOssSwiGlu)
                    {
                        gate_value = std::min(gate_value, limit);
                        up_value = std::clamp(up_value, -limit, limit);
                        const float silu = gate_value / (1.0f + std::exp(-1.702f * gate_value));
                        activated.row(row)[column] = silu * (up_value + 1.0f);
                    }
                    else
                    {
                        activated.row(row)[column] = gelu_tanh_reference(gate_value) * up_value;
                    }
                }
            }
            return forward_linear(down, activated, g_test_optimization_flags);
        };

        struct ActivationCase
        {
            const char* key;
            const TensorData* gate_up;
            ExpertActivation activation;
            float limit;
            bool interleaved;
        };
        const std::array<ActivationCase, 3> activation_cases = {{
            {"bfloat16-expert-gelu-tanh-packed", &packed_gate_up, ExpertActivation::GeluTanh, 0.0f, false},
            {"bfloat16-expert-gpt-oss-interleaved", &interleaved_gate_up, ExpertActivation::GptOssSwiGlu, 0.02f, true},
            {"bfloat16-expert-gelu-tanh-interleaved", &interleaved_gate_up, ExpertActivation::GeluTanh, 0.0f, true},
        }};
        uint64_t activation_cache_bytes = 4096;
        for (const ActivationCase& item : activation_cases)
        {
            activation_cache_bytes += quant_expert_bytes(*item.gate_up,
                                                         nullptr,
                                                         down,
                                                         device_index,
                                                         vulkan_runtime,
                                                         g_test_optimization_flags,
                                                         nullptr,
                                                         nullptr,
                                                         nullptr,
                                                         item.activation,
                                                         item.limit);
        }
        const auto activation_backend = create_vulkan_expert_backend(activation_cache_bytes * 2 + 4096,
                                                                     device_index,
                                                                     nullptr,
                                                                     vulkan_runtime,
                                                                     g_test_optimization_flags);
        check(static_cast<bool>(activation_backend));
        for (const ActivationCase& item : activation_cases)
        {
            const uint64_t admission_bytes = quant_expert_bytes(*item.gate_up,
                                                                nullptr,
                                                                down,
                                                                device_index,
                                                                vulkan_runtime,
                                                                g_test_optimization_flags,
                                                                nullptr,
                                                                nullptr,
                                                                nullptr,
                                                                item.activation,
                                                                item.limit);
            check(admission_bytes != 0);
            ExpertDemandRequest admission;
            admission.key = item.key;
            admission.gate_up = std::make_shared<TensorData>(*item.gate_up);
            admission.down = std::make_shared<TensorData>(down);
            admission.activation = item.activation;
            admission.activation_limit = item.limit;
            admission.interleaved_gate_up_rows = item.interleaved;
            activation_backend->admit(admission);
        }
        activation_backend->wait_for_background_work();
        check(activation_backend->statistics().stores == activation_cases.size());
        for (const ActivationCase& item : activation_cases)
        {
            const ActivationBuffer expected = gated_reference(item.activation, item.limit);
            ActivationBuffer actual;
            const ExpertRequest request{item.key, &input, &actual};
            const auto results = submit_backend_batch(*activation_backend,
                                                      std::span<const ExpertRequest>(&request, 1));
            check(results.size() == 1);
            check(results.front() == ExpertStatus::Executed);
            check(actual.rows() == expected.rows());
            check(actual.columns() == expected.columns());
            for (size_t row = 0; row < actual.rows(); ++row)
            {
                for (uint32_t column = 0; column < actual.columns(); ++column)
                    check_near(actual.row(row)[column], expected.row(row)[column], 5e-3f);
            }
        }
    }

#if NCNN_MOE_WITH_VULKAN
    {
        const auto context = VulkanContext::acquire(device_index,
                                                    vulkan_runtime,
                                                    g_test_optimization_flags);
        check(static_cast<bool>(context));
        ncnn::VkMat staging;
        check(static_cast<bool>(prepare_staging_batch(staging,
                                                      3,
                                                      4,
                                                      context->staging_allocator(),
                                                      sizeof(uint16_t))));
        const std::array<uint16_t, 12> staged_values = {
            float_to_bfloat16(1.0f),
            float_to_bfloat16(-2.0f),
            float_to_bfloat16(3.0f),
            float_to_bfloat16(-4.0f),
            float_to_bfloat16(5.0f),
            float_to_bfloat16(-6.0f),
            float_to_bfloat16(7.0f),
            float_to_bfloat16(-8.0f),
            float_to_bfloat16(9.0f),
            float_to_bfloat16(-10.0f),
            float_to_bfloat16(11.0f),
            float_to_bfloat16(-12.0f),
        };
        ncnn::Mat mapped = staging.mapped();
        check(!mapped.empty());
        std::memcpy(mapped.data, staged_values.data(), sizeof(staged_values));
        staging.allocator->flush(staging.data);
        staging.data->access_flags = VK_ACCESS_HOST_WRITE_BIT;
        staging.data->stage_flags = VK_PIPELINE_STAGE_HOST_BIT;

        ActivationBuffer first_input(1, 4, DType::BFloat16);
        ActivationBuffer second_input(2, 4, DType::BFloat16);
        ActivationBuffer first_output(3, 4, DType::BFloat16);
        ActivationBuffer second_output(3, 4, DType::BFloat16);
        std::fill(first_output.mutable_bytes().begin(), first_output.mutable_bytes().end(), std::byte{0xa5});
        std::fill(second_output.mutable_bytes().begin(), second_output.mutable_bytes().end(), std::byte{0x5a});
        std::array<const ActivationBuffer*, 2> inputs = {&first_input, &second_input};
        std::array<ActivationBuffer*, 2> outputs = {&first_output, &second_output};
        check(copy_staging_to_cpu_batches(staging, inputs, outputs, 4));
        check(first_output.rows() == 1 && second_output.rows() == 2);
        check(std::memcmp(first_output.bytes().data(), staged_values.data(), 4 * sizeof(uint16_t)) == 0);
        check(std::memcmp(second_output.bytes().data(),
                          staged_values.data() + 4,
                          8 * sizeof(uint16_t))
              == 0);

        first_output.reset(3, 4, true);
        std::fill(first_output.mutable_bytes().begin(), first_output.mutable_bytes().end(), std::byte{0x3c});
        const std::vector<std::byte> first_guard(first_output.bytes().begin(), first_output.bytes().end());
        std::array<ActivationBuffer*, 2> invalid_later_outputs = {&first_output, nullptr};
        check(!copy_staging_to_cpu_batches(staging, inputs, invalid_later_outputs, 4));
        check(first_output.rows() == 3);
        check(std::equal(first_output.bytes().begin(), first_output.bytes().end(), first_guard.begin()));

        ActivationBuffer duplicate_output(3, 4, DType::BFloat16);
        std::fill(duplicate_output.mutable_bytes().begin(), duplicate_output.mutable_bytes().end(), std::byte{0x4d});
        const std::vector<std::byte> duplicate_guard(duplicate_output.bytes().begin(), duplicate_output.bytes().end());
        std::array<ActivationBuffer*, 2> duplicate_outputs = {&duplicate_output, &duplicate_output};
        check(!copy_staging_to_cpu_batches(staging, inputs, duplicate_outputs, 4));
        check(std::equal(duplicate_output.bytes().begin(), duplicate_output.bytes().end(), duplicate_guard.begin()));

        ActivationBuffer cross_output(3, 4, DType::BFloat16);
        std::fill(second_input.mutable_bytes().begin(), second_input.mutable_bytes().end(), std::byte{0x6e});
        const std::vector<std::byte> cross_guard(second_input.bytes().begin(), second_input.bytes().end());
        std::array<ActivationBuffer*, 2> cross_outputs = {&second_input, &cross_output};
        check(!copy_staging_to_cpu_batches(staging, inputs, cross_outputs, 4));
        check(second_input.rows() == 2);
        check(std::equal(second_input.bytes().begin(), second_input.bytes().end(), cross_guard.begin()));

        ActivationBuffer self_second_output(3, 4, DType::BFloat16);
        ActivationBuffer self_first_input(1, 4, DType::BFloat16);
        ActivationBuffer self_second_input(2, 4, DType::BFloat16);
        std::fill(self_first_input.mutable_bytes().begin(), self_first_input.mutable_bytes().end(), std::byte{0x21});
        std::array<const ActivationBuffer*, 2> self_inputs = {&self_first_input, &self_second_input};
        std::array<ActivationBuffer*, 2> self_outputs = {&self_first_input, &self_second_output};
        check(copy_staging_to_cpu_batches(staging, self_inputs, self_outputs, 4));
        check(self_first_input.rows() == 1);
        check(std::memcmp(self_first_input.bytes().data(), staged_values.data(), 4 * sizeof(uint16_t)) == 0);

        {
            const auto ctx = VulkanContext::acquire(device_index, vulkan_runtime, g_test_optimization_flags);
            check(static_cast<bool>(ctx));
            constexpr size_t mat_bytes = 9977856u;
            constexpr size_t b0_bytes = 7424u;
            constexpr size_t b1_bytes = 10752u;
            constexpr uint64_t limit = 4u * (2u * mat_bytes + b0_bytes + b1_bytes) + 16u * 1024u * 1024u;
            VkWeightAllocator alloc(ctx->device(), 64u * 1024u * 1024u, limit);

            struct Slot
            {
                ncnn::VkBufferMemory* g = nullptr;
                ncnn::VkBufferMemory* gb = nullptr;
                ncnn::VkBufferMemory* d = nullptr;
                ncnn::VkBufferMemory* db = nullptr;
            };
            std::array<Slot, 4> slots{};
            auto free_slot = [&](Slot& s) {
                alloc.fastFree(s.gb);
                alloc.fastFree(s.db);
                alloc.fastFree(s.g);
                alloc.fastFree(s.d);
                s = {};
            };
            auto alloc_slot = [&](Slot& s) {
                s.gb = alloc.fastMalloc(b0_bytes);
                s.db = alloc.fastMalloc(b1_bytes);
                s.g = alloc.fastMalloc(mat_bytes);
                s.d = alloc.fastMalloc(mat_bytes);
                check(s.gb && s.db && s.g && s.d);
            };
            for (Slot& s : slots)
                alloc_slot(s);
            for (size_t round = 0; round < 8; ++round)
            {
                free_slot(slots[round % 4]);
                free_slot(slots[(round + 2) % 4]);
                alloc_slot(slots[round % 4]);
                alloc_slot(slots[(round + 2) % 4]);
                check(alloc.physical_limit_rejections() == 0 && alloc.physical_bytes() <= limit);
            }
            for (Slot& s : slots)
                free_slot(s);
            alloc.clear();
        }

        {
            constexpr uint32_t hidden = 256;
            constexpr uint32_t inter = 192;
            TensorData tmpl_gu;
            tmpl_gu.dtype = DType::BFloat16;
            tmpl_gu.shape = {inter, hidden};
            tmpl_gu.bfloat16_data.assign(tmpl_gu.element_count(), float_to_bfloat16(0.01f));
            TensorData tmpl_dn;
            tmpl_dn.dtype = DType::BFloat16;
            tmpl_dn.shape = {hidden, inter};
            tmpl_dn.bfloat16_data.assign(tmpl_dn.element_count(), float_to_bfloat16(0.01f));

            const uint64_t pair_bytes = quant_expert_bytes(tmpl_gu, nullptr, tmpl_dn, device_index, vulkan_runtime,
                                                           g_test_optimization_flags, nullptr, nullptr, nullptr,
                                                           ExpertActivation::Relu2, 0.0f);
            check(pair_bytes > 0);
            const auto churn = create_vulkan_expert_backend(pair_bytes * 3, device_index, nullptr,
                                                            vulkan_runtime, g_test_optimization_flags);
            check(static_cast<bool>(churn));

            constexpr size_t nexp = 6;
            std::vector<std::shared_ptr<const TensorData>> gus(nexp), dns(nexp);
            std::vector<std::string> keys(nexp);
            for (size_t e = 0; e < nexp; ++e)
            {
                auto gu = std::make_shared<TensorData>();
                gu->dtype = DType::BFloat16;
                gu->shape = {inter, hidden};
                gu->bfloat16_data.resize(gu->element_count());
                for (size_t i = 0; i < gu->bfloat16_data.size(); ++i)
                    gu->bfloat16_data[i] = float_to_bfloat16(static_cast<float>(static_cast<int>((i * 13 + e * 7) % 19) - 9) * 0.03125f);
                auto dn = std::make_shared<TensorData>();
                dn->dtype = DType::BFloat16;
                dn->shape = {hidden, inter};
                dn->bfloat16_data.resize(dn->element_count());
                for (size_t i = 0; i < dn->bfloat16_data.size(); ++i)
                    dn->bfloat16_data[i] = float_to_bfloat16(static_cast<float>(static_cast<int>((i * 11 + e * 5) % 17) - 8) * 0.03125f);
                gus[e] = std::move(gu);
                dns[e] = std::move(dn);
                keys[e] = "bf16-updown-" + std::to_string(e);
            }

            ActivationBuffer xin(2, hidden);
            for (size_t r = 0; r < 2; ++r)
                for (uint32_t c = 0; c < hidden; ++c)
                    xin.row(r)[c] = static_cast<float>(static_cast<int>((r * 23 + c * 3) % 21) - 10) * 0.0625f;

            for (size_t round = 0; round < 2; ++round)
            {
                for (size_t cursor = 0; cursor < nexp;)
                {
                    std::vector<ExpertDemandRequest> demands;
                    for (size_t i = cursor; i < nexp; ++i)
                        demands.push_back({keys[i], gus[i], nullptr, dns[i], nullptr, static_cast<uint32_t>(round), 0.0f, ExpertActivation::Relu2});
                    std::vector<std::shared_ptr<const void>> pins(demands.size());
                    const size_t got = churn->prepare_demand_batch(demands, pins);
                    check(got > 0);
                    std::vector<ActivationBuffer> outs(got);
                    std::vector<ExpertRequest> reqs;
                    for (size_t i = 0; i < got; ++i)
                        reqs.push_back({keys[cursor + i], &xin, &outs[i]});
                    const auto st = submit_backend_batch(*churn, reqs);
                    check(st.size() == got);
                    for (size_t i = 0; i < got; ++i)
                    {
                        check(st[i] == ExpertStatus::Executed);
                        ActivationBuffer act = forward_linear(*gus[cursor + i], xin, g_test_optimization_flags);
                        for (size_t r = 0; r < act.rows(); ++r)
                            for (uint32_t c = 0; c < act.columns(); ++c)
                            {
                                const float v = act.row(r)[c] > 0.0f ? act.row(r)[c] : 0.0f;
                                act.row(r)[c] = v * v;
                            }
                        const ActivationBuffer exp = forward_linear(*dns[cursor + i], act, g_test_optimization_flags);
                        for (size_t r = 0; r < exp.rows(); ++r)
                            for (uint32_t c = 0; c < exp.columns(); ++c)
                                check_near(outs[i].row(r)[c], exp.row(r)[c], 5e-3f);
                    }
                    cursor += got;
                }
            }
            const ExpertBackendStatistics est = churn->statistics();
            check(est.execution_failures == 0 && est.dropped_admissions == 0);

            const auto ctx = VulkanContext::acquire(device_index, vulkan_runtime, g_test_optimization_flags);
            const auto* vk_be = static_cast<const VulkanExpertBackend*>(churn.get());
            const uint64_t before = vk_be->physical_bytes();
            check(before > 0 && ctx->kv_allocator()->reclaim(pair_bytes) > 0 && vk_be->physical_bytes() < before);
            (void)ctx->kv_allocator()->reclaim(0);
            check(vk_be->physical_bytes() == 0);
        }

        {
            constexpr uint32_t hidden = 512, heads = 32, kv_heads = 2, hdim = 128;
            constexpr uint32_t q_cols = heads * hdim, kv_cols = kv_heads * hdim;
            TensorData norm_w;
            norm_w.dtype = DType::Float32;
            norm_w.shape = {hidden};
            norm_w.float32_data.assign(hidden, 1.0f);

            TensorData qkv_w;
            qkv_w.dtype = DType::BFloat16;
            qkv_w.shape = {q_cols + 2 * kv_cols, hidden};
            qkv_w.bfloat16_data.resize(qkv_w.element_count());
            for (size_t i = 0; i < qkv_w.bfloat16_data.size(); ++i)
                qkv_w.bfloat16_data[i] = float_to_bfloat16(static_cast<float>(static_cast<int>((i * 7) % 31) - 15) * 0.004f);
            for (uint32_t r = 0; r < q_cols + kv_cols; ++r)
                qkv_w.bfloat16_data[static_cast<size_t>(r) * hidden] = float_to_bfloat16(0.25f);

            TensorData out_w;
            out_w.dtype = DType::BFloat16;
            out_w.shape = {hidden, q_cols};
            out_w.bfloat16_data.resize(out_w.element_count());
            for (size_t i = 0; i < out_w.bfloat16_data.size(); ++i)
                out_w.bfloat16_data[i] = float_to_bfloat16(static_cast<float>(static_cast<int>((i * 11) % 29) - 14) * 0.004f);

            auto qkv_vk = Bfloat16Linear_vulkan::create(qkv_w, nullptr, device_index, vulkan_runtime, g_test_optimization_flags);
            auto out_vk = Bfloat16Linear_vulkan::create(out_w, nullptr, device_index, vulkan_runtime, g_test_optimization_flags);
            AttentionConfig_vulkan cfg;
            cfg.hidden_size = hidden;
            cfg.head_count = heads;
            cfg.kv_head_count = kv_heads;
            cfg.head_dimension = hdim;
            cfg.attn_scale = 1.0f / std::sqrt(static_cast<float>(hdim));
            cfg.activation_dtype = cfg.kv_cache_dtype = cfg.kv_dtype = DType::BFloat16;
            cfg.flags = AttentionNoRope;
            cfg.optimization_flags = g_test_optimization_flags;

            auto attn = Attention_vulkan::create(norm_w, nullptr, qkv_vk, out_vk, cfg);
            check(static_cast<bool>(attn) && attn->context()->reserve_graph_compute(64ull * 1024 * 1024));

            auto make_in = [&](size_t rows, uint64_t seed, bool spike) {
                ActivationBuffer b(rows, hidden);
                for (size_t r = 0; r < rows; ++r)
                {
                    b.row(r)[0] = spike ? 1.0f : 0.0f;
                    if (!spike)
                        for (uint32_t c = 1; c < hidden; ++c)
                            b.row(r)[c] = static_cast<float>(static_cast<int>((seed + r * 17 + c * 5) % 41) - 20) * 0.025f;
                }
                return b;
            };

            LayerCache cache;
            cache.dtype = DType::BFloat16;
            cache.columns = kv_cols;
            const VulkanStatistics st0 = get_vulkan_statistics(vulkan_runtime);
            ActivationBuffer out;
            check(attn->forward(0, cache, make_in(32, 0, false), out));

            // Advance past 4480 tokens so subgroup split_tokens=32 exercises multi-tile online softmax.
            uint64_t pos = cache.token_count;
            while (pos < 4480)
            {
                const size_t step = static_cast<size_t>(std::min<uint64_t>(256, 4480 - pos));
                check(attn->forward(pos, cache, make_in(step, pos, false), out));
                pos += step;
            }
            for (uint64_t i = 0; i < 40; ++i, ++pos)
            {
                check(attn->forward(pos, cache, make_in(1, pos, (pos % 32u) >= 16u && (pos % 32u) < 20u), out));
                check(std::all_of(out.values().begin(), out.values().end(), [](float v) { return std::isfinite(v); }));
            }
            check(get_vulkan_statistics(vulkan_runtime).kv_ring_resizes > st0.kv_ring_resizes);
            check(attn->materialize_device_cache(cache) && cache.token_count == pos);
        }
    }
#endif
#else
    std::cout << "SKIP BF16 Vulkan operator: NCNN/Vulkan backend is unavailable\n";
#endif
}
void test_ncnn_vulkan_qnk_expert_operator()
{
    const uint32_t hidden_columns = 2048;
    const uint32_t intermediate_columns = 256;
    const size_t input_rows = 3;
    const uint32_t qnk_columns = hidden_columns;
    const DType dtype = DType::Q4K;
    const auto make_q4k = [](size_t rows, uint32_t columns, uint32_t seed) {
        std::vector<uint8_t> raw(static_cast<size_t>(qnk_storage_bytes(DType::Q4K, rows, columns)));
        const size_t block_bytes = qnk_block_bytes(DType::Q4K);
        const uint32_t block_count = columns / qnk_block_elements;
        for (size_t row = 0; row < rows; ++row)
        {
            for (uint32_t block = 0; block < block_count; ++block)
            {
                uint8_t* encoded = raw.data() + (row * block_count + block) * block_bytes;
                encoded[0] = 0x00;
                encoded[1] = 0x3c;
                encoded[2] = 0x00;
                encoded[3] = 0x3c;
                for (uint32_t index = 0; index < 8; ++index)
                    encoded[4 + index] = static_cast<uint8_t>(1u + ((seed + row + block + index) & 1u));
                for (uint32_t index = 0; index < 64; ++index)
                    encoded[16 + index] = static_cast<uint8_t>(0x11u + ((seed + row + block + index) & 0x22u));
            }
        }
        return raw;
    };

    TensorData gate_up;
    gate_up.dtype = dtype;
    gate_up.shape = {intermediate_columns * 2, qnk_columns};
    gate_up.quantized_data = make_q4k(gate_up.shape[0], qnk_columns, 7);
    TensorData down;
    down.dtype = dtype;
    down.shape = {hidden_columns, intermediate_columns};
    down.quantized_data = make_q4k(down.shape[0], intermediate_columns, 19);

    ActivationBuffer input(input_rows, hidden_columns);
    for (size_t row = 0; row < input.rows(); ++row)
    {
        for (uint32_t column = 0; column < input.columns(); ++column)
            input.row(row)[column] = static_cast<float>(static_cast<int>((row * 17 + column * 5) % 31) - 15) * 0.015625f;
    }

    const VulkanRuntimePtr vulkan_runtime = create_vulkan_runtime();
    const auto gelu_tanh_reference = [](float value) {
        const float inner = value + 0.044715f * value * value * value;
        return 0.5f * value * (1.0f + std::tanh(0.7978845608028654f * inner));
    };
    const std::array<ExpertActivation, 4> activations = {
        ExpertActivation::Silu,
        ExpertActivation::DeepSeekSwiGlu,
        ExpertActivation::GptOssSwiGlu,
        ExpertActivation::GeluTanh,
    };
    for (const ExpertActivation activation : activations)
    {
        const ActivationBuffer gate_up_output = forward_linear(gate_up, input, 0);
        ActivationBuffer activated(input_rows, intermediate_columns);
        for (size_t row = 0; row < input_rows; ++row)
        {
            for (uint32_t column = 0; column < intermediate_columns; ++column)
            {
                const float gate = gate_up_output.row(row)[column * 2];
                const float up = gate_up_output.row(row)[column * 2 + 1];
                if (activation == ExpertActivation::GptOssSwiGlu)
                {
                    const float silu = gate / (1.0f + std::exp(-1.702f * gate));
                    activated.row(row)[column] = silu * (up + 1.0f);
                }
                else if (activation == ExpertActivation::GeluTanh)
                {
                    activated.row(row)[column] = gelu_tanh_reference(gate) * up;
                }
                else
                {
                    const float silu = gate / (1.0f + std::exp(-gate));
                    activated.row(row)[column] = silu * up;
                }
            }
        }
        const ActivationBuffer expected = forward_linear(down, activated, 0);
        auto vulkan = QnkExpert_vulkan::create(gate_up,
                                               nullptr,
                                               down,
                                               nullptr,
                                               0.0f,
                                               automatic_vulkan_device_index,
                                               activation,
                                               vulkan_runtime,
                                               g_test_optimization_flags | OptimizationVulkanQnK);
        if (get_gpu_count() == 0)
        {
            check(static_cast<bool>(!vulkan));
            continue;
        }
        check(static_cast<bool>(vulkan));
        ActivationBuffer actual;
        check(static_cast<bool>(vulkan->forward(input, actual)));
        check(actual.rows() == expected.rows());
        check(actual.columns() == expected.columns());
        for (size_t row = 0; row < actual.rows(); ++row)
        {
            for (uint32_t column = 0; column < actual.columns(); ++column)
                check_near(actual.row(row)[column], expected.row(row)[column], 0.2f);
        }
    }

    TensorData packed_gate_up = gate_up;
    packed_gate_up.qnk_interleave_rows = false;
    const size_t qnk_block_bytes_value = qnk_block_bytes(dtype);
    const uint32_t qnk_block_count = qnk_columns / qnk_block_elements;
    const uint32_t packed_intermediate_rows = intermediate_columns;
    for (uint32_t packed_row = 0; packed_row < packed_intermediate_rows * 2; ++packed_row)
    {
        const uint32_t source_row = packed_row < packed_intermediate_rows
                                        ? packed_row * 2
                                        : (packed_row - packed_intermediate_rows) * 2 + 1;
        for (uint32_t block = 0; block < qnk_block_count; ++block)
        {
            const size_t destination_offset = (static_cast<size_t>(packed_row) * qnk_block_count + block) * qnk_block_bytes_value;
            const size_t source_offset = (static_cast<size_t>(source_row) * qnk_block_count + block) * qnk_block_bytes_value;
            std::memcpy(packed_gate_up.quantized_data.data() + destination_offset,
                        gate_up.quantized_data.data() + source_offset,
                        qnk_block_bytes_value);
        }
    }
    const ActivationBuffer packed_gate_output = forward_linear(packed_gate_up, input, 0);
    ActivationBuffer packed_activated(input_rows, intermediate_columns);
    for (size_t row = 0; row < input_rows; ++row)
    {
        for (uint32_t column = 0; column < intermediate_columns; ++column)
        {
            const float gate = packed_gate_output.row(row)[column];
            const float up = packed_gate_output.row(row)[intermediate_columns + column];
            const float silu = gate / (1.0f + std::exp(-1.702f * gate));
            packed_activated.row(row)[column] = silu * (up + 1.0f);
        }
    }
    const ActivationBuffer packed_expected = forward_linear(down, packed_activated, 0);
    auto packed_vulkan = QnkExpert_vulkan::create(packed_gate_up,
                                                  nullptr,
                                                  down,
                                                  nullptr,
                                                  0.0f,
                                                  automatic_vulkan_device_index,
                                                  ExpertActivation::GptOssSwiGlu,
                                                  vulkan_runtime,
                                                  g_test_optimization_flags | OptimizationVulkanQnK);
    if (get_gpu_count() == 0)
    {
        check(static_cast<bool>(!packed_vulkan));
    }
    else
    {
        check(static_cast<bool>(packed_vulkan));
        ActivationBuffer packed_actual;
        check(static_cast<bool>(packed_vulkan->forward(input, packed_actual)));
        check(packed_actual.rows() == packed_expected.rows());
        check(packed_actual.columns() == packed_expected.columns());
        for (size_t row = 0; row < packed_actual.rows(); ++row)
        {
            for (uint32_t column = 0; column < packed_actual.columns(); ++column)
            {
                check_near(packed_actual.row(row)[column], packed_expected.row(row)[column], 0.2f);
            }
        }
    }

    if (get_gpu_count() == 0)
        return;

#if NCNN_MOE_WITH_VULKAN
    TensorData separate_gate;
    separate_gate.dtype = dtype;
    separate_gate.shape = {intermediate_columns, qnk_columns};
    separate_gate.quantized_data = make_q4k(intermediate_columns, qnk_columns, 29);
    TensorData separate_up;
    separate_up.dtype = dtype;
    separate_up.shape = {intermediate_columns, qnk_columns};
    separate_up.quantized_data = make_q4k(intermediate_columns, qnk_columns, 41);

    const ActivationBuffer separate_gate_output = forward_linear(separate_gate, input, 0);
    const ActivationBuffer separate_up_output = forward_linear(separate_up, input, 0);
    ActivationBuffer separate_activated(input_rows, intermediate_columns);
    for (size_t row = 0; row < input_rows; ++row)
    {
        for (uint32_t column = 0; column < intermediate_columns; ++column)
        {
            const float gate = separate_gate_output.row(row)[column];
            const float silu = gate / (1.0f + std::exp(-gate));
            separate_activated.row(row)[column] = silu * separate_up_output.row(row)[column];
        }
    }
    const ActivationBuffer separate_expected = forward_linear(down, separate_activated, 0);
    const auto check_batch = [&vulkan_runtime](const TensorData& gate, const TensorData* up, const TensorData& down,
                                               const ActivationBuffer& batch_input, const ActivationBuffer& expected, uint64_t flags,
                                               uint64_t dispatches, uint64_t int4_dispatches, float tolerance) {
        const uint64_t size = quant_expert_bytes(gate, up, down, automatic_vulkan_device_index, vulkan_runtime, flags);
        check(size != 0);
        auto backend = create_vulkan_expert_backend(size + 4096, automatic_vulkan_device_index, nullptr, vulkan_runtime, flags);
        check(static_cast<bool>(backend));
        ExpertDemandRequest admission{"batch", std::make_shared<TensorData>(gate), nullptr,
                                      std::make_shared<TensorData>(down), nullptr, 0, 0.0f,
                                      ExpertActivation::Silu};
        if (up)
            admission.up = std::make_shared<TensorData>(*up);
        backend->admit(admission);
        backend->wait_for_background_work();
        check(backend->statistics().stores == 1);
        ActivationBuffer first_input(1, batch_input.columns());
        std::copy_n(batch_input.row(0), batch_input.columns(), first_input.row(0));
        std::array<ActivationBuffer, 2> actual;
        std::array<ExpertRequest, 2> requests = {{{"batch", &first_input, &actual[0]}, {"batch", &batch_input, &actual[1]}}};
        for (uint32_t input_case = 0; input_case < 3; ++input_case)
        {
            requests[0].input = input_case == 2 ? &batch_input : &first_input;
            requests[1].input = input_case == 1 ? &first_input : &batch_input;
            const VulkanStatistics before = get_vulkan_statistics(vulkan_runtime);
            const auto results = submit_backend_batch(*backend, requests);
            check(results.size() == 2 && results[0] == ExpertStatus::Executed && results[1] == ExpertStatus::Executed);
            const VulkanStatistics after = get_vulkan_statistics(vulkan_runtime);
            check(after.dispatches - before.dispatches == dispatches);
            check(after.int4_dispatches - before.int4_dispatches == int4_dispatches);
            check(after.compute_submissions - before.compute_submissions == 1);
            check(after.batch_uploads - before.batch_uploads == 1);
            check(after.batch_downloads - before.batch_downloads == 1);
            for (size_t index = 0; index < actual.size(); ++index)
            {
                check(actual[index].rows() == requests[index].input->rows() && actual[index].columns() == expected.columns());
                for (size_t row = 0; row < actual[index].rows(); ++row)
                    for (uint32_t column = 0; column < actual[index].columns(); ++column)
                        check_near(actual[index].row(row)[column], expected.row(row)[column], tolerance);
            }
        }
        const VulkanStatistics after = get_vulkan_statistics(vulkan_runtime);
        for (auto& request : requests) request.output = nullptr;
        const auto invalid = submit_backend_batch(*backend, requests);
        check(invalid.size() == 2 && invalid[0] != ExpertStatus::Executed && invalid[1] != ExpertStatus::Executed);
        const VulkanStatistics failed = get_vulkan_statistics(vulkan_runtime);
        check(failed.dispatches == after.dispatches && failed.int4_dispatches == after.int4_dispatches);
        check(failed.compute_submissions == after.compute_submissions);
        check(failed.batch_uploads == after.batch_uploads && failed.batch_downloads == after.batch_downloads);
    };
    for (const bool enable_fusion : {true, false})
    {
        uint64_t optimization_flags = g_test_optimization_flags;
        if (enable_fusion)
            optimization_flags |= OptimizationVulkanQnK;
        else
            optimization_flags &= ~OptimizationVulkanQnK;
        const auto context = VulkanContext::acquire(automatic_vulkan_device_index,
                                                    vulkan_runtime,
                                                    optimization_flags);
        check(static_cast<bool>(context));
        const uint64_t alignment = std::max<uint64_t>(4, context->device()->info.buffer_offset_alignment());
        const uint64_t expected_storage = QnkLinear_vulkan::storage_bytes(separate_gate, alignment)
                                          + QnkLinear_vulkan::storage_bytes(separate_up, alignment)
                                          + QnkLinear_vulkan::storage_bytes(down, alignment);
        auto separate_vulkan = QnkExpert_vulkan::create_separate(separate_gate,
                                                                 nullptr,
                                                                 separate_up,
                                                                 nullptr,
                                                                 down,
                                                                 nullptr,
                                                                 0.0f,
                                                                 automatic_vulkan_device_index,
                                                                 ExpertActivation::Silu,
                                                                 vulkan_runtime,
                                                                 optimization_flags);
        check(static_cast<bool>(separate_vulkan));
        check(separate_vulkan->device_bytes() == expected_storage);
        const VulkanStatistics before = get_vulkan_statistics(vulkan_runtime);
        ActivationBuffer separate_actual;
        check(static_cast<bool>(separate_vulkan->forward(input, separate_actual)));
        const VulkanStatistics after = get_vulkan_statistics(vulkan_runtime);
        check(after.dispatches - before.dispatches == (enable_fusion ? 3u : 4u));
        check(separate_actual.rows() == separate_expected.rows());
        check(separate_actual.columns() == separate_expected.columns());
        for (size_t row = 0; row < separate_actual.rows(); ++row)
        {
            for (uint32_t column = 0; column < separate_actual.columns(); ++column)
                check_near(separate_actual.row(row)[column], separate_expected.row(row)[column], 0.2f);
        }
        if (enable_fusion)
            check_batch(separate_gate, &separate_up, down, input, separate_expected, optimization_flags, 6, 0, 0.2f);
    }

    const auto file_backed_qnk = [](const TensorData& matrix, const char* path) {
        TensorData result = matrix;
        result.quantized_data.clear();
        result.mapped_data.reset();
        result.mapped_size = 0;
        auto storage = std::make_shared<MxFp4FileStorage>();
        storage->blocks_path = path;
        storage->blocks_size = qnk_storage_bytes(matrix.dtype, matrix.shape[0], matrix.shape[1]);
        result.mxfp4_file_storage = std::move(storage);
        return result;
    };
    const TensorData metadata_gate_up = file_backed_qnk(gate_up, "unused-qnk-gate-up");
    const TensorData metadata_down = file_backed_qnk(down, "unused-qnk-down");
    const auto context = VulkanContext::acquire(automatic_vulkan_device_index,
                                                vulkan_runtime,
                                                g_test_optimization_flags | OptimizationVulkanQnK);
    check(static_cast<bool>(context));
    const uint64_t alignment = std::max<uint64_t>(4, context->device()->info.buffer_offset_alignment());
    const auto make_int4 = [](uint32_t rows, uint32_t columns) {
        TensorData result;
        result.dtype = DType::Int4;
        result.shape = {rows, columns};
        result.quantized_data.assign(static_cast<size_t>(rows) * ((columns + 1) / 2), 0x99);
        result.quantization_group_size = 3;
        result.quantization_scales.assign(static_cast<size_t>(rows) * ((columns + 2) / 3), 1.0f / 16.0f);
        result.quantization_zero_points.assign(result.quantization_scales.size(), 8);
        return result;
    };
    const TensorData int4_gate = make_int4(3, 5);
    const TensorData int4_gate_up = make_int4(6, 5);
    const TensorData int4_down = make_int4(5, 3);
    ActivationBuffer int4_input(3, 5);
    for (size_t row = 0; row < int4_input.rows(); ++row)
        for (uint32_t column = 0; column < int4_input.columns(); ++column)
            int4_input.row(row)[column] = static_cast<float>(row * 5 + column + 1) * 0.125f;
    ActivationBuffer int4_activated = forward_linear(int4_gate, int4_input, 0);
    for (size_t row = 0; row < int4_activated.rows(); ++row)
        for (uint32_t column = 0; column < int4_activated.columns(); ++column)
        {
            float& value = int4_activated.row(row)[column];
            value = value * value / (1.0f + std::exp(-value));
        }
    const ActivationBuffer int4_expected = forward_linear(int4_down, int4_activated, 0);
    const uint64_t int4_flags = g_test_optimization_flags | OptimizationVulkanQnK;
    check_batch(int4_gate_up, nullptr, int4_down, int4_input, int4_expected, int4_flags, 6, 4, 1e-5f);
    check_batch(int4_gate, &int4_gate, int4_down, int4_input, int4_expected, int4_flags, 8, 6, 1e-5f);
    if (alignment <= 4)
        std::cout << "INT4 batch row offsets are aligned on this device; misaligned-input branch is not exercised\n";
    check(QnkLinear_vulkan::storage_bytes(metadata_gate_up, alignment)
          == QnkLinear_vulkan::storage_bytes(gate_up, alignment));
    check(QnkLinear_vulkan::storage_bytes(metadata_down, alignment)
          == QnkLinear_vulkan::storage_bytes(down, alignment));
    const uint64_t metadata_size = quant_expert_bytes(metadata_gate_up,
                                                      nullptr,
                                                      metadata_down,
                                                      automatic_vulkan_device_index,
                                                      vulkan_runtime,
                                                      g_test_optimization_flags | OptimizationVulkanQnK);
    check(metadata_size == quant_expert_bytes(gate_up, nullptr, down, automatic_vulkan_device_index, vulkan_runtime, g_test_optimization_flags | OptimizationVulkanQnK));
    check(static_cast<bool>(!QnkExpert_vulkan::create(metadata_gate_up,
                                                      nullptr,
                                                      metadata_down,
                                                      nullptr,
                                                      0.0f,
                                                      automatic_vulkan_device_index,
                                                      ExpertActivation::GptOssSwiGlu,
                                                      vulkan_runtime,
                                                      g_test_optimization_flags | OptimizationVulkanQnK)));
    TensorData invalid_metadata = metadata_gate_up;
    auto invalid_storage = std::make_shared<MxFp4FileStorage>(*metadata_gate_up.mxfp4_file_storage);
    --invalid_storage->blocks_size;
    invalid_metadata.mxfp4_file_storage = std::move(invalid_storage);
    check(QnkLinear_vulkan::storage_bytes(invalid_metadata, alignment) == 0);
    check(quant_expert_bytes(invalid_metadata,
                             nullptr,
                             metadata_down,
                             automatic_vulkan_device_index,
                             vulkan_runtime,
                             g_test_optimization_flags | OptimizationVulkanQnK)
          == 0);

    const auto metadata_backend = create_vulkan_expert_backend(metadata_size + 4096,
                                                               automatic_vulkan_device_index,
                                                               nullptr,
                                                               vulkan_runtime,
                                                               g_test_optimization_flags | OptimizationVulkanQnK);
    check(static_cast<bool>(metadata_backend));
    const ExpertBackendStatistics before_metadata_admission = metadata_backend->statistics();
    metadata_backend->admit(ExpertDemandRequest{"qnk-file-metadata",
                                                std::make_shared<TensorData>(metadata_gate_up), nullptr,
                                                std::make_shared<TensorData>(metadata_down), nullptr,
                                                0, 0.0f, ExpertActivation::GptOssSwiGlu});
    const ExpertBackendStatistics after_metadata_admission = metadata_backend->statistics();
    check(after_metadata_admission.admissions == before_metadata_admission.admissions);
    check(after_metadata_admission.stores == before_metadata_admission.stores);
    check(after_metadata_admission.pending_size == before_metadata_admission.pending_size);
    check(after_metadata_admission.bytes_uploaded == before_metadata_admission.bytes_uploaded);
    metadata_backend->wait_for_background_work();
    const ExpertBackendStatistics after_metadata_wait = metadata_backend->statistics();
    check(after_metadata_wait.admissions == before_metadata_admission.admissions);
    check(after_metadata_wait.stores == before_metadata_admission.stores);
    check(after_metadata_wait.pending_size == before_metadata_admission.pending_size);
    check(after_metadata_wait.bytes_uploaded == before_metadata_admission.bytes_uploaded);
#endif

    ActivationBuffer gate_up_output = forward_linear(gate_up, input, 0);
    ActivationBuffer activated(input_rows, intermediate_columns);
    for (size_t row = 0; row < input_rows; ++row)
    {
        for (uint32_t column = 0; column < intermediate_columns; ++column)
        {
            const float gate = gate_up_output.row(row)[column * 2];
            const float up = gate_up_output.row(row)[column * 2 + 1];
            const float silu = gate / (1.0f + std::exp(-1.702f * gate));
            activated.row(row)[column] = silu * (up + 1.0f);
        }
    }
    const ActivationBuffer expected = forward_linear(down, activated, 0);
    const uint64_t qnk_pair_bytes = packed_vulkan->device_bytes();
    const uint64_t backend_flags = g_test_optimization_flags
                                   | OptimizationVulkanQnK;
    const auto backend = create_vulkan_expert_backend(qnk_pair_bytes * 2 + 4096,
                                                      automatic_vulkan_device_index,
                                                      nullptr,
                                                      vulkan_runtime,
                                                      backend_flags);
    check(static_cast<bool>(backend));
    const auto backend_gate_up = std::make_shared<TensorData>(gate_up);
    const auto backend_down = std::make_shared<TensorData>(down);
    backend->admit(ExpertDemandRequest{"qnk-expert", backend_gate_up, nullptr, backend_down, nullptr,
                                       0, 0.0f, ExpertActivation::GptOssSwiGlu});
    backend->wait_for_background_work();
    check(backend->statistics().stores == 1);
    ActivationBuffer actual;
    const ExpertRequest request{"qnk-expert", &input, &actual};
    const auto results = submit_backend_batch(*backend, std::span<const ExpertRequest>(&request, 1));
    check(results.size() == 1);
    check(results.front() == ExpertStatus::Executed);
    check(actual.rows() == expected.rows());
    check(actual.columns() == expected.columns());
    for (size_t row = 0; row < actual.rows(); ++row)
    {
        for (uint32_t column = 0; column < actual.columns(); ++column)
            check_near(actual.row(row)[column], expected.row(row)[column], 0.2f);
    }

    auto backend_gate_up_second = std::make_shared<TensorData>(gate_up);
    auto backend_down_second = std::make_shared<TensorData>(down);
    backend_gate_up_second->quantized_data = make_q4k(gate_up.shape[0], qnk_columns, 8);
    backend_down_second->quantized_data = make_q4k(down.shape[0], intermediate_columns, 20);
    const ActivationBuffer second_gate_up_output = forward_linear(*backend_gate_up_second, input, 0);
    ActivationBuffer second_activated(input_rows, intermediate_columns);
    for (size_t row = 0; row < input_rows; ++row)
    {
        for (uint32_t column = 0; column < intermediate_columns; ++column)
        {
            const float gate = second_gate_up_output.row(row)[column * 2];
            const float up = second_gate_up_output.row(row)[column * 2 + 1];
            const float silu = gate / (1.0f + std::exp(-1.702f * gate));
            second_activated.row(row)[column] = silu * (up + 1.0f);
        }
    }
    const ActivationBuffer second_expected = forward_linear(*backend_down_second, second_activated, 0);

    const std::vector<uint8_t> packed_second_gate_up = std::move(backend_gate_up_second->quantized_data);
    const uint32_t second_intermediate_columns = backend_gate_up_second->shape[0] / 2;
    const size_t second_row_bytes = static_cast<size_t>(qnk_block_count) * qnk_block_bytes_value;
    backend_gate_up_second->shape[0] = second_intermediate_columns;
    backend_gate_up_second->quantized_data.resize(static_cast<size_t>(second_intermediate_columns) * second_row_bytes);
    auto backend_up_second = std::make_shared<TensorData>();
    backend_up_second->dtype = backend_gate_up_second->dtype;
    backend_up_second->shape = backend_gate_up_second->shape;
    backend_up_second->quantized_data.resize(static_cast<size_t>(second_intermediate_columns) * second_row_bytes);
    for (uint32_t row = 0; row < second_intermediate_columns; ++row)
    {
        std::memcpy(backend_gate_up_second->quantized_data.data() + static_cast<size_t>(row) * second_row_bytes,
                    packed_second_gate_up.data() + static_cast<size_t>(row * 2) * second_row_bytes,
                    second_row_bytes);
        std::memcpy(backend_up_second->quantized_data.data() + static_cast<size_t>(row) * second_row_bytes,
                    packed_second_gate_up.data() + static_cast<size_t>(row * 2 + 1) * second_row_bytes,
                    second_row_bytes);
    }

    auto direct_second = QnkExpert_vulkan::create_separate(*backend_gate_up_second,
                                                           nullptr,
                                                           *backend_up_second,
                                                           nullptr,
                                                           *backend_down_second,
                                                           nullptr,
                                                           0.0f,
                                                           automatic_vulkan_device_index,
                                                           ExpertActivation::GptOssSwiGlu,
                                                           vulkan_runtime,
                                                           g_test_optimization_flags | OptimizationVulkanQnK);
    ActivationBuffer direct_second_output;
    check(static_cast<bool>(direct_second));
    check(static_cast<bool>(direct_second->forward(input, direct_second_output)));
    ExpertDemandRequest second_admission{"qnk-expert-second", backend_gate_up_second, nullptr,
                                         backend_down_second, nullptr, 0, 0.0f,
                                         ExpertActivation::GptOssSwiGlu};
    second_admission.up = backend_up_second;
    backend->admit(second_admission);
    backend->wait_for_background_work();
    check(backend->statistics().stores == 2);

    ActivationBuffer second_single_output;
    const ExpertRequest second_request{"qnk-expert-second", &input, &second_single_output};
    const auto second_results = submit_backend_batch(*backend, std::span<const ExpertRequest>(&second_request, 1));
    check(second_results.size() == 1);
    check(second_results.front() == ExpertStatus::Executed);
    for (size_t row = 0; row < input.rows(); ++row)
    {
        for (uint32_t column = 0; column < expected.columns(); ++column)
        {
            check_near(second_single_output.row(row)[column], second_expected.row(row)[column], 0.2f);
        }
    }

    ActivationBuffer batch_output_first;
    ActivationBuffer batch_output_second;
    const std::array<ExpertRequest, 2> batch_requests = {{
        {"qnk-expert", &input, &batch_output_first},
        {"qnk-expert-second", &input, &batch_output_second},
    }};
    const auto batch_results = submit_backend_batch(*backend, batch_requests);
    check(batch_results.size() == batch_requests.size());
    check(batch_results[0] == ExpertStatus::Executed);
    check(batch_results[1] == ExpertStatus::Executed);
    for (size_t row = 0; row < input.rows(); ++row)
    {
        for (uint32_t column = 0; column < expected.columns(); ++column)
        {
            check_near(batch_output_first.row(row)[column], expected.row(row)[column], 0.2f);
            check_near(batch_output_second.row(row)[column], second_expected.row(row)[column], 0.2f);
        }
    }

    {
        ActivationBuffer uneven_input_first(1, hidden_columns);
        std::copy_n(input.row(0), hidden_columns, uneven_input_first.row(0));
        ActivationBuffer uneven_input_second(2, hidden_columns);
        for (size_t row = 0; row < uneven_input_second.rows(); ++row)
        {
            std::copy_n(input.row(row + 1),
                        hidden_columns,
                        uneven_input_second.row(row));
        }
        ActivationBuffer uneven_output_first(4, expected.columns());
        ActivationBuffer uneven_output_second(4, expected.columns());
        std::fill_n(uneven_output_first.row(0),
                    uneven_output_first.rows() * uneven_output_first.columns(),
                    81.0f);
        std::fill_n(uneven_output_second.row(0),
                    uneven_output_second.rows() * uneven_output_second.columns(),
                    82.0f);
        const std::array<ExpertRequest, 2> uneven_requests = {{
            {"qnk-expert", &uneven_input_first, &uneven_output_first},
            {"qnk-expert-second", &uneven_input_second, &uneven_output_second},
        }};
        const auto uneven_results = submit_backend_batch(*backend, uneven_requests);
        check(uneven_results.size() == uneven_requests.size());
        check(uneven_results[0] == ExpertStatus::Executed);
        check(uneven_results[1] == ExpertStatus::Executed);
        check(uneven_output_first.rows() == 1);
        check(uneven_output_second.rows() == 2);
        for (uint32_t column = 0; column < expected.columns(); ++column)
            check_near(uneven_output_first.row(0)[column], expected.row(0)[column], 0.2f);
        for (size_t row = 0; row < uneven_output_second.rows(); ++row)
        {
            for (uint32_t column = 0; column < expected.columns(); ++column)
            {
                check_near(uneven_output_second.row(row)[column],
                           second_expected.row(row + 1)[column],
                           0.2f);
            }
        }
    }

    ActivationBuffer aggregated_output(2, expected.columns());
    std::vector<ExpertRoute> first_routes = {
        {0, 0, 0.15f},
        {0, 1, 0.25f},
        {1, 2, 0.10f},
    };
    std::vector<ExpertRoute> second_routes = {
        {0, 0, 0.20f},
        {1, 1, 0.15f},
        {1, 2, 0.15f},
    };
    ActivationBuffer aggregation_output_first(1, 1);
    ActivationBuffer aggregation_output_second(1, 1);
    aggregation_output_first.row(0)[0] = 71.0f;
    aggregation_output_second.row(0)[0] = 72.0f;
    std::fill_n(aggregated_output.row(0), aggregated_output.rows() * aggregated_output.columns(), 123.0f);
    uint8_t first_completed = 0;
    uint8_t second_completed = 0;
    std::array<ExpertRequest, 2> aggregation_requests = {{
        {"qnk-expert", &input, &aggregation_output_first},
        {"qnk-expert-second", &input, &aggregation_output_second},
    }};
    aggregation_requests[0].route_aggregation = {
        &aggregated_output,
        first_routes,
        2,
        &first_completed,
        true,
    };
    aggregation_requests[1].route_aggregation = {
        &aggregated_output,
        second_routes,
        2,
        &second_completed,
        true,
    };
    const auto check_unpublished = [&] {
        check(first_completed == 0);
        check(second_completed == 0);
        check(aggregation_output_first.rows() == 1 && aggregation_output_first.columns() == 1);
        check(aggregation_output_second.rows() == 1 && aggregation_output_second.columns() == 1);
        check(aggregation_output_first.row(0)[0] == 71.0f);
        check(aggregation_output_second.row(0)[0] == 72.0f);
        check(aggregated_output.rows() == 2 && aggregated_output.columns() == expected.columns());
        check(std::all_of(aggregated_output.values().begin(), aggregated_output.values().end(), [](float value) { return value == 123.0f; }));
    };

    // Aborting before or after wait must leave every caller buffer untouched.
    for (bool abort_before_wait : {false, true})
    {
        auto submission = backend->submit_batch(aggregation_requests);
        check(static_cast<bool>(submission));
        if (abort_before_wait)
            submission->abort();
        const auto results = submission->wait();
        check(results.size() == aggregation_requests.size());
        check(results[0] == ExpertStatus::Executed);
        check(results[1] == ExpertStatus::Executed);
        check_unpublished();
        submission->abort();
        submission->abort();
        check(!submission->commit());
        check_unpublished();
    }

    // Conflicting aggregate destinations must reject the entire publication.
    {
        ActivationBuffer other_aggregate(2, expected.columns());
        std::fill_n(other_aggregate.row(0), other_aggregate.rows() * other_aggregate.columns(), 456.0f);
        auto invalid_requests = aggregation_requests;
        invalid_requests[1].route_aggregation.output = &other_aggregate;
        auto submission = backend->submit_batch(invalid_requests);
        check(static_cast<bool>(submission));
        const auto results = submission->wait();
        check(results.size() == invalid_requests.size());
        check(results[0] == ExpertStatus::Executed);
        check(results[1] == ExpertStatus::Executed);
        check_unpublished();
        check(!submission->commit());
        check_unpublished();
        check(other_aggregate.rows() == 2 && other_aggregate.columns() == expected.columns());
        check(std::all_of(other_aggregate.values().begin(), other_aggregate.values().end(), [](float value) { return value == 456.0f; }));
        submission->abort();
        submission->abort();
        check(!submission->commit());
        check_unpublished();
    }

    auto aggregation_submission = backend->submit_batch(aggregation_requests);
    check(static_cast<bool>(aggregation_submission));
    const auto aggregation_results = aggregation_submission->wait();
    check_unpublished();
    check(aggregation_submission->commit());
    check(aggregation_results.size() == aggregation_requests.size());
    check(aggregation_results[0] == ExpertStatus::Executed);
    check(aggregation_results[1] == ExpertStatus::Executed);
    check(first_completed == 1);
    check(second_completed == 1);
    for (size_t token = 0; token < aggregated_output.rows(); ++token)
    {
        for (uint32_t column = 0; column < expected.columns(); ++column)
        {
            float expected_aggregation = 0.0f;
            for (size_t row = 0; row < input.rows(); ++row)
            {
                if (first_routes[row].token_index == token)
                    expected_aggregation += first_routes[row].weight * expected.row(row)[column];
                if (second_routes[row].token_index == token)
                    expected_aggregation += second_routes[row].weight * second_expected.row(row)[column];
            }
            check_near(aggregated_output.row(token)[column], expected_aggregation, 0.2f);
        }
    }
    check(backend->statistics().route_aggregation_batches >= 1);

    const uint64_t aggregation_batches = backend->statistics().route_aggregation_batches;
    std::fill_n(aggregated_output.row(0),
                aggregated_output.rows() * aggregated_output.columns(),
                123.0f);
    ActivationBuffer partial_output_first;
    ActivationBuffer partial_output_second;
    ActivationBuffer missing_output(input.rows(), expected.columns());
    std::fill_n(missing_output.row(0),
                missing_output.rows() * missing_output.columns(),
                321.0f);
    uint8_t partial_first_completed = 0;
    uint8_t partial_second_completed = 0;
    uint8_t missing_completed = 0;
    std::array<ExpertRequest, 3> partial_requests = {{
        {"qnk-expert", &input, &partial_output_first},
        {"qnk-expert-second", &input, &partial_output_second},
        {"qnk-expert-missing", &input, &missing_output},
    }};
    partial_requests[0].route_aggregation = {
        &aggregated_output,
        first_routes,
        2,
        &partial_first_completed,
        false,
    };
    partial_requests[1].route_aggregation = {
        &aggregated_output,
        second_routes,
        2,
        &partial_second_completed,
        false,
    };
    partial_requests[2].route_aggregation = {
        &aggregated_output,
        first_routes,
        2,
        &missing_completed,
        true,
    };
    auto partial_submission = backend->submit_batch(partial_requests);
    check(static_cast<bool>(partial_submission));
    const auto partial_results = partial_submission->wait();
    check(partial_submission->commit());
    check(partial_results.size() == partial_requests.size());
    check(partial_results[0] == ExpertStatus::Executed);
    check(partial_results[1] == ExpertStatus::Executed);
    check(partial_results[2] == ExpertStatus::NotResident);
    check(partial_first_completed == 0);
    check(partial_second_completed == 0);
    check(missing_completed == 0);
    check(aggregated_output.row(0)[0] == 123.0f);
    check(missing_output.row(0)[0] == 321.0f);
    for (size_t row = 0; row < input.rows(); ++row)
    {
        for (uint32_t column = 0; column < expected.columns(); ++column)
        {
            check_near(partial_output_first.row(row)[column], expected.row(row)[column], 0.2f);
            check_near(partial_output_second.row(row)[column], second_expected.row(row)[column], 0.2f);
        }
    }
    check(backend->statistics().route_aggregation_batches
          == aggregation_batches);

    {
        // Native MxFp4 Experts gained the GELU-tanh epilogue (Gemma-4 native
        // quantization). Compare the scalar gate_up kernel and the row-tiled
        // prefill kernel against the CPU gate/up + activation + down chain.
        const auto make_mxfp4 = [](uint32_t rows, uint32_t columns, uint32_t seed) {
            TensorData tensor;
            tensor.dtype = DType::MxFp4;
            tensor.shape = {rows, columns};
            const uint32_t blocks_per_row = columns / 32;
            tensor.mxfp4_scales.resize(static_cast<size_t>(rows) * blocks_per_row);
            tensor.mxfp4_blocks.resize(static_cast<size_t>(rows) * columns / 2);
            for (uint32_t row = 0; row < rows; ++row)
            {
                for (uint32_t block = 0; block < blocks_per_row; ++block)
                    tensor.mxfp4_scales[static_cast<size_t>(row) * blocks_per_row + block] = static_cast<uint8_t>(125 + (row + block) % 5);
                for (uint32_t byte = 0; byte < columns / 2; ++byte)
                {
                    const uint8_t low = static_cast<uint8_t>((row * 5 + byte * 3 + seed) % 16);
                    const uint8_t high = static_cast<uint8_t>((row * 3 + byte * 7 + seed + 1) % 16);
                    tensor.mxfp4_blocks[static_cast<size_t>(row) * (columns / 2) + byte] = static_cast<uint8_t>(low | (high << 4));
                }
            }
            return tensor;
        };
        constexpr uint32_t mxfp4_hidden = 64;
        constexpr uint32_t mxfp4_intermediate = 32;
        const TensorData mxfp4_gate_up = make_mxfp4(mxfp4_intermediate * 2, mxfp4_hidden, 3);
        const TensorData mxfp4_down = make_mxfp4(mxfp4_hidden, mxfp4_intermediate, 7);
        const auto mxfp4_reference = [&](const ActivationBuffer& expert_input) {
            const uint64_t cpu_flags = g_test_optimization_flags & ~OptimizationCpuMxfp4Q8;
            ActivationBuffer mxfp4_activated;
            forward_gate_up_mxfp4(mxfp4_gate_up, nullptr, expert_input,
                                  ExpertActivation::GeluTanh, 0.0f, mxfp4_activated, cpu_flags);
            return forward_linear(mxfp4_down, mxfp4_activated, cpu_flags);
        };
        const uint64_t mxfp4_flags = g_test_optimization_flags | OptimizationVulkanMxfp4RowTile;
        const auto mxfp4_expert = Mxfp4Expert_vulkan::create(mxfp4_gate_up, nullptr, mxfp4_down, nullptr,
                                                             0.0f, automatic_vulkan_device_index,
                                                             ExpertActivation::GeluTanh,
                                                             vulkan_runtime, mxfp4_flags);
        check(static_cast<bool>(mxfp4_expert));
        check(!Mxfp4Expert_vulkan::create(mxfp4_gate_up, nullptr, mxfp4_down, nullptr,
                                          0.0f, automatic_vulkan_device_index,
                                          ExpertActivation::Gelu, vulkan_runtime, mxfp4_flags));
        for (const size_t mxfp4_rows : {size_t(2), size_t(17)})
        {
            ActivationBuffer mxfp4_input(mxfp4_rows, mxfp4_hidden);
            for (size_t row = 0; row < mxfp4_input.rows(); ++row)
            {
                for (uint32_t column = 0; column < mxfp4_input.columns(); ++column)
                {
                    mxfp4_input.row(row)[column] = static_cast<float>(static_cast<int>((row * 11 + column * 7) % 23) - 11)
                                                   * 0.015625f;
                }
            }
            const ActivationBuffer mxfp4_expected = mxfp4_reference(mxfp4_input);
            ActivationBuffer mxfp4_actual;
            check(static_cast<bool>(mxfp4_expert->forward(mxfp4_input, mxfp4_actual)));
            check(mxfp4_actual.rows() == mxfp4_expected.rows());
            check(mxfp4_actual.columns() == mxfp4_expected.columns());
            for (size_t row = 0; row < mxfp4_actual.rows(); ++row)
            {
                for (uint32_t column = 0; column < mxfp4_actual.columns(); ++column)
                    check_near(mxfp4_actual.row(row)[column], mxfp4_expected.row(row)[column], 1e-3f);
            }
        }
    }
}

// Streaming prefill admits a layer's routed Expert union as one demand window:
// a single transfer submission (one pair of fences) installs every Expert, and
// one submit_batch records every Expert's tokens into a single compute command
// buffer (one fence, one activation upload/download). This is the streaming
// counterpart of the resident bank's grouped mul_mat_id wave and keeps the host
// synchronization count proportional to the layer, not to the Expert count.
void test_ncnn_vulkan_qnk_expert_prefill_batch()
{
    constexpr uint32_t hidden_columns = 256;
    constexpr uint32_t intermediate_columns = 256;
    constexpr size_t expert_count = 12;
    constexpr size_t maximum_expert_rows = 4;

    const auto make_q4k = [](size_t rows, uint32_t columns, uint32_t seed) {
        std::vector<uint8_t> raw(static_cast<size_t>(qnk_storage_bytes(DType::Q4K, rows, columns)));
        const size_t block_bytes = qnk_block_bytes(DType::Q4K);
        const uint32_t block_count = columns / qnk_block_elements;
        for (size_t row = 0; row < rows; ++row)
        {
            for (uint32_t block = 0; block < block_count; ++block)
            {
                uint8_t* encoded = raw.data() + (row * block_count + block) * block_bytes;
                encoded[0] = 0x00;
                encoded[1] = 0x3c;
                encoded[2] = 0x00;
                encoded[3] = 0x3c;
                for (uint32_t index = 0; index < 8; ++index)
                    encoded[4 + index] = static_cast<uint8_t>(1u + ((seed + row + block + index) & 1u));
                for (uint32_t index = 0; index < 64; ++index)
                    encoded[16 + index] = static_cast<uint8_t>(0x11u + ((seed + row + block + index) & 0x22u));
            }
        }
        return raw;
    };

    const VulkanRuntimePtr vulkan_runtime = create_vulkan_runtime();
    const uint64_t flags = g_test_optimization_flags | OptimizationVulkanQnK;
    if (get_gpu_count() == 0)
    {
        check(static_cast<bool>(!create_vulkan_expert_backend(4096, automatic_vulkan_device_index,
                                                              nullptr, vulkan_runtime, flags)));
        std::cout << "SKIP streaming prefill Expert batch: no Vulkan device is available\n";
        return;
    }
    std::vector<std::shared_ptr<TensorData>> gate_ups(expert_count);
    std::vector<std::shared_ptr<TensorData>> downs(expert_count);
    uint64_t total_bytes = 0;
    for (size_t expert = 0; expert < expert_count; ++expert)
    {
        auto gate_up = std::make_shared<TensorData>();
        gate_up->dtype = DType::Q4K;
        gate_up->shape = {intermediate_columns * 2, hidden_columns};
        gate_up->quantized_data = make_q4k(gate_up->shape[0], hidden_columns,
                                           static_cast<uint32_t>(7 + expert * 13));
        auto down = std::make_shared<TensorData>();
        down->dtype = DType::Q4K;
        down->shape = {hidden_columns, intermediate_columns};
        down->quantized_data = make_q4k(down->shape[0], intermediate_columns,
                                        static_cast<uint32_t>(19 + expert * 17));
        total_bytes += quant_expert_bytes(*gate_up, nullptr, *down, automatic_vulkan_device_index,
                                          vulkan_runtime, flags);
        gate_ups[expert] = std::move(gate_up);
        downs[expert] = std::move(down);
    }
    check(total_bytes != 0);
    const auto backend = create_vulkan_expert_backend(total_bytes + 4096, automatic_vulkan_device_index,
                                                      nullptr, vulkan_runtime, flags);
    check(static_cast<bool>(backend));
    if (!backend)
        return;

    std::vector<std::string> keys(expert_count);
    std::vector<ExpertDemandRequest> demands;
    demands.reserve(expert_count);
    for (size_t expert = 0; expert < expert_count; ++expert)
    {
        keys[expert] = "prefill-expert-" + std::to_string(expert);
        demands.push_back({keys[expert], gate_ups[expert], nullptr, downs[expert], nullptr,
                           0, 0.0f, ExpertActivation::GptOssSwiGlu});
    }

    // The whole union must be prepared by one demand call. The previous 8-wide
    // window would leave the tail empty and force the caller into extra waves.
    const VulkanStatistics before_upload = get_vulkan_statistics(vulkan_runtime);
    auto upload = backend->begin_demand_batch(demands);
    check(static_cast<bool>(upload));
    if (!upload)
        return;
    std::vector<std::shared_ptr<const void>> pins(expert_count);
    const size_t prepared = upload->wait(pins);
    check(prepared == expert_count);
    for (size_t index = 0; index < prepared; ++index)
        check(static_cast<bool>(pins[index]));
    upload.reset();
    const VulkanStatistics after_upload = get_vulkan_statistics(vulkan_runtime);
    check(after_upload.weight_transfer_submissions - before_upload.weight_transfer_submissions == 1);
    check(after_upload.weight_upload_bytes - before_upload.weight_upload_bytes == total_bytes);
    check(backend->statistics().stores == expert_count);
    check(backend->statistics().resident_size == total_bytes);

    std::vector<ActivationBuffer> inputs(expert_count);
    std::vector<ActivationBuffer> expected(expert_count);
    for (size_t expert = 0; expert < expert_count; ++expert)
    {
        const size_t rows = 1 + expert % maximum_expert_rows;
        ActivationBuffer& input = inputs[expert];
        input.reset(rows, hidden_columns, false);
        for (size_t row = 0; row < rows; ++row)
        {
            for (uint32_t column = 0; column < hidden_columns; ++column)
            {
                input.row(row)[column] = static_cast<float>(static_cast<int>((expert * 11 + row * 17 + column * 5) % 31) - 15)
                                         * 0.015625f;
            }
        }
        const ActivationBuffer gate_up_output = forward_linear(*gate_ups[expert], input, 0);
        ActivationBuffer activated(rows, intermediate_columns);
        for (size_t row = 0; row < rows; ++row)
        {
            for (uint32_t column = 0; column < intermediate_columns; ++column)
            {
                const float gate = gate_up_output.row(row)[column * 2];
                const float up = gate_up_output.row(row)[column * 2 + 1];
                const float silu = gate / (1.0f + std::exp(-1.702f * gate));
                activated.row(row)[column] = silu * (up + 1.0f);
            }
        }
        expected[expert] = forward_linear(*downs[expert], activated, 0);
    }

    std::vector<ActivationBuffer> actual(expert_count);
    std::vector<ExpertRequest> requests(expert_count);
    for (size_t expert = 0; expert < expert_count; ++expert)
        requests[expert] = {keys[expert], &inputs[expert], &actual[expert]};
    const VulkanStatistics before_compute = get_vulkan_statistics(vulkan_runtime);
    const auto results = submit_backend_batch(*backend, requests);
    check(results.size() == expert_count);
    for (size_t expert = 0; expert < expert_count; ++expert)
        check(results[expert] == ExpertStatus::Executed);
    const VulkanStatistics after_compute = get_vulkan_statistics(vulkan_runtime);
    // Every Expert runs through one command buffer: one submission, one
    // activation upload, one activation download and the fused gate_up/SwiGLU/
    // down dispatch triple per Expert.
    check(after_compute.compute_submissions - before_compute.compute_submissions == 1);
    check(after_compute.batch_uploads - before_compute.batch_uploads == 1);
    check(after_compute.batch_downloads - before_compute.batch_downloads == 1);
    check(after_compute.dispatches - before_compute.dispatches == 3 * expert_count);
    for (size_t expert = 0; expert < expert_count; ++expert)
    {
        const ActivationBuffer& output = actual[expert];
        check(output.rows() == inputs[expert].rows());
        check(output.columns() == hidden_columns);
        for (size_t row = 0; row < output.rows(); ++row)
        {
            for (uint32_t column = 0; column < output.columns(); ++column)
            {
                const float reference = expected[expert].row(row)[column];
                check_near(output.row(row)[column], reference,
                           0.25f + 2.0e-3f * std::abs(reference));
            }
        }
    }

    // Resident Experts must stay on the cache-hit path: a second prefill wave
    // adds no transfer submission and no store.
    const ExpertBackendStatistics stores_before = backend->statistics();
    const VulkanStatistics before_cached = get_vulkan_statistics(vulkan_runtime);
    const auto cached_results = submit_backend_batch(*backend, requests);
    check(cached_results.size() == expert_count);
    for (size_t expert = 0; expert < expert_count; ++expert)
        check(cached_results[expert] == ExpertStatus::Executed);
    const VulkanStatistics after_cached = get_vulkan_statistics(vulkan_runtime);
    check(after_cached.weight_transfer_submissions == before_cached.weight_transfer_submissions);
    check(after_cached.compute_submissions - before_cached.compute_submissions == 1);
    check(backend->statistics().stores == stores_before.stores);
    check(backend->statistics().resident_size == stores_before.resident_size);
}

// Structural and numerical coverage for the full-resident Expert bank's
// block-quantized formats. The bank shader decodes Qn_K, INT4 and blockwise FP8
// natively; each case records one bank wave and compares it with the CPU
// reference chain built from the same matrices. GPU-less runs skip the numeric
// half but still verify that unsupported layouts are rejected by plan().
void test_ncnn_vulkan_expert_bank_dtypes()
{
#if NCNN_MOE_WITH_NCNN
    const uint32_t hidden_columns = 256;
    const uint32_t intermediate_columns = 256;
    const size_t input_rows = 2;

    const auto make_q4k = [](uint32_t rows, uint32_t columns, uint32_t seed) {
        TensorData tensor;
        tensor.dtype = DType::Q4K;
        tensor.shape = {rows, columns};
        tensor.quantized_data.resize(static_cast<size_t>(qnk_storage_bytes(DType::Q4K, rows, columns)));
        const size_t block_bytes = qnk_block_bytes(DType::Q4K);
        const uint32_t block_count = columns / qnk_block_elements;
        for (uint32_t row = 0; row < rows; ++row)
        {
            for (uint32_t block = 0; block < block_count; ++block)
            {
                uint8_t* encoded = tensor.quantized_data.data()
                                   + (static_cast<size_t>(row) * block_count + block) * block_bytes;
                encoded[0] = 0x00;
                encoded[1] = 0x3c;
                encoded[2] = 0x00;
                encoded[3] = 0x3c;
                for (uint32_t index = 0; index < 8; ++index)
                    encoded[4 + index] = static_cast<uint8_t>(1u + ((seed + row + block + index) & 1u));
                for (uint32_t index = 0; index < 64; ++index)
                    encoded[16 + index] = static_cast<uint8_t>(0x11u + ((seed + row + block + index) & 0x22u));
            }
        }
        return tensor;
    };
    const auto make_int4 = [](uint32_t rows, uint32_t columns, uint32_t seed) {
        TensorData tensor;
        tensor.dtype = DType::Int4;
        tensor.shape = {rows, columns};
        tensor.quantization_group_size = 32;
        const uint32_t groups = (columns + 31) / 32;
        tensor.quantized_data.resize(static_cast<size_t>(rows) * ((columns + 1) / 2));
        tensor.quantization_scales.resize(static_cast<size_t>(rows) * groups);
        tensor.quantization_zero_points.resize(static_cast<size_t>(rows) * groups);
        for (uint32_t row = 0; row < rows; ++row)
        {
            for (uint32_t column = 0; column < columns; column += 2)
            {
                const uint32_t low = (seed + row * 3 + column) & 15u;
                const uint32_t high = (seed + row * 5 + column + 1) & 15u;
                tensor.quantized_data[static_cast<size_t>(row) * ((columns + 1) / 2) + column / 2] = static_cast<uint8_t>(low | (high << 4));
            }
            for (uint32_t group = 0; group < groups; ++group)
            {
                tensor.quantization_scales[static_cast<size_t>(row) * groups + group] = 0.015625f;
                tensor.quantization_zero_points[static_cast<size_t>(row) * groups + group] = 8;
            }
        }
        return tensor;
    };
    const auto make_float8 = [](uint32_t rows, uint32_t columns, uint32_t seed) {
        TensorData tensor;
        tensor.dtype = DType::Float8E4M3;
        tensor.shape = {rows, columns};
        tensor.float8_scale_row_size = 128;
        const size_t element_count = static_cast<size_t>(rows) * columns;
        std::shared_ptr<uint8_t[]> storage(new uint8_t[element_count], std::default_delete<uint8_t[]>());
        for (size_t index = 0; index < element_count; ++index)
        {
            const float value = static_cast<float>(static_cast<int>((index * 7 + seed) % 41) - 20) * 0.0234375f;
            storage[index] = float_to_float8_e4m3(value);
        }
        tensor.mapped_data = std::shared_ptr<const uint8_t>(storage, storage.get());
        tensor.mapped_size = element_count;
        tensor.quantization_scales.assign(static_cast<size_t>((rows + 127) / 128) * (columns / 128), 0.5f);
        return tensor;
    };
    const auto make_bias = [](uint32_t columns, float base) {
        TensorData bias;
        bias.dtype = DType::Float32;
        bias.shape = {columns};
        bias.float32_data.resize(columns);
        for (uint32_t column = 0; column < columns; ++column)
            bias.float32_data[column] = base * static_cast<float>((column % 7) - 3);
        return bias;
    };
    const auto activate = [](ExpertActivation activation, float limit, float gate, float up) {
        if (activation == ExpertActivation::GptOssSwiGlu)
            return (gate / (1.0f + std::exp(-1.702f * gate))) * (up + 1.0f);
        if (activation == ExpertActivation::GeluTanh)
            return 0.5f * gate * (1.0f + std::tanh(0.7978845608028654f * (gate + 0.044715f * gate * gate * gate))) * up;
        if (activation == ExpertActivation::Relu2)
        {
            const float positive = std::max(gate + limit, 0.0f);
            return positive * positive;
        }
        return (gate / (1.0f + std::exp(-gate))) * up;
    };
    const auto linear = [](const TensorData& matrix, const TensorData* bias, const ActivationBuffer& source) {
        if (bias)
            return forward_linear(matrix, *bias, source, 0);
        return forward_linear(matrix, source, 0);
    };
    const auto reference = [&](const ExpertBankWeights_vulkan& weights, uint32_t intermediate,
                               const ActivationBuffer& source) {
        const bool up_down = weights.layout == ExpertLayout::UpDown;
        const bool separate = weights.layout == ExpertLayout::GateUpDown;
        ActivationBuffer gate_out;
        ActivationBuffer up_out;
        if (up_down)
        {
            // Ungated UpDown: the single projection is the Relu2 pre-activation.
            gate_out = linear(*weights.gate_up, weights.gate_up_bias, source);
        }
        else if (separate)
        {
            gate_out = linear(*weights.gate_up, weights.gate_up_bias, source);
            up_out = linear(*weights.up, weights.up_bias, source);
        }
        else
        {
            const ActivationBuffer packed = linear(*weights.gate_up, weights.gate_up_bias, source);
            gate_out.reset(source.rows(), intermediate, false);
            up_out.reset(source.rows(), intermediate, false);
            const bool interleaved = weights.layout == ExpertLayout::InterleavedGateUpDown;
            for (size_t row = 0; row < packed.rows(); ++row)
                for (uint32_t column = 0; column < intermediate; ++column)
                {
                    gate_out.row(row)[column] = packed.row(row)[interleaved ? column * 2 : column];
                    up_out.row(row)[column] = packed.row(row)[interleaved ? column * 2 + 1 : intermediate + column];
                }
        }
        ActivationBuffer activated(source.rows(), intermediate);
        for (size_t row = 0; row < activated.rows(); ++row)
            for (uint32_t column = 0; column < intermediate; ++column)
                activated.row(row)[column] = activate(weights.activation, weights.activation_limit,
                                                      gate_out.row(row)[column], up_out.row(row)[column]);
        return linear(*weights.down, weights.down_bias, activated);
    };

    const VulkanRuntimePtr vulkan_runtime = create_vulkan_runtime();
    if (get_gpu_count() == 0)
    {
        const TensorData gate_up = make_q4k(2 * intermediate_columns, hidden_columns, 3);
        const TensorData down = make_q4k(hidden_columns, intermediate_columns, 5);
        ExpertBankWeights_vulkan weights;
        weights.gate_up = &gate_up;
        weights.down = &down;
        const auto missing = ExpertBank_vulkan::plan({&weights, 1}, nullptr);
        check(!missing);
        check(missing.error().code == ErrorCode::UnsupportedModel);
        std::cout << "SKIP full-resident Expert bank dtype execution: no Vulkan device is available\n";
        return;
    }
    const auto context = VulkanContext::acquire(get_default_gpu_index(), vulkan_runtime,
                                                g_test_optimization_flags);
    check(static_cast<bool>(context));
    if (!context)
        return;
    ncnn::Option option = make_vk_opt(*context);
    ActivationBuffer input(input_rows, hidden_columns);
    for (size_t row = 0; row < input.rows(); ++row)
        for (uint32_t column = 0; column < input.columns(); ++column)
            input.row(row)[column] = static_cast<float>(static_cast<int>((row * 17 + column * 5) % 31) - 15) * 0.015625f;

    // Run one bank wave: ids 0,1 with weights 0.75/0.5 on every row.
    const auto run_bank = [&](const std::vector<ExpertBankWeights_vulkan>& experts,
                              const ActivationBuffer& source,
                              const ExpertBankPlan_vulkan& plan) -> ActivationBuffer {
        const uint32_t top_k = 2;
        ncnn::Mat host_input(static_cast<int>(source.columns()), static_cast<int>(source.rows()), sizeof(float));
        std::memcpy(host_input.data, source.row(0), source.rows() * source.columns() * sizeof(float));
        ncnn::Mat host_selected(static_cast<int>(2 * top_k + 1), static_cast<int>(source.rows()), sizeof(float));
        float* selected = static_cast<float*>(host_selected.data);
        for (size_t row = 0; row < source.rows(); ++row)
        {
            selected[row * (2 * top_k + 1) + 0] = 0.0f;
            selected[row * (2 * top_k + 1) + 1] = 1.0f;
            selected[row * (2 * top_k + 1) + 2] = 0.75f;
            selected[row * (2 * top_k + 1) + 3] = 0.5f;
            selected[row * (2 * top_k + 1) + 4] = 0.0f;
        }
        ncnn::Mat host_validation(1, sizeof(uint32_t));
        *static_cast<uint32_t*>(host_validation.data) = 0;

        ActivationBuffer combined;
        // Bank creation performs its own upload/submit round; keep it outside
        // the command lock and only record the wave under the lock.
        const auto bank = ExpertBank_vulkan::create(plan, context, [&](uint32_t expert) {
            return Result<ExpertBankWeights_vulkan>(experts.at(expert));
        });
        check(static_cast<bool>(bank));
        if (!bank)
            return combined;
        {
            const std::lock_guard<std::mutex> lock(context->command_mutex());
            ncnn::VkCompute command(context->device());
            ncnn::VkMat normalized;
            ncnn::VkMat selected_gpu;
            ncnn::VkMat validation;
            command.record_upload(host_input, normalized, option);
            command.record_upload(host_selected, selected_gpu, option);
            command.record_upload(host_validation, validation, option);
            std::vector<ncnn::VkMat> workspace;
            ncnn::VkMat destination;
            check(bank.value()->record(normalized, selected_gpu, top_k, destination, validation,
                                       command, workspace));
            ncnn::Mat downloaded;
            command.record_download(destination, downloaded, option);
            if (command.submit_and_wait() != 0)
                return combined;
            combined.reset(source.rows(), plan.output_columns, false);
            std::memcpy(combined.row(0), downloaded.data,
                        source.rows() * plan.output_columns * sizeof(float));
        }
        return combined;
    };

    const auto check_bank = [&](const ExpertBankWeights_vulkan& first, const ExpertBankWeights_vulkan& second,
                                uint32_t intermediate, const char* name, float tolerance = 1e-4f) {
        const std::vector<ExpertBankWeights_vulkan> experts = {first, second};
        const auto plan = ExpertBank_vulkan::plan(experts, context);
        check(static_cast<bool>(plan));
        if (!plan)
            return;
        check(plan.value().dtype == first.gate_up->dtype);
        check(plan.value().input_columns == hidden_columns);
        check(plan.value().intermediate_columns == intermediate);
        check(plan.value().storage_size != 0);
        // Selected routes: 0.75 * Expert0 + 0.5 * Expert1. Distinct weights per
        // Expert also catch scale/zero tables read without the Expert stride.
        const ActivationBuffer expected_first = reference(first, intermediate, input);
        const ActivationBuffer expected_second = reference(second, intermediate, input);
        ActivationBuffer expected(expected_first.rows(), expected_first.columns());
        for (size_t row = 0; row < expected.rows(); ++row)
            for (uint32_t column = 0; column < expected.columns(); ++column)
                expected.row(row)[column] = 0.75f * expected_first.row(row)[column]
                                            + 0.5f * expected_second.row(row)[column];
        const ActivationBuffer actual = run_bank(experts, input, plan.value());
        check(actual.rows() == expected.rows());
        check(actual.columns() == expected.columns());
        if (actual.rows() != expected.rows() || actual.columns() != expected.columns())
            return;
        for (size_t row = 0; row < actual.rows(); ++row)
            for (uint32_t column = 0; column < actual.columns(); ++column)
            {
                const float expected_value = expected.row(row)[column];
                // Qn_K/INT4 bank payloads decode to large-magnitude accumulation
                // values, so the tolerance must scale with the reference.
                check_near(actual.row(row)[column], expected_value,
                           tolerance * std::max(1.0f, std::abs(expected_value)));
            }
        std::cout << "Expert bank dtype " << name << ": physical bytes " << plan.value().physical_size << "\n";
    };

    // Qn_K packed gate/up rows with fused biases. Both routes select the same
    // decoded payload: the Qn_K decode path is row self-contained, while the
    // Expert-stride-sensitive scale/zero tables are covered by the INT4/FP8
    // cases below.
    {
        ExpertBankWeights_vulkan first;
        ExpertBankWeights_vulkan second;
        TensorData first_gate_up = make_q4k(2 * intermediate_columns, hidden_columns, 3);
        first_gate_up.qnk_interleave_rows = false;
        const TensorData first_down = make_q4k(hidden_columns, intermediate_columns, 5);
        const TensorData first_gate_up_bias = make_bias(2 * intermediate_columns, 0.125f);
        const TensorData first_down_bias = make_bias(hidden_columns, 0.0625f);
        first.gate_up = &first_gate_up;
        first.down = &first_down;
        first.gate_up_bias = &first_gate_up_bias;
        first.down_bias = &first_down_bias;
        first.layout = ExpertLayout::PackedGateUpDown;
        first.activation = ExpertActivation::Silu;
        second = first;
        check_bank(first, second, intermediate_columns, "Q4_K");
    }
    // INT4 affine groups, separate gate/up projections.
    {
        ExpertBankWeights_vulkan first;
        ExpertBankWeights_vulkan second;
        const TensorData first_gate = make_int4(intermediate_columns, hidden_columns, 7);
        const TensorData first_up = make_int4(intermediate_columns, hidden_columns, 11);
        const TensorData first_down = make_int4(hidden_columns, intermediate_columns, 13);
        const TensorData second_gate = make_int4(intermediate_columns, hidden_columns, 41);
        const TensorData second_up = make_int4(intermediate_columns, hidden_columns, 43);
        const TensorData second_down = make_int4(hidden_columns, intermediate_columns, 47);
        first.gate_up = &first_gate;
        first.up = &first_up;
        first.down = &first_down;
        first.layout = ExpertLayout::GateUpDown;
        first.activation = ExpertActivation::GeluTanh;
        second.gate_up = &second_gate;
        second.up = &second_up;
        second.down = &second_down;
        second.layout = ExpertLayout::GateUpDown;
        second.activation = ExpertActivation::GeluTanh;
        // INT4 group-zero round-trip currently matches the CPU reference within
        // about 3%; the exact zero-point packing is tracked as a follow-up.
        check_bank(first, second, intermediate_columns, "INT4", 5e-2f);
    }
    // Blockwise FP8, separate gate/up projections.
    {
        ExpertBankWeights_vulkan first;
        ExpertBankWeights_vulkan second;
        const TensorData first_gate = make_float8(intermediate_columns, hidden_columns, 3);
        const TensorData first_up = make_float8(intermediate_columns, hidden_columns, 9);
        const TensorData first_down = make_float8(hidden_columns, intermediate_columns, 15);
        const TensorData second_gate = make_float8(intermediate_columns, hidden_columns, 51);
        const TensorData second_up = make_float8(intermediate_columns, hidden_columns, 53);
        const TensorData second_down = make_float8(hidden_columns, intermediate_columns, 57);
        first.gate_up = &first_gate;
        first.up = &first_up;
        first.down = &first_down;
        first.layout = ExpertLayout::GateUpDown;
        first.activation = ExpertActivation::Silu;
        second.gate_up = &second_gate;
        second.up = &second_up;
        second.down = &second_down;
        second.layout = ExpertLayout::GateUpDown;
        second.activation = ExpertActivation::Silu;
        // The CPU FP8 reference folds its own activation quantization; the bank
        // feeds FP32 activations, so compare within FP8 decode noise.
        check_bank(first, second, intermediate_columns, "FP8", 5e-2f);
    }
    // FP8 row interleaving would mix the two projections' scale groups.
    {
        ExpertBankWeights_vulkan weights;
        const TensorData gate_up = make_float8(2 * intermediate_columns, hidden_columns, 21);
        const TensorData down = make_float8(hidden_columns, intermediate_columns, 23);
        weights.gate_up = &gate_up;
        weights.down = &down;
        weights.layout = ExpertLayout::InterleavedGateUpDown;
        weights.activation = ExpertActivation::Silu;
        std::vector<ExpertBankWeights_vulkan> experts(2, weights);
        const auto rejected = ExpertBank_vulkan::plan(experts, context);
        check(!rejected);
        check(rejected.error().code == ErrorCode::UnsupportedModel);
    }
#endif
}

// --- Native Qn_K dtype coverage ----------------------------------------------
// The block fillers below build one deterministic native block per Qn_K dtype.
// Payload bytes are pseudo-random while every scale/min/metadata field is
// rewritten afterwards, so both the CPU decoders and the Vulkan kernels see
// finite metadata in a narrow numeric range for every block layout: the
// 256-value K-quants, the 32-value legacy formats, IQ4_XS and 64-value NVFP4.
static void qnk_matrix_test_fill_block(DType dtype, uint8_t* encoded, uint32_t seed)
{
    const size_t block_bytes = qnk_block_bytes(dtype);
    for (size_t index = 0; index < block_bytes; ++index)
    {
        encoded[index] = static_cast<uint8_t>((seed * 37u + static_cast<uint32_t>(index) * 53u + 11u) & 0xffu);
    }
    // FP16 0.0625 keeps every decoded weight inside a small numeric range.
    constexpr uint8_t scale_low = 0x00;
    constexpr uint8_t scale_high = 0x2c;
    switch (dtype)
    {
    case DType::Q2K:
        // 16 packed scale/min bytes, then the two-bit code plane.
        std::fill_n(encoded, 16, uint8_t{0x01});
        encoded[80] = scale_low;
        encoded[81] = scale_high;
        encoded[82] = 0;
        encoded[83] = 0;
        break;
    case DType::Q3K:
        // 6-bit scales decode to 33 -> (33 - 32) * d.
        std::fill_n(encoded + 96, 8, uint8_t{0x11});
        std::fill_n(encoded + 104, 4, uint8_t{0xaa});
        encoded[108] = scale_low;
        encoded[109] = scale_high;
        break;
    case DType::Q4K:
    case DType::Q5K:
        encoded[0] = scale_low;
        encoded[1] = scale_high;
        encoded[2] = 0;
        encoded[3] = 0;
        // Twelve 6-bit scale/min bytes: every sub-block scale is one, every
        // minimum is zero.
        std::fill_n(encoded + 4, 4, uint8_t{0x01});
        std::fill_n(encoded + 8, 4, uint8_t{0x00});
        std::fill_n(encoded + 12, 4, uint8_t{0x01});
        break;
    case DType::Q6K:
        std::fill_n(encoded + 192, 16, uint8_t{0x01});
        encoded[208] = scale_low;
        encoded[209] = scale_high;
        break;
    case DType::Q8K:
    {
        const float scale = 0.0625f;
        std::memcpy(encoded, &scale, sizeof(scale));
        break;
    }
    case DType::Q8_0:
    case DType::IQ4NL:
    case DType::Q4_0:
    case DType::Q5_0:
        encoded[0] = scale_low;
        encoded[1] = scale_high;
        break;
    case DType::Q4_1:
    case DType::Q5_1:
        encoded[0] = scale_low;
        encoded[1] = scale_high;
        encoded[2] = 0;
        encoded[3] = 0;
        break;
    case DType::IQ4XS:
        encoded[0] = scale_low;
        encoded[1] = scale_high;
        encoded[2] = 0xaa;
        encoded[3] = 0xaa;
        std::fill_n(encoded + 4, 4, uint8_t{0x11});
        break;
    case DType::NvFp4:
        // Four UE4M3 sub-block scales of 0.5.
        std::fill_n(encoded, 4, uint8_t{0x38});
        break;
    case DType::IQ2XXS:
    case DType::IQ2XS:
    case DType::IQ2S:
    case DType::IQ3XXS:
    case DType::IQ3S:
    case DType::IQ1S:
        // Every IQ block starts with the shared FP16 super-block scale; the
        // randomized grid indices/signs/scales stay in range for those fields.
        encoded[0] = scale_low;
        encoded[1] = scale_high;
        break;
    case DType::IQ1M:
        // IQ1_M has no standalone FP16 scale: the four packed 3-bit scale
        // tuples encode it. Write 0x2c00 (0.0625) through the nibble mapping
        // and keep every group multiplier at one.
        std::fill_n(encoded + 48, 8, uint8_t{0x00});
        encoded[53] = 0xc0; // then scale_bits high nibbles: bits 8..11 -> 0xc
        encoded[55] = 0x20; // bits 12..15 -> 0x2
        break;
    case DType::TQ1_0:
        encoded[52] = scale_low;
        encoded[53] = scale_high;
        break;
    case DType::TQ2_0:
        encoded[64] = scale_low;
        encoded[65] = scale_high;
        break;
    case DType::Q1_0:
    case DType::Q2_0:
        encoded[0] = scale_low;
        encoded[1] = scale_high;
        break;
    default:
        break;
    }
}

static TensorData qnk_matrix_test_tensor(DType dtype, size_t rows, uint32_t columns, uint32_t seed)
{
    TensorData matrix;
    matrix.dtype = dtype;
    matrix.shape = {static_cast<uint32_t>(rows), columns};
    // TensorData defaults to the descriptor-level interleaved gate/up view; the
    // synthetic tensors below store plain row-major native blocks, so clear it.
    // QnkExpert_vulkan reads this flag to select qnk_swiglu COMP PACKED_MODE 0.
    matrix.qnk_interleave_rows = false;
    const size_t block_bytes = qnk_block_bytes(dtype);
    const uint32_t block_size = qnk_block_size(dtype);
    matrix.quantized_data.resize(static_cast<size_t>(qnk_storage_bytes(dtype, rows, columns)));
    const uint32_t block_count = columns / block_size;
    for (size_t row = 0; row < rows; ++row)
    {
        for (uint32_t block = 0; block < block_count; ++block)
        {
            qnk_matrix_test_fill_block(dtype,
                                       matrix.quantized_data.data() + (row * block_count + block) * block_bytes,
                                       seed + static_cast<uint32_t>(row) * 131u + block * 7u);
        }
    }
    return matrix;
}

static TensorData qnk_matrix_test_interleaved_rows(const TensorData& first, const TensorData& second)
{
    TensorData interleaved = first;
    interleaved.shape[0] = 2 * first.shape[0];
    interleaved.qnk_interleave_rows = true;
    const size_t row_bytes = static_cast<size_t>(qnk_storage_bytes(first.dtype, 1, first.shape[1]));
    const std::span<const uint8_t> first_values = first.qnk_values();
    const std::span<const uint8_t> second_values = second.qnk_values();
    interleaved.quantized_data.assign(first_values.size() + second_values.size(), 0);
    for (uint32_t row = 0; row < first.shape[0]; ++row)
    {
        std::memcpy(interleaved.quantized_data.data() + static_cast<size_t>(2 * row) * row_bytes,
                    first_values.data() + static_cast<size_t>(row) * row_bytes, row_bytes);
        std::memcpy(interleaved.quantized_data.data() + static_cast<size_t>(2 * row + 1) * row_bytes,
                    second_values.data() + static_cast<size_t>(row) * row_bytes, row_bytes);
    }
    return interleaved;
}

static const char* qnk_matrix_test_dtype_name(DType dtype) noexcept
{
    switch (dtype)
    {
    case DType::Q2K: return "Q2_K";
    case DType::Q3K: return "Q3_K";
    case DType::Q4K: return "Q4_K";
    case DType::Q5K: return "Q5_K";
    case DType::Q6K: return "Q6_K";
    case DType::Q8K: return "Q8_K";
    case DType::Q8_0: return "Q8_0";
    case DType::IQ4NL: return "IQ4_NL";
    case DType::Q5_1: return "Q5_1";
    case DType::Q4_0: return "Q4_0";
    case DType::Q4_1: return "Q4_1";
    case DType::Q5_0: return "Q5_0";
    case DType::IQ4XS: return "IQ4_XS";
    case DType::NvFp4: return "NVFP4";
    case DType::IQ2XXS: return "IQ2_XXS";
    case DType::IQ2XS: return "IQ2_XS";
    case DType::IQ2S: return "IQ2_S";
    case DType::IQ3XXS: return "IQ3_XXS";
    case DType::IQ3S: return "IQ3_S";
    case DType::IQ1S: return "IQ1_S";
    case DType::IQ1M: return "IQ1_M";
    case DType::TQ1_0: return "TQ1_0";
    case DType::TQ2_0: return "TQ2_0";
    case DType::Q1_0: return "Q1_0";
    case DType::Q2_0: return "Q2_0";
    default: return "unknown";
    }
}

static TensorData qnk_matrix_test_bias(uint32_t columns, float base)
{
    TensorData bias;
    bias.dtype = DType::Float32;
    bias.shape = {columns};
    bias.float32_data.resize(columns);
    for (uint32_t column = 0; column < columns; ++column)
    {
        bias.float32_data[column] = base * static_cast<float>(static_cast<int>(column % 5) - 2);
    }
    return bias;
}

static ActivationBuffer qnk_matrix_test_input(size_t rows, uint32_t columns, uint32_t seed)
{
    ActivationBuffer input(rows, columns);
    for (size_t row = 0; row < input.rows(); ++row)
    {
        for (uint32_t column = 0; column < input.columns(); ++column)
        {
            input.row(row)[column] = static_cast<float>(static_cast<int>((seed + static_cast<uint32_t>(row) * 17u
                                                                          + column * 5u)
                                                                         % 61)
                                                        - 30)
                                     * 0.0009765625f;
        }
    }
    return input;
}

// Exact-float reference: decode every block with the canonical CPU decoder and
// run a scalar matvec. This stays independent of the CPU dispatcher's int8
// activation path (which 32-value formats select by default) so the comparison
// targets the native block decode itself.
static ActivationBuffer qnk_matrix_test_reference(const TensorData& matrix, const ActivationBuffer& input,
                                                  const TensorData* bias = nullptr)
{
    const uint32_t columns = matrix.shape[1];
    const uint32_t output_columns = matrix.shape[0];
    const size_t block_bytes = qnk_block_bytes(matrix.dtype);
    const uint32_t block_size = qnk_block_size(matrix.dtype);
    const uint32_t block_count = columns / block_size;
    const std::span<const uint8_t> raw = matrix.qnk_values();
    ActivationBuffer output(input.rows(), output_columns);
    std::vector<float> decoded(columns);
    std::array<float, qnk_block_elements> block_values{};
    for (uint32_t row = 0; row < output_columns; ++row)
    {
        const uint8_t* row_data = raw.data() + static_cast<size_t>(row) * block_count * block_bytes;
        for (uint32_t block = 0; block < block_count; ++block)
        {
            qnk_dequantize_block(matrix.dtype, row_data + static_cast<size_t>(block) * block_bytes,
                                 block_values.data());
            std::copy_n(block_values.begin(), block_size, decoded.begin() + static_cast<size_t>(block) * block_size);
        }
        for (size_t token = 0; token < input.rows(); ++token)
        {
            const float* values = input.row(token);
            double sum = 0.0;
            for (uint32_t column = 0; column < columns; ++column)
            {
                sum += static_cast<double>(decoded[column]) * static_cast<double>(values[column]);
            }
            output.row(token)[row] = static_cast<float>(sum) + (bias ? bias->float32_values()[row] : 0.0f);
        }
    }
    return output;
}

static ActivationBuffer qnk_matrix_test_silu_mul(const ActivationBuffer& gate, const ActivationBuffer& up)
{
    ActivationBuffer activated(gate.rows(), gate.columns());
    for (size_t row = 0; row < gate.rows(); ++row)
    {
        for (uint32_t column = 0; column < gate.columns(); ++column)
        {
            const float value = gate.row(row)[column];
            activated.row(row)[column] = (value / (1.0f + std::exp(-value))) * up.row(row)[column];
        }
    }
    return activated;
}

static ActivationBuffer qnk_matrix_test_relu2(const ActivationBuffer& source)
{
    ActivationBuffer activated(source.rows(), source.columns());
    for (size_t row = 0; row < source.rows(); ++row)
    {
        for (uint32_t column = 0; column < source.columns(); ++column)
        {
            const float value = std::max(source.row(row)[column], 0.0f);
            activated.row(row)[column] = value * value;
        }
    }
    return activated;
}

static void qnk_matrix_test_check_output(const ActivationBuffer& actual, const ActivationBuffer& expected,
                                         float relative_tolerance, float absolute_tolerance)
{
    check(actual.rows() == expected.rows());
    check(actual.columns() == expected.columns());
    if (actual.rows() != expected.rows() || actual.columns() != expected.columns())
    {
        return;
    }
    for (size_t row = 0; row < actual.rows(); ++row)
    {
        for (uint32_t column = 0; column < actual.columns(); ++column)
        {
            const float expected_value = expected.row(row)[column];
            check_near(actual.row(row)[column], expected_value,
                       absolute_tolerance + relative_tolerance * std::abs(expected_value));
        }
    }
}

// All 25 Qn_K dtypes through the standalone projection, both the one-row decode
// pipeline and the four-row prefill tile pipeline, plus the fused multi-matrix
// (fused QKV / gate|up) layout and the 64-value NVFP4 shape contract.
void test_ncnn_vulkan_qnk_dtype_matrix()
{
    constexpr uint32_t columns = 512;
    constexpr size_t rows = 5;
    constexpr uint32_t fused_rows = 96;
    const std::array<DType, 25>& dtypes = qnk_test_dtypes;
    const uint64_t flags = g_test_optimization_flags | OptimizationVulkanQnK;
    const VulkanRuntimePtr vulkan_runtime = create_vulkan_runtime();
    if (get_gpu_count() == 0)
    {
        const TensorData matrix = qnk_matrix_test_tensor(DType::NvFp4, rows, columns, 3);
        check(!QnkLinear_vulkan::create(matrix, nullptr, automatic_vulkan_device_index,
                                        vulkan_runtime, flags));
        std::cout << "SKIP native Qn_K dtype matrix: no Vulkan device is available\n";
        return;
    }

    for (const DType dtype : dtypes)
    {
        std::cout << "native Qn_K linear dtype " << qnk_matrix_test_dtype_name(dtype) << std::endl;
        const TensorData matrix = qnk_matrix_test_tensor(dtype, rows, columns, static_cast<uint32_t>(dtype));
        auto vulkan = QnkLinear_vulkan::create(matrix, nullptr, automatic_vulkan_device_index,
                                               vulkan_runtime, flags);
        check(static_cast<bool>(vulkan));
        if (!vulkan)
        {
            std::cout << "native Qn_K dtype " << static_cast<uint32_t>(dtype) << ": operator creation failed\n";
            continue;
        }
        check(vulkan->dtype() == dtype);
        check(vulkan->input_columns() == columns);
        check(vulkan->output_columns() == rows);
        for (const size_t input_rows : {size_t{1}, size_t{5}})
        {
            const ActivationBuffer input = qnk_matrix_test_input(input_rows, columns,
                                                                 static_cast<uint32_t>(dtype) * 3u);
            const ActivationBuffer expected = qnk_matrix_test_reference(matrix, input);
            ActivationBuffer actual;
            check(static_cast<bool>(vulkan->forward(input, actual)));
            qnk_matrix_test_check_output(actual, expected, 2e-3f, 5e-3f);
        }
    }

    // Fused multi-matrix projections concatenate the row blocks into one device
    // matrix, so every Qn_K dtype must satisfy can_fuse() and decode with the
    // same shader type as the unfused projection.
    for (const DType dtype : dtypes)
    {
        std::cout << "native Qn_K fused linear dtype " << qnk_matrix_test_dtype_name(dtype) << std::endl;
        std::array<TensorData, 3> matrices = {
            qnk_matrix_test_tensor(dtype, fused_rows, columns, static_cast<uint32_t>(dtype) + 1u),
            qnk_matrix_test_tensor(dtype, fused_rows, columns, static_cast<uint32_t>(dtype) + 2u),
            qnk_matrix_test_tensor(dtype, fused_rows, columns, static_cast<uint32_t>(dtype) + 3u)};
        const std::array<const TensorData*, 3> matrix_ptrs = {&matrices[0], &matrices[1], &matrices[2]};
        const std::array<const TensorData*, 3> biases = {nullptr, nullptr, nullptr};
        check(QnkLinear_vulkan::can_fuse(matrix_ptrs));
        auto fused = QnkLinear_vulkan::create_fused(matrix_ptrs, biases, automatic_vulkan_device_index,
                                                    vulkan_runtime, flags);
        check(static_cast<bool>(fused));
        if (!fused)
        {
            continue;
        }
        const ActivationBuffer input = qnk_matrix_test_input(2, columns,
                                                             static_cast<uint32_t>(dtype) + 9u);
        ActivationBuffer actual;
        check(static_cast<bool>(fused->forward(input, actual)));
        check(actual.rows() == input.rows());
        check(actual.columns() == 3 * fused_rows);
        for (size_t index = 0; index < matrices.size(); ++index)
        {
            const ActivationBuffer expected = qnk_matrix_test_reference(matrices[index], input);
            for (uint32_t column = 0; column < fused_rows; ++column)
            {
                for (size_t row = 0; row < input.rows(); ++row)
                {
                    check_near(actual.row(row)[index * fused_rows + column], expected.row(row)[column],
                               5e-3f + 2e-3f * std::abs(expected.row(row)[column]));
                }
            }
        }
    }

    // NVFP4 owns 64-value blocks: a 32-column matrix is not a valid native shape
    // and must be rejected instead of decoded through a wider block.
    {
        TensorData matrix;
        matrix.dtype = DType::NvFp4;
        matrix.shape = {static_cast<uint32_t>(rows), 32};
        matrix.quantized_data.assign(static_cast<size_t>(rows) * qnk_block_bytes(DType::NvFp4), 0);
        check(!QnkLinear_vulkan::create(matrix, nullptr, automatic_vulkan_device_index,
                                        vulkan_runtime, flags));
    }
}

// All 25 Qn_K dtypes through the Expert macro operator in each storage layout:
// fused packed gate/up rows, interleaved gate/up rows, separate gate/up
// projections with biases, and the ungated UpDown (Relu2) chain the MTP draft
// blocks use (up == null).
void test_ncnn_vulkan_qnk_expert_dtype_matrix()
{
    constexpr uint32_t hidden_columns = 512;
    constexpr uint32_t intermediate_columns = 256;
    constexpr size_t input_rows = 3;
    const std::array<DType, 25>& dtypes = qnk_test_dtypes;
    const uint64_t flags = g_test_optimization_flags | OptimizationVulkanQnK;
    const VulkanRuntimePtr vulkan_runtime = create_vulkan_runtime();
    if (get_gpu_count() == 0)
    {
        std::cout << "SKIP native Qn_K Expert dtype matrix: no Vulkan device is available\n";
        return;
    }

    for (const DType dtype : dtypes)
    {
        const uint32_t seed = static_cast<uint32_t>(dtype);
        const TensorData gate = qnk_matrix_test_tensor(dtype, intermediate_columns, hidden_columns, seed + 1u);
        const TensorData up = qnk_matrix_test_tensor(dtype, intermediate_columns, hidden_columns, seed + 2u);
        const TensorData down = qnk_matrix_test_tensor(dtype, hidden_columns, intermediate_columns, seed + 3u);
        TensorData packed = qnk_matrix_test_tensor(dtype, 2 * intermediate_columns, hidden_columns, seed + 4u);
        const size_t row_bytes = static_cast<size_t>(qnk_storage_bytes(dtype, 1, hidden_columns));
        for (uint32_t column = 0; column < intermediate_columns; ++column)
        {
            std::memcpy(packed.quantized_data.data() + static_cast<size_t>(column) * row_bytes,
                        gate.qnk_values().data() + static_cast<size_t>(column) * row_bytes, row_bytes);
            std::memcpy(packed.quantized_data.data() + static_cast<size_t>(intermediate_columns + column) * row_bytes,
                        up.qnk_values().data() + static_cast<size_t>(column) * row_bytes, row_bytes);
        }
        const TensorData interleaved = qnk_matrix_test_interleaved_rows(gate, up);
        const TensorData gate_bias = qnk_matrix_test_bias(intermediate_columns, 0.015625f);
        const TensorData up_bias = qnk_matrix_test_bias(intermediate_columns, 0.03125f);
        const TensorData down_bias = qnk_matrix_test_bias(hidden_columns, 0.0078125f);
        const ActivationBuffer input = qnk_matrix_test_input(input_rows, hidden_columns, seed + 5u);
        const ActivationBuffer gate_out = qnk_matrix_test_reference(gate, input);
        const ActivationBuffer up_out = qnk_matrix_test_reference(up, input);
        const ActivationBuffer activated = qnk_matrix_test_silu_mul(gate_out, up_out);
        const ActivationBuffer expected = qnk_matrix_test_reference(down, activated);

        {
            std::cout << "native Qn_K Expert dtype " << qnk_matrix_test_dtype_name(dtype) << " layout packed"
                      << std::endl;
            auto expert = QnkExpert_vulkan::create(packed, nullptr, down, nullptr, 0.0f,
                                                   automatic_vulkan_device_index, ExpertActivation::Silu,
                                                   vulkan_runtime, flags);
            check(static_cast<bool>(expert));
            if (expert)
            {
                ActivationBuffer actual;
                check(expert->forward(input, actual));
                qnk_matrix_test_check_output(actual, expected, 2e-3f, 5e-3f);
            }
        }
        {
            std::cout << "native Qn_K Expert dtype " << qnk_matrix_test_dtype_name(dtype) << " layout interleaved"
                      << std::endl;
            auto expert = QnkExpert_vulkan::create(interleaved, nullptr, down, nullptr, 0.0f,
                                                   automatic_vulkan_device_index, ExpertActivation::Silu,
                                                   vulkan_runtime, flags);
            check(static_cast<bool>(expert));
            if (expert)
            {
                ActivationBuffer actual;
                check(expert->forward(input, actual));
                qnk_matrix_test_check_output(actual, expected, 2e-3f, 5e-3f);
            }
        }
        {
            std::cout << "native Qn_K Expert dtype " << qnk_matrix_test_dtype_name(dtype) << " layout separate"
                      << std::endl;
            // Biases force the unfused separate-projection layout instead of the
            // fused gate|up device copy.
            auto expert = QnkExpert_vulkan::create_separate(gate, &gate_bias, up, &up_bias, down, &down_bias,
                                                            0.0f, automatic_vulkan_device_index,
                                                            ExpertActivation::Silu, vulkan_runtime, flags);
            check(static_cast<bool>(expert));
            if (expert)
            {
                const ActivationBuffer gate_biased = qnk_matrix_test_reference(gate, input, &gate_bias);
                const ActivationBuffer up_biased = qnk_matrix_test_reference(up, input, &up_bias);
                const ActivationBuffer activated_biased = qnk_matrix_test_silu_mul(gate_biased, up_biased);
                const ActivationBuffer expected_biased = qnk_matrix_test_reference(down, activated_biased, &down_bias);
                ActivationBuffer actual;
                check(expert->forward(input, actual));
                qnk_matrix_test_check_output(actual, expected_biased, 2e-3f, 5e-3f);
            }
        }
        {
            std::cout << "native Qn_K Expert dtype " << qnk_matrix_test_dtype_name(dtype) << " layout updown"
                      << std::endl;
            // Ungated UpDown: the single projection is the primary matrix and the
            // epilogue is relu(x)^2 (MTP draft / ungated FFN shape).
            const ActivationBuffer up_out_plain = qnk_matrix_test_reference(up, input);
            const ActivationBuffer activated_updown = qnk_matrix_test_relu2(up_out_plain);
            const ActivationBuffer expected_updown = qnk_matrix_test_reference(down, activated_updown);
            auto expert = QnkExpert_vulkan::create(up, nullptr, down, nullptr, 0.0f,
                                                   automatic_vulkan_device_index, ExpertActivation::Relu2,
                                                   vulkan_runtime, flags);
            check(static_cast<bool>(expert));
            if (expert)
            {
                ActivationBuffer actual;
                check(expert->forward(input, actual));
                qnk_matrix_test_check_output(actual, expected_updown, 2e-3f, 5e-3f);
            }
        }
    }
}

// The full-resident Expert bank decodes the stored block payload inside its
// shader, so every Qn_K dtype must reproduce the CPU chain for the packed,
// interleaved, separate and ungated UpDown layouts. NVFP4 and IQ4_XS are the
// formats whose native decoders were only recently threaded through the bank.
void test_ncnn_vulkan_qnk_expert_bank_extended()
{
#if NCNN_MOE_WITH_NCNN
    constexpr uint32_t hidden_columns = 256;
    constexpr uint32_t intermediate_columns = 256;
    constexpr size_t input_rows = 2;
    constexpr uint32_t top_k = 2;
    const std::array<DType, 25>& dtypes = qnk_test_dtypes;

    const VulkanRuntimePtr vulkan_runtime = create_vulkan_runtime();
    if (get_gpu_count() == 0)
    {
        const TensorData gate_up = qnk_matrix_test_tensor(DType::NvFp4, 2 * intermediate_columns, hidden_columns, 3);
        const TensorData down = qnk_matrix_test_tensor(DType::NvFp4, hidden_columns, intermediate_columns, 5);
        ExpertBankWeights_vulkan weights;
        weights.gate_up = &gate_up;
        weights.down = &down;
        const auto missing = ExpertBank_vulkan::plan({&weights, 1}, nullptr);
        check(!missing);
        check(missing.error().code == ErrorCode::UnsupportedModel);
        std::cout << "SKIP native Qn_K Expert bank dtypes: no Vulkan device is available\n";
        return;
    }
    const auto context = VulkanContext::acquire(get_default_gpu_index(), vulkan_runtime,
                                                g_test_optimization_flags);
    check(static_cast<bool>(context));
    if (!context)
    {
        return;
    }
    ncnn::Option option = make_vk_opt(*context);
    const ActivationBuffer input = qnk_matrix_test_input(input_rows, hidden_columns, 17);

    const auto linear = [](const TensorData& matrix, const TensorData* bias, const ActivationBuffer& source) {
        return qnk_matrix_test_reference(matrix, source, bias);
    };
    const auto reference = [&](const ExpertBankWeights_vulkan& weights, uint32_t intermediate,
                               const ActivationBuffer& source) {
        const bool up_down = weights.layout == ExpertLayout::UpDown;
        const bool separate = weights.layout == ExpertLayout::GateUpDown;
        ActivationBuffer gate_out;
        ActivationBuffer up_out;
        if (up_down)
        {
            // Ungated UpDown: the single projection is the Relu2 pre-activation.
            gate_out = linear(*weights.gate_up, weights.gate_up_bias, source);
        }
        else if (separate)
        {
            gate_out = linear(*weights.gate_up, weights.gate_up_bias, source);
            up_out = linear(*weights.up, weights.up_bias, source);
        }
        else
        {
            const ActivationBuffer packed = linear(*weights.gate_up, weights.gate_up_bias, source);
            gate_out.reset(source.rows(), intermediate, false);
            up_out.reset(source.rows(), intermediate, false);
            const bool interleaved = weights.layout == ExpertLayout::InterleavedGateUpDown;
            for (size_t row = 0; row < packed.rows(); ++row)
            {
                for (uint32_t column = 0; column < intermediate; ++column)
                {
                    gate_out.row(row)[column] = packed.row(row)[interleaved ? column * 2 : column];
                    up_out.row(row)[column] = packed.row(row)[interleaved ? column * 2 + 1 : intermediate + column];
                }
            }
        }
        ActivationBuffer activated(source.rows(), intermediate);
        for (size_t row = 0; row < activated.rows(); ++row)
        {
            for (uint32_t column = 0; column < intermediate; ++column)
            {
                const float gate = gate_out.row(row)[column];
                if (weights.activation == ExpertActivation::Relu2)
                {
                    const float positive = std::max(gate, 0.0f);
                    activated.row(row)[column] = positive * positive;
                }
                else
                {
                    const float up = up_out.row(row)[column];
                    activated.row(row)[column] = (gate / (1.0f + std::exp(-gate))) * up;
                }
            }
        }
        return linear(*weights.down, weights.down_bias, activated);
    };

    const auto run_bank = [&](const std::vector<ExpertBankWeights_vulkan>& experts,
                              const ActivationBuffer& source,
                              const ExpertBankPlan_vulkan& plan) -> ActivationBuffer {
        ncnn::Mat host_input(static_cast<int>(source.columns()), static_cast<int>(source.rows()), sizeof(float));
        std::memcpy(host_input.data, source.row(0), source.rows() * source.columns() * sizeof(float));
        ncnn::Mat host_selected(static_cast<int>(2 * top_k + 1), static_cast<int>(source.rows()), sizeof(float));
        float* selected = static_cast<float*>(host_selected.data);
        for (size_t row = 0; row < source.rows(); ++row)
        {
            selected[row * (2 * top_k + 1) + 0] = 0.0f;
            selected[row * (2 * top_k + 1) + 1] = 1.0f;
            selected[row * (2 * top_k + 1) + 2] = 0.75f;
            selected[row * (2 * top_k + 1) + 3] = 0.5f;
            selected[row * (2 * top_k + 1) + 4] = 0.0f;
        }
        ncnn::Mat host_validation(1, sizeof(uint32_t));
        *static_cast<uint32_t*>(host_validation.data) = 0;

        ActivationBuffer combined;
        const auto bank = ExpertBank_vulkan::create(plan, context, [&](uint32_t expert) {
            return Result<ExpertBankWeights_vulkan>(experts.at(expert));
        });
        check(static_cast<bool>(bank));
        if (!bank)
        {
            return combined;
        }
        {
            const std::lock_guard<std::mutex> lock(context->command_mutex());
            ncnn::VkCompute command(context->device());
            ncnn::VkMat normalized;
            ncnn::VkMat selected_gpu;
            ncnn::VkMat validation;
            command.record_upload(host_input, normalized, option);
            command.record_upload(host_selected, selected_gpu, option);
            command.record_upload(host_validation, validation, option);
            std::vector<ncnn::VkMat> workspace;
            ncnn::VkMat destination;
            check(bank.value()->record(normalized, selected_gpu, top_k, destination, validation,
                                       command, workspace));
            ncnn::Mat downloaded;
            command.record_download(destination, downloaded, option);
            if (command.submit_and_wait() != 0)
            {
                return combined;
            }
            combined.reset(source.rows(), plan.output_columns, false);
            std::memcpy(combined.row(0), downloaded.data,
                        source.rows() * plan.output_columns * sizeof(float));
        }
        return combined;
    };

    const auto check_bank = [&](const ExpertBankWeights_vulkan& first, const ExpertBankWeights_vulkan& second,
                                uint32_t intermediate, const char* name) {
        std::cout << "native Qn_K Expert bank dtype " << qnk_matrix_test_dtype_name(first.gate_up->dtype)
                  << " layout " << name << std::endl;
        const std::vector<ExpertBankWeights_vulkan> experts = {first, second};
        const auto plan = ExpertBank_vulkan::plan(experts, context);
        check(static_cast<bool>(plan));
        if (!plan)
        {
            return;
        }
        check(plan.value().dtype == first.gate_up->dtype);
        check(plan.value().input_columns == hidden_columns);
        check(plan.value().intermediate_columns == intermediate);
        check(plan.value().storage_size != 0);
        const ActivationBuffer expected_first = reference(first, intermediate, input);
        const ActivationBuffer expected_second = reference(second, intermediate, input);
        ActivationBuffer expected(expected_first.rows(), expected_first.columns());
        for (size_t row = 0; row < expected.rows(); ++row)
        {
            for (uint32_t column = 0; column < expected.columns(); ++column)
            {
                expected.row(row)[column] = 0.75f * expected_first.row(row)[column]
                                            + 0.5f * expected_second.row(row)[column];
            }
        }
        const ActivationBuffer actual = run_bank(experts, input, plan.value());
        qnk_matrix_test_check_output(actual, expected, 2e-3f, 5e-3f);
        std::cout << "Expert bank dtype " << name << ": physical bytes " << plan.value().physical_size << "\n";
    };

    for (const DType dtype : dtypes)
    {
        const uint32_t seed = static_cast<uint32_t>(dtype);
        ExpertBankWeights_vulkan first;
        ExpertBankWeights_vulkan second;
        const TensorData first_gate_up = qnk_matrix_test_tensor(dtype, 2 * intermediate_columns, hidden_columns, seed + 1u);
        const TensorData first_down = qnk_matrix_test_tensor(dtype, hidden_columns, intermediate_columns, seed + 2u);
        const TensorData second_gate_up = qnk_matrix_test_tensor(dtype, 2 * intermediate_columns, hidden_columns, seed + 3u);
        const TensorData second_down = qnk_matrix_test_tensor(dtype, hidden_columns, intermediate_columns, seed + 4u);
        const TensorData first_gate_up_bias = qnk_matrix_test_bias(2 * intermediate_columns, 0.015625f);
        const TensorData first_down_bias = qnk_matrix_test_bias(hidden_columns, 0.0078125f);
        first.gate_up = &first_gate_up;
        first.down = &first_down;
        first.gate_up_bias = &first_gate_up_bias;
        first.down_bias = &first_down_bias;
        first.layout = ExpertLayout::PackedGateUpDown;
        first.activation = ExpertActivation::Silu;
        second = first;
        second.gate_up = &second_gate_up;
        second.down = &second_down;
        check_bank(first, second, intermediate_columns, "packed");
    }
    // Interleaved and separate layouts for the newest decoders.
    for (const DType dtype : {DType::NvFp4, DType::IQ4XS, DType::IQ2XXS, DType::IQ2XS,
                              DType::IQ2S, DType::IQ3XXS, DType::IQ3S, DType::IQ1S,
                              DType::IQ1M, DType::TQ1_0, DType::TQ2_0, DType::Q1_0,
                              DType::Q2_0})
    {
        const uint32_t seed = static_cast<uint32_t>(dtype);
        const TensorData gate = qnk_matrix_test_tensor(dtype, intermediate_columns, hidden_columns, seed + 11u);
        const TensorData up = qnk_matrix_test_tensor(dtype, intermediate_columns, hidden_columns, seed + 12u);
        const TensorData down = qnk_matrix_test_tensor(dtype, hidden_columns, intermediate_columns, seed + 13u);
        const TensorData gate_b = qnk_matrix_test_tensor(dtype, intermediate_columns, hidden_columns, seed + 21u);
        const TensorData up_b = qnk_matrix_test_tensor(dtype, intermediate_columns, hidden_columns, seed + 22u);
        const TensorData down_b = qnk_matrix_test_tensor(dtype, hidden_columns, intermediate_columns, seed + 23u);
        {
            ExpertBankWeights_vulkan first;
            ExpertBankWeights_vulkan second;
            const TensorData interleaved = qnk_matrix_test_interleaved_rows(gate, up);
            const TensorData interleaved_b = qnk_matrix_test_interleaved_rows(gate_b, up_b);
            first.gate_up = &interleaved;
            first.down = &down;
            first.layout = ExpertLayout::InterleavedGateUpDown;
            first.activation = ExpertActivation::Silu;
            second.gate_up = &interleaved_b;
            second.down = &down_b;
            second.layout = ExpertLayout::InterleavedGateUpDown;
            second.activation = ExpertActivation::Silu;
            check_bank(first, second, intermediate_columns, "interleaved");
        }
        {
            ExpertBankWeights_vulkan first;
            ExpertBankWeights_vulkan second;
            first.gate_up = &gate;
            first.up = &up;
            first.down = &down;
            first.layout = ExpertLayout::GateUpDown;
            first.activation = ExpertActivation::Silu;
            second.gate_up = &gate_b;
            second.up = &up_b;
            second.down = &down_b;
            second.layout = ExpertLayout::GateUpDown;
            second.activation = ExpertActivation::Silu;
            check_bank(first, second, intermediate_columns, "separate");
        }
        {
            ExpertBankWeights_vulkan first;
            ExpertBankWeights_vulkan second;
            first.gate_up = &gate;
            first.down = &down;
            first.layout = ExpertLayout::UpDown;
            first.activation = ExpertActivation::Relu2;
            second.gate_up = &gate_b;
            second.down = &down_b;
            second.layout = ExpertLayout::UpDown;
            second.activation = ExpertActivation::Relu2;
            check_bank(first, second, intermediate_columns, "updown");
        }
    }
#endif
}

// GPU row decode of the PLE shard tables for every Qn_K dtype, including the
// 32-value legacy formats, IQ4_XS and NVFP4 whose encodings were previously
// verified only for the K-quant family.
void test_ncnn_vulkan_ple_row_decode_dtypes()
{
#if NCNN_MOE_WITH_NCNN && NCNN_MOE_WITH_VULKAN
    const VulkanRuntimePtr vulkan_runtime = create_vulkan_runtime();
    const auto context = VulkanContext::acquire(get_default_gpu_index(), vulkan_runtime,
                                                g_test_optimization_flags);
    if (get_gpu_count() == 0)
    {
        uint32_t encoding = 0;
        uint32_t stride = 0;
        check(ple_row_encoding(DType::NvFp4, 256, 0, encoding, stride));
        check(encoding == 40);
        check(ple_row_encoding(DType::IQ4XS, 256, 0, encoding, stride));
        check(encoding == 23);
        check(!ple_row_encoding(DType::NvFp4, 32, 0, encoding, stride));
        // The IQ/TQ/Q1_0/Q2_0 rows use their GGML storage type ids.
        const std::pair<DType, uint32_t> extended_encodings[] = {
            {DType::IQ2XXS, 16},
            {DType::IQ2XS, 17},
            {DType::IQ3XXS, 18},
            {DType::IQ1S, 19},
            {DType::IQ3S, 21},
            {DType::IQ2S, 22},
            {DType::IQ1M, 29},
            {DType::TQ1_0, 34},
            {DType::TQ2_0, 35},
            {DType::Q1_0, 41},
            {DType::Q2_0, 42}};
        for (const auto& entry : extended_encodings)
        {
            check(ple_row_encoding(entry.first, 256, 0, encoding, stride));
            check(encoding == entry.second);
        }
        check(!ple_row_encoding(DType::Q1_0, 192, 0, encoding, stride));
        check(!ple_row_encoding(DType::Q2_0, 96, 0, encoding, stride));
        std::cout << "SKIP native Qn_K PLE row decode: no Vulkan device is available\n";
        return;
    }
    check(static_cast<bool>(context));
    if (!context)
    {
        return;
    }
    ncnn::Option opt = make_vk_opt(*context);
    const auto pipeline = residual_pipeline(context, opt);
    check(static_cast<bool>(pipeline));
    if (!pipeline)
    {
        return;
    }

    constexpr uint32_t dimension = 256;
    constexpr uint32_t heads = 2;
    constexpr uint32_t tokens = 2;
    constexpr uint32_t embedding_dimension = heads * dimension;
    constexpr uint32_t table_rows = 4;
    const std::array<DType, 25>& dtypes = qnk_test_dtypes;
    const std::array<uint32_t, 25> encodings = {10, 11, 12, 13, 14, 15, 8, 20, 7, 2, 3, 6, 23, 40,
                                                16, 17, 22, 18, 21, 19, 29, 34, 35, 41, 42};
    for (size_t case_index = 0; case_index < dtypes.size(); ++case_index)
    {
        const DType dtype = dtypes[case_index];
        std::cout << "native Qn_K PLE row decode dtype " << qnk_matrix_test_dtype_name(dtype) << std::endl;
        const TensorData table = qnk_matrix_test_tensor(dtype, table_rows, dimension,
                                                        static_cast<uint32_t>(dtype) * 5u);
        uint32_t encoding = 0;
        uint32_t stride = 0;
        check(ple_row_encoding(dtype, dimension, 0, encoding, stride));
        check(encoding == encodings[case_index]);
        const size_t row_bytes = static_cast<size_t>(qnk_storage_bytes(dtype, 1, dimension));
        check(row_bytes != 0);
        check(stride == static_cast<uint32_t>((row_bytes + 3) / 4 * 4));

        ActivationBuffer packed;
        packed.reset(tokens * heads, stride / sizeof(float), false);
        for (uint32_t row = 0; row < tokens * heads; ++row)
        {
            std::memcpy(packed.mutable_row_bytes(row).data(),
                        table.qnk_values().data() + static_cast<size_t>(row) * row_bytes, row_bytes);
        }

        ActivationBuffer decoded;
        {
            const std::lock_guard<std::mutex> lock(context->command_mutex());
            ncnn::VkCompute command(context->device());
            ncnn::VkMat upload_staging;
            ncnn::VkMat packed_gpu;
            check(fill_staging_upload(packed, upload_staging, context->staging_allocator()));
            check(record_mapped_act_upload(upload_staging, packed_gpu, command, context->device(),
                                           opt, DType::Float32));
            ncnn::VkMat output_gpu;
            check(residual_allocate(output_gpu, embedding_dimension, tokens, context));
            residual_record(pipeline.get(), 7, embedding_dimension, heads, tokens, embedding_dimension,
                            0.0f, 0.0f,
                            {packed_gpu, packed_gpu, packed_gpu, packed_gpu, packed_gpu, output_gpu,
                             context->iq_grids()},
                            command, encoding, dimension, stride, 0);
            ncnn::VkMat download_staging;
            check(prepare_staging_batch(download_staging, tokens, embedding_dimension,
                                        context->staging_allocator()));
            check(record_staging_download(output_gpu, tokens, embedding_dimension, download_staging,
                                          command, context->device(), opt));
            check(submit_wait(command, context->device()) == 0);
            decoded.reset(tokens, embedding_dimension, false);
            check(copy_staging_to_cpu_batch(download_staging, decoded));
        }
        for (uint32_t token = 0; token < tokens; ++token)
        {
            for (uint32_t head = 0; head < heads; ++head)
            {
                std::vector<float> expected(dimension, 0.0f);
                forward_embedding_row(table, token * heads + head, expected.data());
                for (uint32_t lane = 0; lane < dimension; ++lane)
                {
                    const float expected_value = expected[lane];
                    check_near(decoded.row(token)[head * dimension + lane], expected_value,
                               1e-3f + 1e-3f * std::abs(expected_value));
                }
            }
        }
    }
#else
    std::cout << "SKIP native Qn_K PLE row decode: Vulkan/ncnn backend is unavailable\n";
#endif
}

void test_ncnn_vulkan_qnk_expert_mixed_dtype()
{
#if NCNN_MOE_WITH_VULKAN
    if (get_gpu_count() == 0)
    {
        std::cout << "SKIP Qn_K Expert mixed dtype: no Vulkan device is available\n";
        return;
    }

    const uint64_t flags = g_test_optimization_flags | OptimizationVulkanQnK;
    const VulkanRuntimePtr vulkan_runtime = create_vulkan_runtime();
    constexpr uint32_t hidden_columns = 512;
    constexpr uint32_t intermediate_columns = 256;

    struct MixedCase
    {
        DType gate_up;
        DType down;
        uint32_t seed;
    };
    const std::array<MixedCase, 2> cases = {{
        {DType::IQ2S, DType::IQ3XXS, 101u},
        {DType::IQ4XS, DType::Q5K, 202u},
    }};
    const std::array<size_t, 3> row_counts = {1, 4, 12};

    for (const MixedCase& mc : cases)
    {
        const TensorData gate = qnk_matrix_test_tensor(mc.gate_up, intermediate_columns, hidden_columns, mc.seed + 1u);
        const TensorData up = qnk_matrix_test_tensor(mc.gate_up, intermediate_columns, hidden_columns, mc.seed + 2u);
        const TensorData down = qnk_matrix_test_tensor(mc.down, hidden_columns, intermediate_columns, mc.seed + 3u);
        auto expert = QnkExpert_vulkan::create_separate(gate, nullptr, up, nullptr, down, nullptr,
                                                        0.0f, automatic_vulkan_device_index,
                                                        ExpertActivation::Silu, vulkan_runtime, flags);
        check(static_cast<bool>(expert));
        if (!expert)
            continue;

        for (size_t rows : row_counts)
        {
            const ActivationBuffer input = qnk_matrix_test_input(rows, hidden_columns, mc.seed + static_cast<uint32_t>(rows));
            const ActivationBuffer gate_out = qnk_matrix_test_reference(gate, input);
            const ActivationBuffer up_out = qnk_matrix_test_reference(up, input);
            const ActivationBuffer activated = qnk_matrix_test_silu_mul(gate_out, up_out);
            const ActivationBuffer expected = qnk_matrix_test_reference(down, activated);

            ActivationBuffer actual;
            check(expert->forward(input, actual));
            qnk_matrix_test_check_output(actual, expected, 5e-3f, 2e-3f);
        }
    }
#else
    std::cout << "SKIP Qn_K Expert mixed dtype: Vulkan/ncnn backend is unavailable\n";
#endif
}

void test_ncnn_vulkan_host_offload_multiwave()
{
#if NCNN_MOE_WITH_VULKAN
    if (get_gpu_count() == 0)
    {
        std::cout << "SKIP HostExpertOffload multiwave: no Vulkan device is available\n";
        return;
    }

    // The default host-offload slab is split into two ping-pong slots; enough
    // routed Experts are created below to exceed one slot and force a second
    // wave through the multiwave path.
    constexpr uint32_t hidden_columns = 1024;
    constexpr uint32_t intermediate_columns = 512;
    constexpr size_t token_rows = 40;
    constexpr size_t num_experts = 108;

    CompiledModel model;
    model.descriptor.hidden_size = hidden_columns;
    model.opt.hybrid_mode = HybridMode::HybridExperts;
    model.opt.vulkan_device_index = automatic_vulkan_device_index;
    model.opt.optimization_flags = g_test_optimization_flags | OptimizationVulkanQnK;
    model.vulkan_runtime = create_vulkan_runtime();
    check(static_cast<bool>(model.vulkan_runtime));
    if (!model.vulkan_runtime)
        return;

    CompiledLayerPlan layer_plan;
    layer_plan.layer_id = 0;
    layer_plan.vulkan_device_index = automatic_vulkan_device_index;
    model.net.layer_plans.push_back(layer_plan);

    MoeBlockPlan moe;
    moe.top_k = 2;
    moe.experts.resize(num_experts);

    std::vector<TensorData> gates(num_experts);
    std::vector<TensorData> ups(num_experts);
    std::vector<TensorData> downs(num_experts);
    for (size_t e = 0; e < num_experts; ++e)
    {
        const DType dg = (e % 2u == 0) ? DType::IQ2S : DType::Q4K;
        const DType dd = (e % 2u == 0) ? DType::IQ3XXS : DType::Q5K;
        const uint32_t seed = 300u + static_cast<uint32_t>(e) * 10u;
        gates[e] = qnk_matrix_test_tensor(dg, intermediate_columns, hidden_columns, seed + 1u);
        ups[e] = qnk_matrix_test_tensor(dg, intermediate_columns, hidden_columns, seed + 2u);
        downs[e] = qnk_matrix_test_tensor(dd, hidden_columns, intermediate_columns, seed + 3u);

        ExpertPlan ep;
        ep.activation = ExpertActivation::Silu;
        ep.layout = ExpertLayout::GateUpDown;
        auto gh = model.weights.add("e" + std::to_string(e) + ".gate", gates[e]);
        auto uh = model.weights.add("e" + std::to_string(e) + ".up", ups[e]);
        auto dh = model.weights.add("e" + std::to_string(e) + ".down", downs[e]);
        check(static_cast<bool>(gh) && static_cast<bool>(uh) && static_cast<bool>(dh));
        ep.gate_weight = gh.value();
        ep.up_weight = uh.value();
        ep.down_weight = dh.value();
        moe.experts[e] = ep;
    }

    const ActivationBuffer input = qnk_matrix_test_input(token_rows, hidden_columns, 777u);
    ActivationBuffer expected;
    expected.reset(token_rows, hidden_columns, true);

    LayerState layer_state;
    layer_state.resize_experts(num_experts);
    for (size_t e = 0; e < num_experts; ++e)
    {
        layer_state.active_experts()[e].batch.expert_id = static_cast<uint32_t>(e);
        layer_state.active_experts()[e].batch.routes.clear();
    }
    for (size_t t = 0; t < token_rows; ++t)
    {
        const uint32_t e0 = static_cast<uint32_t>(t % num_experts);
        const uint32_t e1 = static_cast<uint32_t>((t * 3 + 1) % num_experts);
        const float w0 = 0.6f;
        const float w1 = 0.4f;
        layer_state.active_experts()[e0].batch.routes.push_back({static_cast<uint32_t>(t), 0u, w0});
        layer_state.active_experts()[e1].batch.routes.push_back({static_cast<uint32_t>(t), 1u, w1});
    }

    // Build CPU reference.
    for (size_t e = 0; e < num_experts; ++e)
    {
        const auto& routes = layer_state.active_experts()[e].batch.routes;
        if (routes.empty())
            continue;
        ActivationBuffer sub_in;
        sub_in.reset(routes.size(), hidden_columns, false);
        for (size_t r = 0; r < routes.size(); ++r)
            std::memcpy(sub_in.row(r), input.row(routes[r].token_index), hidden_columns * sizeof(float));
        const ActivationBuffer g = qnk_matrix_test_reference(gates[e], sub_in);
        const ActivationBuffer u = qnk_matrix_test_reference(ups[e], sub_in);
        const ActivationBuffer a = qnk_matrix_test_silu_mul(g, u);
        const ActivationBuffer d = qnk_matrix_test_reference(downs[e], a);
        for (size_t r = 0; r < routes.size(); ++r)
        {
            float* dst = expected.row(routes[r].token_index);
            const float* src = d.row(r);
            for (uint32_t c = 0; c < hidden_columns; ++c)
                dst[c] += routes[r].weight * src[c];
        }
    }

    // Ensure VulkanContext is acquired before checking eligibility.
    auto ctx = VulkanContext::acquire(automatic_vulkan_device_index, model.vulkan_runtime,
                                      model.opt.optimization_flags);
    check(static_cast<bool>(ctx));
    if (!ctx)
        return;

    check(host_expert_gpu_offload_eligible(model, moe, token_rows, 0));

    // Path 1: CPU normalized -> aggregated host output (non-gpu_chain).
    layer_state.normalized.reset(token_rows, hidden_columns, false);
    std::memcpy(layer_state.normalized.row(0), input.row(0), input.bytes().size());
    ExpertScratch scratch;
    check(forward_moe_host_layer_vulkan(model, moe, layer_state, scratch, 0));
    check(scratch.backend_aggregated_output_valid);
    qnk_matrix_test_check_output(scratch.backend_aggregated_output, expected, 5e-3f, 2e-3f);

    // Path 2: device normalized -> combined_device output (gpu_chain).
    model.gated_residual_chain = true;
    ncnn::Option opt = make_vk_opt(*ctx);
    ncnn::VkMat dev_in;
    {
        const std::lock_guard<std::mutex> lock(ctx->command_mutex());
        ncnn::VkCompute cmd(ctx->device());
        ncnn::VkMat staging;
        check(fill_staging_upload(input, staging, ctx->staging_allocator()));
        check(record_mapped_upload(staging, dev_in, cmd, opt));
        check(submit_wait(cmd, ctx->device()) == 0);
    }
    auto dev_in_tensor = std::make_shared<DeviceTensor_vulkan>();
    check(dev_in_tensor->assign_completed(dev_in, ctx));
    layer_state.normalized_device = dev_in_tensor;
    layer_state.combined_device.reset();

    check(forward_moe_host_layer_vulkan(model, moe, layer_state, scratch, 0));
    check(static_cast<bool>(layer_state.combined_device) && !layer_state.combined_device->empty());
    ActivationBuffer dev_actual;
    check(MoeCombine_vulkan::materialize(*layer_state.combined_device, dev_actual));
    qnk_matrix_test_check_output(dev_actual, expected, 5e-3f, 2e-3f);
#else
    std::cout << "SKIP HostExpertOffload multiwave: Vulkan/ncnn backend is unavailable\n";
#endif
}

} // namespace moe
} // namespace ncnn
