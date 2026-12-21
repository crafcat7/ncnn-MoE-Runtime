#include "testutil.h"

#include "backends/vulkan/core/pageindex.h"
#include "backends/vulkan/layer/qsalayout.h"
#include "engine/graphresources.h"
#include "engine/memorysnapshot.h"
#include "engine/sessionstate.h"
#include "graph/compiledmodel.h"

#include <algorithm>
#include <iterator>
#include <map>

#if NCNN_MOE_WITH_VULKAN
#include "backends/vulkan/core/context.h"
#include "backends/vulkan/core/kv_alloc.h"
#include "backends/vulkan/core/memory.h"
#include "backends/vulkan/core/tensor.h"
#include "backends/vulkan/layer/attention_vulkan.h"
#include "backends/vulkan/layer/qsaattention_vulkan.h"
#include "backends/vulkan/linear/qnk.h"
#include "backends/vulkan/net/memory.h"
#include "backends/vulkan/net/workspaceplan.h"
#endif

namespace ncnn {
namespace moe {

static int test_page_index()
{
    const size_t page = graph_page_size;
    TEST_CHECK(align_page_size(4097, 16) == 8192 && align_page_size(4097, 16384) == 16384);
    TEST_CHECK(align_page_size(UINT64_MAX - 1, 16) == UINT64_MAX);
    TEST_CHECK(align_graph_size(17, 16) == 32 && align_graph_size(4097, 16) == 8192);

    // Cross several bitmap levels with only host metadata. A large free
    // run cannot be synthesized by summing the holes on either side.
    const size_t big = 32769 * page;
    // The tail and both inline holes stay too small. The two long
    // spans have to share a bitmap bin, including when one is split.
    VkPageIndex wide(2 * big + 7 * page, 16);
    const auto a = wide.allocate(page);
    const auto pin_a = wide.allocate(page);
    const auto b = wide.allocate(page);
    const auto pin_b = wide.allocate(page);
    const auto left = wide.allocate(big);
    const auto pin = wide.allocate(page);
    const auto right = wide.allocate(big);
    const auto pin_c = wide.allocate(page);
    TEST_CHECK(a && pin_a && b && pin_b && left && pin && right && pin_c);
    wide.release(a);
    wide.release(b);
    wide.release(left);
    wide.release(right);
    TEST_CHECK(!wide.allocate(big + 1));
    const auto small = wide.allocate(2 * page);
    TEST_CHECK(small && wide.size(small) == 2 * page);
    const auto exact = wide.allocate(big);
    TEST_CHECK(exact && wide.offset(exact) != wide.offset(small));
    wide.release(exact);
    wide.release(pin);
    wide.release(small);
    wide.release(pin_a);
    wide.release(pin_b);
    wide.release(pin_c);
    TEST_CHECK(wide.allocate(2 * big + 7 * page));

    // Pack from both ends of a page. Returning the last slice must
    // also restore the adjacent whole-page run.
    VkPageIndex mixed(4 * page, 256);
    const auto tail = mixed.allocate(1, true);
    const auto low = mixed.allocate(257);
    TEST_CHECK(tail && low && mixed.offset(tail) == 4 * page - 256 && mixed.offset(low) == 3 * page);
    TEST_CHECK(!mixed.allocate(3 * page + 1));
    mixed.release(tail);
    mixed.release(low);
    TEST_CHECK(mixed.allocate(4 * page));
    VkPageIndex strict(8 * page, 4 * page);
    const auto aligned = strict.allocate(17);
    TEST_CHECK(aligned && strict.size(aligned) == 4 * page && !strict.allocate(4 * page + 1));

    // Reference search from live addresses, independent of the bins and
    // neighbour links. Equal lengths may use either address.
    const size_t capacity = 113 * page;
    VkPageIndex arena(capacity, 16);
    std::map<size_t, uint32_t> live;
    test_srand(119);
    for (int i = 0; i < 10000; ++i)
    {
        if (!live.empty() && test_rand() % 5 < 2)
        {
            auto it = live.begin();
            std::advance(it, test_rand() % live.size());
            arena.release(it->second);
            live.erase(it);
            continue;
        }
        const size_t limit = test_rand() % 2 ? page : page * 7;
        const size_t bytes = 1 + test_rand() % limit;
        const size_t need = bytes < page ? (bytes + 15) / 16 * 16 : (bytes + page - 1) / page * page;
        const auto id = arena.allocate(bytes);
        size_t best = SIZE_MAX, selected = SIZE_MAX;
        const auto consider = [&](size_t start, size_t size) {
            if (size < need) return;
            best = std::min(best, size);
            if (id && start == arena.offset(id)) selected = size;
        };
        const auto gap = [&](size_t start, size_t end) {
            const size_t aligned = std::min(end, (start + page - 1) / page * page);
            consider(start, aligned - start);
            const size_t whole = (end - aligned) / page * page;
            consider(aligned, whole);
            consider(aligned + whole, end - aligned - whole);
        };
        size_t cursor = 0;
        for (const auto& range : live)
        {
            TEST_CHECK(cursor <= range.first);
            gap(cursor, range.first);
            cursor = range.first + arena.size(range.second);
        }
        TEST_CHECK(cursor <= capacity);
        gap(cursor, capacity);
        TEST_CHECK((id != 0) == (best != SIZE_MAX) && selected == best);
        if (id)
        {
            TEST_CHECK(arena.size(id) == need && live.emplace(arena.offset(id), id).second);
        }
    }
    for (const auto& item : live) arena.release(item.second);
    uint64_t free = 0, largest = 0;
    arena.get_free_size(free, largest);
    TEST_CHECK(free == capacity && largest == capacity);
    TEST_CHECK(!arena.allocate(0) && !arena.allocate(SIZE_MAX));
    return 0;
}

static int test_host_budget()
{
    const uint64_t mb = UINT64_C(1024) * 1024;
    const uint64_t gb = 1024 * mb;
    MoeModelDescriptor descriptor;
    descriptor.hidden_size = descriptor.intermediate_size = 1024;
    descriptor.vocabulary_size = 16384;
    descriptor.expert_count = descriptor.experts_per_token = 4;
    descriptor.layers.resize(1);
    auto& layer = descriptor.layers.front();
    layer.attention.kind = AttentionKind::None;
    layer.moe.expert_count = layer.moe.top_k = 4;
    layer.moe.flags = MoeDescriptorFileBackedExperts;
    layer.moe.expert_weight_dtype = DType::BFloat16;

    LoadOption opt;
    opt.hybrid_mode = HybridMode::CpuOnly;
    opt.expert_memory_mode = ExpertMemoryMode::OnDemand;
    auto initial = plan_model_memory(descriptor, opt, 16 * gb, false, 2 * gb);
    TEST_CHECK(initial);
    const uint64_t dense = initial.value().estimated_dense_size;
    const uint64_t active = initial.value().minimum_active_expert_size;
    TEST_CHECK(active == 24 * mb && initial.value().expert_cache_size == gb - dense);
    auto& plan = initial.value();
    TEST_CHECK(finalize_model_memory_plan(plan, opt, 0) && plan.expert_cache_size == gb - dense);
    TEST_CHECK(finalize_model_memory_plan(plan, opt, mb) && plan.expert_cache_size == gb - dense + mb);
    TEST_CHECK(finalize_model_memory_plan(plan, opt, mb) && plan.estimated_dense_size == dense - mb);
    auto full = plan_model_memory(descriptor, opt, 16 * gb, false, 16 * gb);
    TEST_CHECK(full && full.value().expert_cache_size == 10 * gb - dense);
    auto unknown = plan_model_memory(descriptor, opt, 0);
    TEST_CHECK(unknown && unknown.value().host_memory_budget == 8 * gb && unknown.value().expert_cache_size == 2 * gb);

    // One staging pool per active device, including with a small explicit budget.
    opt.hybrid_mode = HybridMode::HybridExperts;
    opt.vulkan_device_indices = {0, 1};
    opt.expert_cache_size = active;
    opt.host_memory_budget = dense + 128 * mb + active;
    auto exact = plan_model_memory(descriptor, opt, 16 * gb);
    TEST_CHECK(exact && finalize_model_memory_plan(exact.value(), opt, 0));
    TEST_CHECK(exact.value().expert_cache_size == active);
    --opt.host_memory_budget;
    TEST_CHECK(!plan_model_memory(descriptor, opt, 16 * gb));
    ++opt.host_memory_budget;
    opt.expert_cache_size = active - 1;
    TEST_CHECK(!plan_model_memory(descriptor, opt, 16 * gb));
    opt.expert_cache_size = active;
    opt.host_memory_budget = dense + active;
    opt.expert_host_layers = 1;
    TEST_CHECK(plan_model_memory(descriptor, opt, 16 * gb));
    opt.expert_host_layers = 0;
    opt.flags |= OptionDisableGpuExpertExecution;
    TEST_CHECK(plan_model_memory(descriptor, opt, 16 * gb));
    opt.flags &= ~OptionDisableGpuExpertExecution;

    // Mapped dense slices may cover a live shortfall only for the active set.
    // The fixture supplies metadata, without mapping a four-GiB weight file.
    opt.vulkan_device_indices = {0};
    opt.host_memory_budget = opt.expert_cache_size = 0;
    WeightMapping weights;
    weights["lm_head.weight"].mapped_size = 4 * gb;
    for (uint32_t expert = 0; expert < descriptor.expert_count; ++expert)
        for (bool gate : {true, false})
        {
            auto& t = weights["layers.0.experts." + std::to_string(expert) + (gate ? ".gate_up.weight" : ".down.weight")];
            t.dtype = DType::BFloat16;
            t.shape = {gate ? 2048u : 1024u, 1024u};
            auto storage = std::make_shared<MxFp4FileStorage>();
            storage->blocks_path = "metadata-only";
            storage->blocks_size = t.element_count() * sizeof(float);
            t.mxfp4_file_storage = storage;
        }
    const uint64_t fixed = 4 * gb + 64 * mb;
    const uint64_t available = 2 * gb + fixed + active - 1;
    auto mapped = plan_model_memory(descriptor, opt, 16 * gb, false, available, &weights);
    TEST_CHECK(mapped && mapped.value().expert_cache_size == active);
    TEST_CHECK(mapped.value().host_memory_budget == fixed + active);
    TEST_CHECK(finalize_model_memory_plan(mapped.value(), opt, 0) && mapped.value().expert_cache_size == active);
    TEST_CHECK(finalize_model_memory_plan(mapped.value(), opt, 4 * gb));
    TEST_CHECK(mapped.value().expert_cache_size == 4 * gb + active - 1);
    TEST_CHECK(!plan_model_memory(descriptor, opt, 4 * gb, false, 2 * gb, &weights));
    opt.expert_cache_size = active + 1;
    TEST_CHECK(!plan_model_memory(descriptor, opt, 16 * gb, false, available, &weights));
    return 0;
}

static int test_resource_budget()
{
    GpuResourcePlan plan({2, 1000, 100}, 2, 100);
    plan.commit({200, 40, 100});
    TEST_CHECK(plan.execution_size() == 280);
    TEST_CHECK(plan.check_budget({2, 1000, 300}, {120, 100, 100}));
    TEST_CHECK(!plan.check_budget({2, 1000, 300}, {121, 100, 100}));
    TEST_CHECK(!plan.check_budget({2, 1000, 301}, {120, 100, 100}));
    TEST_CHECK(!plan.check_budget({1, 1000, 0}, {}));
    TEST_CHECK(!plan.check_budget({2, 900, 300}, {120, 100, 100}));
    plan.allocated_execution_size = 280;
    TEST_CHECK(plan.check_budget({2, 1000, 580}, {120, 100, 100}));
    TEST_CHECK(plan.cache_capacity({2, 1000, 580}) == 420);
    GpuExecutionBudget budget{};
    TEST_CHECK(plan.get_budget({2, 1000, 680}, 0, 0, budget));
    TEST_CHECK(budget.total == 600 && budget.additional == 320);
    TEST_CHECK(plan.remaining_capacity({2, 1000, 680}, 100) == 220);
    plan.usage_baseline = 500;
    TEST_CHECK(plan.check_budget({2, 1500, 1080}, {120, 100, 100}));
    TEST_CHECK(!plan.check_budget({2, 1500, 1081}, {120, 100, 100}));
    TEST_CHECK(plan.cache_capacity({2, 1500, 1080}) == 420);
    TEST_CHECK(!plan.check_budget({2, 1500, 1080}, {UINT64_MAX, 0, 0}));
    TEST_CHECK(!plan.check_budget({2, 1500, 1080}, {0, UINT64_MAX, 0}));
    uint64_t bytes = 0;
    TEST_CHECK(!(GpuResourceRequest{0, 1, UINT64_MAX}).get_execution_size(1, bytes));
    TEST_CHECK(!(GpuResourceRequest{0, 0, UINT64_MAX / 2 + 1}).get_execution_size(2, bytes));
    TEST_CHECK(!(GpuResourceRequest{}).get_execution_size(0, bytes));
    plan.num_sessions = 0;
    TEST_CHECK(!plan.check_budget({2, 1500, 1080}, {}));

    const uint64_t mb = UINT64_C(1024) * 1024;
    const uint64_t gb = 1024 * mb;
    TEST_CHECK(gpu_cache_target(512 * mb) == 384 * mb);
    TEST_CHECK(gpu_cache_target(512 * mb, 100 * mb) == 300 * mb);
    TEST_CHECK(gpu_cache_target(2 * gb) == 1792 * mb);
    TEST_CHECK(gpu_cache_target(gb, 500 * mb, 750 * mb) == 750 * mb);
    TEST_CHECK(gpu_cache_target(gb, 16 * mb, gb, 770 * mb) == 770 * mb);
    TEST_CHECK(!gpu_cache_target(770 * mb - 1, 16 * mb, gb, 770 * mb));
    TEST_CHECK(gpu_cache_limit(32 * mb, gb) == 96 * mb);
    TEST_CHECK(gpu_cache_limit(32 * mb, 48 * mb) == 48 * mb);
    TEST_CHECK(!gpu_cache_limit(32 * mb, 32 * mb - 1));
    return 0;
}

static int test_qsa_layout()
{
    AttentionBlockPlan plan;
    plan.kv_head_count = 2;
    plan.head_dimension = 4;
    QsaCacheLayout layout{};
    // Exercise capacity boundaries, odd index widths and a partial pooled row.
    plan.kv_cache_dtype = DType::Float32;
    plan.index_head_dimension = 5;
    plan.compression_ratio = 6;
    TEST_CHECK(layout.init(plan, 0) && layout.kv.rows == 16);
    TEST_CHECK(layout.init(plan, 16) && layout.kv.bytes() == 512);
    TEST_CHECK(layout.index_raw.bytes() == 320 && layout.pooled_keys.rows == 2 && layout.bytes() == 1392);
    plan.kv_cache_dtype = DType::BFloat16;
    plan.index_head_dimension = 6;
    plan.compression_ratio = 128;
    TEST_CHECK(layout.init(plan, 17) && layout.kv.rows == 32);
    TEST_CHECK(layout.index_raw.bytes() == 384 && layout.pooled_keys.rows == 1 && layout.bytes() == 1440);
    TEST_CHECK(layout.init(plan, 512) && layout.kv.rows == 512);
    TEST_CHECK(layout.init(plan, 513) && layout.kv.rows == 1024 && layout.pooled_keys.rows == 8);

    // The BF16 cache-write shader falls back to one word per odd-width value.
    plan.kv_head_count = 1;
    plan.head_dimension = 5;
    plan.kv_cache_dtype = DType::BFloat16;
    plan.compression_ratio = 4;
    plan.index_head_dimension = 5;
    TEST_CHECK(layout.init(plan, 17, 640));
    TEST_CHECK(layout.kv.words_per_row == 5 && layout.kv.bytes() == 640);
    TEST_CHECK(!layout.init(plan, 17, 639));
    TEST_CHECK(!layout.init(plan, UINT64_MAX));
    plan.head_dimension = UINT32_MAX;
    TEST_CHECK(!layout.init(plan, 1));
    plan.head_dimension = 8;
    plan.compression_ratio = 0;
    TEST_CHECK(!layout.init(plan, 1));
    plan.compression_ratio = 4;
    TEST_CHECK(layout.init(plan, 17));

    QsaSnapshotLayout image{};
    TEST_CHECK(image.init(layout, 17, 2, 1));
    TEST_CHECK(image.keys.bytes == 272 && image.values.offset == 272 && image.index_raw.offset == 544);
    TEST_CHECK(image.index_raw.bytes == 340 && image.pooled_keys.bytes == 40 && image.padded_bytes == 924);
    for (uint64_t page : {4096u, 16384u, 65536u})
    {
        TEST_CHECK(image.init(layout, 17, 2, page));
        TEST_CHECK(image.keys.offset == 0 && image.values.offset == page && image.index_raw.offset == 2 * page);
        TEST_CHECK(image.pooled_keys.offset == 3 * page && image.pooled_keys.bytes == 40 && image.padded_bytes == 4 * page);
        TEST_CHECK(image.init(layout, 17, 0, page) && image.padded_bytes == 3 * page);
    }
    TEST_CHECK(image.init(layout, 0, 0, 4096) && !image.padded_bytes);
    TEST_CHECK(!image.init(layout, 33, 0, 4096));
    TEST_CHECK(!image.init(layout, static_cast<uint64_t>(UINT32_MAX) + 1, 0, 4096));
    TEST_CHECK(!image.init(layout, 15, 4, 4096));
    TEST_CHECK(!image.init(layout, 16, 4, 0));
    TEST_CHECK(!image.init(layout, 16, 4, UINT64_MAX));
    return 0;
}

static void add_attention(Net& graph, AttentionKind kind)
{
    CompiledLayerPlan layer;
    layer.layer_id = static_cast<uint32_t>(graph.layer_plans.size());
    layer.attention.kind = kind;
    layer.attention.kv_head_count = 1;
    layer.attention.head_dimension = 4;
    graph.layer_plans.push_back(layer);
}

static int test_memory_snapshot()
{
    CompiledModel model;
    add_attention(model.net, AttentionKind::Standard);
    add_attention(model.net, AttentionKind::Standard);
    model.net.layer_plans[1].attention.sliding_window = 8;
    add_attention(model.net, AttentionKind::Standard);
    model.net.layer_plans[2].attention.flags = AttentionBlockQsa;
    add_attention(model.net, AttentionKind::Mamba2);
    add_attention(model.speculative.net, AttentionKind::Standard);
    auto& resources = model.graph_resources;
    resources = std::make_shared<GraphResources>();
    auto& plan = resources->plan;
    plan.prefill_rows = 8;
    plan.context_tokens = 16;
    plan.sequence_count = 2;
    plan.host_output_workspace_size = 128;
    plan.session_state.push_back({0, 10});
    plan.prefill.devices.push_back({0, 32});
    plan.decode.devices.push_back({0, 75});

    SessionState state;
    state.layers.resize(4);
    state.speculative_layers.resize(1);
    state.layers[0].keys.resize(8);
    state.speculative_layers[0].keys.resize(4);
    auto report = MemorySnapshot::capture(model, state);
    TEST_CHECK(report && report.value().objects.size() == 5);
    const auto& objects = report.value().objects;
    TEST_CHECK(objects[0].id.role == MemoryRole::Kv && !objects[0].id.draft);
    TEST_CHECK(objects[1].id.role == MemoryRole::SlidingKv);
    TEST_CHECK(objects[2].id.role == MemoryRole::Qsa);
    TEST_CHECK(objects[3].id.role == MemoryRole::Recurrent);
    TEST_CHECK(objects[4].id.role == MemoryRole::Kv && objects[4].id.draft);
    TEST_CHECK(objects[0].host_bytes == state.layers[0].allocated_bytes());
    TEST_CHECK(objects[4].host_bytes == state.speculative_layers[0].allocated_bytes());
    // Whole-batch decode is divided before applying the session multiplier.
    TEST_CHECK(report.value().devices.size() == 1 && report.value().devices[0].planned_graph_bytes == 96);
    plan.prefill_rows = 1;
    plan.context_tokens = 1024;
    plan.prefill.devices[0].peak_size = 50;
    auto next = MemorySnapshot::capture(model, state);
    TEST_CHECK(next && next.value().devices[0].planned_graph_bytes == 120);
    TEST_CHECK(next.value().objects[1].id.layer_index == 1 && next.value().objects[1].id.role == MemoryRole::SlidingKv);
    plan.prefill_rows = 0; // Failed re-reservation invalidated the old shape.
    auto invalid = MemorySnapshot::capture(model, state);
    TEST_CHECK(invalid && invalid.value().devices[0].planned_graph_bytes == 0);
    TEST_CHECK(invalid.value().planned_host_output_bytes == 128);
    return 0;
}

#if NCNN_MOE_WITH_VULKAN
static int test_ffn_workspace(VkGraphAllocator& pool, size_t alignment)
{
    VkFfnPlan plan;
    TEST_CHECK(!plan.create(alignment, 7, true, false));
    TEST_CHECK(!plan.create(3, 256, true, false));
    TEST_CHECK(!plan.create(alignment, UINT32_MAX - 3, false, false));
    TEST_CHECK(!plan.elements());

    // Exercise a nonzero base, internal alignment gaps and both gate layouts.
    const size_t stride = std::max<size_t>(256, alignment);
    TEST_CHECK(pool.reserve(4 * stride));
    const auto initial = pool.usage();
    auto* prefix = pool.fastMalloc(stride);
    TEST_CHECK(prefix);
    for (uint32_t variant = 0; variant < 3; ++variant)
    {
        const bool separate = variant == 0;
        const bool up_down = variant == 2;
        const uint32_t count = separate ? 3 : 2;
        TEST_CHECK(plan.create(stride, 12, separate, up_down));
        TEST_CHECK(plan.elements() * sizeof(float) == (count - 1) * stride + 48);
        const auto before = pool.usage();
        std::vector<ncnn::VkMat> retained;
        VkFfnWorkspace packed;
        QnkExpert_vulkan::PhaseScratch ps;
        TEST_CHECK(plan.bind(&pool, packed, ps, retained));
        TEST_CHECK(retained.size() == 1);
        TEST_CHECK(pool.usage().suballocations == before.suballocations + 1);
        const auto& base = retained.front();
        TEST_CHECK(base.buffer_offset() == stride && ps.gate_gpu.buffer_offset() == stride);
        TEST_CHECK(ps.gate_gpu.w == (separate || up_down ? 12 : 24));
        TEST_CHECK(ps.up_gpu.empty() != separate);
        if (separate)
            TEST_CHECK(ps.up_gpu.buffer_offset() == 2 * stride && ps.up_gpu.w == 12);
        TEST_CHECK(ps.intermediate_gpu.buffer_offset() == count * stride);
        TEST_CHECK(ps.intermediate_gpu.buffer() == base.buffer());
        TEST_CHECK(ps.intermediate_gpu.buffer_capacity() == 48 && ps.intermediate_gpu.data->capacity == 48);
        TEST_CHECK(ps.intermediate_gpu.buffer_offset() + 48 == base.buffer_offset() + base.buffer_capacity());
        ps.gate_gpu.data->access_flags = VK_ACCESS_SHADER_WRITE_BIT;
        TEST_CHECK(!ps.intermediate_gpu.data->access_flags && !base.data->access_flags);
    }
    pool.fastFree(prefix);
    TEST_CHECK(!pool.usage().live_bytes && pool.usage().largest_free_bytes == initial.largest_free_bytes);
    pool.clear();
    return 0;
}

static int test_qsa_workspace_budget()
{
    AttentionBlockPlan qsa;
    qsa.head_count = 16;
    qsa.kv_head_count = 2;
    qsa.head_dimension = 256;
    qsa.index_head_count = 4;
    qsa.index_head_dimension = 128;
    qsa.index_top_k = 512;
    qsa.compression_ratio = 4;
    const auto dynamic = [&](uint32_t rows, uint32_t context) {
        return QsaAttention_vulkan::scratch_elements(qsa, 2048, rows, context, true);
    };
    // The admitted context also covers earlier one-row split reductions.
    TEST_CHECK(dynamic(1, 255).empty());
    TEST_CHECK(dynamic(1, 256) == std::vector<uint64_t>({4096 * 8, 32 * 8}));
    TEST_CHECK(dynamic(1, 511) == dynamic(1, 256));
    TEST_CHECK(dynamic(1, 512) == std::vector<uint64_t>({4096 * 64, 32 * 64}));
    TEST_CHECK(dynamic(1, 2051) == dynamic(1, 512));
    TEST_CHECK(dynamic(1, 2052) == std::vector<uint64_t>({512, 513, 512, 4096 * 64, 32 * 64}));
    TEST_CHECK(dynamic(2, 2052) == std::vector<uint64_t>({1024, 1026, 1024}));
    qsa.index_top_k = 63;
    TEST_CHECK(dynamic(1, 512) == std::vector<uint64_t>({512, 128, 63}));
    return 0;
}

static int test_sdpa_budget()
{
    AttentionConfig_vulkan config;
    config.hidden_size = 1024;
    config.head_count = 4;
    config.kv_head_count = 1;
    config.head_dimension = 256;
    config.optimization_flags = 0;
    // Each operand uses 5120 bytes. A 4 KiB offset constraint moves
    // the second operand to 8192, requiring a fourth 4096-byte row.
    const auto sizes = [&](uint32_t rows, uint32_t sequences, uint64_t alignment) {
        return Attention_vulkan::scratch_elements(config, rows, 5, sequences, 2, true, false, VkWorkspaceMode::Packed, alignment);
    };
    const auto split = sizes(3, 1, 4096);
    TEST_CHECK(split.size() >= 2 && split[0] == 1280 && split[1] == 1280);
    TEST_CHECK(sizes(2, 1, 16).size() == split.size());
    TEST_CHECK(sizes(3, 1, 0) == split && sizes(3, 2, 16).size() == split.size() + 2);
#if NCNN_BATCH
    TEST_CHECK(Attention_vulkan::sdpa_slot_rows(config, 5, 16) == 3);
    TEST_CHECK(Attention_vulkan::sdpa_slot_rows(config, 5, 4096) == 4);
    TEST_CHECK(sizes(3, 1, 16) == std::vector<uint64_t>(split.begin() + 2, split.end()));
    config.flags = AttentionSink;
    TEST_CHECK(Attention_vulkan::sdpa_slot_rows(config, 6, 16) == 4);
    config.flags = 0;
#else
    TEST_CHECK(sizes(3, 1, 16) == split);
#endif
    config.has_norm_bias = true;
    TEST_CHECK(sizes(3, 1, 4096).size() == split.size() + 2);
    // Three queries at five destinations need 16 FP32 elements per
    // channel. Sinks switch the broadcast mask to one channel per head.
    config.has_norm_bias = false;
    config.optimization_flags = OptimizationVulkanDeviceRope;
    const auto packed = [&](bool direct_ring) {
        return Attention_vulkan::scratch_elements(config, 3, 5, 1, sizeof(float), direct_ring, false, VkWorkspaceMode::Packed, 16);
    };
    TEST_CHECK(packed(true) == std::vector<uint64_t>({64, 16, 12}));
    TEST_CHECK(packed(false) == packed(true)); // append reads fixed K/V
    config.flags = AttentionSink;
    TEST_CHECK(packed(false) == std::vector<uint64_t>({80, 80, 12}));
    config.head_count = 1;
    config.head_dimension = 3;
    TEST_CHECK(packed(false) == std::vector<uint64_t>({20, 20, 3, 9})); // padded reshape
    // Independent Q and SDPA output each use 12 words. A nine-element
    // FP16 channel rounds to 16 elements, so each K/V needs eight words.
    const auto split_sdpa = Attention_vulkan::scratch_elements(config, 3, 5, 1, 2, false, false, VkWorkspaceMode::Split, 16);
    TEST_CHECK(split_sdpa == std::vector<uint64_t>({12, 12, 8, 8, 20, 20, 20, 20, 12, 3072, 27, 3072, 3, 9}));
    config.head_dimension = config.kv_head_count = UINT32_MAX;
    TEST_CHECK(Attention_vulkan::sdpa_slot_rows(config, UINT32_MAX, 16) == UINT64_MAX);
    return 0;
}

static int test_sdpa_scratch(VkGraphAllocator& pool, size_t page)
{
    // One operand uses 1.5 pages when device alignment permits it.
    const int rows = pool.vkdev->info.buffer_offset_alignment() <= page / 2 ? 3 : 4;
    const int width = static_cast<int>(page / 32);
    const size_t bytes = rows * page / 2;
    TEST_CHECK(pool.reserve(16 * page));
    ncnn::VkMat key, value;
    TEST_CHECK(Attention_vulkan::create_sdpa_scratch(width, rows, 4, &pool, key, value));
    TEST_CHECK(key.c == 4 && key.cstep == static_cast<size_t>(width * rows));
    TEST_CHECK(key.buffer_capacity() == bytes && value.buffer_capacity() == bytes);
#if NCNN_BATCH
    TEST_CHECK(key.data == value.data && value.buffer_offset() == key.buffer_offset() + bytes);
    TEST_CHECK(pool.usage().suballocations == 1 && pool.usage().live_bytes == 2 * bytes && !pool.usage().page_padding_bytes);
    key.release();
    TEST_CHECK(pool.usage().live_bytes == 2 * bytes);
#else
    key.release();
#endif
    value.release();
    TEST_CHECK(!pool.usage().live_bytes);

    ncnn::VkBufferMemory* pieces[8];
    for (auto& piece : pieces)
    {
        piece = pool.fastMalloc(2 * page);
        TEST_CHECK(piece);
    }
    pool.fastFree(pieces[1]);
    pool.fastFree(pieces[3]);
    const auto before = pool.usage();
    TEST_CHECK(before.largest_free_bytes == 2 * page && before.free_bytes == 4 * page);
    TEST_CHECK(Attention_vulkan::create_sdpa_scratch(width, rows, 4, &pool, key, value));
    TEST_CHECK(key.data != value.data && key.buffer_capacity() == bytes && value.buffer_capacity() == bytes);
    TEST_CHECK(pool.usage().suballocations == before.suballocations + 2 && !pool.usage().free_bytes);
    key.release();
    value.release();
    for (size_t i = 0; i < 8; ++i)
        if (i != 1 && i != 3) pool.fastFree(pieces[i]);
    TEST_CHECK(pool.usage().largest_free_bytes == 16 * page);

#if NCNN_BATCH
    for (bool fits : {false, true})
    {
        VkWorkspacePlan plan;
        plan.alignment = std::max<size_t>(4, pool.vkdev->info.buffer_offset_alignment());
        plan.bytes = page + 2 * bytes;
        plan.slices.resize(VkWorkspace::DenseSlotCount);
        auto& slot = plan.slices[VkWorkspace::Attended];
        slot.offset = page;
        slot.bytes = 2 * bytes - (fits ? 0 : 16);
        slot.w = static_cast<int>(slot.bytes / sizeof(float));
        slot.h = 1;
        VkWorkspace scratch;
        TEST_CHECK(plan.bind(scratch, &pool));
        const auto before = pool.usage();
        TEST_CHECK(Attention_vulkan::create_sdpa_scratch(width, rows, 4, &pool, key, value, &scratch));
        TEST_CHECK(key.data == value.data && value.buffer_offset() == key.buffer_offset() + bytes);
        TEST_CHECK(key.buffer_capacity() == bytes && value.buffer_capacity() == bytes);
        TEST_CHECK((key.data == &slot.binding) == fits && (key.refcount == nullptr) == fits);
        TEST_CHECK(scratch.usage.sdpa_reused_bytes == (fits ? 2 * bytes : 0));
        TEST_CHECK(pool.usage().suballocations == before.suballocations + (fits ? 0 : 1));
        if (fits)
        {
            // Growth must keep the parent live, even though neither
            // descriptor owns a reference to the underlying block.
            VkGraphGrowth growth;
            TEST_CHECK(pool.get_growth(17 * page, growth));
            TEST_CHECK(!pool.reserve(17 * page, growth.required_bytes - 1));
            TEST_CHECK(!pool.usage().retired_bytes && key.buffer() == slot.binding.buffer);
            TEST_CHECK(pool.reserve(17 * page, growth.required_bytes));
            TEST_CHECK(pool.usage().retired_bytes == before.physical_bytes);
            TEST_CHECK(key.buffer_offset() == page && value.buffer_offset() + bytes == plan.bytes);
        }
        key.release();
        value.release();
        TEST_CHECK(pool.usage().live_bytes == before.live_bytes);
    }
    TEST_CHECK(!pool.usage().retired_bytes && pool.usage().largest_free_bytes == 17 * page);
#endif
    pool.clear();
    return 0;
}

static int test_segmented_workspace(VkGraphAllocator& pool, size_t page)
{
    page = std::max<size_t>(page, 64 * 1024); // Cover the minimum arena block.
    TEST_CHECK(pool.reserve(6 * page));
    // Keep the first range live to test a nonzero base before fragmenting it.
    auto* first = pool.fastMalloc(2 * page);
    TEST_CHECK(first);
    VkWorkspacePlan plan;
    plan.bytes = 4 * page;
    plan.alignment = page;
    plan.slices.resize(3);
    for (uint32_t i = 0; i < 3; ++i)
    {
        auto& s = plan.slices[i];
        s.bytes = 2 * page;
        s.offset = i == 1 ? s.bytes : 0;
        s.w = static_cast<int>(s.bytes / sizeof(float));
        s.h = 1;
        s.first = i;
        s.last = i + 1;
        s.reused = i == 2;
    }
    VkWorkspace bound;
    TEST_CHECK(plan.bind(bound, &pool) && bound.usage.segments == 1);
    {
        // The recorder can bind a later output before its aliasing input.
        auto y = bound.view(VkWorkspace::Conv);
        auto x = bound.view(VkWorkspace::InputNorm);
        TEST_CHECK(x.buffer_offset() == 2 * page && y.buffer_offset() == x.buffer_offset());
        TEST_CHECK(!x.refcount && !y.refcount && x.data != y.data && !x.data->access_flags);
        TEST_CHECK((y.data->access_flags & VK_ACCESS_SHADER_WRITE_BIT) && (y.data->stage_flags & VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT));
        TEST_CHECK(bound.view(VkWorkspace::Fused, 2 * page + 1).empty());
    }
    bound.clear();
    auto* pin = pool.fastMalloc(page);
    TEST_CHECK(pin);
    pool.fastFree(first);
    auto over_budget = plan;
    // The initial three-page tensor expires before two simultaneous
    // two-page tensors. The holes could supply 3 + 2 pages, but the
    // contiguous plan admitted only four. Reject before acquiring either.
    auto& initial = over_budget.slices[0];
    initial.bytes = 3 * page;
    initial.w = static_cast<int>(initial.bytes / sizeof(float));
    initial.last = initial.first;
    const auto available = pool.usage();
    TEST_CHECK(available.free_bytes == 5 * page && available.largest_free_bytes == 3 * page);
    VkWorkspace rejected;
    TEST_CHECK(!over_budget.bind(rejected, &pool) && rejected.usage.planned_bytes == over_budget.bytes
               && !rejected.usage.bound_bytes && !rejected.usage.segments);
    TEST_CHECK(pool.usage().suballocations == available.suballocations && pool.usage().free_bytes == available.free_bytes);
    {
        TEST_CHECK(plan.bind(bound, &pool) && bound.usage.segments == 2 && bound.usage.bound_bytes == plan.bytes);
        auto late = bound.view(VkWorkspace::Conv);
        auto a = bound.view(VkWorkspace::InputNorm);
        auto b = bound.view(VkWorkspace::Fused);
        TEST_CHECK(!late.refcount && a.data != late.data && a.buffer_offset() == late.buffer_offset());
        TEST_CHECK(late.data->access_flags & VK_ACCESS_SHADER_WRITE_BIT);
        TEST_CHECK(a.buffer_offset() + a.buffer_capacity() <= b.buffer_offset() || b.buffer_offset() + b.buffer_capacity() <= a.buffer_offset());
        pool.fastFree(pin);
        const auto old = pool.usage();
        TEST_CHECK(pool.reserve(7 * page) && pool.usage().retired_bytes == old.physical_bytes);
        TEST_CHECK(bound.view(VkWorkspace::Fused).buffer() == b.buffer());
    }
    bound.clear();
    TEST_CHECK(!pool.usage().retired_bytes && !pool.usage().live_bytes);
    pool.clear();
    return 0;
}

static int test_delta_segments(VkGraphAllocator& pool, size_t page)
{
    // Scale the 512-row DeltaNet geometry down to pages. The 256-page
    // Expert output expires separately from the 193 + 128 + 64 live set.
    VkWorkspacePlan plan;
    plan.bytes = 385 * page;
    plan.alignment = page;
    plan.slices.resize(VkWorkspace::MoeSlotCount);
    auto add = [&](VkWorkspace::Slot slot, size_t pages, uint32_t first, uint32_t last) {
        auto& s = plan.slices[slot];
        s.bytes = pages * page;
        s.w = static_cast<int>(s.bytes / sizeof(float));
        s.h = 1;
        s.first = first;
        s.last = last;
    };
    add(VkWorkspace::PleKeyNorm, 128, 0, 0);
    add(VkWorkspace::PleGated, 128, 0, 0);
    add(VkWorkspace::Fused, 193, 1, 3);
    add(VkWorkspace::Conv, 128, 2, 3);
    add(VkWorkspace::Attended, 64, 3, 4);
    add(VkWorkspace::Routes, 1, 6, 10);
    add(VkWorkspace::ExpertIntermediate, 64, 8, 9);
    add(VkWorkspace::ExpertOutputs, 256, 9, 10);

    TEST_CHECK(pool.reserve(386 * page));
    auto* first = pool.fastMalloc(257 * page);
    auto* pin = pool.fastMalloc(page);
    auto* second = pool.fastMalloc(128 * page);
    TEST_CHECK(first && pin && second);
    pool.fastFree(first);
    const auto before = pool.usage();
    TEST_CHECK(pool.can_fit(257 * page) && !pool.can_fit(257 * page + 1));
    VkWorkspace failed;
    TEST_CHECK(!plan.bind(failed, &pool) && !failed.usage.bound_bytes);
    TEST_CHECK(pool.usage().suballocations == before.suballocations + 1 && pool.usage().free_bytes == before.free_bytes);
    pool.fastFree(second);
    {
        // Grow the first segment by just one page. Opening a third
        // segment for Attended would exceed the admitted parent.
        VkWorkspace bound;
        TEST_CHECK(plan.bind(bound, &pool) && bound.usage.segments == 2 && bound.usage.bound_bytes == plan.bytes);
        TEST_CHECK(!pool.usage().free_bytes && pool.usage().physical_bytes == before.physical_bytes);
        auto fused = bound.view(VkWorkspace::Fused);
        auto recurrent = bound.view(VkWorkspace::Attended);
        auto conv = bound.view(VkWorkspace::Conv);
        auto expert = bound.view(VkWorkspace::ExpertOutputs);
        TEST_CHECK(fused.buffer_offset() == expert.buffer_offset() && (fused.data->access_flags & VK_ACCESS_SHADER_WRITE_BIT));
        TEST_CHECK(fused.buffer_offset() + fused.buffer_capacity() == recurrent.buffer_offset());
        TEST_CHECK(recurrent.buffer_offset() + recurrent.buffer_capacity() == pin->offset);
        TEST_CHECK(conv.buffer_offset() == pin->offset + page);
        TEST_CHECK(bound.view(VkWorkspace::Routes).buffer_offset() >= expert.buffer_offset() + expert.buffer_capacity());
        TEST_CHECK(bound.view(VkWorkspace::PleKeyNorm).buffer_offset() != bound.view(VkWorkspace::PleGated).buffer_offset());
    }
    pool.fastFree(pin);
    TEST_CHECK(pool.usage().largest_free_bytes == 386 * page);
    pool.clear();
    return 0;
}

static int test_cm2_scratch(VulkanContext& context)
{
    auto* kv = context.kv_allocator();
    const uint64_t initial = kv->usage().live_bytes;
    ncnn::VkCompute cmd(context.device());
    ncnn::Option opt = make_vk_opt(context);
    opt.blob_vkallocator = kv;
    opt.staging_vkallocator = context.staging_allocator();

    // Record a round trip, then grow the scratch before submitting the copies.
    ncnn::Mat input(1024, sizeof(float));
    input.fill(3.0f);
    ncnn::Mat output;
    auto small = context.cm2_scratch(cmd, input.w, 0, sizeof(float));
    TEST_CHECK(!small.empty());
    const uint64_t bytes = small.buffer_capacity();
    cmd.record_clone(input, small, opt);
    cmd.record_clone(small, output, opt);
    small.release();

    auto large = context.cm2_scratch(cmd, 1024, 16, sizeof(uint16_t));
    TEST_CHECK(!large.empty() && kv->usage().live_bytes == initial + bytes + large.buffer_capacity());
    TEST_CHECK(submit_wait(cmd, context.device()) == 0);
    TEST_CHECK(!output.empty() && output[0] == 3.0f && output[input.w - 1] == 3.0f);
    TEST_CHECK(kv->usage().live_bytes == initial + large.buffer_capacity());

    // Discarding a recording must also release its old scratch.
    TEST_CHECK(cmd.reset() == 0);
    large.release();
    TEST_CHECK(!context.cm2_scratch(cmd, 1024, 16, sizeof(uint16_t)).empty());
    auto next = context.cm2_scratch(cmd, 1024, 32, sizeof(uint16_t));
    TEST_CHECK(!next.empty() && cmd.reset() == 0);
    TEST_CHECK(kv->usage().live_bytes == initial + next.buffer_capacity());
    return 0;
}

static int test_pools(uint32_t device)
{
    CompiledModel model;
    model.vulkan_runtime = create_vulkan_runtime();
    auto context = VulkanContext::acquire(device, model.vulkan_runtime, model.opt.optimization_flags);
    TEST_CHECK(context);
    TEST_CHECK(test_cm2_scratch(*context) == 0);
    VkGraphAllocator pool(context->device());
    TEST_CHECK(test_ffn_workspace(pool, context->device()->info.buffer_offset_alignment()) == 0);
    const size_t page = std::max<size_t>(graph_page_size, context->device()->info.buffer_offset_alignment());
    {
        // Reuse complete pages of an idle preparation block, even if
        // preparation left a non-page-aligned tail.
        VkGraphAllocator prepared(context->device());
        auto* prep = prepared.fastMalloc(16 * page + 1);
        TEST_CHECK(prep);
        prepared.fastFree(prep);
        const auto physical = prepared.usage().physical_bytes;
        TEST_CHECK(prepared.reserve(16 * page));
        TEST_CHECK(prepared.usage().physical_bytes == physical && prepared.usage().free_bytes % page == 0);
    }
    TEST_CHECK(test_qsa_workspace_budget() == 0);
    TEST_CHECK(test_sdpa_budget() == 0);
    TEST_CHECK(test_sdpa_scratch(pool, page) == 0);
    TEST_CHECK(test_segmented_workspace(pool, page) == 0);
    TEST_CHECK(test_delta_segments(pool, page) == 0);
    TEST_CHECK(pool.reserve(page * 16 - 1));
    const auto baseline = pool.usage();
    TEST_CHECK(baseline.reserved_compute_bytes == page * 16 && baseline.page_bytes == page && baseline.page_index_bytes);
    auto* small = pool.fastMalloc(32);
    auto* large = pool.fastMalloc(page + 1);
    TEST_CHECK(small && large && large->offset % page == 0 && large->capacity <= 2 * page);
    const auto split = pool.usage();
    TEST_CHECK(split.page_padding_bytes == 2 * page - large->capacity && split.peak_page_padding_bytes == split.page_padding_bytes);
    TEST_CHECK(split.live_bytes == small->capacity + 2 * page && split.live_bytes + split.free_bytes == baseline.free_bytes);
    pool.fastFree(small);
    pool.fastFree(large);
    TEST_CHECK(!pool.usage().page_padding_bytes && pool.usage().largest_free_bytes == baseline.free_bytes);
    pool.clear();
    const size_t unit = 65536;
    {
        // A short-lived exact fit must not strand session state in the middle
        // of the workspace. Retiring a block must still wait for both states.
        TEST_CHECK(pool.reserve(6 * unit));
        auto* state = pool.state_allocator();
        auto* hole = pool.fastMalloc(unit);
        auto* scratch = pool.fastMalloc(unit);
        auto* first = state->fastMalloc(unit);
        TEST_CHECK(hole && scratch && first);
        pool.fastFree(hole);
        auto* second = state->fastMalloc(unit);
        TEST_CHECK(second && first->buffer == scratch->buffer && second->buffer == first->buffer);
        TEST_CHECK(first->offset == 5 * unit && second->offset == 4 * unit);
        pool.fastFree(scratch);
        TEST_CHECK(pool.usage().largest_free_bytes == 4 * unit && pool.usage().free_bytes == 4 * unit);
        const auto original = pool.usage().physical_bytes;
        TEST_CHECK(pool.reserve(8 * unit));
        state->fastFree(first);
        TEST_CHECK(pool.usage().retired_bytes == original && !state->fastMalloc(8 * unit + 1));
        state->fastFree(second);
        TEST_CHECK(!pool.usage().retired_bytes && pool.usage().reclaimed_bytes == original);
        pool.clear();
    }

    {
        // Late readers can finish out of generation order. A span ID
        // can be reused in each generation without aliasing its storage.
        ncnn::VkBufferMemory* held[3];
        uint64_t padding = 0;
        for (size_t i = 0; i < 3; ++i)
        {
            TEST_CHECK(pool.reserve((16 + i) * page));
            held[i] = pool.fastMalloc(page + 1);
            TEST_CHECK(held[i]);
            padding += 2 * page - held[i]->capacity;
        }
        const auto generations = pool.usage();
        TEST_CHECK(generations.retired_bytes && generations.page_padding_bytes == padding);
        pool.fastFree(held[1]);
        TEST_CHECK(pool.usage().retired_bytes && pool.usage().retired_bytes < generations.retired_bytes);
        pool.fastFree(held[0]);
        const auto current = pool.usage();
        TEST_CHECK(!current.retired_bytes && current.reclaimed_bytes == generations.retired_bytes);
        TEST_CHECK(current.page_padding_bytes == 2 * page - held[2]->capacity && current.free_bytes == 16 * page);
        pool.fastFree(held[2]);
        TEST_CHECK(pool.usage().largest_free_bytes == 18 * page);
        pool.clear();
    }
    TEST_CHECK(pool.reserve(4 * unit));
    TEST_CHECK(pool.usage().peak_live_bytes == 0 && pool.usage().suballocations == 0);
    ncnn::VkBufferMemory* parts[4];
    for (auto& part : parts)
    {
        part = pool.fastMalloc(unit);
        TEST_CHECK(part);
    }
    pool.fastFree(parts[0]);
    pool.fastFree(parts[2]);
    const auto fragmented = pool.usage();
    TEST_CHECK(fragmented.live_bytes == unit * 2 && fragmented.peak_live_bytes == unit * 4);
    TEST_CHECK(fragmented.largest_free_bytes == unit && !pool.fastMalloc(unit + 1));
    TEST_CHECK(fragmented.free_bytes == 2 * unit && fragmented.suballocations == 4);
    // Two disjoint holes fit the ordinary UpDown tensors but not one range.
    {
        VkFfnPlan plan;
        TEST_CHECK(plan.create(unit, unit / sizeof(float), false, true));
        std::vector<ncnn::VkMat> retained;
        VkFfnWorkspace packed;
        QnkExpert_vulkan::PhaseScratch ps;
        TEST_CHECK(!plan.bind(&pool, packed, ps, retained) && retained.empty());
        TEST_CHECK(pool.usage().suballocations == fragmented.suballocations);
        ps.gate_gpu.create(unit / sizeof(float), 1, sizeof(float), &pool);
        ps.intermediate_gpu.create(unit / sizeof(float), 1, sizeof(float), &pool);
        TEST_CHECK(!ps.gate_gpu.empty() && !ps.intermediate_gpu.empty() && !pool.usage().free_bytes);
    }
    VkGraphGrowth growth;
    TEST_CHECK(pool.get_growth(6 * unit, growth));
    TEST_CHECK(growth.current_bytes == fragmented.physical_bytes);
    TEST_CHECK(growth.required_bytes >= growth.current_bytes + 6 * unit);
    TEST_CHECK(!pool.reserve(6 * unit, growth.required_bytes - 1));
    TEST_CHECK(pool.usage().physical_bytes == fragmented.physical_bytes && !pool.usage().retired_bytes);
    TEST_CHECK(pool.reserve(6 * unit, growth.required_bytes));
    const auto grown = pool.usage();
    TEST_CHECK(grown.reserved_compute_bytes == 6 * unit);
    TEST_CHECK(grown.physical_bytes >= unit * 10 && grown.suballocations == fragmented.suballocations + 2);
    TEST_CHECK(grown.free_bytes == 6 * unit); // Exclude idle holes in the retired block.
    TEST_CHECK(grown.peak_live_bytes == unit * 4 && grown.live_bytes == unit * 2);
    TEST_CHECK(grown.retired_bytes == fragmented.physical_bytes && grown.peak_physical_bytes == grown.physical_bytes);
    auto* full = pool.fastMalloc(6 * unit);
    TEST_CHECK(full && !pool.fastMalloc(1));
    pool.fastFree(full);
    pool.fastFree(parts[1]);
    TEST_CHECK(pool.usage().retired_bytes == fragmented.physical_bytes);
    pool.fastFree(parts[3]);
    const auto drained = pool.usage();
    TEST_CHECK(!drained.retired_bytes && drained.reclaimed_bytes == fragmented.physical_bytes);
    TEST_CHECK(drained.physical_bytes == grown.physical_bytes - fragmented.physical_bytes);
    TEST_CHECK(drained.peak_physical_bytes == grown.physical_bytes);
    TEST_CHECK(pool.usage().live_bytes == 0 && pool.usage().largest_free_bytes == unit * 6);
    TEST_CHECK(pool.get_growth(8 * unit, growth));
    TEST_CHECK(growth.required_bytes < growth.current_bytes + 8 * unit);
    TEST_CHECK(pool.reserve(8 * unit, growth.required_bytes));
    TEST_CHECK(pool.usage().peak_physical_bytes == grown.physical_bytes);
    TEST_CHECK(pool.usage().reclaimed_bytes == grown.physical_bytes);
    pool.clear();
    TEST_CHECK(pool.usage().peak_live_bytes == 0 && pool.usage().physical_bytes == 0);

    // A different execution borrows the old block between quote and reserve.
    TEST_CHECK(pool.reserve(4 * unit) && pool.get_growth(6 * unit, growth));
    TEST_CHECK(growth.new_block_bytes == growth.required_bytes);
    const uint64_t overlap = growth.current_bytes + growth.new_block_bytes;
    const uint64_t tight = growth.required_bytes;
    {
        VkWorkspacePlan plan;
        plan.bytes = unit;
        VkWorkspace late;
        TEST_CHECK(plan.bind(late, &pool) && !pool.reserve(6 * unit, tight));
        TEST_CHECK(pool.usage().live_bytes == unit && !pool.usage().retired_bytes);
        TEST_CHECK(pool.reserve(6 * unit, overlap) && pool.usage().physical_bytes == overlap);
        TEST_CHECK(pool.usage().retired_bytes == growth.current_bytes);
    }
    TEST_CHECK(!pool.usage().retired_bytes && pool.usage().reclaimed_bytes == growth.current_bytes);
    TEST_CHECK(pool.usage().physical_bytes == growth.required_bytes);
    pool.clear();

    // Keep a real command operand alive through its fence and an extra reader
    // past the fence. Neither the submission nor completion is a free event.
    TEST_CHECK(pool.reserve(4 * unit));
    {
        ncnn::VkMat staging, operand;
        TEST_CHECK(prepare_staging_batch(staging, 1, 256, context->staging_allocator()));
        std::fill_n(static_cast<float*>(staging.mapped_ptr()), 256, 1.f);
        ncnn::VkCompute command(context->device());
        auto opt = make_vk_opt(*context);
        opt.blob_vkallocator = &pool;
        TEST_CHECK(record_mapped_upload(staging, operand, command, opt));
        ncnn::VkMat reader = operand;
        TEST_CHECK(command.submit() == 0);
        const bool enlarged = pool.reserve(6 * unit);
        TEST_CHECK(wait_cmd(command, context->device()) == 0);
        TEST_CHECK(enlarged && pool.usage().retired_bytes >= 4 * unit);
        operand.release();
        TEST_CHECK(pool.usage().retired_bytes >= 4 * unit);
        reader.release();
    }
    TEST_CHECK(!pool.usage().retired_bytes && pool.usage().reclaimed_bytes >= 4 * unit);
    pool.clear();

    // Clear disarms outstanding headers in the current and retired
    // generations. Late releases must leave a newly admitted block intact.
    TEST_CHECK(pool.reserve(2 * unit));
    auto* old = pool.fastMalloc(page);
    TEST_CHECK(old && pool.reserve(4 * unit));
    auto* first_live = pool.fastMalloc(page);
    auto* middle = pool.fastMalloc(page);
    auto* last_live = pool.fastMalloc(page);
    TEST_CHECK(first_live && middle && last_live);
    pool.fastFree(middle);
    pool.clear();
    TEST_CHECK(pool.reserve(4 * unit));
    pool.fastFree(first_live);
    pool.fastFree(old);
    pool.fastFree(last_live);
    TEST_CHECK(!pool.usage().live_bytes && pool.usage().largest_free_bytes == 4 * unit);
    pool.clear();

    // A missing second device must fail preflight before either pool grows.
    auto& devices = model.memory_plan.gpu_devices;
    const uint64_t mb = 1024 * 1024;
    devices.push_back(GpuResourcePlan({device, context->device()->get_heap_budget() * mb, context->device()->get_heap_usage() * mb}, 1));
    GraphResources graph;
    ModelGraphMemoryPlan next;
    next.prefill.devices = {{device, 2 * unit}, {device + 1, unit}};
    bool allocation_started = false;
    const auto missing = graph.reserve(model, next, allocation_started, &devices);
    TEST_CHECK(!missing && !allocation_started && missing.error().code == ErrorCode::InternalError);
    TEST_CHECK(!devices[0].allocated_execution_size && !context->blob_allocator()->usage().reserved_compute_bytes);
    next.prefill.devices.pop_back();
    TEST_CHECK(graph.reserve(model, next, allocation_started, &devices) && allocation_started);
    TEST_CHECK(devices[0].allocated_execution_size == context->blob_allocator()->usage().physical_bytes);

    // The ActivationBuffer retains a slot even after the VkMat view goes away.
    VkHostOutput output;
    ActivationBuffer first, second, third;
    ncnn::VkMat view;
    TEST_CHECK(output.prepare(context, 1, 256, unit, view, first));
    view.release();
    TEST_CHECK(output.prepare(context, 1, 256, unit, view, second));
    view.release();
    const uint64_t retained = output.allocated_bytes();
    TEST_CHECK(output.borrowed_slots() == 2 && retained >= 2 * 256 * sizeof(float));
    TEST_CHECK(!output.prepare(context, 1, 256, unit, view, third));
    first.clear();
    TEST_CHECK(output.borrowed_slots() == 1 && output.prepare(context, 1, 256, unit, view, third));
    TEST_CHECK(output.allocated_bytes() == retained && output.borrowed_slots() == 2);

    // Build the two state layouts using the actual device KV allocator.
    add_attention(model.net, AttentionKind::Standard);
    add_attention(model.net, AttentionKind::Standard);
    for (auto& layer : model.net.layer_plans)
    {
        layer.attention_backend = ExecutionBackend::Vulkan;
        layer.vulkan_device_index = device;
    }
    model.net.layer_plans[0].attention.sliding_window = 8;
    auto& attention = model.net.layer_plans[1].attention;
    attention.flags = AttentionBlockQsa;
    attention.index_head_dimension = 4;
    attention.compression_ratio = 4;
    auto& resources = model.graph_resources;
    resources = std::make_shared<GraphResources>();
    resources->plan.prefill_rows = 8;
    resources->plan.context_tokens = 16;
    resources->plan.session_state.push_back({device, 1024 + 832});

    SessionState state;
    state.layers.resize(2);
    auto* kv = context->kv_allocator();
    const auto initial = kv->usage();
    auto& ring = state.layers[0].vulkan_attention_cache;
    ring = std::make_shared<AttentionCache_vulkan>();
    ring->key.create(4, 32, sizeof(float), kv);
    ring->value.create(4, 32, sizeof(float), kv);
    auto& qsa = state.layers[1].qsa_device_state;
    qsa = QsaCache_vulkan::create(context, attention, 16);
    TEST_CHECK(qsa && qsa->capacity == 16);
    state.layers[1].device_allocated_size = qsa->allocated_bytes();
    state.layers[1].token_count = 15;
    qsa->pooled_blocks = 2;
    auto snapshot = MemorySnapshot::capture(model, state);
    TEST_CHECK(snapshot && snapshot.value().devices.size() == 1 && snapshot.value().objects.size() == 2);
    const auto& objects = snapshot.value().objects;
    TEST_CHECK(objects[0].planned_bytes == 1024 && objects[0].kv_bytes == 1024);
    TEST_CHECK(objects[1].planned_bytes == 832 && objects[1].kv_bytes == 832);
    TEST_CHECK(objects[1].snapshot_payload_bytes == 752);
    TEST_CHECK(!objects[0].graph_bytes && !objects[1].graph_bytes);
    TEST_CHECK(snapshot.value().devices[0].planned_kv_bytes == 1856);
    const auto& actual = snapshot.value().devices[0].kv;
    TEST_CHECK(actual.live_bytes >= initial.live_bytes + 1856 && actual.suballocations == initial.suballocations + 6);
    auto previous = qsa;
    qsa = QsaCache_vulkan::create(context, attention, 17);
    TEST_CHECK(qsa && qsa->capacity == 32 && qsa->allocated_bytes() == 1664);
    const auto both = kv->usage();
    TEST_CHECK(both.live_bytes >= actual.live_bytes + 1664 && both.suballocations == actual.suballocations + 4);
    previous.reset();
    TEST_CHECK(kv->usage().live_bytes < both.live_bytes);
    TEST_CHECK(!QsaCache_vulkan::create(context, attention, UINT64_MAX));
    TEST_CHECK(kv->usage().suballocations == both.suballocations);
    state.layers.clear();
    TEST_CHECK(kv->usage().live_bytes == initial.live_bytes);

    // A partial compression block requires score scratch but has no pooled row.
    attention.compression_ratio = 6;
    attention.kv_cache_dtype = DType::BFloat16;
    attention.index_head_dimension = 5;
    QsaCacheLayout layout;
    TEST_CHECK(layout.init(attention, 512));
    TEST_CHECK(layout.pooled_keys.rows == 85 && layout.index_raw.words_per_row == 5);
    TEST_CHECK(layout.pooled_keys.bytes() == 1712);
    CompiledModel gated;
    gated.net.layer_plans.push_back(model.net.layer_plans[1]);
    TEST_CHECK(gated_residual_resources(gated, device).session_state_size == 2 * layout.bytes());
    auto packed = QsaCache_vulkan::create(context, attention, 512);
    TEST_CHECK(packed && packed->keys.w == 2 && packed->values.w == 2 && packed->index_raw.w == 5);
    TEST_CHECK(packed->pooled_keys.h == 85 && packed->allocated_bytes() == layout.bytes());
    return 0;
}
#endif

} // namespace moe
} // namespace ncnn

int main()
{
    TEST_CHECK(ncnn::moe::test_page_index() == 0);
    TEST_CHECK(ncnn::moe::test_host_budget() == 0);
    TEST_CHECK(ncnn::moe::test_resource_budget() == 0);
    TEST_CHECK(ncnn::moe::test_qsa_layout() == 0);
    TEST_CHECK(ncnn::moe::test_memory_snapshot() == 0);
#if NCNN_MOE_WITH_VULKAN
    for (const auto& gpu : ncnn::moe::get_gpu_infos())
        if (gpu.compute_queue_count != 0 && gpu.heap_available != 0)
            TEST_CHECK(ncnn::moe::test_pools(gpu.device_index) == 0);
#endif
    return 0;
}
