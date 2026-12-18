#include "testutil.h"

#include "kernels/bfloat16.h"
#include "kernels/mxfp4.h"
#include "ncnn/moe/compat.h"
#include "ncnn/moe/option.h"
#include "ncnn/moe/types.h"
#include "storage/expertcache.h"
#include "storage/expertresidency.h"
#include "storage/mappedfile.h"

#include <stdint.h>
#include <stdio.h>
#include <string.h>

#if !defined(_WIN32)
#include <sys/time.h>
#include <unistd.h>
#endif

#include <limits>
#include <memory>
#include <string>
#include <vector>

namespace ncnn {
namespace moe {

struct CacheTestDir
{
    std::string dir;

    bool init(const char* prefix)
    {
        dir = test_make_temp_dir(prefix);
        return !dir.empty();
    }

    void cleanup()
    {
        if (!dir.empty())
        {
            test_remove_temp_dir(dir);
            dir.clear();
        }
    }
};

static bool write_binary_file(const std::string& path, const void* data, size_t size)
{
    FILE* file = fopen(path.c_str(), "wb");
    if (!file)
        return false;
    const bool ok = size == 0 || fwrite(data, 1, size, file) == size;
    fclose(file);
    return ok;
}

static int test_file_cleanup_and_timestamps()
{
    CacheTestDir fixture;
    TEST_CHECK(fixture.init("ncnn_moe_files_"));
    const FilePath root(fixture.dir);
    const FilePath tree = root / "tree";
    const FilePath media = root / "media";
    const FilePath frame = media / "frame.bmp";
    TEST_CHECK(fs_create_directory(tree) && fs_create_directory(media));
    TEST_CHECK(write_binary_file(frame.string(), "a", 1));
    TEST_CHECK(write_binary_file((tree / "regular").string(), "b", 1));
    TEST_CHECK(!fs_remove_all(FilePath(frame.string() + "/")) && fs_is_regular_file(frame));
    TEST_CHECK(!fs_remove_all(tree / ".") && fs_is_regular_file(tree / "regular"));
#if !defined(_WIN32)
    // All links and their targets are confined to the new test fixture.
    TEST_CHECK(symlink("../media", (tree / "images").c_str()) == 0);
    TEST_CHECK(symlink("../missing", (tree / "dangling").c_str()) == 0);
    const FilePath alias = root / "alias";
    TEST_CHECK(symlink("media", alias.c_str()) == 0);
    TEST_CHECK(fs_remove_all(FilePath(alias.string() + "/")));
    TEST_CHECK(!fs_exists(alias) && fs_is_regular_file(frame));
#endif
    TEST_CHECK(fs_remove_all(tree));
    TEST_CHECK(!fs_exists(tree) && fs_is_regular_file(frame));
    TEST_CHECK(fs_remove_all(tree));
#if !defined(_WIN32)
    // Replacing a same-size frame within one second must invalidate its cache key.
    struct timeval times[2] = {{1700000000, 0}, {1700000000, 100000}};
    TEST_CHECK(utimes(frame.c_str(), times) == 0);
    uint64_t first = 0;
    TEST_CHECK(fs_last_write_time(frame, &first));
    TEST_CHECK(write_binary_file(frame.string(), "b", 1));
    times[1].tv_usec = 900000;
    TEST_CHECK(utimes(frame.c_str(), times) == 0);
    uint64_t second = 0;
    TEST_CHECK(fs_last_write_time(frame, &second));
    TEST_CHECK(second > first);
#endif
    fixture.cleanup();
    return 0;
}

static TensorData make_mapped_bf16_tensor(uint32_t rows, uint32_t cols, float base_value)
{
    auto storage = std::make_shared<std::vector<uint16_t>>(static_cast<size_t>(rows) * cols);
    for (size_t i = 0; i < storage->size(); ++i)
        (*storage)[i] = float_to_bfloat16(base_value + static_cast<float>(i));

    TensorData tensor;
    tensor.dtype = DType::BFloat16;
    tensor.shape.push_back(rows);
    tensor.shape.push_back(cols);
    tensor.mapped_data = std::shared_ptr<const uint8_t>(storage, reinterpret_cast<const uint8_t*>(storage->data()));
    tensor.mapped_size = storage->size() * sizeof(uint16_t);
    return tensor;
}

static int test_aligned_file_read()
{
    FileReadRange range{};
    const uint64_t base = UINT64_C(5) << 30;
    TEST_CHECK(range.init(base + 4093, 7, 4096, 1));
    TEST_CHECK(range.aligned_offset == base && range.prefix_size == 4093 && range.request_size == 4100);
    TEST_CHECK(range.init(base + 4093, 7, 4096, 512));
    TEST_CHECK(range.required_size() == 4100 && range.payload_size == 7 && range.request_size == 4608);
    TEST_CHECK(range.init(base + 65536, 65536, 65536, 65536));
    TEST_CHECK(range.aligned_offset == base + 65536 && range.prefix_size == 0 && range.request_size == 65536);
    TEST_CHECK(range.init(base + 65535, 2, 65536, 65536));
    TEST_CHECK(range.prefix_size == 65535 && range.required_size() == 65537 && range.request_size == 131072);
    TEST_CHECK(!range.init(0, 1, 0, 512));
    TEST_CHECK(!range.init(0, 1, 512, 0));
    TEST_CHECK(!range.init(1, 0, 1, 1));
    TEST_CHECK(!range.init(UINT64_MAX - 1, 2, 1, 1));
    TEST_CHECK(!range.init(UINT64_MAX - 1, 1, 4096, 4096));
    TEST_CHECK(range.init(UINT64_MAX - 1, 1, 4096, 1));
    return 0;
}

static int test_mapped_file_range_and_share()
{
    CacheTestDir tmp;
    TEST_CHECK(tmp.init("ncnn_moe_mapped_"));

    const std::string bin_path = tmp.dir + "/slice.bin";
    std::vector<uint8_t> raw(65536 + 23);
    for (size_t i = 0; i < raw.size(); ++i)
        raw[i] = static_cast<uint8_t>((i * 13 + i / 4096 + 5) & 0xffu);
    TEST_CHECK(write_binary_file(bin_path, raw.data(), raw.size()));

    Result<std::shared_ptr<MappedFileRange>> range_res = MappedFileRange::open(bin_path, 64, 96);
    TEST_CHECK(static_cast<bool>(range_res));
    const std::shared_ptr<MappedFileRange>& range = range_res.value();
    TEST_CHECK(range->size() == 96);
    range->prefault();
    TEST_CHECK(memcmp(range->data(), raw.data() + 64, 96) == 0);

    MxFp4ByteBuffer shared_bytes = range->share_bytes();
    TEST_CHECK(shared_bytes.size() == 96);
    TEST_CHECK(memcmp(shared_bytes.data(), raw.data() + 64, 96) == 0);

    std::shared_ptr<const uint8_t> shared_ptr = range->share_data();
    TEST_CHECK(static_cast<bool>(shared_ptr));
    TEST_CHECK(memcmp(shared_ptr.get(), raw.data() + 64, 96) == 0);

    const auto cross_page = MappedFileRange::open(bin_path, 65535, 24);
    TEST_CHECK(cross_page && memcmp(cross_page.value()->data(), raw.data() + 65535, 24) == 0);
    const auto tail = MappedFileRange::open(bin_path, 65539, 20);
    TEST_CHECK(tail && memcmp(tail.value()->data(), raw.data() + 65539, 20) == 0);
    Result<std::shared_ptr<MappedFileRange>> bad_range = MappedFileRange::open(bin_path, 65539, 21);
    TEST_CHECK(!bad_range);

    tmp.cleanup();
    return 0;
}

static int test_expert_cache_bfloat16_and_read_ahead()
{
    const TensorData gu1 = make_mapped_bf16_tensor(2, 2, 1.0f);
    const TensorData dn1 = make_mapped_bf16_tensor(2, 2, 5.0f);
    const TensorData gu2 = make_mapped_bf16_tensor(2, 2, 9.0f);
    const TensorData dn2 = make_mapped_bf16_tensor(2, 2, 13.0f);
    const TensorData gu3 = make_mapped_bf16_tensor(2, 2, 17.0f);
    const TensorData dn3 = make_mapped_bf16_tensor(2, 2, 21.0f);
    static const uint64_t pair_size = 16;

    // Mmap mode keeps file-backed pointers without extra BF16 vector copies.
    ExpertCache mapped_cache(pair_size, 0, {}, ExpertIoMode::Mmap);
    Result<ExpertCacheLease> mapped = mapped_cache.acquire_pair(gu1, dn1);
    TEST_CHECK(static_cast<bool>(mapped));
    TEST_CHECK(static_cast<bool>(mapped.value().gate_up->mapped_data));
    TEST_CHECK(mapped.value().gate_up->bfloat16_data.empty());
    TEST_CHECK_NEAR(bfloat16_to_float(mapped.value().gate_up->bfloat16_values()[2]), 3.0f, 0.0f);

    const std::string key1 = ExpertCache::make_pair_key(gu1, dn1);
    TEST_CHECK(mapped_cache.is_ready(gu1, dn1, key1));
    Result<ExpertCacheLease> hit = mapped_cache.acquire_pair(gu1, dn1, std::numeric_limits<uint32_t>::max(), key1);
    TEST_CHECK(static_cast<bool>(hit));
    const ExpertCacheStatistics mstats = mapped_cache.statistics();
    TEST_CHECK(mstats.misses == 1);
    TEST_CHECK(mstats.hits == 1);
    TEST_CHECK(mstats.bytes_read == pair_size);
    TEST_CHECK(mstats.resident_size == pair_size);

    // Buffered mode copies payload into bfloat16_data.
    ExpertCache copied_cache(pair_size);
    Result<ExpertCacheLease> copied = copied_cache.acquire_pair(gu1, dn1);
    TEST_CHECK(static_cast<bool>(copied));
    TEST_CHECK(!copied.value().gate_up->mapped_data);
    TEST_CHECK(copied.value().gate_up->bfloat16_data.size() == 4);
    TEST_CHECK_NEAR(bfloat16_to_float(copied.value().down->bfloat16_values()[3]), 8.0f, 0.0f);

    // Capacity-bounded read-ahead admits prefix fitting capacity and pins leases cleanly.
    const std::string key2 = ExpertCache::make_pair_key(gu2, dn2);
    const std::string key3 = ExpertCache::make_pair_key(gu3, dn3);
    std::vector<ExpertCachePairRequest> requests(3);
    requests[0].gate_up = &gu1;
    requests[0].down = &dn1;
    requests[0].residency_group = 0;
    requests[0].prepared_key = key1;
    requests[1].gate_up = &gu2;
    requests[1].down = &dn2;
    requests[1].residency_group = 0;
    requests[1].prepared_key = key2;
    requests[2].gate_up = &gu3;
    requests[2].down = &dn3;
    requests[2].residency_group = 0;
    requests[2].prepared_key = key3;

    ExpertCache ahead_cache(pair_size * 2);
    Result<size_t> queued = ahead_cache.request_pairs(requests);
    TEST_CHECK(static_cast<bool>(queued));
    TEST_CHECK(queued.value() == 2);
    ahead_cache.wait_for_background_work();
    TEST_CHECK(ahead_cache.is_ready(gu1, dn1, key1));
    TEST_CHECK(ahead_cache.is_ready(gu2, dn2, key2));
    TEST_CHECK(!ahead_cache.is_ready(gu3, dn3, key3));

    std::vector<ExpertCachePairRequest> first_two(requests.begin(), requests.begin() + 2);
    std::vector<ExpertCacheLease> pinned(2);
    Result<bool> pinned_ready = ahead_cache.try_acquire_ready_pairs(first_two, pinned);
    TEST_CHECK(static_cast<bool>(pinned_ready) && pinned_ready.value());

    // Capacity is held by pinned leases, so admitting the third request returns 0 without waiting.
    std::vector<ExpertCachePairRequest> last_one(requests.begin() + 2, requests.end());
    Result<size_t> blocked = ahead_cache.request_pairs(last_one);
    TEST_CHECK(static_cast<bool>(blocked) && blocked.value() == 0);

    pinned.clear();
    Result<ExpertCacheLease> evicted_admit = ahead_cache.acquire_pair(gu3, dn3, 0, key3);
    TEST_CHECK(static_cast<bool>(evicted_admit));
    TEST_CHECK(ahead_cache.statistics().evictions >= 1);

    return 0;
}

static int test_expert_cache_file_backed_mxfp4_and_residency()
{
    CacheTestDir tmp;
    TEST_CHECK(tmp.init("ncnn_moe_mxfp4_cache_"));

    const std::string blocks_path = tmp.dir + "/blocks.bin";
    const std::string scales_path = tmp.dir + "/scales.bin";
    std::vector<uint8_t> blocks(64 * 16 + 32 * 16);
    std::vector<uint8_t> scales(64 + 32);
    for (size_t i = 0; i < blocks.size(); ++i)
        blocks[i] = static_cast<uint8_t>((i * 7 + 1) & 0xffu);
    for (size_t i = 0; i < scales.size(); ++i)
        scales[i] = static_cast<uint8_t>(120 + (i % 15));
    TEST_CHECK(write_binary_file(blocks_path, blocks.data(), blocks.size()));
    TEST_CHECK(write_binary_file(scales_path, scales.data(), scales.size()));

    auto gu_storage = std::make_shared<MxFp4FileStorage>();
    gu_storage->blocks_path = blocks_path;
    gu_storage->blocks_offset = 0;
    gu_storage->blocks_size = 64 * 16;
    gu_storage->scales_path = scales_path;
    gu_storage->scales_offset = 0;
    gu_storage->scales_size = 64;

    auto dn_storage = std::make_shared<MxFp4FileStorage>();
    dn_storage->blocks_path = blocks_path;
    dn_storage->blocks_offset = 64 * 16;
    dn_storage->blocks_size = 32 * 16;
    dn_storage->scales_path = scales_path;
    dn_storage->scales_offset = 64;
    dn_storage->scales_size = 32;

    TensorData gate_up;
    gate_up.dtype = DType::MxFp4;
    gate_up.shape.push_back(64);
    gate_up.shape.push_back(32);
    gate_up.mxfp4_file_storage = gu_storage;

    TensorData down;
    down.dtype = DType::MxFp4;
    down.shape.push_back(32);
    down.shape.push_back(32);
    down.mxfp4_file_storage = dn_storage;

    TEST_CHECK(ExpertCache::is_file_backed_pair(gate_up, down));

    ExpertCache cache(4096, 1, {}, ExpertIoMode::Buffered);
    Result<ExpertCacheLease> lease_res = cache.acquire_pair(gate_up, down, 0);
    TEST_CHECK(static_cast<bool>(lease_res));
    const ExpertCacheLease& lease = lease_res.value();
    TEST_CHECK(lease.gate_up->mxfp4_blocks.size() == 64 * 16);
    TEST_CHECK(lease.gate_up->mxfp4_scales.size() == 64);
    TEST_CHECK(memcmp(lease.gate_up->mxfp4_blocks.data(), blocks.data(), 64 * 16) == 0);
    TEST_CHECK(memcmp(lease.down->mxfp4_scales.data(), scales.data() + 64, 32) == 0);

    // Residency coordinator tracks host and device copy lifetime independently via opaque tokens.
    ExpertResidencyCoordinator coordinator;
    const std::string key = ExpertCache::make_pair_key(gate_up, down);
    TEST_CHECK(!coordinator.host_resident(key));
    TEST_CHECK(!coordinator.device_resident(key));
    std::shared_ptr<const void> host_token = coordinator.register_host(key);
    std::shared_ptr<const void> dev_token = coordinator.register_device(key);
    TEST_CHECK(coordinator.host_resident(key));
    TEST_CHECK(coordinator.device_resident(key));
    host_token.reset();
    TEST_CHECK(!coordinator.host_resident(key));
    TEST_CHECK(coordinator.device_resident(key));
    dev_token.reset();
    TEST_CHECK(!coordinator.device_resident(key));

    tmp.cleanup();
    return 0;
}

static float ref_gguf_mxfp4_value(const uint8_t* block, uint32_t column)
{
    static const float table[16] = {
        0.0f,
        0.5f,
        1.0f,
        1.5f,
        2.0f,
        3.0f,
        4.0f,
        6.0f,
        -0.0f,
        -0.5f,
        -1.0f,
        -1.5f,
        -2.0f,
        -3.0f,
        -4.0f,
        -6.0f,
    };
    const uint8_t code = static_cast<uint8_t>((block[1 + column % 16] >> (column < 16 ? 0 : 4)) & 15u);
    return table[code] * ldexpf(1.0f, static_cast<int>(block[0]) - 127);
}

static int test_gguf_mxfp4_unpack_roundtrip()
{
    uint8_t source[34];
    memset(source, 0, sizeof(source));
    source[0] = 125;
    source[17] = 128;
    for (uint32_t block = 0; block < 2; ++block)
    {
        for (uint32_t column = 0; column < 16; ++column)
            source[block * 17 + 1 + column] = static_cast<uint8_t>(((column + block) % 16) | (((15 - column + block) % 16) << 4));
    }

    uint8_t blocks[32];
    uint8_t scales[2];
    memset(blocks, 0, sizeof(blocks));
    memset(scales, 0, sizeof(scales));
    TEST_CHECK(unpack_gguf_mxfp4(source, blocks, scales));

    for (uint32_t column = 0; column < 64; ++column)
    {
        float input[64];
        memset(input, 0, sizeof(input));
        input[column] = 1.0f;
        const float actual = mxfp4_dot(blocks, scales, 2, input);
        const float expected = ref_gguf_mxfp4_value(source + (column / 32) * 17, column % 32);
        TEST_CHECK_NEAR(actual, expected, 1e-6f);
    }

    return 0;
}

} // namespace moe
} // namespace ncnn

int main()
{
    ncnn::moe::test_srand(7767517);
    return 0
           || ncnn::moe::test_file_cleanup_and_timestamps()
           || ncnn::moe::test_aligned_file_read()
           || ncnn::moe::test_mapped_file_range_and_share()
           || ncnn::moe::test_expert_cache_bfloat16_and_read_ahead()
           || ncnn::moe::test_expert_cache_file_backed_mxfp4_and_residency()
           || ncnn::moe::test_gguf_mxfp4_unpack_roundtrip();
}
