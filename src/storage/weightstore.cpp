#include "weightstore.h"

#include "mappedfile.h"

#include "kernels/int4.h"
#include "kernels/mxfp4.h"
#include "kernels/qnk.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <utility>

namespace ncnn {
namespace moe {

bool is_mapped_bf16(const TensorData& tensor) noexcept
{
    if (tensor.dtype != DType::BFloat16
        || tensor.shape.size() != 2
        || !tensor.mapped_data)
    {
        return false;
    }
    const uint64_t elements = static_cast<uint64_t>(tensor.shape[0])
                              * tensor.shape[1];
    if (elements == 0
        || elements > std::numeric_limits<uint64_t>::max() / sizeof(uint16_t)
        || elements > std::numeric_limits<size_t>::max())
    {
        return false;
    }
    return tensor.mapped_size == elements * sizeof(uint16_t)
           && tensor.bfloat16_values().size() == static_cast<size_t>(elements);
}

bool is_deferred_f32_bf16(const TensorData& tensor) noexcept
{
    if (tensor.dtype != DType::BFloat16 || tensor.shape.size() != 2
        || !tensor.mxfp4_file_storage || tensor.mapped_data || tensor.mapped_size != 0
        || !tensor.float32_data.empty() || !tensor.bfloat16_data.empty()
        || !tensor.quantized_data.empty() || !tensor.mxfp4_blocks.empty()
        || is_qnk_dtype(tensor.qnk_dtype))
        return false;
    const uint64_t elems = tensor.element_count();
    if (elems == 0 || elems > std::numeric_limits<uint64_t>::max() / sizeof(float)
        || elems > std::numeric_limits<size_t>::max())
        return false;
    const WeightStorage& file = *tensor.mxfp4_file_storage;
    return file.layout == WeightLayout::Separate
           && !file.interleave_rows
           && !file.blocks_path.empty()
           && file.blocks_size == elems * sizeof(float)
           && file.blocks_offset <= std::numeric_limits<uint64_t>::max() - file.blocks_size
           && file.scales_path.empty()
           && file.secondary_blocks_path.empty();
}

bool has_bf16_payload(const TensorData& tensor) noexcept
{
    return tensor.bfloat16_values().size() == tensor.element_count()
           || is_deferred_f32_bf16(tensor);
}

static bool has_expert_range(const TensorData& tensor) noexcept
{
    return tensor.mxfp4_file_storage && !tensor.mxfp4_file_storage->blocks_path.empty();
}

bool is_file_expert_pair(const TensorData& first, const TensorData& down, ExpertLayout layout) noexcept
{
    if (layout == ExpertLayout::GateUpDown || first.shape.size() != 2 || down.shape.size() != 2
        || !first.shape[0] || !first.shape[1] || first.shape[1] != down.shape[0])
        return false;
    const bool packed = layout != ExpertLayout::UpDown;
    if (first.shape[0] != static_cast<uint64_t>(down.shape[1]) * (packed ? 2 : 1))
        return false;
    if (first.dtype == DType::BFloat16)
        return (is_mapped_bf16(first) || is_deferred_f32_bf16(first))
               && (is_mapped_bf16(down) || is_deferred_f32_bf16(down));
    if (!has_expert_range(first) || !has_expert_range(down))
        return false;
    if (first.dtype == DType::MxFp4)
        return down.dtype == DType::MxFp4;
    return packed && is_qnk_dtype(first.dtype) && is_qnk_dtype(down.dtype);
}

Result<void> check_qnk_expert(const TensorData& gate, const TensorData& up, const TensorData& down)
{
    if (!is_qnk_dtype(gate.dtype) || gate.dtype != up.dtype || gate.shape.size() != 2
        || gate.shape != up.shape || gate.input_column_indices != up.input_column_indices)
        return Error{ErrorCode::UnsupportedModel, "on-demand Qn_K gate/up Experts require matching dtype, shape, and input columns"};
    if (!is_qnk_dtype(down.dtype) || !has_expert_range(gate) || !has_expert_range(up) || !has_expert_range(down))
        return Error{ErrorCode::UnsupportedModel, "on-demand Qn_K Experts require file-backed gate, up, and down matrices"};
    if (gate.shape[0] > UINT32_MAX / 2)
        return Error{ErrorCode::InvalidModel, "Qn_K gate/up Expert row count overflows"};
    const uint32_t rows = gate.shape[0] * 2;
    const uint64_t size = qnk_storage_bytes(gate.dtype, rows, gate.shape[1]);
    if (!size || down.shape.size() != 2 || gate.shape[1] != down.shape[0] || gate.shape[0] != down.shape[1])
        return Error{ErrorCode::InvalidModel, "Qn_K packed gate/up Expert dimensions are invalid"};

    const WeightStorage& a = *gate.mxfp4_file_storage;
    const WeightStorage& b = *up.mxfp4_file_storage;
    if (!a.secondary_blocks_path.empty() || !b.secondary_blocks_path.empty())
        return Error{ErrorCode::UnsupportedModel, "Qn_K gate/up projections must each use one raw file range"};
    if (a.blocks_size != size / 2 || b.blocks_size != size / 2)
        return Error{ErrorCode::InvalidModel, "Qn_K gate/up file ranges do not match their matrix shapes"};
    return {};
}

static bool valid_range(WeightSlice part, uint64_t expected) noexcept
{
    if (!expected)
        return part.file->empty() && !part.offset && !part.size;
    return !part.file->empty() && part.size == expected && part.offset <= std::numeric_limits<uint64_t>::max() - part.size;
}

Result<uint64_t> packed_quant_size(DType dtype, uint64_t rows, uint64_t columns, const char* name)
{
    if (dtype != DType::MxFp4 && !is_qnk_dtype(dtype))
        return uint64_t{0};
    if (dtype == DType::MxFp4 && rows < 4)
        return uint64_t{0};
    if (rows > std::numeric_limits<size_t>::max() || columns > std::numeric_limits<uint32_t>::max()
        || (dtype == DType::MxFp4 && columns % 32 != 0))
        return Error{ErrorCode::InvalidModel, std::string(name) + " has invalid dimensions"};

    const size_t height = static_cast<size_t>(rows);
    const uint32_t width = static_cast<uint32_t>(columns);
    const uint64_t size = dtype == DType::MxFp4
                              ? mxfp4_q8_packed_storage_bytes(height, width / 32)
                              : qnk_packed_storage_bytes(dtype, height, width);
    if (size == 0)
        return Error{ErrorCode::InvalidModel, std::string(name) + " has invalid dimensions or overflows"};
    return size;
}

Result<uint64_t> file_tensor_size(const TensorData& tensor)
{
    if (tensor.dtype == DType::BFloat16)
    {
        if (is_mapped_bf16(tensor))
            return tensor.mapped_size;
        if (is_deferred_f32_bf16(tensor))
            return tensor.element_count() * sizeof(uint16_t);
    }
    if (is_qnk_dtype(tensor.dtype))
    {
        if (!tensor.mxfp4_file_storage)
            return Error{ErrorCode::InvalidArgument, "expert cache requires a file-backed Qn_K tensor"};
        const WeightStorage& source = *tensor.mxfp4_file_storage;
        if (source.layout != WeightLayout::Separate || source.interleave_rows
            || tensor.shape.size() != 2
            || !tensor.float32_data.empty() || !tensor.bfloat16_data.empty()
            || !tensor.int64_data.empty() || !tensor.int8_data.empty()
            || !tensor.quantized_data.empty() || !tensor.mxfp4_blocks.empty()
            || !tensor.quantization_scales.empty() || tensor.quantization_group_size != 0
            || !tensor.quantization_zero_points.empty() || !tensor.quantization_group_indices.empty()
            || !tensor.mxfp4_scales.empty() || tensor.mapped_data || tensor.mapped_size != 0
            || !source.scales_path.empty() || source.scales_offset != 0 || source.scales_size != 0
            || !source.secondary_scales_path.empty() || source.secondary_scales_offset != 0 || source.secondary_scales_size != 0)
        {
            return Error{ErrorCode::InvalidModel, "invalid file-backed Qn_K tensor metadata"};
        }
        const uint64_t size = qnk_storage_bytes(tensor.dtype, tensor.shape[0], tensor.shape[1]);
        const bool split = !source.secondary_blocks_path.empty();
        const uint64_t part = split ? size / 2 : size;
        if (!size || size > std::numeric_limits<size_t>::max()
            || (split && tensor.shape[0] % 2)
            || !valid_range(source.blocks(), part)
            || !valid_range(source.secondary_blocks(), split ? part : 0))
            return Error{ErrorCode::InvalidModel, "invalid file-backed Qn_K range"};
        auto columns = check_input_columns(tensor);
        if (!columns)
            return columns.error();
        return size;
    }
    if (tensor.dtype != DType::MxFp4 || !tensor.mxfp4_file_storage)
        return Error{ErrorCode::InvalidArgument, "expert cache requires file-backed MXFP4, Qn_K, or BF16 tensors"};
    const WeightStorage& source = *tensor.mxfp4_file_storage;
    const bool gguf = source.layout == WeightLayout::GgufBlockInterleaved;
    if (!gguf && source.layout != WeightLayout::Separate)
        return Error{ErrorCode::InvalidModel, "unknown file-backed MXFP4 layout"};
    if (tensor.shape.size() != 2 || (source.interleave_rows && tensor.shape[0] % 2))
        return Error{ErrorCode::InvalidModel, "invalid file-backed MXFP4 matrix shape"};

    // Each block stores 32 values and one scale. GGUF keeps the scale in the block.
    const uint64_t size = block_storage_bytes(tensor.dtype, tensor.shape[0], tensor.shape[1]);
    const uint64_t part = source.interleave_rows ? size / 2 : size;
    const uint64_t scales = gguf ? 0 : part / qnk_block_bytes(tensor.dtype);
    const uint64_t blocks = part - scales;
    if (!size || size > std::numeric_limits<size_t>::max()
        || !valid_range(source.blocks(), blocks)
        || !valid_range(source.scales(), scales)
        || !valid_range(source.secondary_blocks(), source.interleave_rows ? blocks : 0)
        || !valid_range(source.secondary_scales(), source.interleave_rows ? scales : 0))
        return Error{ErrorCode::InvalidModel, "invalid file-backed MXFP4 range"};
    return size;
}

Result<ExpertPairSize> expert_pair_size(const TensorData& gate_up, const TensorData& down, bool reserve_packed)
{
    ExpertPairSize bytes;
    const uint64_t limit = std::numeric_limits<uint64_t>::max();
    for (const TensorData* tensor : {&gate_up, &down})
    {
        const auto size = file_tensor_size(*tensor);
        if (!size)
            return size.error();
        if (size.value() > limit - bytes.resident)
            return Error{ErrorCode::InvalidModel, "expert pair byte count overflows"};
        bytes.stored += size.value();
        bytes.resident += size.value();

        if (is_qnk_dtype(tensor->dtype))
        {
            const uint64_t columns = tensor->input_column_indices.size();
            if (columns > (limit - bytes.resident) / sizeof(uint32_t))
                return Error{ErrorCode::InvalidModel, "Qn_K column-map byte count overflows"};
            bytes.resident += columns * sizeof(uint32_t);
        }
        if (reserve_packed)
        {
            const auto packed = packed_quant_size(tensor->dtype, tensor->shape[0], tensor->shape[1], "packed expert");
            if (!packed)
                return packed.error();
            if (packed.value() > limit - bytes.resident)
                return Error{ErrorCode::InvalidModel, "packed expert pair byte count overflows"};
            bytes.resident += packed.value();
        }
    }
    return bytes;
}

Result<uint64_t> tensor_storage_size(const TensorData& tensor, uint64_t* file_size)
{
    if (file_size)
        *file_size = 0;
    if (tensor.dtype == DType::Int4)
        return int4_storage_bytes(tensor);
    uint64_t size = tensor.mapped_size;
    size += static_cast<uint64_t>(tensor.float32_data.size()) * sizeof(float);
    size += static_cast<uint64_t>(tensor.bfloat16_data.size()) * sizeof(uint16_t);
    size += static_cast<uint64_t>(tensor.int64_data.size()) * sizeof(int64_t);
    size += tensor.int8_data.size();
    size += tensor.quantized_data.size();
    size += static_cast<uint64_t>(tensor.quantization_scales.size()) * sizeof(float);
    size += static_cast<uint64_t>(tensor.input_column_indices.size()) * sizeof(uint32_t);
    size += tensor.mxfp4_blocks.size();
    size += tensor.mxfp4_scales.size();
    if (tensor.mxfp4_file_storage)
    {
        auto stored = file_tensor_size(tensor);
        if (!stored)
            return stored.error();
        if (stored.value() > std::numeric_limits<uint64_t>::max() - size)
            return Error{ErrorCode::InvalidModel, "tensor storage size overflows"};
        size += stored.value();
        if (file_size)
            *file_size = stored.value();
    }
    return size;
}

bool map_weight(TensorData& tensor, const WeightStorage& file, bool prefault)
{
    if (file.layout != WeightLayout::Separate || file.interleave_rows
        || (tensor.dtype != DType::MxFp4 && !is_qnk_dtype(tensor.dtype)))
        return false;
    auto primary = MappedFileRange::map(file.blocks());
    if (!primary)
        return false;
    if (tensor.dtype == DType::MxFp4)
    {
        auto scales = MappedFileRange::map(file.scales());
        if (!scales)
            return false;
        if (prefault)
        {
            primary.value()->prefault();
            scales.value()->prefault();
        }
        tensor.mxfp4_blocks = primary.value()->share_bytes();
        tensor.mxfp4_scales = scales.value()->share_bytes();
    }
    else if (file.secondary_blocks_path.empty())
    {
        if (prefault)
            primary.value()->prefault();
        tensor.mapped_data = primary.value()->share_data();
        tensor.mapped_size = file.blocks_size;
    }
    else
    {
        auto secondary = MappedFileRange::map(file.secondary_blocks());
        if (!secondary
            || file.secondary_blocks_size > std::numeric_limits<size_t>::max()
            || file.blocks_size > std::numeric_limits<size_t>::max() - file.secondary_blocks_size)
            return false;
        tensor.quantized_data.resize(static_cast<size_t>(file.blocks_size + file.secondary_blocks_size));
        std::copy_n(primary.value()->data(), static_cast<size_t>(file.blocks_size), tensor.quantized_data.data());
        std::copy_n(secondary.value()->data(), static_cast<size_t>(file.secondary_blocks_size),
                    tensor.quantized_data.data() + static_cast<size_t>(file.blocks_size));
    }
    return true;
}

bool is_linear_weight(DType dtype) noexcept
{
    return dtype == DType::Float32 || dtype == DType::BFloat16
           || dtype == DType::Int4 || dtype == DType::Int8
           || dtype == DType::Float8E4M3 || dtype == DType::MxFp4 || is_qnk_dtype(dtype);
}

static Result<void> check_weight(const TensorData& tensor, const std::string& name,
                                 std::initializer_list<uint32_t> shape, const DType* expected)
{
    const DType dtype = tensor.dtype;
    if (expected ? dtype != *expected : !is_linear_weight(dtype))
        return Error{ErrorCode::InvalidModel, "unexpected dtype for tensor: " + name};
    if (tensor.shape.size() != shape.size()
        || !std::equal(tensor.shape.begin(), tensor.shape.end(), shape.begin()))
        return Error{ErrorCode::InvalidModel, "unexpected shape for tensor: " + name};

    if (dtype == DType::Float32)
    {
        if (tensor.float32_values().size() != tensor.element_count())
            return Error{ErrorCode::InvalidModel, "invalid float32 data length for tensor: " + name};
        if (!tensor.float32_data.empty() && tensor.mapped_data)
            return Error{ErrorCode::InvalidModel, "float32 tensor has duplicate storage: " + name};
        if (!tensor.bfloat16_data.empty()
            || !tensor.int8_data.empty()
            || !tensor.quantization_scales.empty()
            || !tensor.mxfp4_blocks.empty()
            || !tensor.mxfp4_scales.empty())
            return Error{ErrorCode::InvalidModel, "float32 tensor contains quantized storage: " + name};
    }
    else if (dtype == DType::BFloat16)
    {
        if (!has_bf16_payload(tensor))
            return Error{ErrorCode::InvalidModel, "invalid bfloat16 data length for tensor: " + name};
        // A Hybrid model keeps the block-quantized payload behind the BF16
        // expansion so one-row CPU decode can read it without a second upload.
        if (!tensor.bfloat16_data.empty() && tensor.mapped_data && !is_qnk_dtype(tensor.qnk_dtype))
            return Error{ErrorCode::InvalidModel, "bfloat16 tensor has duplicate storage: " + name};
        if (!tensor.float32_data.empty()
            || !tensor.int8_data.empty()
            || !tensor.quantization_scales.empty()
            || !tensor.mxfp4_blocks.empty()
            || !tensor.mxfp4_scales.empty())
            return Error{ErrorCode::InvalidModel, "bfloat16 tensor contains unrelated storage: " + name};
    }
    else if (dtype == DType::Int4)
    {
        auto valid = validate_int4_tensor(tensor);
        if (!valid)
            return valid.error();
    }
    else if (dtype == DType::Int8)
    {
        if (tensor.shape.size() != 2)
            return Error{ErrorCode::InvalidModel, "int8 tensor must be a matrix: " + name};
        if (tensor.int8_values().size() != tensor.element_count())
            return Error{ErrorCode::InvalidModel, "invalid int8 data length for tensor: " + name};
        if (!tensor.int8_data.empty() && tensor.mapped_data)
            return Error{ErrorCode::InvalidModel, "int8 tensor has duplicate storage: " + name};
        if (tensor.quantization_scales.size() != tensor.shape[0])
            return Error{ErrorCode::InvalidModel, "invalid per-row scale count for tensor: " + name};
        if (!tensor.float32_data.empty())
            return Error{ErrorCode::InvalidModel, "int8 tensor contains float32 storage: " + name};
        for (float scale : tensor.quantization_scales)
        {
            if (!std::isfinite(scale) || scale <= 0.0f)
                return Error{ErrorCode::InvalidModel, "invalid int8 scale for tensor: " + name};
        }
    }
    else if (dtype == DType::Float8E4M3)
    {
        if ((!tensor.quantized_data.empty() && tensor.mapped_data)
            || !tensor.float32_data.empty() || !tensor.bfloat16_data.empty()
            || !tensor.int8_data.empty() || !tensor.int64_data.empty()
            || !tensor.mxfp4_blocks.empty() || !tensor.mxfp4_scales.empty()
            || tensor.mxfp4_file_storage)
            return Error{ErrorCode::InvalidModel, "FP8 tensor contains duplicate or unrelated storage: " + name};
        if (tensor.shape.size() != 2 || tensor.float8_values().size() != tensor.element_count())
            return Error{ErrorCode::InvalidModel, "invalid blockwise FP8 data length for tensor: " + name};
        if (tensor.float8_scale_row_size != 1 && tensor.float8_scale_row_size != 128)
            return Error{ErrorCode::InvalidModel, "unsupported FP8 output scale grouping: " + name};
        const uint64_t output_blocks = (tensor.shape[0] + tensor.float8_scale_row_size - 1) / tensor.float8_scale_row_size;
        const uint64_t input_blocks = (tensor.shape[1] + 127) / 128;
        if (tensor.quantization_scales.size() != output_blocks * input_blocks)
            return Error{ErrorCode::InvalidModel, "invalid blockwise FP8 scale count for tensor: " + name};
        for (float scale : tensor.quantization_scales)
        {
            if (!std::isfinite(scale) || scale <= 0.0f)
                return Error{ErrorCode::InvalidModel, "invalid blockwise FP8 scale for tensor: " + name};
        }
    }
    else if (dtype == DType::Int64)
    {
        if (tensor.int64_values().size() != tensor.element_count())
            return Error{ErrorCode::InvalidModel, "invalid int64 data length for tensor: " + name};
    }
    else if (dtype == DType::MxFp4)
    {
        if (tensor.shape.size() != 2 || tensor.shape[1] % 32 != 0)
            return Error{ErrorCode::InvalidModel, "MXFP4 tensor must be a matrix with 32-aligned columns: " + name};
        if (tensor.mxfp4_file_storage)
        {
            const auto size = file_tensor_size(tensor);
            if (!size)
                return Error{ErrorCode::InvalidModel, size.error().message + ": " + name};
            if (!tensor.mxfp4_blocks.empty() || !tensor.mxfp4_scales.empty())
                return Error{ErrorCode::InvalidModel, "invalid file-backed MXFP4 storage: " + name};
        }
        else
        {
            if (tensor.mxfp4_blocks.size() != tensor.element_count() / 2)
                return Error{ErrorCode::InvalidModel, "invalid MXFP4 block data length for tensor: " + name};
            if (tensor.mxfp4_scales.size() != tensor.element_count() / 32)
                return Error{ErrorCode::InvalidModel, "invalid MXFP4 scale data length for tensor: " + name};
        }
        if (!tensor.float32_data.empty()
            || !tensor.bfloat16_data.empty()
            || !tensor.int8_data.empty()
            || !tensor.int64_data.empty()
            || !tensor.quantized_data.empty()
            || !tensor.quantization_scales.empty()
            || tensor.quantization_group_size != 0
            || !tensor.quantization_zero_points.empty()
            || !tensor.quantization_group_indices.empty()
            || tensor.mapped_data)
            return Error{ErrorCode::InvalidModel, "MXFP4 tensor contains unrelated storage: " + name};
    }
    else if (is_qnk_dtype(dtype))
    {
        if (tensor.mxfp4_file_storage)
        {
            auto size = file_tensor_size(tensor);
            if (!size)
                return Error{ErrorCode::InvalidModel, size.error().message + ": " + name};
            return {};
        }
        if (tensor.shape.size() != 2 || tensor.qnk_values().empty()
            || tensor.qnk_values().size() != qnk_storage_bytes(dtype, tensor.shape[0], tensor.shape[1])
            || (!tensor.quantized_data.empty() && tensor.mapped_data))
        {
            return Error{ErrorCode::InvalidModel, "invalid Qn_K tensor storage: " + name};
        }
        if (!tensor.float32_data.empty()
            || !tensor.bfloat16_data.empty()
            || !tensor.int8_data.empty()
            || !tensor.int64_data.empty()
            || !tensor.quantization_scales.empty()
            || tensor.quantization_group_size != 0
            || !tensor.quantization_zero_points.empty()
            || !tensor.quantization_group_indices.empty()
            || !tensor.mxfp4_blocks.empty()
            || !tensor.mxfp4_scales.empty())
        {
            return Error{ErrorCode::InvalidModel, "Qn_K tensor contains unrelated storage: " + name};
        }
    }
    else
    {
        return Error{ErrorCode::UnsupportedModel, "unsupported tensor dtype: " + name};
    }
    if (dtype != DType::Int4)
    {
        auto valid = check_input_columns(tensor);
        if (!valid)
            return valid.error();
    }
    return {};
}

Result<void> WeightBinding::reserve(size_t joined)
{
    if (mapping.find("") != mapping.end())
        return Error{ErrorCode::InvalidArgument, "tensor name cannot be empty"};
    if (mapping.size() > invalid_tensor_handle - store.size())
        return Error{ErrorCode::InvalidModel, "too many tensors"};
    if (joined > mapping.size())
        return Error{ErrorCode::InvalidModel, "invalid joined projection count"};
    store.reserve(store.size() + mapping.size() - joined);
    return {};
}

void WeightBinding::finalize()
{
    // Backend validation and host memory accounting also cover unbound entries.
    for (auto& entry : mapping)
        (void)store.add(std::move(entry.second));
    WeightMapping().swap(mapping);
}

WeightMapping::iterator WeightBinding::find(const char* suffix)
{
    return mapping.find(name.assign(prefix).append(suffix));
}

Result<void> WeightBinding::check(WeightMapping::iterator it, std::initializer_list<uint32_t> shape,
                                  const DType* expected) const
{
    if (it == mapping.end())
        return Error{ErrorCode::InvalidModel, "missing tensor: " + name};
    return check_weight(it->second, it->first, shape, expected);
}

Result<void> WeightBinding::bind(WeightMapping::iterator it, std::initializer_list<uint32_t> shape,
                                 TensorHandle& dst, const DType* expected, bool optional)
{
    if (optional && it == mapping.end())
    {
        dst = invalid_tensor_handle;
        return {};
    }
    auto valid = check(it, shape, expected);
    if (!valid)
        return valid;
    dst = store.add(std::move(it->second));
    mapping.erase(it);
    return {};
}

Result<void> WeightBinding::tensor(const char* suffix, std::initializer_list<uint32_t> shape,
                                   DType dtype, TensorHandle& dst, bool optional)
{
    return bind(find(suffix), shape, dst, &dtype, optional);
}

Result<void> WeightBinding::linear(const char* suffix, std::initializer_list<uint32_t> shape,
                                   TensorHandle& dst, bool optional)
{
    return bind(find(suffix), shape, dst, nullptr, optional);
}

TensorHandle WeightStore::add(TensorData&& tensor)
{
    tensor.pair_id = invalid_tensor_handle;
    tensors.push_back(std::move(tensor));
    return static_cast<TensorHandle>(tensors.size() - 1);
}

Result<TensorHandle> WeightStore::add(std::string name, TensorData tensor)
{
    if (name.empty())
        return Error{ErrorCode::InvalidArgument, "tensor name cannot be empty"};
    if (handles.find(name) != handles.end())
        return Error{ErrorCode::InvalidModel, "duplicate tensor: " + name};

    const TensorHandle handle = add(std::move(tensor));
    handles.emplace(std::move(name), handle);
    return handle;
}

TensorHandle WeightStore::find_handle(const std::string& name) const noexcept
{
    const auto it = handles.find(name);
    return it == handles.end() ? invalid_tensor_handle : it->second;
}

} // namespace moe
} // namespace ncnn
