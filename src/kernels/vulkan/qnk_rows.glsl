#ifndef QNK_LOAD2
#define QNK_LOAD2(i) uvec2(quantized_words[(i)], quantized_words[(i) + 1u])
#endif
#ifndef QNK_HEADER
#define QNK_HEADER(i) uvec4(QNK_LOAD2(i), QNK_LOAD2((i) + 2u))
#endif

// Q3_K and Q6_K store two eight-byte strips at the same halfword alignment.
uvec4 qnk_strips(uint low, uint high)
{
    const uint l = low >> 2u;
    const uint h = high >> 2u;
    const uvec4 words = uvec4(quantized_words[l], quantized_words[l + 1u],
                              quantized_words[h], quantized_words[h + 1u]);
    const uvec4 next = uvec4(words.y, quantized_words[l + 2u], words.w, quantized_words[h + 2u]);
    return (low & 2u) == 0u ? words : (words >> 16u) | (next << 16u);
}

// Each lane decodes eight consecutive weights for projection or FP16 staging.
void qnk_decode_k_row(uint base, uint type, uint lane, out vec4 low, out vec4 high)
{
    if (type == 0u)
    {
        const uint i = base >> 2u;
        const uint sm = qnk_byte(base + (lane >> 1u));
        const vec2 d = unpackHalf2x16(quantized_words[i + 20u]);
        const float scale = d.x * float(sm & 15u);
        const float min_val = d.y * float(sm >> 4u);
        const uint q = i + 4u + (lane >> 4u) * 8u + (lane & 3u) * 2u;
        const uint shift = ((lane >> 2u) & 3u) * 2u;
        const uvec2 bits = (uvec2(quantized_words[q], quantized_words[q + 1u]) >> shift) & 0x03030303u;
        low = scale * qnk_bytes4(bits.x) - min_val;
        high = scale * qnk_bytes4(bits.y) - min_val;
        return;
    }
    if (type == 1u)
    {
        const uint sub = lane >> 1u;
        const uint lo = (qnk_byte(base + 96u + (sub & 7u)) >> ((sub >> 3u) * 4u)) & 15u;
        const uint hi = (qnk_byte(base + 104u + (sub & 3u)) >> ((sub >> 2u) * 2u)) & 3u;
        const int sc = int(lo | (hi << 4u)) - 32;
        const float scale = qnk_f16(base + 108u);
        const uint h = base + (lane & 3u) * 8u;
        const uvec4 data = qnk_strips(h + 32u + (lane >> 4u) * 32u, h);
        const uint shift = ((lane >> 2u) & 3u) * 2u;
        const uvec2 bits = ((data.xy >> shift) & 0x03030303u) | (((data.zw >> (lane >> 2u)) & 0x01010101u) << 2u);
        // Apply the signed subblock scale before converting the codes to FP32.
        const uvec4 shifts = uvec4(0u, 8u, 16u, 24u);
        low = scale * vec4(sc * (ivec4((uvec4(bits.x) >> shifts) & 7u) - 4));
        high = scale * vec4(sc * (ivec4((uvec4(bits.y) >> shifts) & 7u) - 4));
        return;
    }
    if (type == 4u)
    {
        const uint super_id = lane >> 4u;
        const uint group_id = (lane >> 2u) & 3u;
        const uint sublane_base = (lane & 3u) * 8u;
        const uint low_off = super_id * 64u + ((group_id & 1u) != 0u ? 32u : 0u) + sublane_base;
        const uint high_off = 128u + super_id * 32u + sublane_base;
        const uint low_shift = group_id >= 2u ? 4u : 0u;
        const uint high_shift = group_id * 2u;
        const uint scale_off = 192u + (lane >> 1u);
        const uvec4 data = qnk_strips(base + low_off, base + high_off);
        const uint idx = base + scale_off;
        const int sc = bitfieldExtract(int(quantized_words[idx >> 2u]), int(idx & 3u) * 8, 8);
        const float scale = qnk_f16(base + 208u) * float(sc);
        const uvec2 bits = ((data.xy >> low_shift) & 0x0f0f0f0fu) | (((data.zw >> high_shift) & 0x03030303u) << 4u);
        low = scale * (qnk_bytes4(bits.x) - 32.0);
        high = scale * (qnk_bytes4(bits.y) - 32.0);
        return;
    }

    const uint group_id = lane >> 3u;
    const uint sublane_base = (lane & 3u) * 8u;
    const uint nibble_shift = lane & 4u;
    const uint sub = lane >> 2u;
    const uint q_lane_off = (type == 2u ? 16u : 48u) + group_id * 32u + sublane_base;
    const uint i = base >> 2u;
    const uvec4 header = QNK_HEADER(i);
    const uvec2 sm = qnk_scale_min(header.yzw, sub);
    const vec2 dmin_pair = unpackHalf2x16(header.x);
    const float scale = dmin_pair.x * float(sm.x);
    const float min_val = dmin_pair.y * float(sm.y);
    // Both K formats start on a word boundary. Extract all four codes
    // together before converting them to FP32.
    const uint q = (base + q_lane_off) >> 2u;
    uvec2 bits = (QNK_LOAD2(q) >> nibble_shift) & 0x0f0f0f0fu;
    if (type == 3u)
    {
        const uint h = (base + 16u + sublane_base) >> 2u;
        bits |= ((QNK_LOAD2(h) >> sub) & 0x01010101u) << 4u;
    }
    low = scale * qnk_bytes4(bits.x) - min_val;
    high = scale * qnk_bytes4(bits.y) - min_val;
}

void qnk_decode_q8_row(uint block_offset, uint byte_base, out vec4 low, out vec4 high)
{
    float scale;
    uvec2 words;
    if (weight_type == 5u)
    {
        // Q8_K stores an FP32 scale followed by 256 aligned codes.
        const uint i = block_offset >> 2u;
        const uint q = i + 1u + (byte_base >> 2u);
        scale = uintBitsToFloat(quantized_words[i]);
        words = uvec2(quantized_words[q], quantized_words[q + 1u]);
    }
    else
    {
        const bool planar = p.block_bytes == 32u;
        const uint scale_at = planar ? p.input_columns * p.output_columns + (block_offset >> 4u) : block_offset;
        const uint codes = block_offset + byte_base + (planar ? 0u : 2u);
        scale = qnk_f16(scale_at);
        words = uvec2(qnk_u32(codes), qnk_u32(codes + 4u));
    }
    // Flip each sign bit to map signed bytes to [0, 255].
    low = scale * (qnk_bytes4(words.x ^ 0x80808080u) - 128.0);
    high = scale * (qnk_bytes4(words.y ^ 0x80808080u) - 128.0);
}
