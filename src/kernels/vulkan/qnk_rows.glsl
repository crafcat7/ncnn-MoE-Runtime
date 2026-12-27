// Each lane decodes eight consecutive weights for projection or FP16 staging.
void qnk_decode_k4_row(uint base, uint type, uint lane, out vec4 low, out vec4 high)
{
    const uint group_id = lane >> 3u;
    const uint sublane_base = (lane & 3u) * 8u;
    const uint nibble_shift = lane & 4u;
    const uint sub = lane >> 2u;
    const uint q_lane_off = (type == 2u ? 16u : 48u) + group_id * 32u + sublane_base;
    const uint i = base >> 2u;
    const uvec3 header = uvec3(quantized_words[i + 1u], quantized_words[i + 2u], quantized_words[i + 3u]);
    const uvec2 sm = qnk_scale_min(header, sub);
    const vec2 dmin_pair = unpackHalf2x16(quantized_words[i]);
    const float scale = dmin_pair.x * float(sm.x);
    const float min_val = dmin_pair.y * float(sm.y);
    // Both K formats start on a word boundary. Extract all four codes
    // together before converting them to FP32.
    const uint q = (base + q_lane_off) >> 2u;
    uvec2 bits = (uvec2(quantized_words[q], quantized_words[q + 1u]) >> nibble_shift) & 0x0f0f0f0fu;
    if (type == 3u)
    {
        const uint h = (base + 16u + sublane_base) >> 2u;
        bits |= ((uvec2(quantized_words[h], quantized_words[h + 1u]) >> sub) & 0x01010101u) << 4u;
    }
    low = scale * qnk_bytes4(bits.x) - min_val;
    high = scale * qnk_bytes4(bits.y) - min_val;
}

void qnk_decode_q6_row(uint base, uint lane, out vec4 low, out vec4 high)
{
    const uint super_id = lane >> 4u;
    const uint group_id = (lane >> 2u) & 3u;
    const uint sublane_base = (lane & 3u) * 8u;
    const uint low_off = super_id * 64u + ((group_id & 1u) != 0u ? 32u : 0u) + sublane_base;
    const uint high_off = 128u + super_id * 32u + sublane_base;
    const uint low_shift = group_id >= 2u ? 4u : 0u;
    const uint high_shift = group_id * 2u;
    const uint scale_off = 192u + (lane >> 1u);
    // A Q6_K block starts on a halfword. Both eight-byte strips have
    // the same alignment and the third word stays inside the block.
    const uint l = (base + low_off) >> 2u;
    const uint h = (base + high_off) >> 2u;
    const uvec4 words = uvec4(quantized_words[l], quantized_words[l + 1u],
                              quantized_words[h], quantized_words[h + 1u]);
    const uvec4 next = uvec4(words.y, quantized_words[l + 2u], words.w, quantized_words[h + 2u]);
    const uvec4 data = (base & 2u) == 0u ? words : (words >> 16u) | (next << 16u);
    const uvec2 low_w = data.xy;
    const uvec2 high_w = data.zw;
    const uint idx = base + scale_off;
    const int sc = bitfieldExtract(int(quantized_words[idx >> 2u]), int(idx & 3u) * 8, 8);
    const float scale = qnk_f16(base + 208u) * float(sc);
    const uvec2 bits = ((low_w >> low_shift) & 0x0f0f0f0fu) | (((high_w >> high_shift) & 0x03030303u) << 4u);
    low = scale * (qnk_bytes4(bits.x) - 32.0);
    high = scale * (qnk_bytes4(bits.y) - 32.0);
}

void qnk_decode_q8_row(uint block_offset, uint byte_base, out vec4 low, out vec4 high)
{
    const bool planar = p.block_bytes == 32u;
    const uint scale_at = planar ? p.input_columns * p.output_columns + (block_offset >> 4u) : block_offset;
    const uint codes = block_offset + byte_base + (planar ? 0u : 2u);
    const float scale = qnk_f16(scale_at);
    const uint w0 = qnk_u32(codes);
    const uint w1 = qnk_u32(codes + 4u);
    // Flip each sign bit to map signed bytes to [0, 255].
    low = scale * (qnk_bytes4(w0 ^ 0x80808080u) - 128.0);
    high = scale * (qnk_bytes4(w1 ^ 0x80808080u) - 128.0);
}
