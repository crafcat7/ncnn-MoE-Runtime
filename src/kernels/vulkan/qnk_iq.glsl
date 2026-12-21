// Include after the shader defines offsets for its supported IQ formats.
uint qnk_grid_word(uint base, uint index)
{
    return iq_grid_words[base + index];
}

uint qnk_grid_u64(uint base, uint index, uint upper)
{
    return iq_grid_words[base + index * 2u + upper];
}

#ifdef QNK_IQ1S_GRID_OFFSET
uint qnk_grid_u16(uint base, uint index)
{
    const uint word = iq_grid_words[base + (index >> 1u)];
    return (word >> ((index & 1u) * 16u)) & 0xffffu;
}
#endif

// Four packed grid bytes as magnitudes. Code j is byte j (little endian).
vec4 qnk_grid_bytes(uint word)
{
    return vec4(float(word & 255u), float((word >> 8u) & 255u),
                float((word >> 16u) & 255u), float(word >> 24u));
}

#ifdef QNK_IQ1S_GRID_OFFSET
float qnk_grid_ternary(uint packed, uint index)
{
    const uint bits = (packed >> (2u * index)) & 3u;
    return float(int(bits) - int((bits & 2u) << 1u));
}

vec4 qnk_grid_ternary4(uint packed, uint first)
{
    return vec4(qnk_grid_ternary(packed, first + 0u), qnk_grid_ternary(packed, first + 1u),
                qnk_grid_ternary(packed, first + 2u), qnk_grid_ternary(packed, first + 3u));
}
#endif

vec4 qnk_grid_signs(vec4 magnitude, uint signs, uint first_bit)
{
    return vec4((signs & (1u << (first_bit + 0u))) != 0u ? -magnitude.x : magnitude.x,
                (signs & (1u << (first_bit + 1u))) != 0u ? -magnitude.y : magnitude.y,
                (signs & (1u << (first_bit + 2u))) != 0u ? -magnitude.z : magnitude.z,
                (signs & (1u << (first_bit + 3u))) != 0u ? -magnitude.w : magnitude.w);
}

// Parity bit of the 7-bit IQ2/IQ3 sign tuples expands them to a sign byte.
uint qnk_iq2_signs(uint sign7)
{
    return sign7 | (uint(bitCount(sign7)) << 7u);
}

// Eight decoded values of one lane of a 256-value grid-quantized block.
// IQ2_XXS (18), IQ2_XS (19), IQ2_S (20), IQ3_XXS (21), IQ3_S (22),
// IQ1_S (23) and IQ1_M (24).
void qnk_decode_iq8(uint block, uint type, uint lane, out vec4 low, out vec4 high)
{
    const uint group = lane >> 2u;
    const uint within = lane & 3u;
#ifdef QNK_IQ2XXS_GRID_OFFSET
    if (type == 18u)
    {
        const uint base = block + 2u + group * 8u;
        const uint signscale = qnk_u32(base + 4u);
        const float db = qnk_f16(block) * (0.5 + float(signscale >> 28u)) * 0.25;
        const uint signs = qnk_iq2_signs((signscale >> (7u * within)) & 127u);
        const uint index = qnk_byte(base + within);
        low = qnk_grid_signs(qnk_grid_bytes(qnk_grid_u64(QNK_IQ2XXS_GRID_OFFSET, index, 0u)) * db, signs, 0u);
        high = qnk_grid_signs(qnk_grid_bytes(qnk_grid_u64(QNK_IQ2XXS_GRID_OFFSET, index, 1u)) * db, signs, 4u);
        return;
    }
    if (type == 19u)
    {
        const uint code = qnk_u16(block + 2u + (4u * group + within) * 2u);
        const float db = qnk_f16(block)
                         * (0.5 + float((qnk_byte(block + 66u + group) >> (4u * (within >> 1u))) & 15u)) * 0.25;
        const uint signs = qnk_iq2_signs(code >> 9u);
        const uint index = code & 511u;
        low = qnk_grid_signs(qnk_grid_bytes(qnk_grid_u64(QNK_IQ2XS_GRID_OFFSET, index, 0u)) * db, signs, 0u);
        high = qnk_grid_signs(qnk_grid_bytes(qnk_grid_u64(QNK_IQ2XS_GRID_OFFSET, index, 1u)) * db, signs, 4u);
        return;
    }
#endif
    if (type == 20u)
    {
        const uint qh = qnk_byte(block + 66u + group);
        const uint code = qnk_byte(block + 2u + 4u * group + within) | ((qh << (8u - 2u * within)) & 0x300u);
        const float db = qnk_f16(block)
                         * (0.5 + float((qnk_byte(block + 74u + group) >> (4u * (within >> 1u))) & 15u)) * 0.25;
        const uint signs = qnk_byte(block + 34u + 4u * group + within);
        low = qnk_grid_signs(qnk_grid_bytes(qnk_grid_u64(QNK_IQ2S_GRID_OFFSET, code, 0u)) * db, signs, 0u);
        high = qnk_grid_signs(qnk_grid_bytes(qnk_grid_u64(QNK_IQ2S_GRID_OFFSET, code, 1u)) * db, signs, 4u);
        return;
    }
    if (type == 21u)
    {
        const uint packed = qnk_u32(block + 66u + 4u * group);
        const float db = qnk_f16(block) * (0.5 + float(packed >> 28u)) * 0.5;
        const uint signs = qnk_iq2_signs((packed >> (7u * within)) & 127u);
        low = qnk_grid_signs(qnk_grid_bytes(qnk_grid_word(QNK_IQ3XXS_GRID_OFFSET, qnk_byte(block + 2u + 8u * group + 2u * within))) * db, signs, 0u);
        high = qnk_grid_signs(qnk_grid_bytes(qnk_grid_word(QNK_IQ3XXS_GRID_OFFSET, qnk_byte(block + 3u + 8u * group + 2u * within))) * db, signs, 4u);
        return;
    }
#ifdef QNK_IQ1S_GRID_OFFSET
    if (type == 22u)
#endif
    {
        const uint pair = group >> 1u;
        const uint subblock = group & 1u;
        const uint qh = qnk_byte(block + 66u + group);
        const uint offsets = block + 2u + pair * 16u + subblock * 8u + 2u * within;
        const uint code0 = qnk_byte(offsets) | ((qh << (8u - 2u * within)) & 0x100u);
        const uint code1 = qnk_byte(offsets + 1u) | ((qh << (7u - 2u * within)) & 0x100u);
        const uint signs = qnk_byte(block + 74u + pair * 8u + subblock * 4u + within);
        const float db = qnk_f16(block)
                         * (1.0 + 2.0 * float((qnk_byte(block + 106u + pair) >> (4u * subblock)) & 15u));
        low = qnk_grid_signs(qnk_grid_bytes(qnk_grid_word(QNK_IQ3S_GRID_OFFSET, code0)) * db, signs, 0u);
        high = qnk_grid_signs(qnk_grid_bytes(qnk_grid_word(QNK_IQ3S_GRID_OFFSET, code1)) * db, signs, 4u);
#ifdef QNK_IQ1S_GRID_OFFSET
        return;
#endif
    }
#ifdef QNK_IQ1S_GRID_OFFSET
    if (type == 23u)
    {
        const uint high_bits = qnk_u16(block + 34u + group * 2u);
        const float dl = qnk_f16(block) * (2.0 * float((high_bits >> 12u) & 7u) + 1.0);
        const float delta = (high_bits & 0x8000u) != 0u ? -0.125 : 0.125;
        const uint code = qnk_byte(block + 2u + 4u * group + within) | (((high_bits >> (3u * within)) & 7u) << 8u);
        const uint packed = qnk_grid_u16(QNK_IQ1S_GRID_OFFSET, code);
        low = dl * (qnk_grid_ternary4(packed, 0u) + vec4(delta));
        high = dl * (qnk_grid_ternary4(packed, 4u) + vec4(delta));
        return;
    }
    // IQ1_M (24) has no separate block scale. Four packed 3-bit scale tuples
    // carry the shared FP16 scale plus the per-group multipliers.
    const uint qh = qnk_byte(block + 32u + 2u * group + (within >> 1u)) >> (4u * (within & 1u));
    const uint code = qnk_byte(block + 4u * group + within) | ((qh & 7u) << 8u);
    const uint scale0 = qnk_u16(block + 48u);
    const uint scale1 = qnk_u16(block + 50u);
    const uint scale2 = qnk_u16(block + 52u);
    const uint scale3 = qnk_u16(block + 54u);
    const uint scale_bits = (scale0 >> 12u) | ((scale1 >> 8u) & 0x00f0u)
                            | ((scale2 >> 4u) & 0x0f00u) | (scale3 & 0xf000u);
    const uint group_scale = qnk_u16(block + 48u + (group >> 1u) * 2u);
    const uint shift = (group & 1u) * 6u + (within >= 2u ? 3u : 0u);
    const float dl = unpackHalf2x16(scale_bits).x * (2.0 * float((group_scale >> shift) & 7u) + 1.0);
    const float delta = (qh & 8u) != 0u ? -0.125 : 0.125;
    const uint packed = qnk_grid_u16(QNK_IQ1S_GRID_OFFSET, code);
    low = dl * (qnk_grid_ternary4(packed, 0u) + vec4(delta));
    high = dl * (qnk_grid_ternary4(packed, 4u) + vec4(delta));
#endif
}
