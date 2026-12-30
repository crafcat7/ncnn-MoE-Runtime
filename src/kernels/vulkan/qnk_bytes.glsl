uint qnk_byte(uint index)
{
    const uint word = quantized_words[index >> 2];
    return (word >> ((index & 3u) * 8u)) & 255u;
}

uint qnk_u16(uint index)
{
    const uint shift = (index & 3u) * 8u;
    const uint first = quantized_words[index >> 2u] >> shift;
    return (shift <= 16u ? first : first | (quantized_words[(index >> 2u) + 1u] << 8u)) & 65535u;
}

uint qnk_u32(uint index)
{
    const uint shift = (index & 3u) * 8u;
    const uint first = quantized_words[index >> 2u];
    return shift == 0u ? first : (first >> shift) | (quantized_words[(index >> 2u) + 1u] << (32u - shift));
}

float qnk_f16(uint index)
{
    // Block scales are halfword aligned, including the second block of a pair.
    return unpackHalf2x16(quantized_words[index >> 2u] >> ((index & 2u) * 8u)).x;
}
