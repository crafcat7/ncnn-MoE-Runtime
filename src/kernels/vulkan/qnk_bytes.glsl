uint qnk_byte(uint index)
{
    const uint word = quantized_words[index >> 2];
    return (word >> ((index & 3u) * 8u)) & 255u;
}

// Byte selector over three already-loaded header words (12 packed bytes).
uint qnk_packed_byte(uint w0, uint w1, uint w2, uint index)
{
    const uint word = index < 4u ? w0 : (index < 8u ? w1 : w2);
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
    return unpackHalf2x16(qnk_u16(index)).x;
}
