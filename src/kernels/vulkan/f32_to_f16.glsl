// Round to nearest, ties to even. A rounded mantissa of 0x400 increments the exponent.
uint f32_to_f16_rne(float v)
{
    const uint bits = floatBitsToUint(v);
    const uint sign = (bits >> 16u) & 0x8000u;
    const uint exponent = (bits >> 23u) & 0xffu;
    const uint mantissa = bits & 0x7fffffu;
    if (exponent == 0xffu)
        return sign | 0x7c00u | (mantissa != 0u ? 0x200u : 0u);
    const int half_exponent = int(exponent) - 112;
    if (half_exponent >= 31)
        return sign | 0x7c00u;
    if (half_exponent <= 0)
    {
        if (half_exponent < -10)
            return sign;
        const uint shifted = mantissa | 0x800000u;
        const uint shift = uint(14 - half_exponent);
        const uint half_bits = shifted >> shift;
        const uint remainder = shifted & ((1u << shift) - 1u);
        const uint halfway = 1u << (shift - 1u);
        return sign | (half_bits + ((remainder > halfway || (remainder == halfway && (half_bits & 1u) != 0u)) ? 1u : 0u));
    }
    const uint shifted = mantissa + 0xfffu + ((mantissa >> 13u) & 1u);
    return sign | ((uint(half_exponent) << 10u) + (shifted >> 13u));
}
