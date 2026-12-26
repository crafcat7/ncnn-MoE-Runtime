#if ncnn_vendorID == 0x10de && ncnn_subgroupSize == 32 && ncnn_subgroup_basic && ncnn_subgroup_shuffle
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_shuffle : require
#define NCNN_IQ4_SHUFFLE
#endif

const int iq4nl[16] = int[16](-127, -104, -83, -65, -49, -35, -22, -10,
                               1, 13, 25, 38, 53, 69, 89, 113);

// All lanes participate in the aligned IQ4_XS block loop. Keep one
// codebook entry per lane instead of indexing a private array per code.
float iq4_value(uint code)
{
#ifdef NCNN_IQ4_SHUFFLE
    const float value = float(iq4nl[gl_SubgroupInvocationID & 15u]);
    return subgroupShuffle(value, code);
#else
    return float(iq4nl[code]);
#endif
}

vec4 iq4_values(uint word, float scale)
{
    const uvec4 c = (uvec4(word) >> uvec4(0u, 8u, 16u, 24u)) & 15u;
    return scale * vec4(iq4_value(c.x), iq4_value(c.y), iq4_value(c.z), iq4_value(c.w));
}

// The last four scales share their upper bits with the first four.
uvec2 qnk_scale_min(uvec3 header, uint index)
{
    const uvec3 b = header >> ((index & 3u) * 8u);
    const uvec2 low = (b.zz >> uvec2(0u, 4u)) & 15u;
    return index < 4u ? b.xy & 63u : low | ((b.xy >> 2u) & 48u);
}

vec4 qnk_bytes4(uint bits)
{
    return vec4((uvec4(bits) >> uvec4(0, 8, 16, 24)) & 255u);
}
