// Preserve the low part of each FP32 operand across the BF16 multiply.
#extension GL_KHR_cooperative_matrix : require
#extension GL_KHR_memory_scope_semantics : require
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_EXT_bfloat16 : require

#define CM_A coopmat<bfloat16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseA>
#define CM_B coopmat<bfloat16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseB>
#define CM_C coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>

CM_C cm_mad(CM_A a, CM_A da, CM_B b, CM_B db, CM_C sum, CM_C err)
{
    err = coopMatMulAdd(da, db, err);
    err = coopMatMulAdd(a, db, err);
    err = coopMatMulAdd(da, b, err);
    return coopMatMulAdd(a, b, sum) + err;
}

CM_C cm_mad(CM_A a, CM_A da, CM_B b, CM_B db, CM_C sum)
{
    return cm_mad(a, da, b, db, sum, CM_C(0.0));
}
