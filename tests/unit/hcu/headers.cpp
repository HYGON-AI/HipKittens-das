// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.

#include "kittens.cuh"
#include "kernels/hcu/bridge/aiter.cuh"
static_assert(!hk_bridge::tensor_like<int>);
static_assert(requires(hk_bridge::attention a) { a.v32<kittens::bf16>(); });
#ifdef BAD_BRIDGE_LABEL
void invalid_bridge(hk_bridge::tensor t) {
    hk_bridge::cross_entropy<float,float>({},t,t,t,t);
}
#endif
#include "kernels/hcu/train/kernel.cuh"
#if defined(KITTENS_GFX938) || defined(BAD_TRAIN_HEADER)
#include "kernels/hcu/train/fp8.cuh"
#endif
namespace hk_train {
static_assert(requires(view<kittens::bf16> x,view<int64_t> t,view<float> f) {
    gemm(x,x,f,order::tn);
    glu(x,x,x,activation::gelu);
    glu_backward(x,x,x,x,x,activation::silu);
    cross_entropy(x,t,f,f);
    cross_entropy_backward(f,x,t,f,x);
});
#ifdef BAD_TRAIN_MIX
void invalid(view<kittens::bf16> x,view<kittens::half> y) { gemm(x,y,x); }
#elif defined(BAD_TRAIN_INDEX)
void invalid(view<kittens::half> x,view<float> t) { cross_entropy(x,t,t,t); }
#elif defined(BAD_TRAIN_GLU)
void invalid(view<float> x) { glu(x,x,x,activation::silu); }
#elif defined(KITTENS_GFX938)
static_assert(requires(view<kittens::bf8> a,view<kittens::fp8e4m3> b,view<kittens::half> y,view<float> s) {
    gemm_fp8(a,b,y,order::nt,{s,s});
    quantize_transpose_fp8(y,b,b,s,s);
});
#ifdef BAD_TRAIN_FP8
void invalid(view<kittens::bf8> x,view<float> y) { gemm_fp8(x,y,y,order::nn,{}); }
#endif
#endif
} // namespace hk_train
#include "kernels/hcu/moe/kernel.cuh"
#if defined(KITTENS_GFX938) || defined(BAD_MOE_HEADER)
#include "kernels/hcu/moe/fp8.cuh"
#endif
namespace hk_moe {
static_assert(detail::tile_bound(16,256,64)==16 && detail::tile_bound(224,32,64)==35);
static_assert(requires(view<kittens::bf16> a,view<kittens::int8> q,view<int> ids,view<float> w,scales s) {
    grouped_gemm(a,a,ids,a);
    grouped_gemm(q,q,ids,a,s,true);
    topk(a,ids,w);
    permute(q,ids,q,ids,ids);
    unpermute(a,ids,w,a);
});
#ifdef BAD_MOE_MIX
void invalid(view<kittens::bf16> x,view<kittens::half> y,view<int> o) { grouped_gemm(x,y,o,x); }
#elif defined(BAD_MOE_SCORE)
void invalid(view<kittens::int8> x,view<int> i,view<float> w) { topk(x,i,w); }
#elif defined(BAD_MOE_OUT)
void invalid(view<int> x,view<float> w) { unpermute(x,x,w,x); }
#elif defined(KITTENS_GFX938)
static_assert(requires(view<kittens::bf8> x,view<kittens::half> y,view<int> o,scales s) {
    grouped_gemm_fp8(x,x,o,y,s,true);
});
#ifdef BAD_MOE_FP8
void invalid(view<kittens::bf8> x,view<int> o,scales s) { grouped_gemm_fp8(x,x,o,x,s); }
#endif
#endif
} // namespace hk_moe
#include "kernels/hcu/mla/work.cuh"
#include "kernels/hcu/mla/kernel.cuh"
#if defined(KITTENS_GFX938) || defined(BAD_MLA_HEADER)
#include "kernels/hcu/mla/fp8.cuh"
#endif
#if defined(KITTENS_GFX938) || defined(BAD_MLA_V40)
#include "kernels/hcu/mla/v40.cuh"
#endif
namespace hk_mla {
static_assert(requires(view<kittens::bf16> x,view<int> t,options o) {
    launch(x,x,x,o);
    launch_varlen(x,x,x,t,t,1,1);
    launch_paged(x,x,x,t,t,1);
    launch_paged_varlen(x,x,x,t,t,t,1,1);
    launch_paged_csr(x,x,x,t,t,t,t,1);
    launch_work_v32(x,x,x,t,t,t,t);
    reduce_work_splits({}, {}, x,t,t,t);
    split_workspace_bytes(8,16,4);
});
#ifdef BAD_MLA_CSR
void invalid(view<float> x,view<int> y) { launch_paged_csr(x,x,x,y,y,y,y,1); }
#elif defined(BAD_MLA_WORK)
void invalid(view<kittens::half> x,view<float> y) { launch_work_v32(x,x,x,{},{},y,y); }
#elif defined(BAD_MLA_MIX)
void invalid(view<kittens::bf16> x,view<kittens::half> y) { launch(x,x,y); }
#elif defined(BAD_MLA_TYPE)
void invalid(view<float> x) { launch(x,x,x); }
#elif defined(KITTENS_GFX938)
static_assert(requires(view<kittens::fp8e4m3> x,view<kittens::bf16> z,view<int> t) {
    launch_paged_csr_v40(x,z,x,z,z,t,t,t,t,1);
    launch_work_v40(x,z,x,z,z,t,t,t,t);
});
static_assert(requires(view<kittens::fp8e4m3> x,view<kittens::bf8> y,view<int> t,
                       view<kittens::half> z,scales s) {
    launch_fp8(x,y,z,s);
    launch_varlen_fp8(z,y,x,t,t,1,1,s);
    launch_paged_fp8(y,x,x,t,t,1,s);
    launch_paged_varlen_fp8(z,x,z,t,t,t,1,1,s);
    launch_paged_csr_fp8(z,x,z,t,t,t,t,1);
    launch_work_v32_fp8(x,y,z,t,t,t,t);
});
#ifdef BAD_MLA_FP8_OUT
void invalid(view<kittens::bf8> x,scales s) { launch_fp8(x,x,x,s); }
#endif
#endif
} // namespace hk_mla
#include "kernels/hcu/gemm/int8fp32/kernel.cuh"
#include "kernels/hcu/gemm/int8fp32/quant.cuh"

namespace hk_int8 {
static_assert(requires(matrix<int8> x, matrix<bf16> b, matrix<int32> z, matrix<float> s) {
    launch(x,x,z);
    launch(x,x,b,s,s);
    launch(x,x,s,s,s,group_k::k128_col_a);
    dynamic_quant(b,x,s);
});
#ifdef BAD_SCALED_INT32
void invalid(matrix<int8> x, matrix<int32> z, matrix<float> s) { launch(x,x,z,s,s); }
#elif defined(BAD_RAW_FLOAT)
void invalid(matrix<int8> x, matrix<float> z) { launch(x,x,z); }
#elif defined(BAD_QUANT_FP8)
void invalid(matrix<bf16> x, matrix<float> s, matrix<kittens::fp8e4m3> z) { dynamic_quant(x,z,s); }
#endif
} // namespace hk_int8
#include "kernels/hcu/rotary/kernel.cuh"
#include "kernels/hcu/softmax/kernel.cuh"
#include "kernels/hcu/layernorm/kernel.cuh"
#include "kernels/hcu/attn/kernel.cuh"
#include "kernels/hcu/attn/decode.cuh"
#if defined(KITTENS_GFX938) || defined(BAD_FP8_ATTN)
#include "kernels/hcu/attn/fp8.cuh"
#endif
#ifdef KITTENS_GFX938
namespace hk_ops::attention {
static_assert(requires(fp8_view x, prefix_view p, table_view t, fp8_scales s) {
    launch_fp8(x,x,x,x,s);
    launch_varlen_fp8(x,x,x,x,p,p,16,32,s);
    launch_paged_fp8(x,x,x,x,t,p,32,s);
    launch_paged_varlen_fp8(x,x,x,x,p,t,p,16,32,s);
});
static_assert(!std::is_constructible_v<fp8_view,float*,std::initializer_list<int64_t>>);
#ifdef BAD_FP8_ATTN_TYPE
fp8_view invalid_input{static_cast<int*>(nullptr),{1,2,64}};
#endif
} // namespace hk_ops::attention
#endif
#ifdef FP16_FIRST
#include "kernels/hcu/gemm/fp16fp32/kernel.cuh"
#include "kernels/hcu/gemm/bf16fp32/kernel.cuh"
#else
#include "kernels/hcu/gemm/bf16fp32/kernel.cuh"
#include "kernels/hcu/gemm/fp16fp32/kernel.cuh"
#endif

#include "kernels/hcu/gemm/epilogue/kernel.cuh"
namespace hk_gemm::epilogue {
static_assert(requires(tensor<bf16> a,tensor<half> b,options<half> o,hipStream_t stream) {
    launch(op::silu,a,a,a);
    launch(op::qkv,b,b,b,o,stream);
});
static_assert(!std::is_constructible_v<number,bool>);
#ifdef BAD_EPILOGUE_TYPE
options<float> bad;
#endif
#ifdef BAD_EPILOGUE_MIX
void test_mixed(tensor<bf16> a,tensor<half> b) {
    launch(op::silu,a,a,b);
    return;
}
#endif
} // namespace hk_gemm::epilogue

#if defined(KITTENS_GFX938) || defined(BAD_FP8_GEMM)
#include "kernels/hcu/gemm/fp8fp32/kernel.cuh"
#endif
#ifdef KITTENS_GFX938
using E4 = hk_fp8::matrix<kittens::fp8e4m3>;
using E5 = hk_fp8::matrix<kittens::bf8>;
using Scale = hk_fp8::matrix<float>;
static_assert(requires(E4 x, E5 y, hk_gemm::matrix out, Scale s, hipStream_t st) {
    hk_fp8::launch(x,y,out,s,s);
    hk_fp8::launch(y,x,s,s,s,st);
    hk_fp8::launch(x,y,out,s,s,0);
    hk_fp8::launch(x,y,out,s,s,nullptr);
    hk_fp8::launch(x,y,out,s,s,hk_fp8::group_k::k128);
    hk_fp8::launch(y,x,s,s,s,hk_fp8::group_k::k128_col_a,st);
});
#endif

static_assert(requires(hk_ops::tensor<kittens::half> x, hk_ops::tensor<float> lse,
                       hk_ops::attention::prefix_view p, hk_ops::attention::window win) {
    hk_ops::attention::launch(x,x,x,x,false,0,std::nullopt,lse,0);
    hk_ops::attention::launch(x,x,x,x,win,true,1,std::nullopt,lse,nullptr);
    hk_ops::attention::launch_varlen(x,x,x,x,p,p,1,1);
    hk_ops::attention::launch_varlen(x,x,x,x,p,p,1,1,true,win,std::nullopt,lse,0);
    hk_ops::attention::launch_varlen(x,x,x,x,p,p,1,1,false,{},std::nullopt,lse,nullptr);
});

static_assert(requires(hk_ops::tensor<kittens::bf16> x, hk_ops::tensor<float> lse,
                       hk_ops::attention::prefix_view p, hk_ops::attention::table_view t) {
    hk_ops::attention::cache_view<kittens::bf16>{x.data(),1,2,64};
    hk_ops::attention::cache_view<kittens::bf16>{x.data(),1,16,2,64};
    hk_ops::attention::launch_paged(x,x,x,x,t,p,16);
    hk_ops::attention::launch_paged(x,x,x,x,t,p,16,true,{},std::nullopt,lse,0);
    hk_ops::attention::launch_paged_varlen(x,x,x,x,p,t,p,1,16);
    hk_ops::attention::launch_paged_varlen(x,x,x,x,p,t,p,1,16,false,{},std::nullopt,lse,nullptr);
});

void smoke_attention(hk_ops::tensor<kittens::bf16> q, hk_ops::tensor<kittens::bf16> out,
                     hk_ops::tensor<float> lse, hipStream_t stream) {
    hk_ops::attention::launch(q,q,q,out,true,0,std::nullopt,lse,stream);
    return;
}

void smoke_gemm(hk_gemm::matrix a, hk_gemm::matrix b, hk_gemm::matrix c,
                hk_gemm::hf_matrix x, hk_gemm::hf_matrix y, hk_gemm::hf_matrix z,
                hipStream_t stream) {
    hk_gemm::launch(a,b,c,stream);
    hk_gemm::launch(x,y,z,stream);
    return;
}

using namespace kittens;
static_assert(sizeof(rt_int8<16,32>)==8 && sizeof(rt_uint8<32,16,col_l>)==8);
static_assert(sizeof(rt_int32<16,16,col_l>)==16 && sizeof(st<int8,64,64>)==4096);
static_assert(sizeof(rv<uint8,16,align_l>)==4 && sizeof(sv<int32,16>)==64);
using view = gl<bf16,-1,-1,-1,-1>;
using half_view = gl<half,-1,-1,-1,-1>;
static_assert(std::is_same_v<rt_hf<16,16>::dtype,half_2>);

__global__ void smoke_half(half_view a, half_view bt, half_view out) {
    rt_hf<16,16> x, y;
    rt_fl<16,16,col_l> acc;
    load(x,a,{0,0});
    load(y,bt,{0,0});
    zero(acc);
    mma_ABt(acc,x,y,acc);
    store(out,acc,{0,0});
    return;
}

__global__ void smoke(view a, view bt, view out) {
    (void)a; (void)bt; (void)out; // Negative branches use only a subset.
#if defined(BAD_TYPE)
    rt<double,16,16,row_l> invalid;
    (void)invalid;
#elif defined(BAD_BYTE_ROW)
    rt_int8<16,16> invalid;
    (void)invalid;
#elif defined(BAD_BYTE_COL)
    rt_uint8<16,32,col_l> invalid;
    (void)invalid;
#elif defined(BAD_BYTE_SIGN)
    rt_int32<16,16,col_l> d{};
    mma_ABt(d,rt_int8<16,32>{},rt_uint8<16,32>{},d);
#elif defined(BAD_BYTE_ACC)
    rt_fl<16,16,col_l> d{};
    mma_ABt(d,rt_int8<16,32>{},rt_int8<16,32>{},d);
#elif defined(BAD_INTEGER_STORE)
    rt_int32<16,16,detail::mmac_native_l> d{};
    store(out,d,{0,0});
#elif defined(BAD_INTEGER_MMA)
    rt_int32<16,16,detail::mmac_native_l> d{};
    mma_ABt(d,rt_int8<16,32>{},rt_int8<16,32>{},d);
#elif defined(BAD_BYTE_NATIVE)
    rt_int8<16,32,detail::mmac_native_l> invalid;
    (void)invalid;
#elif defined(BAD_NATIVE_STORE)
    rt_fl<16,16,detail::mmac_native_l> x;
    store(out,x,{0,0});
#elif defined(BAD_NATIVE_MMA)
    rt_fl<16,16,detail::mmac_native_l> x;
    rt_bf<16,16> y;
    mma_ABt(x,y,y,x);
#elif defined(BAD_LAYOUT)
    rt_bf<16,16,ducks::st_layout::row> invalid;
    (void)invalid;
#elif defined(BAD_HALF_LAYOUT)
    rt_hf<16,16,ducks::st_layout::row> invalid;
    (void)invalid;
#elif defined(BAD_NATIVE_INPUT)
    rt_bf<16,16,detail::mmac_native_l> invalid;
    (void)invalid;
#elif defined(BAD_TRANSPOSE)
    rt_hf<16,32> x;
    transpose_inplace(x);
#elif defined(BAD_SLICE)
    rt_fl<48,16> x;
    (void)subtile_inplace<32>(x,0);
#elif defined(BAD_FLOAT_MMA)
    rt_fl<16,16> x;
    rt_fl<16,16,col_l> c;
    mma_ABt(c,x,x,c);
#elif defined(BAD_HALF_ACC)
    rt_hf<16,16> x;
    mma_ABt(x,x,x,x);
#elif defined(BAD_MIXED_MMA)
    rt_hf<16,16> x;
    rt_bf<16,16> y;
    rt_fl<16,16,col_l> acc;
    mma_ABt(acc,x,y,acc);
#elif defined(BAD_AB_LAYOUT)
    rt_bf<16,16,col_l> x;
    rt_bf<16,16,col_l> y;
    rt_fl<16,16,col_l> c;
    mma_AB(c,x,y,c);
#elif defined(BAD_AB_K)
    rt_bf<16,16,row_l> x;
    rt_bf<32,16,col_l> y;
    rt_fl<16,16,col_l> c;
    mma_AB(c,x,y,c);
#elif defined(BAD_ABt_LAYOUT)
    rt_bf<16,16,col_l> x;
    rt_bf<16,16,row_l> y;
    rt_fl<16,16,col_l> c;
    mma_ABt(c,x,y,c);
#elif defined(BAD_ABt_K)
    rt_bf<16,16,row_l> x;
    rt_bf<16,32,row_l> y;
    rt_fl<16,16,col_l> c;
    mma_ABt(c,x,y,c);
#elif defined(BAD_AtB_LAYOUT)
    rt_bf<16,16,row_l> x;
    rt_bf<16,16,col_l> y;
    rt_fl<16,16,col_l> c;
    mma_AtB(c,x,y,c);
#elif defined(BAD_AtB_K)
    rt_bf<16,16,col_l> x;
    rt_bf<32,16,col_l> y;
    rt_fl<16,16,col_l> c;
    mma_AtB(c,x,y,c);
#elif defined(BAD_AtBt_LAYOUT)
    rt_bf<16,16,row_l> x;
    rt_bf<16,16,row_l> y;
    rt_fl<16,16,col_l> c;
    mma_AtBt(c,x,y,c);
#elif defined(BAD_AtBt_K)
    rt_bf<16,16,col_l> x;
    rt_bf<16,32,row_l> y;
    rt_fl<16,16,col_l> c;
    mma_AtBt(c,x,y,c);
#elif defined(BAD_ROW_MAX_LAYOUT)
    rt_bf<32,48> x;
    rv<bf16,32,naive_l> v;
    row_max(v,x);
#elif defined(BAD_ROW_MAX_LENGTH)
    rt_bf<32,48> x;
    rv<bf16,16,ortho_l> v;
    row_max(v,x);
#elif defined(BAD_ROW_MAX_DTYPE)
    rt_bf<32,48> x;
    rv<half,32,ortho_l> v;
    row_max(v,x);
#elif defined(BAD_COL_MAX_LAYOUT)
    rt_bf<32,48> x;
    rv<bf16,48,naive_l> v;
    col_max(v,x);
#elif defined(BAD_COL_MAX_LENGTH)
    rt_bf<32,48> x;
    rv<bf16,16,align_l> v;
    col_max(v,x);
#elif defined(BAD_COL_MAX_DTYPE)
    rt_bf<32,48> x;
    rv<half,48,align_l> v;
    col_max(v,x);
#elif defined(BAD_SUB_ROW_LAYOUT)
    rt_bf<32,48> x;
    rv<bf16,32,naive_l> v;
    sub_row(x,x,v);
#elif defined(BAD_SUB_ROW_LENGTH)
    rt_bf<32,48> x;
    rv<bf16,16,ortho_l> v;
    sub_row(x,x,v);
#elif defined(BAD_SUB_ROW_DTYPE)
    rt_bf<32,48> x;
    rv<half,32,ortho_l> v;
    sub_row(x,x,v);
#elif defined(BAD_SUB_COL_LAYOUT)
    rt_bf<32,48> x;
    rv<bf16,48,naive_l> v;
    sub_col(x,x,v);
#elif defined(BAD_SUB_COL_LENGTH)
    rt_bf<32,48> x;
    rv<bf16,16,align_l> v;
    sub_col(x,x,v);
#elif defined(BAD_SUB_COL_DTYPE)
    rt_bf<32,48> x;
    rv<half,48,align_l> v;
    sub_col(x,x,v);
#elif defined(BAD_RV)
    (void)sizeof(rv_fl<17>);
#elif defined(BAD_SV)
    (void)sizeof(sv_hf<0>);
#elif defined(BAD_AXIS)
    rt_bf<16,16> x;
    load<3>(x,a,{0,0});
#elif defined(BAD_STORE_AXIS)
    rt_bf<16,16> x;
    store<-1>(out,x,{0,0});
#elif defined(BAD_LOAD_COORD)
    rt_bf<16,16> x;
    load(x,a,coord<rt_bf<16,32>>{1,2});
#elif defined(BAD_STORE_COORD)
    rt_fl<16,16,col_l> acc;
    zero(acc);
    store(out,acc,coord<rt_bf<16,16>>{1,2});
#elif defined(BAD_GROUP_COORD)
    __shared__ st_bf<32,32> tile;
    group<4>::load(tile,a,coord<rt_bf<32,32>>{1,2});
#elif defined(BAD_ST_SHAPE)
    __shared__ st_bf<64,32> tall;
    __shared__ st_bf<32,16> narrow;
    rt_bf<32,32> x;
    load(x,tall);
    load(x,narrow);
#else
    rt_bf<16,16,row_l> x, y;
    rt_fl<16,16,col_l> acc;
    load(x,a,{0,0});
    load(y,bt,{0,0,0,0});
    zero(acc);
    mma_ABt(acc,x,y,acc);
    store(out,acc,{0,0,0,0});
#endif
    return;
}

__device__ void smoke_mask(rt_fl<32,48,col_l>& a, const rt_fl<32,48,col_l>& b) {
    make_causal(a,b);
    make_causal_t(a,b,-INFINITY);
    tril(subtile_inplace<16>(a,1),subtile_inplace<16>(b,0),-1);
    triu(a,b,1);
    right_fill(a,b,48);
    left_fill(a,b,0);
    upper_fill(a,b,16);
    lower_fill(a,b,32,-INFINITY);
#if defined(BAD_MASK_LAYOUT)
    rt_fl<32,48> dst;
    tril(dst,b,0);
#elif defined(BAD_MASK_TYPE)
    rt_hf<32,48,col_l> dst;
    tril(dst,b,0);
#elif defined(BAD_MASK_LENGTH)
    tril(a,subtile_inplace<16>(b,0),0);
#elif defined(BAD_MASK_CONST)
    tril(subtile_inplace<16>(b,0),subtile_inplace<16>(b,1),0);
#elif defined(BAD_MASK_NATIVE)
    rt_fl<32,48,detail::mmac_native_l> acc;
    tril(acc,acc,0);
#endif
    return;
}

#if defined(BAD_FP8_HEADER)
#include "hcu/arch/gfx938/fp8.cuh"
#elif defined(BAD_FP8_TARGET)
kittens::fp8e4m3 unsupported;
#elif defined(KITTENS_GFX938)
static_assert(sizeof(fp8e4m3_2)==2 && sizeof(fp8e5m2_4)==4);
static_assert(!std::is_convertible_v<float,bf8> && !std::is_convertible_v<bf8,float>);
static_assert(sizeof(rt_base<bf8,col_l>)==8 && sizeof(rt_base<fp8e4m3,row_l>)==8);
static_assert(st_fp8e4m3<32,64>::index(128)==136);
__device__ void smoke_fp8(rt_fp8e4m3<16,32>& a, rt_fp8e5m2<16,32>& b, rt_fl<16,16,col_l>& d) {
#if defined(BAD_FP8_ROW)
    rt_fp8e4m3<16,16> bad;
#elif defined(BAD_FP8_COL)
    rt_fp8e5m2<16,32,col_l> bad;
#elif defined(BAD_FP8_SWAP)
    swap_layout_inplace(a);
#elif defined(BAD_FP8_SLICE)
    rt_fp8e4m3<32,16,col_l> tile;
    subtile_inplace<16>(tile,0);
#elif defined(BAD_FP8_K)
    rt_fp8e5m2<16,64> other;
    mma_ABt(d,a,other,d);
#elif defined(BAD_FP8_BF)
    rt_bf<16,32> other;
    mma_ABt(d,a,other,d);
#elif defined(BAD_FP8_HF)
    rt_hf<16,32> other;
    mma_ABt(d,a,other,d);
#else
    mma_ABt(d,a,b,d);
#endif
    return;
}
#endif

#include "kernels/hcu/ops_bwd/kernel.cuh"
namespace hk_ops::backward {
static_assert(requires(tensor<kittens::bf16> a,tensor<kittens::half> b,norm_options<kittens::half> o) {
    rotary(a,a,a,a,nullptr);
    softmax(b,b,b);
    rmsnorm(a,a,a,a);
    layernorm(b,b,b,b,o,nullptr);
});
static_assert(!std::is_convertible_v<bool,fa::index_arg<int>>);
static_assert(requires(tensor<kittens::bf16> x,tensor<float> l,hk_ops::attention::prefix_view c) {
    attention(x,x,x,x,x,l,x,x,x);
    attention_varlen(x,x,x,x,x,l,x,x,x,c,c,16,16);
});
#if defined(BAD_ATTN_BWD_MIX) || defined(BAD_ATTN_BWD_LSE) || defined(BAD_ATTN_BWD_KV)
void bad_attention(tensor<kittens::bf16> a,tensor<kittens::half> b,tensor<float> l) {
#if defined(BAD_ATTN_BWD_MIX)
    attention(a,a,a,a,a,l,a,a,b);
#elif defined(BAD_ATTN_BWD_LSE)
    attention(a,a,a,a,a,a,a,a,a);
#else
    attention_varlen(a,a,b,b,a,l,a,a,a,{},{},4,4);
#endif
    return;
}
#endif
#ifdef BAD_BWD_TYPE
norm_options<float> bad;
#endif
#ifdef BAD_BWD_MIX
void fail(tensor<kittens::half> a,tensor<kittens::bf16> b) {
    softmax(a,a,b);
    return;
}
#endif
#ifdef BAD_BWD_BOOL
epsilon bad(true);
#endif
} // namespace hk_ops::backward
