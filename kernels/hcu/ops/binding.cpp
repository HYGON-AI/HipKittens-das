// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.

#include "kernels/hcu/rotary/kernel.cuh"
#include "kernels/hcu/softmax/kernel.cuh"
#include "kernels/hcu/layernorm/kernel.cuh"
#include "kernels/hcu/attn/kernel.cuh"
#include "pyutils/pyutils.cuh"

namespace py = pybind11;
namespace {
using obj = py::object;

template<class I>
I integer(const obj& x) {
    if (!PyLong_Check(x.ptr()) || PyBool_Check(x.ptr()))
        throw py::type_error("expected an integer, not bool");
    return x.cast<I>();
}

// The module owns the capsule. Each callable also retains it so an imported
// function remains valid if the module attribute is removed. No static Python
// references survive interpreter shutdown.
struct Handles {
    py::module_ torch=py::module_::import("torch");
    obj tensor=torch.attr("Tensor"), bf=torch.attr("bfloat16"), fp=torch.attr("float16");
#ifdef KITTENS_GFX938
    obj e4=torch.attr("float8_e4m3fn"), e5=torch.attr("float8_e5m2");
#endif
    obj f32=torch.attr("float32"), i32=torch.attr("int32"), strided=torch.attr("strided");
};
using Cache=std::optional<Handles>;

const Handles& handles(const py::capsule& owner) {
    auto& slot=*owner.get_pointer<Cache>();
    if (!slot) {
        // Import can temporarily release the GIL. Publish only a complete set.
        Handles ready;
        if (!slot) slot.emplace(std::move(ready));
    }
    return *slot;
}

template<class F>
void dispatch(const py::capsule& owner, const obj& x, F submit) {
    const auto& types=handles(owner);
    if (!py::isinstance(x,types.tensor) || !x.attr("is_cuda").cast<bool>())
        throw py::value_error("expected a GPU tensor");
    obj dtype=x.attr("dtype");
    int device=x.attr("device").attr("index").cast<int>();
    kittens::py::scoped_device guard(device);
    auto invoke=[&]<class T>() {
        auto view=[&]<class U=T>(const obj& a, bool optional=false) {
            using KV=hk_ops::attention::kv_view<T>;
            using Cache=hk_ops::attention::cache_view<T>;
            using Table=hk_ops::attention::table_view;
            constexpr bool table=std::is_same_v<U,Table>;
            constexpr bool prefix=std::is_same_v<U,int32_t>;
            if constexpr (!prefix && !table && !std::is_same_v<U,Cache> && !std::is_same_v<U,KV>)
                if (optional && a.is_none()) return hk_ops::tensor<U>{};
            if (!py::isinstance(a,types.tensor) || !a.attr("is_cuda").cast<bool>() ||
                a.attr("device").attr("index").cast<int>()!=device)
                throw py::value_error("all tensors must be on the same GPU");
            auto expected=(prefix || table) ? types.i32.ptr() :
                          std::is_same_v<U,float> ? types.f32.ptr() : dtype.ptr();
            if (a.attr("dtype").ptr()!=expected) throw py::value_error("dtype mismatch");
            if (a.attr("layout").ptr()!=types.strided.ptr() ||
                (!table && !a.attr("is_contiguous")().cast<bool>()) || a.attr("is_neg")().cast<bool>())
                throw py::value_error("expected a contiguous dense tensor without a negative view bit");
            py::tuple shape=a.attr("shape");
            if (!shape.size() || shape.size()>4) throw py::value_error("expected rank 1 to 4");
            int64_t dims[4];
            for (size_t i=0; i<shape.size(); ++i) dims[i]=shape[i].cast<int64_t>();
            auto ptr=a.attr("data_ptr")().cast<uintptr_t>();
            if constexpr (table) {
                if (shape.size()!=2) throw py::value_error("expected page table [B,cols]");
                auto pitch=a.attr("stride")(0).cast<int64_t>();
                if ((dims[1]>1 && a.attr("stride")(1).cast<int64_t>()!=1) ||
                    (dims[1] && pitch<dims[1])) throw py::value_error("invalid page table strides");
                return Table{reinterpret_cast<const int32_t*>(ptr),dims[0],dims[1],pitch};
            } else if constexpr (std::is_same_v<U,Cache>) {
                auto data=reinterpret_cast<T*>(ptr);
                if (shape.size()==3) return Cache{data,dims[0],dims[1],dims[2]};
                if (shape.size()!=4) throw py::value_error("expected rank 3 or 4 cache");
                return Cache{data,dims[0],dims[1],dims[2],dims[3]};
            } else if constexpr (prefix) {
                if (shape.size()!=1) throw py::value_error("expected a 1D prefix");
                return hk_ops::attention::prefix_view{reinterpret_cast<const int32_t*>(ptr),dims[0]};
            } else if constexpr (std::is_same_v<U,KV>) {
                if (shape.size()!=3) throw py::value_error("expected packed KV");
                return KV{reinterpret_cast<T*>(ptr),dims[0],dims[1],dims[2]};
            } else return hk_ops::tensor<U>{reinterpret_cast<U*>(ptr),std::span<const int64_t>(dims,shape.size())};
        };
        submit(view(x),view,kittens::py::current_stream(types.torch,x));
        return;
    };
    if (dtype.ptr()==types.bf.ptr()) invoke.template operator()<kittens::bf16>();
    else if (dtype.ptr()==types.fp.ptr()) invoke.template operator()<kittens::half>();
    else throw py::value_error("expected bfloat16 or float16");
    guard.restore();
    return;
}

void register_fp8(py::module_& m,const py::capsule& owner);
} // namespace

PYBIND11_MODULE(tk_ops,m) {
    using py::arg;
    py::capsule owner(new Cache, [](void* p) { delete static_cast<Cache*>(p); });
    m.add_object("_handles",owner);
    m.def("dispatch_attention",[owner](const obj& q,const obj& k,const obj& value,const obj& out,
                                  bool causal,const obj& offset,const obj& scale,const obj& lse,
                                  const obj& left,const obj& right) {
        std::optional<float> factor;
        if (!scale.is_none()) factor=scale.cast<float>();
        auto off=integer<int64_t>(offset);
        hk_ops::attention::window win{integer<int>(left),integer<int>(right)};
        dispatch(owner,q,[&](auto a,auto v,hipStream_t st) {
            auto z=v.template operator()<float>(lse,true);
            if (win.left<0 && win.right<0)
                hk_ops::attention::launch(a,v(k),v(value),v(out),causal,off,factor,z,st);
            else hk_ops::attention::launch(a,v(k),v(value),v(out),win,causal,off,factor,z,st);
        });
    },arg("q"),arg("k"),arg("v"),arg("out"),arg("causal")=false,
       arg("causal_offset")=0,arg("scale")=py::none(),arg("lse")=py::none(),
       py::kw_only(),arg("window_left")=-1,arg("window_right")=-1);
    m.def("dispatch_attention_varlen",[owner](const obj& q,const obj& k,const obj& value,const obj& out,
                                         const obj& cq,const obj& ck,const obj& mq,const obj& mk,
                                         bool causal,const obj& scale,const obj& lse,
                                         const obj& left,const obj& right) {
        std::optional<float> factor;
        if (!scale.is_none()) factor=scale.cast<float>();
        hk_ops::attention::window win{integer<int>(left),integer<int>(right)};
        dispatch(owner,q,[&]<class T>(hk_ops::tensor<T> a,auto v,hipStream_t st) {
            using KV=hk_ops::attention::kv_view<T>;
            auto prefix=[&](const obj& x) { return v.template operator()<int32_t>(x); };
            hk_ops::attention::launch_varlen(a,v.template operator()<KV>(k),
                v.template operator()<KV>(value),v(out),prefix(cq),prefix(ck),
                integer<int>(mq),integer<int>(mk),causal,win,factor,v.template operator()<float>(lse,true),st);
        });
    },arg("q"),arg("k"),arg("v"),arg("out"),arg("cu_seqlens_q"),arg("cu_seqlens_k"),
       arg("max_seqlen_q"),arg("max_seqlen_k"),arg("causal")=false,arg("scale")=py::none(),
       arg("lse")=py::none(),py::kw_only(),arg("window_left")=-1,arg("window_right")=-1);
    m.def("dispatch_rotary",[owner](const obj& x,const obj& cos,const obj& sin,const obj& out) {
        dispatch(owner,x,[&](auto a,auto v,hipStream_t st) {
            hk_ops::rotary::launch(a,v(cos),v(sin),v(out),st);
            return;
        });
        return;
    },arg("x"),arg("cos"),arg("sin"),arg("out"));
    m.def("dispatch_softmax",[owner](const obj& x,const obj& out) {
        dispatch(owner,x,[&](auto a,auto v,hipStream_t st) {
            hk_ops::softmax::launch(a,v(out),st);
            return;
        });
        return;
    },arg("x"),arg("out"));
    m.def("dispatch_rmsnorm",[owner](const obj& x,const obj& weight,const obj& out,float eps,
                                const obj& residual,const obj& out_resid) {
        dispatch(owner,x,[&](auto a,auto v,hipStream_t st) {
            hk_ops::rmsnorm::launch(a,v(weight),v(out),eps,v(residual,true),v(out_resid,true),st);
            return;
        });
        return;
    },arg("x"),arg("weight"),arg("out"),arg("eps")=1e-5f,
       arg("residual")=py::none(),arg("out_resid")=py::none());
    m.def("dispatch_layernorm",[owner](const obj& x,const obj& weight,const obj& bias,const obj& out,
                                  float eps,const obj& residual,const obj& out_resid) {
        dispatch(owner,x,[&](auto a,auto v,hipStream_t st) {
            hk_ops::layernorm::launch(a,v(weight),v(bias),v(out),eps,v(residual,true),v(out_resid,true),st);
            return;
        });
        return;
    },arg("x"),arg("weight"),arg("bias"),arg("out"),arg("eps")=1e-5f,
       arg("residual")=py::none(),arg("out_resid")=py::none());
    m.def("dispatch_attention_paged",[owner](const obj& q,const obj& k,const obj& value,const obj& out,
            const obj& table,const obj& lengths,const obj& mk,
            bool causal,const obj& scale,const obj& lse,const obj& left,const obj& right) {
        using namespace hk_ops::attention;
        std::optional<float> factor;
        if (!scale.is_none()) factor=scale.cast<float>();
        window win{integer<int>(left),integer<int>(right)};
        dispatch(owner,q,[&]<class T>(hk_ops::tensor<T> a,auto v,hipStream_t st) {
            auto cache=[&](const obj& x) { return v.template operator()<cache_view<T>>(x); };
            auto ints=[&](const obj& x) { return v.template operator()<int32_t>(x); };
            launch_paged(a,cache(k),cache(value),v(out),
                v.template operator()<table_view>(table),ints(lengths),integer<int>(mk),
                causal,win,factor,v.template operator()<float>(lse,true),st);
        });
    },arg("q"),arg("k_cache"),arg("v_cache"),arg("out"),
       arg("block_table"),arg("seqlens_k"),arg("max_seqlen_k"),
       arg("causal")=false,arg("scale")=py::none(),arg("lse")=py::none(),py::kw_only(),
       arg("window_left")=-1,arg("window_right")=-1);
    m.def("dispatch_attention_paged_varlen",[owner](const obj& q,const obj& k,const obj& value,const obj& out,
            const obj& cq,const obj& table,const obj& lengths,const obj& mq,const obj& mk,
            bool causal,const obj& scale,const obj& lse,const obj& left,const obj& right) {
        using namespace hk_ops::attention;
        std::optional<float> factor;
        if (!scale.is_none()) factor=scale.cast<float>();
        window win{integer<int>(left),integer<int>(right)};
        dispatch(owner,q,[&]<class T>(hk_ops::tensor<T> a,auto v,hipStream_t st) {
            auto cache=[&](const obj& x) { return v.template operator()<cache_view<T>>(x); };
            auto ints=[&](const obj& x) { return v.template operator()<int32_t>(x); };
            launch_paged_varlen(a,cache(k),cache(value),v(out),ints(cq),
                v.template operator()<table_view>(table),ints(lengths),integer<int>(mq),integer<int>(mk),
                causal,win,factor,v.template operator()<float>(lse,true),st);
        });
    },arg("q"),arg("k_cache"),arg("v_cache"),arg("out"),arg("cu_seqlens_q"),
       arg("block_table"),arg("seqlens_k"),arg("max_seqlen_q"),arg("max_seqlen_k"),
       arg("causal")=false,arg("scale")=py::none(),arg("lse")=py::none(),py::kw_only(),
       arg("window_left")=-1,arg("window_right")=-1);
    register_fp8(m,owner);
    return;
}

#ifdef KITTENS_GFX938
#include "kernels/hcu/attn/fp8.cuh"
#endif

namespace {
#ifdef KITTENS_GFX938
struct Fp8Call {
    const Handles& types;
    int device;

    struct View {
        uintptr_t ptr;
        int64_t dims[4];
        size_t rank;
        PyObject* dtype;
    };

    View read(const obj& x,PyObject* expected=nullptr,bool table=false) const {
        if (!py::isinstance(x,types.tensor) || !x.attr("is_cuda").cast<bool>() ||
            x.attr("device").attr("index").cast<int>()!=device ||
            x.attr("layout").ptr()!=types.strided.ptr() || x.attr("is_neg")().cast<bool>() ||
            (!table && !x.attr("is_contiguous")().cast<bool>()))
            throw py::value_error("invalid device, layout or strides");
        View v{};
        v.dtype=x.attr("dtype").ptr();
        if (expected && v.dtype!=expected) throw py::value_error("unexpected tensor dtype");
        py::tuple shape=x.attr("shape");
        v.rank=shape.size();
        if (!v.rank || v.rank>4) throw py::value_error("invalid tensor rank");
        for (size_t i=0;i<v.rank;i++) {
            v.dims[i]=shape[i].cast<int64_t>();
            if (x.attr("stride")(i).cast<int64_t>()<0) throw py::value_error("negative stride");
        }
        v.ptr=x.attr("data_ptr")().cast<uintptr_t>();
        return v;
    }

    hk_ops::attention::fp8_view view(const obj& x) const {
        auto v=read(x);
        std::span<const int64_t> shape(v.dims,v.rank);
        if (v.dtype==types.e4.ptr()) return {reinterpret_cast<kittens::fp8e4m3*>(v.ptr),shape};
        if (v.dtype==types.e5.ptr()) return {reinterpret_cast<kittens::bf8*>(v.ptr),shape};
        if (v.dtype==types.bf.ptr()) return {reinterpret_cast<kittens::bf16*>(v.ptr),shape};
        if (v.dtype==types.fp.ptr()) return {reinterpret_cast<kittens::half*>(v.ptr),shape};
        throw py::value_error("expected OCP FP8, BF16 or FP16");
    }

    hk_ops::attention::descale_view scale(const obj& x) const {
        if (x.is_none()) return {};
        auto v=read(x,types.f32.ptr());
        if (v.rank!=1 || !v.dims[0]) throw py::value_error("expected nonempty scale vector");
        return {reinterpret_cast<const float*>(v.ptr),v.dims[0]};
    }

    hk_ops::attention::prefix_view prefix(const obj& x) const {
        auto v=read(x,types.i32.ptr());
        if (v.rank!=1) throw py::value_error("expected int32 vector");
        return {reinterpret_cast<const int32_t*>(v.ptr),v.dims[0]};
    }

    hk_ops::attention::table_view table(const obj& x) const {
        auto v=read(x,types.i32.ptr(),true);
        if (v.rank!=2 || (v.dims[1]>1 && x.attr("stride")(1).cast<int64_t>()!=1))
            throw py::value_error("invalid page table");
        return {reinterpret_cast<const int32_t*>(v.ptr),v.dims[0],v.dims[1],x.attr("stride")(0).cast<int64_t>()};
    }

    hk_ops::tensor<float> logs(const obj& x) const {
        if (x.is_none()) return {};
        auto v=read(x,types.f32.ptr());
        return {reinterpret_cast<float*>(v.ptr),std::span<const int64_t>(v.dims,v.rank)};
    }
};

template<class F>
void dispatch_fp8(const py::capsule& owner,const obj& q,const obj& k,const obj& v,const obj& out,
                  const obj& sq,const obj& sk,const obj& sv,const obj& so,const obj& scale,
                  const obj& lse,const obj& left,const obj& right,F run) {
    using namespace hk_ops::attention;
    const auto& types=handles(owner);
    if (!py::isinstance(q,types.tensor) || !q.attr("is_cuda").cast<bool>())
        throw py::value_error("expected GPU queries");
    int device=q.attr("device").attr("index").cast<int>();
    kittens::py::scoped_device guard(device);
    Fp8Call x{types,device};
    fp8_scales scales{x.scale(sq),x.scale(sk),x.scale(sv),x.scale(so)};
    window win{integer<int>(left),integer<int>(right)};
    std::optional<float> factor;
    if (!scale.is_none()) factor=scale.cast<float>();
    run(x,x.view(q),x.view(k),x.view(v),x.view(out),scales,win,factor,x.logs(lse),
        kittens::py::current_stream(types.torch,q));
    guard.restore();
    return;
}
#endif

void register_fp8(py::module_& m,[[maybe_unused]] const py::capsule& owner) {
    using py::arg;
#ifdef KITTENS_GFX938
    m.def("dispatch_attention_fp8",[owner](const obj& q,const obj& k,const obj& v,const obj& out,
            bool causal,const obj& offset,const obj& scale,const obj& lse,
            const obj& sq,const obj& sk,const obj& sv,const obj& so,const obj& left,const obj& right) {
        dispatch_fp8(owner,q,k,v,out,sq,sk,sv,so,scale,lse,left,right,
            [&](const Fp8Call&,auto a,auto b,auto c,auto y,auto scales,auto win,auto factor,auto z,auto st) {
                hk_ops::attention::launch_fp8(a,b,c,y,
                    scales,causal,integer<int64_t>(offset),win,factor,z,st);
                return;
            });
        return;
    },arg("q"),arg("k"),arg("v"),arg("out"),
       arg("causal")=false,arg("causal_offset")=0,arg("scale")=py::none(),arg("lse")=py::none(),py::kw_only(),
       arg("q_scale")=py::none(),arg("k_scale"),arg("v_scale"),arg("out_scale")=py::none(),
       arg("window_left")=-1,arg("window_right")=-1);
    m.def("dispatch_attention_varlen_fp8",[owner](const obj& q,const obj& k,const obj& v,const obj& out,
            const obj& cq,const obj& ck,const obj& mq,const obj& mk,
            bool causal,const obj& scale,const obj& lse,
            const obj& sq,const obj& sk,const obj& sv,const obj& so,const obj& left,const obj& right) {
        dispatch_fp8(owner,q,k,v,out,sq,sk,sv,so,scale,lse,left,right,
            [&](const Fp8Call& x,auto a,auto b,auto c,auto y,auto scales,auto win,auto factor,auto z,auto st) {
                hk_ops::attention::launch_varlen_fp8(a,b,c,y,x.prefix(cq),x.prefix(ck),integer<int>(mq),integer<int>(mk),
                    scales,causal,win,factor,z,st);
                return;
            });
        return;
    },arg("q"),arg("k"),arg("v"),arg("out"),arg("cu_seqlens_q"),arg("cu_seqlens_k"),arg("max_seqlen_q"),arg("max_seqlen_k"),
       arg("causal")=false,arg("scale")=py::none(),arg("lse")=py::none(),py::kw_only(),
       arg("q_scale")=py::none(),arg("k_scale"),arg("v_scale"),arg("out_scale")=py::none(),
       arg("window_left")=-1,arg("window_right")=-1);
    m.def("dispatch_attention_paged_fp8",[owner](const obj& q,const obj& k,const obj& v,const obj& out,
            const obj& table,const obj& lengths,const obj& mk,
            bool causal,const obj& scale,const obj& lse,
            const obj& sq,const obj& sk,const obj& sv,const obj& so,const obj& left,const obj& right) {
        dispatch_fp8(owner,q,k,v,out,sq,sk,sv,so,scale,lse,left,right,
            [&](const Fp8Call& x,auto a,auto b,auto c,auto y,auto scales,auto win,auto factor,auto z,auto st) {
                hk_ops::attention::launch_paged_fp8(a,b,c,y,x.table(table),x.prefix(lengths),integer<int>(mk),
                    scales,causal,win,factor,z,st);
                return;
            });
        return;
    },arg("q"),arg("k_cache"),arg("v_cache"),arg("out"),arg("block_table"),arg("seqlens_k"),arg("max_seqlen_k"),
       arg("causal")=false,arg("scale")=py::none(),arg("lse")=py::none(),py::kw_only(),
       arg("q_scale")=py::none(),arg("k_scale"),arg("v_scale"),arg("out_scale")=py::none(),
       arg("window_left")=-1,arg("window_right")=-1);
    m.def("dispatch_attention_paged_varlen_fp8",[owner](const obj& q,const obj& k,const obj& v,const obj& out,
            const obj& cq,const obj& table,const obj& lengths,const obj& mq,const obj& mk,
            bool causal,const obj& scale,const obj& lse,
            const obj& sq,const obj& sk,const obj& sv,const obj& so,const obj& left,const obj& right) {
        dispatch_fp8(owner,q,k,v,out,sq,sk,sv,so,scale,lse,left,right,
            [&](const Fp8Call& x,auto a,auto b,auto c,auto y,auto scales,auto win,auto factor,auto z,auto st) {
                hk_ops::attention::launch_paged_varlen_fp8(a,b,c,y,x.prefix(cq),x.table(table),x.prefix(lengths),integer<int>(mq),integer<int>(mk),
                    scales,causal,win,factor,z,st);
                return;
            });
        return;
    },arg("q"),arg("k_cache"),arg("v_cache"),arg("out"),arg("cu_seqlens_q"),arg("block_table"),arg("seqlens_k"),arg("max_seqlen_q"),arg("max_seqlen_k"),
       arg("causal")=false,arg("scale")=py::none(),arg("lse")=py::none(),py::kw_only(),
       arg("q_scale")=py::none(),arg("k_scale"),arg("v_scale"),arg("out_scale")=py::none(),
       arg("window_left")=-1,arg("window_right")=-1);
#else
    for (const char* name : {"dispatch_attention_fp8","dispatch_attention_varlen_fp8",
                             "dispatch_attention_paged_fp8","dispatch_attention_paged_varlen_fp8"})
        m.def(name,[](py::args,py::kwargs) { throw py::value_error("OCP FP8 attention requires gfx938"); });
#endif
    return;
}
} // namespace
