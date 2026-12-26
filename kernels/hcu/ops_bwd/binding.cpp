// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.

#include "kernel.cuh"
#include <optional>
#include "pyutils/pyutils.cuh"

namespace py = pybind11;
namespace {
using obj = py::object;

// The module owns the capsule. Each callable also retains it so an imported
// function remains valid if the module attribute is removed. No static Python
// references survive interpreter shutdown.
struct Handles {
    py::module_ torch=py::module_::import("torch");
    obj tensor=torch.attr("Tensor"), bf=torch.attr("bfloat16"), fp=torch.attr("float16");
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
        auto view=[&]<class U=T>(const obj& a,bool optional=false) {
            if (optional && a.is_none()) return hk_ops::tensor<U>{};
            if (!py::isinstance(a,types.tensor) || !a.attr("is_cuda").cast<bool>() ||
                a.attr("device").attr("index").cast<int>()!=device)
                throw py::value_error("all tensors must be on the same GPU");
            auto expected=std::is_same_v<U,float> ? types.f32.ptr() : dtype.ptr();
            if (a.attr("dtype").ptr()!=expected) throw py::value_error("dtype mismatch");
            if (a.attr("layout").ptr()!=types.strided.ptr() ||
                !a.attr("is_contiguous")().cast<bool>() || a.attr("is_neg")().cast<bool>())
                throw py::value_error("expected contiguous storage without a negative view bit");
            py::tuple shape=a.attr("shape");
            if (!shape.size() || shape.size()>4) throw py::value_error("expected rank 1 to 4");
            int64_t dims[4];
            for (size_t i=0; i<shape.size(); ++i) dims[i]=shape[i].cast<int64_t>();
            auto ptr=a.attr("data_ptr")().cast<uintptr_t>();
            return hk_ops::tensor<U>{reinterpret_cast<U*>(ptr),std::span<const int64_t>(dims,shape.size())};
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

using namespace hk_ops::backward;

template<bool Layer>
void norm(const py::capsule& owner,const obj& dout,const obj& x,const obj& w,const obj& dx,
          const obj& eps,const obj& res,const obj& dr,const obj& dw,const obj& db,
          const obj& rstd,const obj& mean) {
    if (PyBool_Check(eps.ptr()) || !(PyLong_Check(eps.ptr()) || PyFloat_Check(eps.ptr())))
        throw py::type_error("epsilon must be a real number");
    float e=eps.cast<float>();
    dispatch(owner,dout,[&]<class T>(hk_ops::tensor<T> dy,auto v,hipStream_t st) {
        norm_options<T> o;
        o.eps=e;
        o.residual=v(res,true);
        o.d_residual=v(dr,true);
        o.rstd=v.template operator()<float>(rstd,true);
        o.mean=v.template operator()<float>(mean,true);
        auto grad=[&](const obj& z,auto& narrow,auto& full) {
            if (!z.is_none() && py::isinstance(z,handles(owner).tensor) &&
                z.attr("dtype").ptr()==handles(owner).f32.ptr())
                full=v.template operator()<float>(z);
            else narrow=v(z,true);
            return;
        };
        grad(dw,o.dw,o.dw_fp32);
        grad(db,o.db,o.db_fp32);
        if constexpr (Layer) layernorm(dy,v(x),v(w),v(dx),o,st);
        else rmsnorm(dy,v(x),v(w),v(dx),o,st);
        return;
    });
    return;
}

template<class I>
I integer(const obj& x) {
    if (PyBool_Check(x.ptr()) || !PyLong_Check(x.ptr()))
        throw py::type_error("expected an integer");
    return x.cast<I>();
}

template<bool Packed>
void attn(const py::capsule& owner,const obj& dy,const obj& q,const obj& k,const obj& v,
          const obj& out,const obj& lse,const obj& dq,const obj& dk,const obj& dv,
          const obj& causal,const obj& scale,const obj& left,const obj& right,int64_t offset,
          const obj& cq=py::none(),const obj& ck=py::none(),int max_q=0,int max_k=0) {
    if (!PyBool_Check(causal.ptr())) throw py::type_error("expected bool causal flag");
    std::optional<float> factor;
    if (!scale.is_none()) {
        if (PyBool_Check(scale.ptr()) || !(PyLong_Check(scale.ptr()) || PyFloat_Check(scale.ptr())))
            throw py::type_error("expected real scale");
        factor=scale.cast<float>();
    }
    hk_ops::attention::window win{integer<int>(left),integer<int>(right)};
    dispatch(owner,dy,[&]<class T>(hk_ops::tensor<T> grad,auto view,hipStream_t st) {
        auto logsum=view.template operator()<float>(lse);
        if constexpr (!Packed) {
            attention(grad,view(q),view(k),view(v),view(out),logsum,view(dq),view(dk),view(dv),
                      causal.cast<bool>(),offset,win,factor,st);
        } else {
            const auto& types=handles(owner);
            auto extra=[&](const obj& a,PyObject* expected,size_t rank) {
                if (!py::isinstance(a,types.tensor) || !a.attr("is_cuda").cast<bool>() ||
                    a.attr("device").attr("index").cast<int>()!=dy.attr("device").attr("index").cast<int>() ||
                    a.attr("dtype").ptr()!=expected || a.attr("layout").ptr()!=types.strided.ptr() ||
                    !a.attr("is_contiguous")().cast<bool>() || a.attr("is_neg")().cast<bool>() ||
                    a.attr("ndim").cast<size_t>()!=rank)
                    throw py::value_error("invalid packed tensor, dtype or device");
                return a.attr("data_ptr")().cast<uintptr_t>();
            };
            auto kv=[&](const obj& a) {
                auto ptr=extra(a,dy.attr("dtype").ptr(),3);
                py::tuple s=a.attr("shape");
                return hk_ops::attention::kv_view<T>(reinterpret_cast<T*>(ptr),
                    s[0].cast<int64_t>(),s[1].cast<int64_t>(),s[2].cast<int64_t>());
            };
            auto prefix=[&](const obj& a) {
                auto ptr=extra(a,types.i32.ptr(),1);
                return hk_ops::attention::prefix_view{reinterpret_cast<const int32_t*>(ptr),
                                                       a.attr("numel")().cast<int64_t>()};
            };
            attention_varlen(grad,view(q),kv(k),kv(v),view(out),logsum,view(dq),kv(dk),kv(dv),
                             prefix(cq),prefix(ck),max_q,max_k,causal.cast<bool>(),win,factor,st);
        }
        return;
    });
    return;
}
} // namespace

PYBIND11_MODULE(tk_ops_bwd,m) {
    using py::arg;
    py::capsule owner(new Cache, [](void* p) { delete static_cast<Cache*>(p); });
    m.add_object("_handles",owner);
    m.def("rotary_backward",[owner](const obj& dout,const obj& cos,const obj& sin,const obj& dx) {
        dispatch(owner,dout,[&](auto dy,auto v,hipStream_t st) {
            rotary(dy,v(cos),v(sin),v(dx),st);
            return;
        });
        return;
    },arg("dout"),arg("cos"),arg("sin"),arg("dx"));
    m.def("softmax_backward",[owner](const obj& dout,const obj& y,const obj& dx) {
        dispatch(owner,dout,[&](auto dy,auto v,hipStream_t st) {
            softmax(dy,v(y),v(dx),st);
            return;
        });
        return;
    },arg("dout"),arg("y"),arg("dx"));
    m.def("rmsnorm_backward",[owner](const obj& dy,const obj& x,const obj& w,const obj& dx,
          const obj& eps,const obj& res,const obj& dr,const obj& dw,const obj& rstd) {
        norm<false>(owner,dy,x,w,dx,eps,res,dr,dw,py::none(),rstd,py::none());
        return;
    },arg("dout"),arg("x"),arg("weight"),arg("dx"),py::kw_only(),arg("eps")=1.e-5f,
       arg("residual")=py::none(),arg("d_residual")=py::none(),arg("dw")=py::none(),
       arg("rstd")=py::none());
    m.def("layernorm_backward",[owner](const obj& dy,const obj& x,const obj& w,const obj& dx,
          const obj& eps,const obj& res,const obj& dr,const obj& dw,const obj& db,
          const obj& rstd,const obj& mean) {
        norm<true>(owner,dy,x,w,dx,eps,res,dr,dw,db,rstd,mean);
        return;
    },arg("dout"),arg("x"),arg("weight"),arg("dx"),py::kw_only(),arg("eps")=1.e-5f,
       arg("residual")=py::none(),arg("d_residual")=py::none(),arg("dw")=py::none(),
       arg("db")=py::none(),arg("rstd")=py::none(),arg("mean")=py::none());
    m.def("attention_backward",[owner](const obj& dy,const obj& q,const obj& k,const obj& v,
          const obj& out,const obj& lse,const obj& dq,const obj& dk,const obj& dv,
          const obj& causal,const obj& offset,const obj& scale,const obj& left,const obj& right) {
        attn<false>(owner,dy,q,k,v,out,lse,dq,dk,dv,causal,scale,left,right,integer<int64_t>(offset));
        return;
    },arg("dout"),arg("q"),arg("k"),arg("v"),arg("out"),arg("lse"),arg("dq"),arg("dk"),arg("dv"),
       arg("causal")=false,arg("causal_offset")=0,arg("scale")=py::none(),py::kw_only(),
       arg("window_left")=-1,arg("window_right")=-1);
    m.def("attention_varlen_backward",[owner](const obj& dy,const obj& q,const obj& k,const obj& v,
          const obj& out,const obj& lse,const obj& dq,const obj& dk,const obj& dv,
          const obj& cq,const obj& ck,const obj& max_q,const obj& max_k,
          const obj& causal,const obj& scale,const obj& left,const obj& right) {
        attn<true>(owner,dy,q,k,v,out,lse,dq,dk,dv,causal,scale,left,right,0,cq,ck,
                   integer<int>(max_q),integer<int>(max_k));
        return;
    },arg("dout"),arg("q"),arg("k"),arg("v"),arg("out"),arg("lse"),arg("dq"),arg("dk"),arg("dv"),
       arg("cu_seqlens_q"),arg("cu_seqlens_k"),arg("max_seqlen_q"),arg("max_seqlen_k"),
       arg("causal")=false,arg("scale")=py::none(),py::kw_only(),arg("window_left")=-1,
       arg("window_right")=-1);
    return;
}
