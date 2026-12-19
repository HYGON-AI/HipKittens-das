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

template<class F>
void dispatch(const obj& x, F submit) {
    auto torch=py::module_::import("torch");
    if (!py::isinstance(x,torch.attr("Tensor")) || !x.attr("is_cuda").cast<bool>())
        throw py::value_error("expected a GPU tensor");
    obj dtype=x.attr("dtype");
    int device=x.attr("device").attr("index").cast<int>();
    kittens::py::scoped_device guard(device);
    auto invoke=[&]<class T>() {
        auto view=[&]<class U=T>(const obj& a, bool optional=false) -> hk_ops::tensor<U> {
            if (optional && a.is_none()) return {};
            if (!py::isinstance(a,torch.attr("Tensor")) || !a.attr("is_cuda").cast<bool>() ||
                a.attr("device").attr("index").cast<int>()!=device)
                throw py::value_error("all tensors must be on the same GPU");
            auto expected=std::is_same_v<U,float>?torch.attr("float32").ptr():dtype.ptr();
            if (a.attr("dtype").ptr()!=expected) throw py::value_error("dtype mismatch");
            if (a.attr("layout").ptr()!=torch.attr("strided").ptr() ||
                !a.attr("is_contiguous")().cast<bool>() || a.attr("is_neg")().cast<bool>())
                throw py::value_error("expected a contiguous dense tensor without a negative view bit");
            py::tuple shape=a.attr("shape");
            if (!shape.size() || shape.size()>4) throw py::value_error("expected rank 1 to 4");
            int64_t dims[4];
            for (size_t i=0; i<shape.size(); ++i) dims[i]=shape[i].cast<int64_t>();
            auto ptr=reinterpret_cast<U*>(a.attr("data_ptr")().cast<uintptr_t>());
            return {ptr,std::span<const int64_t>(dims,shape.size())};
        };
        submit(view(x),view,kittens::py::current_stream(torch,x));
        return;
    };
    if (dtype.ptr()==torch.attr("bfloat16").ptr()) invoke.template operator()<kittens::bf16>();
    else if (dtype.ptr()==torch.attr("float16").ptr()) invoke.template operator()<kittens::half>();
    else throw py::value_error("expected bfloat16 or float16");
    guard.restore();
    return;
}
} // namespace

PYBIND11_MODULE(tk_ops,m) {
    using py::arg;
    m.def("dispatch_attention",[](const obj& q,const obj& k,const obj& value,const obj& out,
                                  bool causal,int64_t offset,const obj& scale,const obj& lse) {
        std::optional<float> factor;
        if (!scale.is_none()) factor=scale.cast<float>();
        dispatch(q,[&](auto a,auto v,hipStream_t st) {
            hk_ops::attention::launch(a,v(k),v(value),v(out),causal,offset,factor,
                                      v.template operator()<float>(lse,true),st);
            return;
        });
        return;
    },arg("q"),arg("k"),arg("v"),arg("out"),arg("causal")=false,
       arg("causal_offset")=0,arg("scale")=py::none(),arg("lse")=py::none());
    m.def("dispatch_rotary",[](const obj& x,const obj& cos,const obj& sin,const obj& out) {
        dispatch(x,[&](auto a,auto v,hipStream_t st) {
            hk_ops::rotary::launch(a,v(cos),v(sin),v(out),st);
            return;
        });
        return;
    },arg("x"),arg("cos"),arg("sin"),arg("out"));
    m.def("dispatch_softmax",[](const obj& x,const obj& out) {
        dispatch(x,[&](auto a,auto v,hipStream_t st) {
            hk_ops::softmax::launch(a,v(out),st);
            return;
        });
        return;
    },arg("x"),arg("out"));
    m.def("dispatch_rmsnorm",[](const obj& x,const obj& weight,const obj& out,float eps,
                                const obj& residual,const obj& out_resid) {
        dispatch(x,[&](auto a,auto v,hipStream_t st) {
            hk_ops::rmsnorm::launch(a,v(weight),v(out),eps,v(residual,true),v(out_resid,true),st);
            return;
        });
        return;
    },arg("x"),arg("weight"),arg("out"),arg("eps")=1e-5f,
       arg("residual")=py::none(),arg("out_resid")=py::none());
    m.def("dispatch_layernorm",[](const obj& x,const obj& weight,const obj& bias,const obj& out,
                                  float eps,const obj& residual,const obj& out_resid) {
        dispatch(x,[&](auto a,auto v,hipStream_t st) {
            hk_ops::layernorm::launch(a,v(weight),v(bias),v(out),eps,v(residual,true),v(out_resid,true),st);
            return;
        });
        return;
    },arg("x"),arg("weight"),arg("bias"),arg("out"),arg("eps")=1e-5f,
       arg("residual")=py::none(),arg("out_resid")=py::none());
    return;
}
