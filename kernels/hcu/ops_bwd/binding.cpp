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
    obj f32=torch.attr("float32"), strided=torch.attr("strided");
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
    return;
}
