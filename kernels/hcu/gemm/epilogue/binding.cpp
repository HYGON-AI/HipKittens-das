// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
#include "kernel.cuh"
#include "pyutils/pyutils.cuh"

namespace py=pybind11;
namespace {
using namespace hk_gemm::epilogue;
using obj=py::object;
struct Handles {
    py::module_ torch=py::module_::import("torch");
    obj type=torch.attr("Tensor"),layout=torch.attr("strided"),f32=torch.attr("float32");
    obj bf=torch.attr("bfloat16"),fp=torch.attr("float16");
};
using Cache=std::optional<Handles>;

float real(const obj& x) {
    if (PyBool_Check(x.ptr()) || (!PyFloat_Check(x.ptr()) && !PyLong_Check(x.ptr())))
        throw py::type_error("expected a real scalar");
    return x.cast<float>();
}

op parse(const std::string& name) {
    static constexpr std::string_view names[]={
        "noop","silu","scale","bias","residual_add","rmsnorm","rmsnorm_scale",
        "swiglu","rmsnorm_swiglu","rope","rmsnorm_rope","qkv",
        "inv_rms","residual_rms","residual_rms_gamma"
    };
    for (size_t i=0;i<std::size(names);i++) if (name==names[i]) return op(i);
    throw py::value_error("unknown epilogue");
}
} // namespace

PYBIND11_MODULE(tk_epilogue,m) {
    using py::arg;
    py::capsule owner(new Cache,[](void* p) { delete static_cast<Cache*>(p); });
    m.add_object("_handles",owner);
    m.def("dispatch",[owner](const std::string& name,const obj& a,const obj& w,const obj& y,
          const obj& scale,const obj& bias,const obj& residual,const obj& r,const obj& gamma,
          const obj& cos,const obj& sin,const obj& cs,const obj& wk,const obj& wv,
          const obj& out_k,const obj& out_v,const obj& hg,const obj& eps,const obj& partials) {
        auto mode=parse(name);
        auto& cache=*owner.get_pointer<Cache>();
        if (!cache) {
            Handles ready;
            if (!cache) cache.emplace(std::move(ready));
        }
        auto& h=*cache;
        if (!py::isinstance(a,h.type) || !a.attr("is_cuda").cast<bool>())
            throw py::value_error("expected a GPU tensor");
        int device=a.attr("device").attr("index").cast<int>();
        kittens::py::scoped_device guard(device);
        obj dtype=a.attr("dtype");
        auto invoke=[&]<class T>() {
            auto view=[&]<class U=T>(const obj& x) {
                if (x.is_none()) return tensor<U>{};
                auto expected=std::is_same_v<U,float>?h.f32.ptr():dtype.ptr();
                if (!py::isinstance(x,h.type) || !x.attr("is_cuda").cast<bool>() ||
                    x.attr("device").attr("index").cast<int>()!=device ||
                    x.attr("dtype").ptr()!=expected || x.attr("layout").ptr()!=h.layout.ptr() ||
                    !x.attr("is_contiguous")().cast<bool>() || x.attr("is_neg")().cast<bool>())
                    throw py::value_error("expected contiguous tensors of matching dtype and device");
                py::tuple shape=x.attr("shape");
                if (!shape.size() || shape.size()>2) throw py::value_error("expected rank one or two");
                int64_t dims[2];
                for (size_t i=0;i<shape.size();i++) {
                    dims[i]=shape[i].cast<int64_t>();
                    if (x.attr("stride")(i).cast<int64_t>()<0) throw py::value_error("negative stride");
                }
                auto ptr=x.attr("data_ptr")().cast<uintptr_t>();
                return tensor<U>{reinterpret_cast<U*>(ptr),std::span<const int64_t>(dims,shape.size())};
            };
            options<T> o{};
            if (!scale.is_none()) {
                if (py::isinstance(scale,h.type)) o.scale=view.template operator()<float>(scale);
                else o.alpha=number(real(scale));
            }
            if (!eps.is_none()) o.eps=number(real(eps));
            o.bias=view(bias);
            o.gamma=view(gamma);
            o.residual=view(residual);
            o.r=view.template operator()<float>(r);
            o.partials=view.template operator()<float>(partials);
            o.cos=view(cos);
            o.sin=view(sin);
            o.cos_sin=view(cs);
            o.wk=view(wk);
            o.wv=view(wv);
            o.out_k=view(out_k);
            o.out_v=view(out_v);
            o.hg=view(hg);
            auto x=view(a),bt=view(w),out=view(y);
            auto st=kittens::py::current_stream(h.torch,a);
            py::gil_scoped_release release;
            launch(mode,x,bt,out,o,st);
            return;
        };
        if (dtype.ptr()==h.bf.ptr()) invoke.template operator()<kittens::bf16>();
        else if (dtype.ptr()==h.fp.ptr()) invoke.template operator()<kittens::half>();
        else throw py::value_error("expected bfloat16 or float16");
        guard.restore();
        return;
    },arg("op"),arg("a"),arg("bt"),arg("out"),py::kw_only(),
      arg("scale")=py::none(),arg("bias")=py::none(),arg("residual")=py::none(),
      arg("r")=py::none(),arg("gamma")=py::none(),arg("cos")=py::none(),arg("sin")=py::none(),
      arg("cos_sin")=py::none(),arg("wk")=py::none(),arg("wv")=py::none(),arg("out_k")=py::none(),
      arg("out_v")=py::none(),arg("hg")=py::none(),arg("eps")=py::none(),arg("partials")=py::none());
    return;
}
