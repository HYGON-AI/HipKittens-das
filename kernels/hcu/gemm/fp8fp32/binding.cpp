// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.

#include "kernel.cuh"
#include "pyutils/pyutils.cuh"

namespace py = pybind11;
namespace {
struct view {
    uint64_t ptr;
    int device, rows, cols;
    py::object dtype;

    view(const py::module_& torch, const py::object& x, bool scale=false, bool column=false) {
        if (!py::isinstance(x,torch.attr("Tensor")) || !x.attr("is_cuda").cast<bool>() ||
            x.attr("layout").ptr()!=torch.attr("strided").ptr() ||
            !x.attr("is_contiguous")().cast<bool>() || x.attr("is_neg")().cast<bool>())
            throw py::value_error("expected contiguous GPU tensor without negative view bit");
        device=x.attr("device").attr("index").cast<int>();
        dtype=x.attr("dtype");
        const py::tuple shape=x.attr("shape");
        auto dim=[&](int i) {
            int64_t n=shape[i].cast<int64_t>();
            if (n<=0 || n>INT_MAX) throw py::value_error("invalid dimension");
            return int(n);
        };
        if (scale && dtype.ptr()!=torch.attr("float32").ptr())
            throw py::value_error("scales must be float32");
        if (scale && x.attr("numel")().cast<int64_t>()==1) rows=cols=1;
        else if (scale && shape.size()==1) {
            rows=column ? dim(0) : 1;
            cols=column ? 1 : dim(0);
        } else {
            if (shape.size()!=2) throw py::value_error("expected rank 2");
            rows=dim(0);
            cols=dim(1);
        }
        ptr=x.attr("data_ptr")().cast<uint64_t>();
    }

    template<class T> hk_fp8::matrix<T> as() const {
        return kittens::make_gl<hk_fp8::matrix<T>>(ptr,1,1,rows,cols);
    }
};

void dispatch(const py::object& a, const py::object& bt, const py::object& out,
              const py::object& scale_a, const py::object& scale_b) {
    auto torch=py::module_::import("torch");
    const view x(torch,a), y(torch,bt), z(torch,out);
    const view sa(torch,scale_a,true,true), sb(torch,scale_b,true);
    for (int dev : {y.device,z.device,sa.device,sb.device})
        if (dev!=x.device) throw py::value_error("expected tensors on the same GPU");

    auto e5=[&](const view& v) {
        if (v.dtype.ptr()==torch.attr("float8_e4m3fn").ptr()) return false;
        if (v.dtype.ptr()==torch.attr("float8_e5m2").ptr()) return true;
        throw py::value_error("expected OCP float8_e4m3fn or float8_e5m2, FNUZ is unsupported");
    };
    const bool ax=e5(x), by=e5(y);
    kittens::py::scoped_device guard(x.device);
    const auto stream=kittens::py::current_stream(torch,a);
    auto submit=[&]<class A, class B>() {
        auto run=[&]<class D>() {
            py::gil_scoped_release release;
            hk_fp8::launch(x.as<A>(),y.as<B>(),z.as<D>(),sa.as<float>(),sb.as<float>(),stream);
            return;
        };
        if (z.dtype.ptr()==torch.attr("bfloat16").ptr()) run.template operator()<kittens::bf16>();
        else if (z.dtype.ptr()==torch.attr("float16").ptr()) run.template operator()<kittens::half>();
        else if (z.dtype.ptr()==torch.attr("float32").ptr()) run.template operator()<float>();
        else throw py::value_error("out must be bfloat16, float16 or float32");
        return;
    };
    using kittens::fp8e4m3;
    using kittens::bf8;
    if (ax) {
        if (by) submit.template operator()<bf8,bf8>();
        else submit.template operator()<bf8,fp8e4m3>();
    } else {
        if (by) submit.template operator()<fp8e4m3,bf8>();
        else submit.template operator()<fp8e4m3,fp8e4m3>();
    }
    guard.restore();
    return;
}
} // namespace

PYBIND11_MODULE(tk_fp8,m) {
    m.def("dispatch_scaled_mm",&dispatch,py::arg("a"),py::arg("bt"),py::arg("out"),
          py::arg("scale_a"),py::arg("scale_b"));
    return;
}
