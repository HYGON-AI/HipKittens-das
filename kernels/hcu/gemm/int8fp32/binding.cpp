// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.

#include "kernel.cuh"
#include "quant.cuh"
#include "pyutils/pyutils.cuh"
#include <optional>

namespace py = pybind11;
namespace {
using obj=py::object;
struct Handles {
    py::module_ torch=py::module_::import("torch");
    obj tensor=torch.attr("Tensor"), strided=torch.attr("strided");
    obj bf=torch.attr("bfloat16"), fp=torch.attr("float16"), f32=torch.attr("float32");
    obj i32=torch.attr("int32"), i8=torch.attr("int8");
#ifdef KITTENS_GFX938
    obj e4=torch.attr("float8_e4m3fn");
#endif
};
using Cache=std::optional<Handles>;

// Call under the GIL. Import may release it, so publish only a complete set.
const Handles& handles(const py::capsule& owner) {
    auto& cache=*owner.get_pointer<Cache>();
    if (!cache) {
        Handles ready;
        if (!cache) cache.emplace(std::move(ready));
    }
    return *cache;
}

struct view {
    uint64_t ptr;
    int device, rows, cols;
    bool matrix, contiguous;
    py::object dtype;

    view(const Handles& h, const py::object& x, bool scale=false, bool column=false) {
        if (!py::isinstance(x,h.tensor) || !x.attr("is_cuda").cast<bool>() ||
            x.attr("layout").ptr()!=h.strided.ptr() ||
            x.attr("is_neg")().cast<bool>())
            throw py::value_error("expected a strided GPU tensor without negative view bit");
        contiguous=x.attr("is_contiguous")().cast<bool>();
        if (!contiguous && !column)
            throw py::value_error("expected contiguous GPU tensor");
        device=x.attr("device").attr("index").cast<int>();
        dtype=x.attr("dtype");
        const py::tuple shape=x.attr("shape");
        matrix=shape.size()==2;
        auto dim=[&](int i) {
            int64_t n=shape[i].cast<int64_t>();
            if (n<=0 || n>INT_MAX) throw py::value_error("invalid dimension");
            return int(n);
        };
        if (scale && dtype.ptr()!=h.f32.ptr())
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

    template<class T> hk_int8::matrix<T> as() const {
        return kittens::make_gl<hk_int8::matrix<T>>(ptr,1,1,rows,cols);
    }
};

void dispatch(const Handles& h, const py::object& a, const py::object& bt, const py::object& out,
              const py::object& scale_a, const py::object& scale_b, const py::object& group_k) {
    const bool explicit_group=!group_k.is_none();
    if (explicit_group && (!PyLong_CheckExact(group_k.ptr()) || !group_k.equal(py::int_(128))))
        throw py::value_error("group_k must be None or the integer 128");
    const view x(h,a), y(h,bt), z(h,out);
    if (x.dtype.ptr()!=h.i8.ptr() || y.dtype.ptr()!=h.i8.ptr())
        throw py::value_error("expected signed int8 input matrices");
    if (x.device!=y.device || x.device!=z.device)
        throw py::value_error("expected all matrices on one device");
    const bool raw=z.dtype.ptr()==h.i32.ptr();
    if (raw && (!scale_a.is_none() || !scale_b.is_none() || explicit_group))
        throw py::value_error("int32 output requires no scales and no group_k");
    if (!raw && (scale_a.is_none() || scale_b.is_none()))
        throw py::value_error("floating output requires both scales");
    using kittens::int8;
    kittens::py::scoped_device guard(x.device);
    const auto stream=kittens::py::current_stream(h.torch,a);
    if (raw) {
        {
            py::gil_scoped_release release;
            hk_int8::launch(x.as<int8>(),y.as<int8>(),z.as<int32_t>(),stream);
        }
        guard.restore();
        return;
    }
    const view sa(h,scale_a,true,true), sb(h,scale_b,true);
    for (int dev : {y.device,z.device,sa.device,sb.device})
        if (dev!=x.device) throw py::value_error("expected tensors on the same GPU");

    const int kg=1+(x.cols-1)/128;
    const bool grouped=explicit_group || (kg>1 && sa.cols==kg && sb.cols==kg);
    if (grouped && (!sa.matrix || !sb.matrix || sa.cols!=kg || sb.cols!=kg))
        throw py::value_error("expected rank-2 scales with one column per K group");
    if (!sa.contiguous) {
        if (!grouped || sa.rows!=x.rows || sb.rows!=1+(y.rows-1)/128 ||
            scale_a.attr("stride")(0).cast<int64_t>()!=1 ||
            scale_a.attr("stride")(1).cast<int64_t>()!=x.rows)
            throw py::value_error("only B128 permits a dense column-major scale_a");
    }

    auto run=[&]<class D>() {
        py::gil_scoped_release release;
        const auto left=sa.contiguous ? sa.as<float>()
            : kittens::make_gl<hk_int8::matrix<float>>(sa.ptr,1,1,kg,x.rows);
        if (grouped) hk_int8::launch(x.as<int8>(),y.as<int8>(),z.as<D>(),left,sb.as<float>(),
            sa.contiguous ? hk_int8::group_k::k128 : hk_int8::group_k::k128_col_a,stream);
        else hk_int8::launch(x.as<int8>(),y.as<int8>(),z.as<D>(),left,sb.as<float>(),stream);
        return;
    };
    if (z.dtype.ptr()==h.bf.ptr()) run.template operator()<kittens::bf16>();
    else if (z.dtype.ptr()==h.fp.ptr()) run.template operator()<kittens::half>();
    else if (z.dtype.ptr()==h.f32.ptr()) run.template operator()<float>();
    else throw py::value_error("out must be int32, bfloat16, float16 or float32");
    guard.restore();
    return;
}

void quant(const Handles& h, const py::object& input, const py::object& out, const py::object& scale,
           const py::object& group_k) {
    const bool grouped=!group_k.is_none();
    if (grouped && (!PyLong_CheckExact(group_k.ptr()) || !group_k.equal(py::int_(128))))
        throw py::value_error("group_k must be None or the integer 128");
    const view x(h,input), z(h,out), s(h,scale,true,true);
    if (z.device!=x.device || s.device!=x.device || !s.matrix)
        throw py::value_error("expected one device and rank-2 scale output");
    const int kg=grouped ? 1+(x.cols-1)/128 : 1;
    if (s.rows!=x.rows || s.cols!=kg || (!s.contiguous && (!grouped ||
        scale.attr("stride")(0).cast<int64_t>()!=1 || scale.attr("stride")(1).cast<int64_t>()!=x.rows)))
        throw py::value_error("expected dense [rows, groups] scale output");
    kittens::py::scoped_device guard(x.device);
    const auto stream=kittens::py::current_stream(h.torch,input);
    using Q=hk_int8::quantization;
    const auto how=!grouped ? Q::token : s.contiguous ? Q::group128 : Q::group128_col;
    const auto physical=s.contiguous ? s.as<float>()
        : kittens::make_gl<hk_int8::matrix<float>>(s.ptr,1,1,kg,x.rows);
    auto run=[&]<class T>() {
        if (z.dtype.ptr()==h.i8.ptr()) {
            py::gil_scoped_release release;
            hk_int8::dynamic_quant(x.as<T>(),z.as<kittens::int8>(),physical,how,stream);
        }
#ifdef KITTENS_GFX938
        else if (z.dtype.ptr()==h.e4.ptr()) {
            py::gil_scoped_release release;
            hk_int8::dynamic_quant(x.as<T>(),z.as<kittens::fp8e4m3>(),physical,how,stream);
        }
#endif
        else throw py::value_error("expected int8 output or OCP E4M3FN on gfx938");
        return;
    };
    if (x.dtype.ptr()==h.bf.ptr()) run.template operator()<kittens::bf16>();
    else if (x.dtype.ptr()==h.fp.ptr()) run.template operator()<kittens::half>();
    else throw py::value_error("expected bfloat16 or float16 activations");
    guard.restore();
    return;
}
} // namespace

PYBIND11_MODULE(tk_int8,m) {
    py::capsule owner(new Cache,[](void* p) { delete static_cast<Cache*>(p); return; });
    m.add_object("_handles",owner);
    // Imported functions retain the capsule even if its attribute is deleted.
    m.def("dispatch_scaled_mm",[owner](const obj& a,const obj& b,const obj& z,const obj& sa,
                                      const obj& sb,const obj& group) {
        dispatch(handles(owner),a,b,z,sa,sb,group);
        return;
    },py::arg("a"),py::arg("bt"),py::arg("out"),
      py::arg("scale_a")=py::none(),py::arg("scale_b")=py::none(),
      py::kw_only(),py::arg("group_k")=py::none());
    m.def("dynamic_quant",[owner](const obj& x,const obj& out,const obj& scale,const obj& group) {
        quant(handles(owner),x,out,scale,group);
        return;
    },py::arg("input"),py::arg("out"),py::arg("scale"),py::kw_only(),py::arg("group_k")=py::none());
    return;
}
