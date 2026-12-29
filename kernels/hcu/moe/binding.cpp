// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.

#include "kernel.cuh"
#ifdef KITTENS_GFX938
#include "fp8.cuh"
#endif
#include <optional>
#include "pyutils/pyutils.cuh"

namespace py=pybind11;
namespace {
using namespace hk_moe;
using obj=py::object;
using detail::require;
using namespace pybind11::literals;

struct Handles {
    py::module_ torch=py::module_::import("torch");
    obj tensor=torch.attr("Tensor"),strided=torch.attr("strided");
    py::str is_cuda{"is_cuda"},layout{"layout"},dtype{"dtype"},shape{"shape"},stream{"cuda_stream"};
    obj neg=tensor.attr("is_neg"),device=tensor.attr("get_device");
    obj contiguous=tensor.attr("is_contiguous"),stride=tensor.attr("stride"),ptr=tensor.attr("data_ptr");
    obj current=torch.attr("cuda").attr("current_stream");
    obj bf=torch.attr("bfloat16"),fp=torch.attr("float16");
    obj i8=torch.attr("int8"),f32=torch.attr("float32"),i32=torch.attr("int32");
#ifdef KITTENS_GFX938
    obj e4=torch.attr("float8_e4m3fn"),e5=torch.attr("float8_e5m2");
#endif
};
using cache=std::optional<Handles>;
const Handles& handles(const py::capsule& owner) {
    auto& h=*owner.get_pointer<cache>();
    if (!h) {
        Handles x;
        if (!h) h.emplace(std::move(x));
    }
    return *h;
}

struct batch {
    const Handles& h;
    int device=-1;
    bool managed=true;

    template<class T> view<T> tensor(const obj& x,const obj& dtype,bool column=false) {
        auto type=reinterpret_cast<PyTypeObject*>(h.tensor.ptr());
        require(PyObject_TypeCheck(x.ptr(),type) && x.attr(h.is_cuda).ptr()==Py_True &&
                x.attr(h.layout).ptr()==h.strided.ptr() && !h.neg(x).cast<bool>() &&
                x.attr(h.dtype).ptr()==dtype.ptr(),"expected a strided HCU tensor with the required dtype");
        // Tensor subclasses may override storage semantics. Route them through
        // the raw allocation checks even when their metadata looks ordinary.
        managed&=Py_TYPE(x.ptr())==type;
        int id=h.device(x).cast<int>();
        if (device<0) device=id;
        require(device==id,"all tensors must share a device");
        py::tuple shape=x.attr(h.shape);
        require(shape.size()>=1 && shape.size()<=4,"expected rank 1 to 4");
        int64_t dims[4];
        for (size_t i=0;i<shape.size();++i) dims[i]=shape[i].cast<int64_t>();
        if (column) {
            require(shape.size()==2 && h.stride(x,0).cast<int64_t>()==1 &&
                    h.stride(x,1).cast<int64_t>()==dims[0],"expected column-major [M,kg]");
            std::swap(dims[0],dims[1]);
        } else require(h.contiguous(x).cast<bool>(),"expected contiguous input or output");
        auto ptr=reinterpret_cast<T*>(h.ptr(x).cast<uintptr_t>());
        return {ptr,std::span<const int64_t>(dims,shape.size())};
    }

    template<class F> void invoke(F fn) {
        kittens::py::scoped_device guard(device);
        auto stream=h.current(device);
        auto st=reinterpret_cast<hipStream_t>(stream.attr(h.stream).cast<uintptr_t>());
        {
            py::gil_scoped_release release;
            fn(detail::launch_context{st,managed ? device : -1});
        }
        guard.restore();
        return;
    }
    template<class F> void output_type(const obj& x,F fn) {
        obj dt=x.attr(h.dtype);
        if (dt.is(h.bf)) fn.template operator()<kittens::bf16>(h.bf);
        else if (dt.is(h.fp)) fn.template operator()<kittens::half>(h.fp);
        else throw py::value_error("expected BF16 or FP16");
        return;
    }
    template<class F> void input_type(const obj& x,F fn) {
        obj dt=x.attr(h.dtype);
        if (dt.is(h.i8)) fn.template operator()<kittens::int8>(h.i8);
#ifdef KITTENS_GFX938
        else if (dt.is(h.e4)) fn.template operator()<kittens::fp8e4m3>(h.e4);
        else if (dt.is(h.e5)) fn.template operator()<kittens::bf8>(h.e5);
#endif
        else output_type(x,fn);
        return;
    }
};

void product(const Handles& h,obj a,obj w,obj off,obj y,obj sa,obj sw,
             std::string mode,bool gate) {
    batch x{h};
    auto offsets=x.tensor<int>(off,h.i32);
    scales s;
    if (mode=="T") s.mode=scaling::tensor;
    else if (mode=="R") s.mode=scaling::row;
    else if (mode=="B128") s.mode=scaling::block128;
    else if (mode=="G128") s.mode=scaling::group128;
    else require(mode=="none","expected none, T, R, B128 or G128");
    if (!sa.is_none()) {
        require(py::isinstance(sa,h.tensor),"scale_a must be a tensor");
        s.column_a=!h.contiguous(sa).cast<bool>();
        s.a=x.tensor<float>(sa,h.f32,s.column_a);
    }
    if (!sw.is_none()) s.w=x.tensor<float>(sw,h.f32);
    x.input_type(a,[&]<class T>(const obj& dt) {
        auto A=x.tensor<T>(a,dt),W=x.tensor<T>(w,dt);
        if constexpr (sizeof(T)==2) {
            auto Y=x.tensor<T>(y,dt);
            require(mode=="none" && !s.a.get().rank && !s.w.get().rank,"unexpected scales");
            x.invoke([&](auto st) { detail::launch_product(A,W,offsets,Y,{},gate,st); });
        } else x.output_type(y,[&]<class D>(const obj& out) {
            auto Y=x.tensor<D>(y,out);
            x.invoke([&](auto st) {
                detail::launch_product(A,W,offsets,Y,s,gate,st);
                return;
            });
            return;
        });
        return;
    });
    return;
}
} // namespace

PYBIND11_MODULE(tk_moe,m) {
    py::capsule owner(new cache,[](void* p) { delete static_cast<cache*>(p); return; });
    m.add_object("_handles",owner);
    m.def("grouped_gemm",[owner](obj a,obj w,obj off,obj y,obj sa,obj sw,std::string mode,bool gate) {
        product(handles(owner),a,w,off,y,sa,sw,mode,gate);
        return;
    },"a"_a,"w"_a,"expert_offsets"_a,"out"_a,py::kw_only(),"scale_a"_a=py::none(),
      "scale_b"_a=py::none(),"mode"_a="none","swiglu"_a=false);
    m.def("topk",[owner](obj l,obj ids,obj v,std::string name,bool norm,obj bias,float factor) {
        const auto& h=handles(owner);
        batch x{h};
        auto i=x.tensor<int>(ids,h.i32);
        auto w=x.tensor<float>(v,h.f32);
        require(name=="softmax" || name=="sigmoid","expected softmax or sigmoid");
        router cfg{name=="sigmoid" ? routing::sigmoid : routing::softmax,norm,factor,{}};
        if (!bias.is_none()) cfg.bias=x.tensor<float>(bias,h.f32);
        auto run=[&]<class T>(const obj& dt) {
            auto a=x.tensor<T>(l,dt);
            x.invoke([&](auto st) { detail::launch_topk(a,i,w,cfg,st); });
            return;
        };
        if (l.attr(h.dtype).ptr()==h.f32.ptr()) run.template operator()<float>(h.f32);
        else x.output_type(l,run);
        return;
    },"logits"_a,"topk_ids"_a,"topk_weights"_a,py::kw_only(),"mode"_a="softmax",
       "renormalize"_a=false,"bias"_a=py::none(),"routed_scaling_factor"_a=1.f);
    m.def("permute",[owner](obj hidden,obj ids,obj y,obj off,obj map) {
        const auto& h=handles(owner);
        batch x{h};
        auto i=x.tensor<int>(ids,h.i32),o=x.tensor<int>(off,h.i32),r=x.tensor<int>(map,h.i32);
        x.input_type(hidden,[&]<class T>(const obj& dt) {
            auto a=x.tensor<T>(hidden,dt),b=x.tensor<T>(y,dt);
            x.invoke([&](auto st) { detail::launch_permute(a,i,b,o,r,st); });
            return;
        });
        return;
    },"hidden"_a,"topk_ids"_a,"permuted_hidden"_a,"expert_offsets"_a,"row_id_map"_a);
    m.def("unpermute",[owner](obj z,obj map,obj weights,obj out) {
        const auto& h=handles(owner);
        batch x{h};
        auto r=x.tensor<int>(map,h.i32);
        auto w=x.tensor<float>(weights,h.f32);
        x.output_type(z,[&]<class T>(const obj& dt) {
            auto a=x.tensor<T>(z,dt),b=x.tensor<T>(out,dt);
            x.invoke([&](auto st) { detail::launch_unpermute(a,r,w,b,st); });
            return;
        });
        return;
    },"expert_out"_a,"row_id_map"_a,"topk_weights"_a,"out"_a);
    return;
}
