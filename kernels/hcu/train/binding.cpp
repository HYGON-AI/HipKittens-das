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
using namespace hk_train;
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
    obj i64=torch.attr("int64"),f32=torch.attr("float32"),i32=torch.attr("int32");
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

    template<class T> view<T> tensor(const obj& x,const obj& dtype,bool strided=false) {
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
        int64_t stride=-1;
        if (strided) {
            require(shape.size()==2 || shape.size()==3,"expected matrix");
            require(h.stride(x,int(shape.size())-1).cast<int64_t>()==1 &&
                    (shape.size()==2 || h.stride(x,1).cast<int64_t>()==dims[2]),"invalid inner strides");
            stride=h.stride(x,0).cast<int64_t>();
            require(stride>=0,"negative stride");
        } else require(h.contiguous(x).cast<bool>(),"expected contiguous input or output");
        auto ptr=reinterpret_cast<T*>(h.ptr(x).cast<uintptr_t>());
        return {ptr,std::span<const int64_t>(dims,shape.size()),stride};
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
    template<class F> void real_type(const obj& a,F fn) {
        if (a.attr(h.dtype).ptr()==h.f32.ptr()) fn.template operator()<float>(h.f32);
        else output_type(a,fn);
        return;
    }
    template<class F> void label_type(const obj& a,F fn) {
        if (a.attr(h.dtype).ptr()==h.i64.ptr()) fn(tensor<int64_t>(a,h.i64));
        else fn(tensor<int>(a,h.i32));
        return;
    }
#ifdef KITTENS_GFX938
    template<class F> void byte_type(const obj& a,F fn) {
        obj dt=a.attr(h.dtype);
        if (dt.is(h.e4)) fn.template operator()<kittens::fp8e4m3>(h.e4);
        else if (dt.is(h.e5)) fn.template operator()<kittens::bf8>(h.e5);
        else throw py::value_error("expected OCP E4M3FN or E5M2");
        return;
    }
#endif
};

order transpose(const std::string& op) {
    if (op=="NT") return order::nt;
    if (op=="NN") return order::nn;
    if (op=="TN") return order::tn;
    if (op=="TT") return order::tt;
    throw py::value_error("expected NT, NN, TN or TT");
}
activation kind(const std::string& name) {
    if (name=="silu") return activation::silu;
    if (name=="none") return activation::gelu;
    if (name=="tanh") return activation::tanh;
    throw py::value_error("expected silu, none or tanh");
}
#ifdef KITTENS_GFX938
scaling granularity(const std::string& name) {
    if (name=="T") return scaling::tensor;
    if (name=="R") return scaling::row;
    if (name=="B128") return scaling::block128;
    throw py::value_error("expected T, R or B128");
}
#endif

void loss(const Handles& h,obj a,obj ids,obj w,obj lse,obj dx,options opt) {
    batch x{h};
    auto u=x.tensor<float>(w,h.f32),s=x.tensor<float>(lse,h.f32);
    x.label_type(ids,[&](auto t) {
        x.real_type(a,[&]<class T>(const obj& dt) {
            auto v=x.tensor<T>(a,dt,true);
            auto y=dx.is_none() ? view<T>{} : x.tensor<T>(dx,dt,true);
            x.invoke([&](auto st) { detail::loss_op(v,t,u,s,y,opt,st); return; });
            return;
        });
        return;
    });
    return;
}
} // namespace

PYBIND11_MODULE(tk_train,m) {
    py::capsule owner(new cache,[](void* p) { delete static_cast<cache*>(p); return; });
    m.add_object("_handles",owner);
    m.def("gemm",[owner](obj a,obj b,obj y,std::string mode) {
        const auto& h=handles(owner);
        batch x{h};
        order op=transpose(mode);
        x.output_type(a,[&]<class T>(const obj& dt) {
            auto l=x.tensor<T>(a,dt,true),r=x.tensor<T>(b,dt,true);
            auto run=[&](auto o) {
                x.invoke([&](auto st) { detail::product(l,r,o,op,{},st); return; });
                return;
            };
            if (y.attr(h.dtype).ptr()==h.f32.ptr()) run(x.tensor<float>(y,h.f32,true));
            else run(x.tensor<T>(y,dt,true));
            return;
        });
        return;
    },"a"_a,"b"_a,"out"_a,"mode"_a="NT");
    m.attr("bmm")=m.attr("gemm");
#ifdef KITTENS_GFX938
    m.def("gemm_fp8",[owner](obj a,obj b,obj y,obj sa,obj sb,std::string mode,std::string group) {
        const auto& h=handles(owner);
        batch x{h};
        auto op=transpose(mode);
        scales s{x.tensor<float>(sa,h.f32),x.tensor<float>(sb,h.f32),granularity(group)};
        x.byte_type(a,[&]<class A>(const obj& da) {
            auto l=x.tensor<A>(a,da,true);
            x.byte_type(b,[&]<class B>(const obj& db) {
                auto r=x.tensor<B>(b,db,true);
                x.real_type(y,[&]<class T>(const obj& dt) {
                    auto o=x.tensor<T>(y,dt,true);
                    x.invoke([&](auto st) { detail::product(l,r,o,op,s,st); return; });
                    return;
                });
                return;
            });
            return;
        });
        return;
    },"a"_a,"b"_a,"out"_a,"scale_a"_a,"scale_b"_a,"mode"_a="NT","group"_a="T");
    m.def("quantize_transpose_fp8",[owner](obj a,obj y,obj yt,obj sy,obj st,std::string group,obj supplied) {
        const auto& h=handles(owner);
        batch x{h};
        auto s=x.tensor<float>(sy,h.f32),t=x.tensor<float>(st,h.f32);
        auto known=supplied.is_none() ? view<float>{} : x.tensor<float>(supplied,h.f32);
        auto op=granularity(group);
        x.output_type(a,[&]<class A>(const obj& dt) {
            auto v=x.tensor<A>(a,dt);
            x.byte_type(y,[&]<class F>(const obj& dtype) {
                auto l=x.tensor<F>(y,dtype),r=x.tensor<F>(yt,dtype);
                x.invoke([&](auto ctx) { detail::quantize(v,l,r,s,t,op,known,ctx); return; });
                return;
            });
            return;
        });
        return;
    },"x"_a,"y"_a,"yt"_a,"scale"_a,"scale_t"_a,"group"_a="B128","known_scale"_a=py::none());
#else
    for (const char* name : {"gemm_fp8","quantize_transpose_fp8"})
        m.def(name,[](py::args,py::kwargs) { throw py::value_error("OCP FP8 requires gfx938"); });
#endif
    m.attr("bmm_fp8")=m.attr("gemm_fp8");
    m.def("glu",[owner](obj gate,obj up,obj out,std::string act) {
        batch x{handles(owner)};
        auto k=kind(act);
        x.output_type(gate,[&]<class T>(const obj& dt) {
            auto a=x.tensor<T>(gate,dt),o=x.tensor<T>(out,dt);
            auto b=up.is_none() ? view<T>{} : x.tensor<T>(up,dt);
            x.invoke([&](auto st) { detail::launch_glu(a,b,{},o,{},k,st); return; });
            return;
        });
        return;
    },"gate"_a,"up"_a,"out"_a,"act"_a="silu");
    m.def("glu_backward",[owner](obj grad,obj gate,obj up,obj dg,obj du,std::string act) {
        batch x{handles(owner)};
        auto k=kind(act);
        x.output_type(gate,[&]<class T>(const obj& dt) {
            auto a=x.tensor<T>(gate,dt),g=x.tensor<T>(grad,dt),o=x.tensor<T>(dg,dt);
            auto b=up.is_none() ? view<T>{} : x.tensor<T>(up,dt);
            auto v=du.is_none() ? view<T>{} : x.tensor<T>(du,dt);
            x.invoke([&](auto st) { detail::launch_glu(a,b,g,o,v,k,st); return; });
            return;
        });
        return;
    },"grad"_a,"gate"_a,"up"_a,"dg"_a,"du"_a,"act"_a="silu");
    m.def("combine",[owner](obj a,obj b,obj y) {
        batch x{handles(owner)};
        x.output_type(a,[&]<class T>(const obj& dt) {
            auto v=x.tensor<T>(a,dt),o=x.tensor<T>(y,dt);
            auto z=b.is_none() ? view<T>{} : x.tensor<T>(b,dt);
            x.invoke([&](auto st) { detail::launch_combine(v,z,o,st); return; });
            return;
        });
        return;
    });
    m.def("cross_entropy",[owner](obj x,obj t,obj l,obj s,int64_t i,float e,float z) {
        loss(handles(owner),x,t,l,s,py::none(),{i,e,z});
        return;
    },"logits"_a,"targets"_a,"loss"_a,"lse"_a,"ignore_index"_a=-100,"label_smoothing"_a=0.f,"z_loss"_a=0.f);
    m.def("cross_entropy_backward",[owner](obj g,obj x,obj t,obj s,obj dx,int64_t i,float e,float z) {
        require(!dx.is_none(),"missing gradient destination");
        loss(handles(owner),x,t,g,s,dx,{i,e,z});
        return;
    },"grad_loss"_a,"logits"_a,"targets"_a,"lse"_a,"dlogits"_a,
      "ignore_index"_a=-100,"label_smoothing"_a=0.f,"z_loss"_a=0.f);
    m.def("reduce_loss",[owner](obj l,obj ids,int n,int64_t ignore,obj out,obj div,bool mean) {
        const auto& h=handles(owner);
        batch x{h};
        auto a=x.tensor<float>(l,h.f32),o=x.tensor<float>(out,h.f32),d=x.tensor<float>(div,h.f32);
        x.label_type(ids,[&](auto t) {
            x.invoke([&](auto st) { detail::totals(a,t,n,ignore,o,d,mean,st); return; });
            return;
        });
        return;
    });
    m.def("expand_loss",[owner](obj g,obj div,obj out) {
        const auto& h=handles(owner);
        batch x{h};
        auto a=x.tensor<float>(g,h.f32),o=x.tensor<float>(out,h.f32);
        auto d=div.is_none() ? view<float>{} : x.tensor<float>(div,h.f32);
        x.invoke([&](auto st) { detail::broadcast(a,d,o,st); return; });
        return;
    });
    return;
}
