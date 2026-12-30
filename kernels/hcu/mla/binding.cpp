// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.

#include "kernel.cuh"
#ifdef KITTENS_GFX938
#include "fp8.cuh"
#include "v40.cuh"
#endif
#include "pyutils/pyutils.cuh"

namespace py=pybind11;
namespace {
using namespace hk_mla;
using obj=py::object;
using detail::require;
using detail::topology;

struct Handles {
    py::module_ torch=py::module_::import("torch");
    obj tensor=torch.attr("Tensor"),strided=torch.attr("strided");
    obj bf=torch.attr("bfloat16"),fp=torch.attr("float16");
    obj f32=torch.attr("float32"),i32=torch.attr("int32");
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
    bool standard=true;

    template<class T> view<T> tensor(const obj& x,const obj& dtype,bool table=false) {
        require(py::isinstance(x,h.tensor) && x.attr("is_cuda").cast<bool>() &&
                x.attr("layout").ptr()==h.strided.ptr() && !x.attr("is_neg")().cast<bool>() &&
                x.attr("dtype").ptr()==dtype.ptr(),"expected a strided GPU tensor with the required dtype");
        standard=standard && reinterpret_cast<PyObject*>(Py_TYPE(x.ptr()))==h.tensor.ptr();
        int id=x.attr("device").attr("index").cast<int>();
        if (device<0) device=id;
        require(device==id,"all tensors must share a device");
        py::tuple shape=x.attr("shape");
        require(shape.size()>=1 && shape.size()<=4,"expected rank 1 to 4");
        int64_t dims[4],pitch=0;
        for (size_t i=0;i<shape.size();++i) dims[i]=shape[i].cast<int64_t>();
        if (table) {
            require(shape.size()==2 && x.attr("stride")(1).cast<int64_t>()==1,
                    "expected page table with contiguous columns");
            pitch=x.attr("stride")(0).cast<int64_t>();
            require(pitch>=dims[1],"page table rows overlap");
        } else require(x.attr("is_contiguous")().cast<bool>(),"expected contiguous input or output");
        auto ptr=reinterpret_cast<T*>(x.attr("data_ptr")().cast<uintptr_t>());
        return {ptr,std::span<const int64_t>(dims,shape.size()),pitch};
    }
    detail::storage data(const obj& x,int& f) {
        require(py::isinstance(x,h.tensor),"expected a tensor");
        obj t=x.attr("dtype");
        if (t.is(h.bf)) { f=0; return tensor<kittens::bf16>(x,t).get(); }
        if (t.is(h.fp)) { f=1; return tensor<kittens::half>(x,t).get(); }
#ifdef KITTENS_GFX938
        if (t.is(h.e4)) { f=2; return tensor<kittens::fp8e4m3>(x,t).get(); }
        if (t.is(h.e5)) { f=3; return tensor<kittens::fp8e5m2>(x,t).get(); }
#endif
        throw py::value_error("unsupported MLA dtype");
    }
};

lse_layout order(const std::string& name) {
    require(name=="head_major" || name=="token_major","expected head_major or token_major");
    return name=="token_major" ? lse_layout::token_major : lse_layout::head_major;
}

void dispatch(const Handles& h,topology mode,bool fp8,const obj& q,const obj& kv,const obj& out,
              const py::args& args,py::kwargs kw,const obj& qr={},const obj& kr={}) {
    bool v40=bool(qr);
#ifndef KITTENS_GFX938
    (void)kr;
    require(!v40,"MLA v4.0 requires gfx938");
    require(!fp8,"OCP FP8 MLA requires gfx938");
#endif
    batch x{h};
    int fq=0,fk=0,fo=0;
    detail::storage a,b,c;
    if (!v40) {
        a=x.data(q,fq);
        b=x.data(kv,fk);
        c=x.data(out,fo);
        require(fp8 ? fk>=2 && fo<=2 : fq<2 && fq==fk && fq==fo,"invalid MLA type combination");
    }
    size_t i=0,used=0;
    auto get=[&](const char* key,bool positional=false) -> obj {
        if (positional && i<args.size()) return args[i++];
        if (kw.contains(key)) { ++used; return kw[key]; }
        if (positional) throw py::value_error(std::string("missing ")+key);
        return py::none();
    };
    auto integer=[&](const char* key,bool required=false,int fallback=-1,bool nullable=false) {
        obj v=get(key,required);
        if ((!required || nullable) && v.is_none()) return fallback;
        require(PyLong_CheckExact(v.ptr()),"expected integer bound");
        auto n=v.cast<int64_t>();
        require(n>=INT_MIN && n<=INT_MAX,"bound out of range");
        return int(n);
    };
    auto optional=[&](const char* key) { return get(key,i<args.size()); };
    auto floats=[&](const char* key,bool pos=false) {
        obj v=pos ? optional(key) : get(key);
        return v.is_none() ? view<float>{} : x.tensor<float>(v,h.f32);
    };
    detail::index idx{mode};
    bool work=mode==topology::work_v32,csr=mode==topology::paged_csr;
    bool packed=mode==topology::packed || mode==topology::paged_packed;
    bool paged=mode==topology::paged || mode==topology::paged_packed;
    view<int> ptr,items;
    view<float> split,logs;
    if (packed) idx.cq=x.tensor<int>(get("cu_seqlens_q",true),h.i32);
    if (mode==topology::packed) idx.ck=x.tensor<int>(get("cu_seqlens_k",true),h.i32);
    if (paged) {
        idx.table=x.tensor<int>(get("block_table",true),h.i32,true);
        idx.length=x.tensor<int>(get("seqlens_k",true),h.i32);
    }
    if (csr || work) {
        if (csr) {
            idx.cq=x.tensor<int>(get("qo_indptr",true),h.i32);
            idx.ck=x.tensor<int>(get("kv_indptr",true),h.i32);
        }
        idx.table=x.tensor<int>(get(kw.contains("kv_indices") ? "kv_indices" : "kv_page_indices",true),h.i32);
        bool keyword=kw.contains("kv_last_page_lens");
        if (keyword || !csr || i==args.size() || !PyLong_CheckExact(args[i].ptr())) {
            obj tail=keyword ? get("kv_last_page_lens") : optional("kv_last_page_lens");
            if (!tail.is_none()) idx.length=x.tensor<int>(tail,h.i32);
        }
        if (work) {
            ptr=x.tensor<int>(get("work_indptr",true),h.i32);
            items=x.tensor<int>(get("work_info_set",true),h.i32);
            split=floats("split_output",true);
            logs=floats("split_lse",true);
        }
    }
    if (packed || csr) idx.max_q=integer("max_seqlen_q",true);
    if (packed || paged || csr)
        idx.max_k=integer("max_seqlen_k",!csr || (i<args.size() &&
                          (!v40 || args[i].is_none() || PyLong_CheckExact(args[i].ptr()))),-1,csr);
    options opt{};
#ifdef KITTENS_GFX938
    detail::v40::inputs fields{};
    if (v40) {
        opt=defaults_v40();
        if (work) idx.max_k=-1;
        fields={x.tensor<kittens::fp8e4m3>(q,h.e4),x.tensor<kittens::bf16>(qr,h.bf),
                x.tensor<kittens::fp8e4m3>(kv,h.e4),x.tensor<kittens::bf16>(kr,h.bf),
                x.tensor<kittens::bf16>(out,h.bf),floats("attn_sink",true)};
    }
#endif
    opt.workspace=floats("workspace");
    opt.num_kv_splits=integer("num_kv_splits",false,0);
    if (obj v=get("lse_order");!v.is_none()) opt.lse_order=order(v.cast<std::string>());
    if (obj v=get("trusted_device_pointers");!v.is_none()) {
        require(PyBool_Check(v.ptr()),"trusted_device_pointers must be bool");
        opt.trusted_device_pointers=v.cast<bool>();
    }
    if (obj v=get("causal");!v.is_none()) {
        require(PyBool_Check(v.ptr()),"causal must be bool");
        opt.causal=v.cast<bool>();
    }
    if (mode==topology::dense) {
        if (obj v=get("causal_offset");!v.is_none()) {
            require(PyLong_CheckExact(v.ptr()),"expected integer causal_offset");
            opt.causal_offset=v.cast<int64_t>();
        }
    }
    opt.window_left=integer("window_left");
    opt.window_right=integer("window_right");
    if (obj v=get(kw.contains("softmax_scale") ? "softmax_scale" : "scale");!v.is_none()) {
        require(PyFloat_Check(v.ptr()) || PyLong_CheckExact(v.ptr()),"expected numeric scale");
        opt.scale=v.cast<float>();
    }
    opt.lse=floats("lse");
    scales sc{};
    if (fp8) sc={floats("kv_scale"),floats("q_scale"),floats("v_scale"),floats("out_scale")};
    opt.trusted_device_pointers&=x.standard;
    require(i==args.size() && used==kw.size(),"unexpected or duplicate MLA arguments");
    kittens::py::scoped_device guard(x.device);
    opt.stream=kittens::py::current_stream(h.torch,q);
    {
        py::gil_scoped_release release;
#ifdef KITTENS_GFX938
        if (v40) {
            if (work) detail::v40::work(fields,idx,ptr,items,split,logs,opt);
            else detail::v40::csr(fields,idx,opt);
        } else
#endif
        if (work) detail::execute_work(a,b,c,fq,fk,fo,idx.table,idx.length,ptr,items,split,logs,opt,sc);
        else detail::execute(a,b,c,fq,fk,fo,idx,opt,sc);
    }
    guard.restore();
    return;
}
} // namespace

PYBIND11_MODULE(tk_mla,m) {
    py::capsule owner(new cache,[](void* ptr) { delete static_cast<cache*>(ptr); return; });
    m.add_object("_handles",owner);
    const char* names[]={"","_varlen","_paged","_paged_varlen","_paged_csr","_work_v32"};
    for (int j=0;j<6;++j) for (bool fp8:{false,true}) {
        auto name=std::string("dispatch_mla")+names[j]+(fp8 ? "_fp8" : "");
        m.def(name.c_str(),[owner,j,fp8](const obj& q,const obj& kv,const obj& out,
                                       const py::args& args,py::kwargs kw) {
            dispatch(handles(owner),topology(j),fp8,q,kv,out,args,kw);
            return;
        },py::arg("q"),py::arg("kv"),py::arg("out"));
    }
    for (bool work:{false,true}) {
        m.def(work ? "dispatch_mla_work_v40" : "dispatch_mla_paged_csr_v40",
              [owner,work](const obj& q,const obj& qr,const obj& k,const obj& kr,const obj& out,
                           const py::args& args,py::kwargs kw) {
            dispatch(handles(owner),work ? topology::work_v32 : topology::paged_csr,
                     false,q,k,out,args,kw,qr,kr);
            return;
        },py::arg("query_nope"),py::arg("query_rope"),py::arg("kv_nope"),
          py::arg("kv_rope"),py::arg("out"));
    }
    m.def("split_workspace_floats",&split_workspace_floats,
          py::arg("active_tq"),py::arg("h"),py::arg("splits"));
    m.def("split_workspace_bytes",&split_workspace_bytes,
          py::arg("active_tq"),py::arg("h"),py::arg("splits"));
    m.def("reduce_mla_work_splits",[owner](const obj& split,const obj& logs,const obj& out,
               const obj& ptr,const obj& ranges,const obj& offsets,const obj& lse,
               const std::string& layout,bool trust,const obj& scale) {
        const auto& h=handles(owner);
        batch x{h};
        int fo;
        auto c=x.data(out,fo);
        require(fo<=2,"invalid output dtype");
        auto v=x.tensor<float>(split,h.f32),l=x.tensor<float>(logs,h.f32);
        auto a=x.tensor<int>(ptr,h.i32),b=x.tensor<int>(ranges,h.i32),d=x.tensor<int>(offsets,h.i32);
        options opt;
        opt.lse_order=order(layout);
        if (!lse.is_none()) opt.lse=x.tensor<float>(lse,h.f32);
        auto so=scale.is_none() ? view<float>{} : x.tensor<float>(scale,h.f32);
        opt.trusted_device_pointers=trust && x.standard;
        kittens::py::scoped_device guard(x.device);
        opt.stream=kittens::py::current_stream(h.torch,out);
        {
            py::gil_scoped_release release;
            detail::execute_reduce(c,fo,v,l,a,b,d,opt,so);
        }
        guard.restore();
        return;
    },py::arg("split_output"),py::arg("split_lse"),py::arg("out"),
      py::arg("reduce_indptr"),py::arg("reduce_final_map"),py::arg("reduce_partial_map"),
      py::arg("lse")=py::none(),py::arg("lse_order")="head_major",
      py::arg("trusted_device_pointers")=false,py::arg("out_scale")=py::none());
    return;
}
