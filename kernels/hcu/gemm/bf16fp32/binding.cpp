// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.

#include "kernel.cuh"
#include "../fp16fp32/kernel.cuh"
#include "pyutils/pyutils.cuh"
#include <unordered_map>

namespace py = pybind11;

namespace {
template<class Matrix>
Matrix as_matrix(const py::object& tensor, kittens::py::tensor_info shape) {
    return kittens::make_gl<Matrix>(tensor.attr("data_ptr")().cast<uint64_t>(),
                                   1,1,int(shape.rows),int(shape.cols));
}

// This binding holds the Python GIL throughout dispatch. Cache only device
// capabilities, never the thread's current device or stream.
void check_device(int index) {
    static std::unordered_map<int, bool> supported;
    auto it = supported.find(index);
    if (it == supported.end()) {
        hipDeviceProp_t prop{};
        HK_CHECK(hipGetDeviceProperties(&prop,index));
        const auto arch = std::string_view(prop.gcnArchName);
        const bool matches = arch.substr(0,arch.find(':')) == kittens::arch::target;
        it = supported.emplace(index, matches && prop.warpSize == 64).first;
    }
    if (!it->second) throw py::value_error(std::string("expected ") + kittens::arch::target + " wave64");
    return;
}

void dispatch_micro(const py::object& a, const py::object& bt, const py::object& c) {
    auto torch=py::module_::import("torch");
    py::object dtype;
    auto x=kittens::py::check_matrix(torch,a,"A",dtype);
    auto y=kittens::py::check_matrix(torch,bt,"Bt",dtype);
    auto z=kittens::py::check_matrix(torch,c,"C",dtype);
    if (x.device!=y.device || x.device!=z.device)
        throw py::value_error("A, Bt and C must be on the same GPU");
    if (x.cols!=y.cols || z.rows!=x.rows || z.cols!=y.rows)
        throw py::value_error("expected A[M,K], Bt[N,K], C[M,N]");
    hk_gemm::validate(x.rows,y.rows,x.cols);
    kittens::py::scoped_device guard(x.device);
    check_device(x.device);
    const auto stream = kittens::py::current_stream(torch,a);
    auto submit = [&]<class Matrix>() {
        hk_gemm::launch(as_matrix<Matrix>(a,x),as_matrix<Matrix>(bt,y),as_matrix<Matrix>(c,z),stream);
        return;
    };
    if (dtype.ptr()==torch.attr("float16").ptr()) submit.template operator()<hk_gemm::hf_matrix>();
    else submit.template operator()<hk_gemm::matrix>();
    guard.restore();
    return;
}
} // namespace

PYBIND11_MODULE(tk_kernel,m) {
    m.def("dispatch_micro",&dispatch_micro,py::arg("A"),py::arg("Bt"),py::arg("C"));
    return;
}
