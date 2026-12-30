// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.


#include "aiter.cuh"
#include <cmath>
#include <iostream>

// A foreign descriptor can use different type numbers and need not own storage.
namespace {
struct descriptor {
    void* p;
    int device_id,rows,cols,code;
    void* data_ptr() const { return p; }
    int dim() const { return cols ? 2 : 1; }
    int size(int i) const { return i ? cols : rows; }
    int stride(int i) const { return !i && cols ? cols : 1; }
    int numel() const { return rows*stride(0); }
    bool is_contiguous() const { return true; }
    int dtype() const { return code; }
};
static_assert(hk_bridge::tensor_like<descriptor>);

hk_bridge::dtype format(int code) {
    if (code==11) return hk_bridge::dtype::f32;
    if (code==42) return hk_bridge::dtype::i32;
    throw std::invalid_argument("unknown type");
}
} // namespace

int main() {
    using namespace hk_bridge;
    int device;
    HK_CHECK(hipGetDevice(&device));
    hipStream_t stream;
    HK_CHECK(hipStreamCreateWithFlags(&stream,hipStreamNonBlocking));
    float* buf;
    HK_CHECK(hipMalloc(&buf,16*sizeof(float)));
    HK_CHECK(hipMemsetAsync(buf,0,16*sizeof(float),stream));
    tensor x(descriptor{buf,device,2,4,11},format);
    tensor labels(descriptor{buf+8,device,2,0,42},format);
    tensor loss(descriptor{buf+10,device,2,0,11},format);
    tensor lse(descriptor{buf+12,device,2,0,11},format);
    for (bool trusted : {false,true}) {
        context ctx{stream,trusted};
        cross_entropy<float,int>(ctx,x,labels,loss,lse);
        bool rejected=false;
        try { cross_entropy<float,int>(ctx,x,labels,loss,loss); }
        catch (const std::invalid_argument&) { rejected=true; }
        if (!rejected) throw std::runtime_error("overlap accepted");
    }
    float result[4];
    HK_CHECK(hipMemcpyAsync(result,buf+10,sizeof(result),hipMemcpyDeviceToHost,stream));
    HK_CHECK(hipStreamSynchronize(stream));
    HK_CHECK(hipFree(buf));
    HK_CHECK(hipStreamDestroy(stream));
    for (float y : result)
        if (!(std::abs(y-std::log(4.f))<1.e-6f)) throw std::runtime_error("wrong result");
    std::cout << "PASS external tensor and stream bridge\n";
    return 0;
}
