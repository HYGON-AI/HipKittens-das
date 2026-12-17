// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.

#pragma once
#include "kittens.cuh"
#include <algorithm>
#include <cmath>
#include <iostream>
#include <random>
#include <vector>

namespace test {
using namespace kittens;
using std::vector;
template<class T> using view = gl<T,-1,-1,-1,-1>;

template<class T> struct buffer {
    T* ptr{};
    size_t n;
    explicit buffer(size_t size) : n(size) { HK_CHECK(hipMalloc(&ptr, n*sizeof(T))); }
    explicit buffer(const vector<T>& v) : buffer(v.size()) {
        HK_CHECK(hipMemcpy(ptr, v.data(), n*sizeof(T), hipMemcpyHostToDevice));
    }
    buffer(const buffer&) = delete;
    buffer& operator=(const buffer&) = delete;
    ~buffer() { (void)hipFree(ptr); }
    vector<T> read() const {
        vector<T> v(n);
        HK_CHECK(hipMemcpy(v.data(), ptr, n*sizeof(T), hipMemcpyDeviceToHost));
        return v;
    }
    view<T> matrix(int r, int c, int start=0) const { return {ptr+start,1,1,r,c}; }
};

inline void finish() {
    HK_CHECK(hipGetLastError());
    HK_CHECK(hipDeviceSynchronize());
    return;
}

inline uint16_t reference_bits(float x) {
    uint32_t u = std::bit_cast<uint32_t>(x);
    uint16_t top = u >> 16, low = u & 0xffff;
    if (std::isnan(x)) return top | 0x40;
    return top + (low > 0x8000 || (low == 0x8000 && (top & 1)));
}
inline bf16 quantize(float x) { return std::bit_cast<bf16>(reference_bits(x)); }
inline float expand(bf16 x) {
    return std::bit_cast<float>(uint32_t(std::bit_cast<uint16_t>(x)) << 16);
}
inline float expand(float x) { return x; }

inline void fill(vector<bf16>& a, vector<bf16>& b, int k, int mode) {
    std::mt19937 gen(0);
    std::uniform_real_distribution<float> dist(mode==3 ? 0.1f : -1.f, mode==3 ? 1.1f : 1.f);
    for (auto* input : {&a, &b}) {
        const bool left = input==&a;
        for (size_t i=0; i<input->size(); ++i) {
            int row=i/k, col=i%k;
            float x;
            if (mode==0) x = (row==(left?5:9) && col==k-1) ? (left?3:-2) : 0;
            else if (mode==1) x = (row*(left?3:7)+col*(left?5:2)+1)%11-5;
            else if (mode>=4) x = col/32==mode-4 ? 1+(row+col)%3 : 0;
            else x=dist(gen);
            (*input)[i]=quantize(x);
        }
    }
    return;
}

inline vector<float> reference(const vector<bf16>& a, const vector<bf16>& bt,
                               int m, int n, int k, const vector<float>& c0={}) {
    vector<float> x(a.size()), y(bt.size()), out(m*n);
    for (size_t i=0; i<a.size(); ++i) x[i]=expand(a[i]);
    for (size_t i=0; i<bt.size(); ++i) y[i]=expand(bt[i]);
    for (int i=0; i<m; ++i)
        for (int j=0; j<n; ++j) {
            float acc=c0.empty()?0.f:c0[i*n+j];
            for (int p=0; p<k; ++p) acc += x[i*k+p]*y[j*k+p];
            out[i*n+j]=acc;
        }
    return out;
}

template<class T>
inline void compare(const vector<T>& out, const vector<float>& ref, int n, bool exact) {
    const bool bf = std::is_same_v<T,bf16>;
    float atol=exact?0.f:(bf?1.e-3f:1.e-5f), rtol=exact?0.f:(bf?1.e-2f:1.e-5f);
    if (out.size()!=ref.size()) throw std::runtime_error("output size mismatch");
    size_t bad=0;
    float worst=0;
    for (size_t i=0; i<out.size(); ++i) {
        float expected=bf?expand(quantize(ref[i])):ref[i];
        float got=expand(out[i]), diff=std::abs(got-expected);
        worst=std::max(worst,diff);
        if (!std::isfinite(got) || diff>atol+rtol*std::abs(expected)) {
            if (!bad) std::cerr<<"first=("<<i/n<<","<<i%n<<") got="<<got<<" ref="<<expected<<"\n";
            ++bad;
        }
    }
    std::cout<<" max_abs="<<worst<<" bad="<<bad<<"/"<<out.size()<<std::endl;
    if (bad) throw std::runtime_error("numerical mismatch");
    return;
}
} // namespace test
