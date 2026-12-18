// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.

#include "kernel.cuh"
#include "tests/common/test.hpp"
#include <array>

using namespace test;
using hk_gemm::launch;

namespace {
half narrow(float x) {
    return std::bit_cast<half>(fp16_reference_bits(x));
}

void check(int m, int n, int k) {
    vector<half> a(m*k), bt(n*k);
    fill(a,bt,k,2);
    auto ref = reference(a,bt,m,n,k);
    for (auto& value : ref) value = expand(narrow(value));

    buffer<half> x(a), y(bt);
    for (int pad : {8,17}) {
        vector<half> initial(m*n+2*pad,narrow(-123.f));
        std::fill_n(initial.begin()+pad,m*n,narrow(NAN));
        vector<half> first;
        for (int rep=0; rep<2; ++rep) {
            buffer<half> c(initial);
            launch(x.matrix(m,k),y.matrix(n,k),c.matrix(m,n,pad),nullptr);
            finish();
            auto result = c.read();
            for (int i=0; i<pad; ++i) {
                if (expand(result[i])!=-123.f || expand(result[m*n+pad+i])!=-123.f)
                    throw std::runtime_error("guard overwritten");
            }
            for (int i=0; i<m*n; ++i) {
                const half value = result[pad+i];
                const float got = expand(value);
                if (!std::isfinite(got) || std::abs(got-ref[i])>1e-3f*(1+std::abs(ref[i])))
                    throw std::runtime_error("FP16 mismatch at "+std::to_string(i));
                if (rep && std::bit_cast<uint16_t>(value)!=std::bit_cast<uint16_t>(first[pad+i]))
                    throw std::runtime_error("non-deterministic output");
            }
            if (!rep) first = std::move(result);
        }
        std::cout<<"PASS "<<m<<" "<<n<<" "<<k<<" pad="<<pad<<" repeats=2\n";
    }
    return;
}

void check_rounding() {
    // The second row sums to the FP32 predecessor of 65520.
    constexpr int m=128, n=128, k=2048;
    vector<half> a(m*k,narrow(0.f)), bt(n*k,narrow(1.f));
    constexpr uint16_t expected[] = {0x7bff,0x7bff,0x7c00,0xfc00,0x0001,0x8001,0x7c00,0xfc00};
    for (int i=0; i<m; ++i) {
        const int r = i%8;
        const float sign = (r==3 || r==5 || r==7) ? -1.f : 1.f;
        a[i*k] = narrow(sign*((r==4 || r==5) ? 0x1p-24f : 65504.f));
        if (r==1) a[i*k+k-2] = narrow(-0x1p-8f);
        if (r>=1 && r<=3) a[i*k+k-1] = narrow(sign*16.f);
        if (r>=6) a[i*k+k-1] = narrow(sign*32.f);
    }
    buffer<half> x(a), y(bt), c(vector<half>(m*n,narrow(NAN)));
    launch(x.matrix(m,k),y.matrix(n,k),c.matrix(m,n),nullptr);
    finish();
    const auto result = c.read();
    for (int i=0; i<m*n; ++i)
        if (std::bit_cast<uint16_t>(result[i])!=expected[(i/n)%8])
            throw std::runtime_error("FP16 boundary mismatch at "+std::to_string(i));
    std::cout<<"PASS FP16 rounding, signed overflow and subnormals\n";
    return;
}
} // namespace

int main() try {
    using shape = std::array<int,3>;
    int count = 0;
    for (auto [m,n,k] : {shape{1,1,1}, shape{65,63,35}, shape{127,193,95},
                         shape{64,64,32}, shape{128,192,96}, shape{1024,1024,64},
                         shape{128,128,2048}, shape{256,512,8192}, shape{512,1024,1024}}) {
        check(m,n,k);
        count += 4;
    }
    check_rounding();
    std::cout<<"PASS FP16 GEMM="<<count<<" boundary=1 failed=0 skipped=0\n";
    return 0;
} catch (const std::exception& e) {
    std::cerr<<"FAIL "<<e.what()<<"\n";
    return 1;
}
