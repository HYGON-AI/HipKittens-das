// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.

#include "kernel.cuh"
#include "tests/common/test.hpp"
#include <array>

using namespace test;
using namespace hk_gemm;

__global__ void inspect_coords(matrix src, matrix direct, matrix grouped) {
    __shared__ st_bf<32,32> tile;
    G::load(tile,src,coord<>{1,2});
    G::sync();
    const int wr=warpid()/2, wc=warpid()%2;
    rt_bf<16,16> x;
    load(x,subtile_inplace<16,16>(tile,{wr,wc}));
    store(grouped,x,coord<rt_bf<16,16>>{wr,wc});
    if (warpid()==0) {
        load(x,src,coord<>{2,3});
        store(direct,x,coord<>{3,4});
    }
    return;
}

void check_coords() {
    // Leave enough padding to catch a spurious tile multiplier in bounds.
    constexpr int stride=128;
    vector<bf16> src(stride*stride), blank(stride*stride,quantize(-1.f));
    for (int i=0; i<stride*stride; ++i)
        src[i]=std::bit_cast<bf16>(uint16_t(0x1000+i));
    buffer<bf16> x(src), out(blank), grouped(32*32);
    inspect_coords<<<1,256>>>(x.matrix(stride,stride),out.matrix(stride,stride),grouped.matrix(32,32));
    finish();
    auto direct=out.read(), staged=grouped.read();
    for (int r=0; r<stride; ++r)
        for (int c=0; c<stride; ++c) {
            const int i=r*stride+c;
            const bool written=r>=3 && r<19 && c>=4 && c<20;
            const auto expected=written ? src[i-stride-1] : blank[i];
            if (expand(direct[i])!=expand(expected))
                throw std::runtime_error("coord<> register load/store mismatch at "+std::to_string(i));
            if (r<32 && c<32 && expand(staged[r*32+c])!=expand(src[(r+1)*stride+c+2]))
                throw std::runtime_error("coord<> group load mismatch at "+std::to_string(i));
        }
    std::cout<<"PASS element coordinates: load(2,3) store(3,4) group(1,2) and guards\n";
    return;
}

void check_invalid_launches() {
    constexpr int capacity=128*128;
    buffer<bf16> input(vector<bf16>(capacity,quantize(1.f)));
    buffer<bf16> output(vector<bf16>(capacity,quantize(-7.f)));
    int rejected=0;
    auto reject = [&](matrix a, matrix b, matrix out) {
        try {
            hk_gemm::launch(a,b,out,nullptr);
        } catch (const std::invalid_argument&) {
            finish();
            for (bf16 x : output.read())
                if (expand(x)!=-7.f) throw std::runtime_error("rejected launch modified output");
            ++rejected;
            return;
        }
        throw std::runtime_error("invalid GEMM accepted by launch");
    };
    auto in=input.matrix(64,32), out=output.matrix(64,64);
    reject(in,input.matrix(64,64),out);
    reject(in,in,output.matrix(128,64));
    reject(in,in,output.matrix(64,128));
    reject(input.matrix(0,32),in,output.matrix(0,64));
    reject(in,input.matrix(-1,32),output.matrix(64,-1));
    reject(input.matrix(65,33),in,output.matrix(65,64));
    reject(output.matrix(65,32),in,output.matrix(65,64,1));
    reject(in,output.matrix(65,32,1),output.matrix(64,65));
    reject(input.matrix(64,0),input.matrix(64,0),out);
    std::cout<<"PASS launch rejected="<<rejected<<" output unchanged\n";
    return;
}

__device__ inline void read_stage(stage& as, stage& bs, matrix a, matrix bt, int t,
                                  rt_bf<32,32>& x, rt_bf<32,32>& y) {
    G::load(as,a,{0,0,0,t});
    G::load(bs,bt,{0,0,0,t});
    G::sync(); // Both panels are ready.
    load(x,subtile_inplace<32,32>(as,{warpid()/2,0}));
    load(y,subtile_inplace<32,32>(bs,{warpid()%2,0}));
    G::sync(); // All waves finished reading before reuse.
    return;
}

__global__ void inspect_lds(matrix a, matrix bt, matrix xout, matrix yout) {
    __shared__ stage as, bs;
    for (int t=0; t<a.cols()/32; ++t) {
        rt_bf<32,32> x, y;
        read_stage(as,bs,a,bt,t,x,y);
        store(xout,x,{0,0,warpid(),t});
        store(yout,y,{0,0,warpid(),t});
    }
    return;
}

void check_lds() {
    constexpr int k=96;
    vector<bf16> a(64*k), b(64*k);
    for (int i=0; i<64*k; ++i) {
        a[i]=std::bit_cast<bf16>(uint16_t(0x3000+i));
        b[i]=std::bit_cast<bf16>(uint16_t(0xb000+i));
    }
    buffer<bf16> x(a), y(b), ax(128*k), by(128*k);
    inspect_lds<<<1,256>>>(x.matrix(64,k),y.matrix(64,k),ax.matrix(128,k),by.matrix(128,k));
    finish();
    auto aa=ax.read(), bb=by.read();
    for (int w=0; w<4; ++w)
        for (int j=0; j<32*k; ++j) {
            int i=w*32*k+j;
            if (expand(aa[i])!=expand(a[(w/2)*32*k+j]) || expand(bb[i])!=expand(b[(w%2)*32*k+j]))
                throw std::runtime_error("LDS mismatch at "+std::to_string(i));
        }
    std::cout<<"PASS LDS 4 waves x 3 stages x 2 fragments x 1024 elements\n";
    return;
}

// Exercise the actual fill helper on both a full and a partial panel.
// Four successive fills share the same storage. The final one has K=1 left.
__global__ void inspect_masked(matrix a, uint16_t* bits) {
    __shared__ stage panel;
    for (int t=0; t<4; ++t) {
        load_masked(panel,a,blockIdx.x,t);
        G::sync();
        for (int j=threadIdx.x; j<64*32; j+=G::GROUP_THREADS)
            bits[(blockIdx.x*4+t)*64*32+j] = std::bit_cast<uint16_t>(panel.at(j/32,j%32));
        G::sync();
    }
    return;
}

void check_masked_lds() {
    constexpr int m=65, k=97;
    vector<bf16> src(m*k);
    for (int i=0; i<m*k; ++i) src[i]=std::bit_cast<bf16>(uint16_t(0x3000+i));
    buffer<bf16> input(src);
    buffer<uint16_t> output(vector<uint16_t>(128*128,0xffff));
    inspect_masked<<<2,G::GROUP_THREADS>>>(input.matrix(m,k),output.ptr);
    finish();
    auto bits=output.read();
    for (int r=0; r<128; ++r)
        for (int c=0; c<128; ++c) {
            int i=((r/64)*4+c/32)*64*32+(r%64)*32+c%32;
            uint16_t expected=r<m && c<k ? std::bit_cast<uint16_t>(src[r*k+c]) : 0;
            if (bits[i]!=expected) throw std::runtime_error("masked LDS data or positive zero");
        }
    std::cout<<"PASS masked LDS 16384 slots, "<<128*128-m*k<<" positive zeros\n";
    return;
}

void check_gemm(int m, int n, int k, int mode) {
    vector<bf16> a(m*k), b(n*k);
    fill(a,b,k,mode);
    auto ref=reference(a,b,m,n,k);
    buffer<bf16> x(a), y(b);
    constexpr int pad=17;
    for (int rep=0; rep<2; ++rep) {
        buffer<bf16> out(vector<bf16>(m*n+2*pad,quantize(NAN)));
        launch(x.matrix(m,k),y.matrix(n,k),out.matrix(m,n,pad),nullptr);
        finish();
        auto v=out.read();
        for (int i=0; i<pad; ++i)
            if (std::bit_cast<uint16_t>(v[i])!=reference_bits(NAN) ||
                std::bit_cast<uint16_t>(v[pad+m*n+i])!=reference_bits(NAN))
                throw std::runtime_error("guard overwritten");
        std::cout<<"M,N,K="<<m<<","<<n<<","<<k<<" mode="<<mode<<" rep="<<rep;
        compare(vector<bf16>(v.begin()+pad,v.end()-pad),ref,n,mode!=2 && mode!=3);
    }
    return;
}

int main() try {
    check_coords();
    check_invalid_launches();
    check_lds();
    check_masked_lds();
    using shape=std::array<int,3>;
    int count=0, rejected=0;
    for (auto [m,n,k] : {shape{64,64,32}, shape{128,192,96}, shape{192,128,96},
                         shape{512,1024,1024}, shape{1024,512,1024}, shape{128,128,2048}}) {
        for (int mode=2; mode<(k==96?7:4); ++mode) {
            check_gemm(m,n,k,mode);
            count+=2;
        }
    }
    for (auto [m,n,k] : {shape{65,64,32},shape{64,65,32},shape{64,64,48},
                         shape{1,1,1},shape{65,63,35},shape{127,193,95},shape{193,127,97}}) {
        for (int mode : {1,2}) {
            check_gemm(m,n,k,mode);
            count+=2;
        }
    }
    // Only validate metadata at the limit. The last grid below would pass
    // with floor division but overflows the limit by one after rounding up.
    validate(INT_MAX,63*64,INT_MAX);
    validate(1,INT_MAX,1);
    constexpr int64_t big=int64_t(INT_MAX)+1;
    using dims=std::array<int64_t,3>;
    for (auto [m,n,k] : {dims{0,64,32},dims{64,0,32},dims{64,64,0},
                         dims{-64,64,32},dims{64,-64,32},dims{64,64,-32},
                         dims{big,1,1},dims{1,big,1},dims{1,1,big},
                         dims{INT_MAX,INT_MAX,1},dims{INT_MAX,63*64+1,1}}) {
        try { validate(m,n,k); }
        catch (const std::invalid_argument&) { ++rejected; continue; }
        throw std::runtime_error("accepted invalid shape");
    }
    std::cout<<"PASS GEMM="<<count<<" rejected="<<rejected<<" failed=0 skipped=0\n";
    return 0;
} catch (const std::exception& e) {
    std::cerr<<"FAIL "<<e.what()<<"\n";
    return 1;
}
