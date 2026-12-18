// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.

#include "tests/common/test.hpp"
using namespace test;

void test_host_bf16() {
    // Fixed expected bits independent of both the device and CPU oracle.
    constexpr struct { uint32_t input; uint16_t expected; } cases[]={
        {0x3f007fff,0x3f00}, {0x3f008000,0x3f00}, {0x3f008001,0x3f01},
        {0x3f018000,0x3f02}, {0xbf008000,0xbf00}, {0xbf018000,0xbf02},
        {0x00000000,0x0000}, {0x80000000,0x8000},
        {0x7f800000,0x7f80}, {0xff800000,0xff80},
        {0x7f800001,0x7fc0}, {0xff812345,0xffc1},
        {0x7fc23456,0x7fc2}, {0xffc00000,0xffc0}
    };
    for (auto [bits,expected] : cases) {
        auto got=arch::bf16_bits(std::bit_cast<float>(bits));
        if (got!=expected) {
            std::cerr<<"host input=0x"<<std::hex<<bits<<" got=0x"<<got<<" expected=0x"<<expected<<"\n";
            throw std::runtime_error("host BF16 conversion");
        }
    }
    std::cout<<"PASS host bf16_bits cases="<<std::size(cases)<<"\n";
    return;
}

template<class T>
__global__ void layout(view<T> input, view<float> initial, view<T> output,
                       uint16_t* raw, float* accum, uint16_t* scalar, uint16_t* pair) {
    rt<T,16,16> a;
    rt_fl<16,16,col_l> c;
    load(a,input,{0,0,0,0});
    load(c,initial,{0,0,0,0});
    for (int s=0; s<4; ++s) {
        int i=4*laneid()+s;
        raw[i]=std::bit_cast<uint16_t>(a.tiles[0][0].slot(s));
        float x=c.tiles[0][0].slot(s);
        accum[i]=x;
        scalar[i]=std::bit_cast<uint16_t>(base_types::convertor<T,float>::convert(x));
    }
    for (int p=0; p<2; ++p) {
        using pair_type = typename rt<T,16,16>::dtype;
        auto v=base_types::convertor<pair_type,float2>::convert(c.tiles[0][0].data[p]);
        pair[4*laneid()+2*p]=std::bit_cast<uint16_t>(v.x);
        pair[4*laneid()+2*p+1]=std::bit_cast<uint16_t>(v.y);
    }
    store(output,c,{0,0,0,0});
    return;
}

template<class T>
void test_layout(bool special) {
    constexpr bool fp16=std::is_same_v<T,half>;
    vector<T> a(256);
    vector<float> c(256);
    constexpr uint32_t cases[]={
        0x3f007fff,0x3f008000,0x3f008001,0x3f018000,0xbf018000,0x80000000,0,
        0x7f800000,0xff800000,0x7f800001,0xff800001,0x7fc00000,0x3e123456,0x3d987654,
        0xbf008000,0x3f018001
    };
    for (int i=0; i<256; ++i) {
        a[i]=std::bit_cast<T>(uint16_t(0x3e00+i));
        // Consecutive slots within a lane correspond to consecutive logical rows.
        int j=(i/16) ^ (i%2);
        c[i]=special?std::bit_cast<float>(cases[j]):(float(i)-128.25f);
    }
    buffer<T> x(a), out(256);
    buffer<float> y(c), accum(256);
    buffer<uint16_t> raw(256), scalar(256), pair(256);
    layout<<<1,64>>>(x.matrix(16,16),y.matrix(16,16),out.matrix(16,16),
                     raw.ptr,accum.ptr,scalar.ptr,pair.ptr);
    finish();
    auto u=raw.read(), s=scalar.read(), p=pair.read();
    auto v=accum.read();
    auto written=out.read();
    for (int l=0; l<64; ++l)
        for (int t=0; t<4; ++t) {
            int i=l*4+t, row=l%16, col=(l/16)*4+t;
            int ai=row*16+col, ci=col*16+row;
            if (u[i]!=std::bit_cast<uint16_t>(a[ai]) ||
                std::bit_cast<uint32_t>(v[i])!=std::bit_cast<uint32_t>(c[ci]))
                throw std::runtime_error("input slot "+std::to_string(i));
            auto expected=fp16 ? fp16_reference_bits(c[ci]) : reference_bits(c[ci]);
            for (auto got : {s[i],p[i],std::bit_cast<uint16_t>(written[ci])}) {
                if (!fp16 && std::isnan(c[ci]) ? ((got & 0x7fc0)!=0x7fc0) : got!=expected) {
                    std::cerr<<"slot "<<i<<" got=0x"<<std::hex<<got<<" expected=0x"<<expected<<"\n";
                    throw std::runtime_error("RNE or element order");
                }
            }
        }
    std::cout<<"PASS layout special="<<special<<" slots=256 scalar/pair/store\n";
    return;
}

// Initialize physical LDS locations with distinct bit patterns, including
// NaNs. Use separate launches so the compiler cannot share the two reads.
template<class T, int R, int C, bool Whole>
__global__ void shared_slots(uint16_t* raw) {
    __shared__ st<T,R,C> tile;
    for (int j=laneid(); j<R*C; j+=WARP_THREADS)
        tile.data[j] = std::bit_cast<T>(uint16_t(0x7f00+j));
    __syncthreads();
    const st<T,R,C>& src = tile;
    rt<T,R,C> dst;
    if constexpr (Whole) load(dst,src);
    else load(dst,subtile_inplace<R,C>(src,{0,0}));
    for (int i=0; i<R/16; ++i)
        for (int j=0; j<C/16; ++j)
            for (int s=0; s<4; ++s) {
                int k = ((i*(C/16)+j)*WARP_THREADS+laneid())*4+s;
                raw[k] = std::bit_cast<uint16_t>(dst.tiles[i][j].slot(s));
            }
    return;
}

template<class T, int R, int C>
void test_shared_slots() {
    buffer<uint16_t> whole(vector<uint16_t>(R*C,0xffff)), sub(vector<uint16_t>(R*C,0xffff));
    shared_slots<T,R,C,true><<<1,WARP_THREADS>>>(whole.ptr);
    finish();
    shared_slots<T,R,C,false><<<1,WARP_THREADS>>>(sub.ptr);
    finish();
    auto a = whole.read(), b = sub.read();
    for (int k=0; k<R*C; ++k) {
        int fragment = k/256, lane = (k/4)%64, slot = k%4;
        int row = 16*(fragment/(C/16))+lane%16;
        int col = 16*(fragment%(C/16))+4*(lane/16)+slot;
        // Independent physical address for these three parent shapes.
        if constexpr (C==32) col ^= ((row>>1)&7)*4;
        uint16_t expected = uint16_t(0x7f00+row*C+col);
        if (a[k]!=b[k] || a[k]!=expected)
            throw std::runtime_error("shared load "+std::to_string(R)+"x"+std::to_string(C)+
                                     " slot "+std::to_string(k));
    }
    std::cout<<"PASS shared load "<<R<<"x"<<C<<" slots="<<R*C<<" full/subtile/expected\n";
    return;
}

template<int K, class T>
__global__ void wave(view<T> a, view<T> b, view<float> c, view<float> out, bool inplace) {
    rt<T,16,K> x,y;
    rt_fl<16,16,col_l> acc,d;
    load(x,a,{0,0,0,0});
    load(y,b,{0,0,0,0});
    load(acc,c,{0,0,0,0});
    if (inplace) {
        mma_ABt(acc,x,y,acc);
        store(out,acc,{0,0,0,0});
    } else {
        mma_ABt(d,x,y,acc);
        store(out,d,{0,0,0,0});
    }
    return;
}

template<class T, int K> void check_wave() {
    vector<T> a(16*K), b(16*K);
    vector<float> c(256);
    for (int i=0; i<256; ++i) c[i]=float(i%17-8)+0.25f;
    buffer<float> init(c);
    for (int mode=0; mode<4; ++mode) {
        fill(a,b,K,mode);
        auto ref=reference(a,b,16,16,K,c);
        buffer<T> x(a), y(b);
        for (bool inplace : {false,true}) {
            buffer<float> out(vector<float>(256,NAN));
            wave<K><<<1,64>>>(x.matrix(16,K),y.matrix(16,K),init.matrix(16,16),out.matrix(16,16),inplace);
            finish();
            std::cout<<"wave K="<<K<<" mode="<<mode<<" inplace="<<inplace;
            compare(out.read(),ref,16,mode<2);
        }
    }
    return;
}

#ifdef KITTENS_GFX936
using native = detail::mmac_native_l;

// Observe physical slots directly, without lane_offset, load or store.
template<class From, class To>
__global__ void exchange(const float* tags, float* mapped, float* restored) {
    rt_fl<16,16,From> x, z;
    rt_fl<16,16,To> y;
    for (int s=0; s<4; ++s) x.tiles[0][0].slot(s) = tags[4*laneid()+s];
    detail::convert_layout(y,x);
    detail::convert_layout(z,y);
    for (int s=0; s<4; ++s) {
        mapped[4*laneid()+s] = y.tiles[0][0].slot(s);
        restored[4*laneid()+s] = z.tiles[0][0].slot(s);
    }
    return;
}

void test_exchange() {
    vector<float> hk(256,-1), hw(256,-1);
    for (int m=0; m<16; ++m)
        for (int n=0; n<16; ++n) {
            int a = 4*(n+16*(m/4))+m%4;
            int b = 4*(m+16*(n%4))+n/4;
            if (hk[a]!=-1 || hw[b]!=-1) throw std::runtime_error("duplicate slot");
            hk[a] = hw[b] = 16*m+n;
        }
    buffer<float> col(hk), raw(hw), dst(256), back(256);
    exchange<native,col_l><<<1,64>>>(raw.ptr,dst.ptr,back.ptr);
    finish();
    if (dst.read()!=hk || back.read()!=hw) throw std::runtime_error("native to col");
    exchange<col_l,native><<<1,64>>>(col.ptr,dst.ptr,back.ptr);
    finish();
    if (dst.read()!=hw || back.read()!=hk) throw std::runtime_error("col to native");
    std::cout<<"PASS native<->col 256 distinct tags each way and both round trips\n";
    return;
}

__global__ void device_bits(const uint32_t* input, uint16_t* output) {
    int i = blockIdx.x*blockDim.x+threadIdx.x;
    output[i] = arch::bf16_bits(std::bit_cast<float>(input[i]));
    return;
}

void test_device_bits() {
    vector<uint32_t> words;
    for (unsigned top=0; top<=0xffff; ++top)
        for (unsigned low : {0u,1u,0x7fffu,0x8000u,0x8001u,0xffffu})
            words.push_back((top<<16)|low);
    buffer<uint32_t> src(words);
    buffer<uint16_t> dst(words.size());
    device_bits<<<words.size()/64,64>>>(src.ptr,dst.ptr);
    finish();
    auto out = dst.read();
    for (size_t i=0; i<words.size(); ++i)
        if (out[i]!=reference_bits(std::bit_cast<float>(words[i])))
            throw std::runtime_error("device bf16_bits at "+std::to_string(i));
    std::cout<<"PASS device bf16_bits cases="<<words.size()<<"\n";
    return;
}
#endif

vector<float> fp16_samples() {
    vector<float> xs;
    // Include all eight multiples of 0x2000 so exact half values such
    // as 65504 (0x477fe000 in FP32) also reach both device conversions.
    for (uint32_t hi=0; hi<65536; ++hi)
        for (uint32_t lo : {0,1,0xfff,0x1000,0x1001,0x2000,0x3000,0x4000,
                            0x6000,0x7fff,0x8000,0x8001,0xa000,0xc000,0xe000,0xffff})
            xs.push_back(std::bit_cast<float>((hi<<16) | lo));
    // Midpoints and both FP32 neighbors for every finite positive
    // binary16 interval (including the overflow threshold), and mirrors.
    for (int h=0; h<0x7c00; ++h) {
        int exp = std::max(1,h>>10);
        float mid = std::ldexp((h&1023) + (h>=1024 ? 1024.5f : 0.5f), exp-25);
        for (float v : {std::nextafter(mid,0.f),mid,std::nextafter(mid,INFINITY)}) {
            xs.push_back(v);
            xs.push_back(-v);
        }
    }
    return xs;
}

__global__ void fp16_convert(const float* xs, uint16_t* scalar, uint32_t* packed, float* expanded) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    float2 v{xs[2*i],xs[2*i+1]};
    scalar[2*i]=arch::fp16_bits(v.x);
    scalar[2*i+1]=arch::fp16_bits(v.y);
    auto h=base_types::convertor<half_2,float2>::convert(v);
    packed[i]=std::bit_cast<uint32_t>(h);
    auto f=base_types::convertor<float2,half_2>::convert(h);
    expanded[2*i]=f.x;
    expanded[2*i+1]=f.y;
    return;
}

void test_fp16_bits() {
    constexpr struct { uint32_t input; uint16_t expected; } cases[]={
        {0,0}, {0x80000000,0x8000}, {0x33000000,0}, {0xb3000000,0x8000},
        {0x33800000,1}, {0x387fe000,0x0400}, {0x38800000,0x0400},
        {0x3f801000,0x3c00}, {0x3f803000,0x3c02},
        {0x477fe000,0x7bff}, {0x477fefff,0x7bff}, {0x477ff000,0x7c00},
        {0xc77ff000,0xfc00}, {0x7f800000,0x7c00}, {0xff800000,0xfc00},
        {0x7f800001,0x7e00}, {0xffab8001,0xff5c}, {0x7fffffff,0x7fff}
    };
    for (auto [bits,expected] : cases)
        if (fp16_reference_bits(std::bit_cast<float>(bits))!=expected)
            throw std::runtime_error("FP16 reference boundary");
    auto xs=fp16_samples();
    const auto n=xs.size();
    if (n%512) throw std::runtime_error("FP16 sample count");
    buffer<float> input(xs), expanded(n);
    buffer<uint16_t> scalar(n);
    buffer<uint32_t> packed(n/2);
    fp16_convert<<<n/512,256>>>(input.ptr,scalar.ptr,packed.ptr,expanded.ptr);
    finish();
    auto s=scalar.read();
    auto p=packed.read();
    auto f=expanded.read();
    for (size_t i=0; i<n; i+=2) {
        auto h=base_types::convertor<half_2,float2>::convert({xs[i],xs[i+1]});
        auto host=std::bit_cast<uint32_t>(h);
        for (int j=0; j<2; ++j) {
            auto ref=fp16_reference_bits(xs[i+j]);
            auto val=std::bit_cast<half>(ref);
            if (arch::fp16_bits(xs[i+j])!=ref || s[i+j]!=ref ||
                uint16_t(host>>(16*j))!=ref || uint16_t(p[i/2]>>(16*j))!=ref)
                throw std::runtime_error("FP16 RNE at "+std::to_string(i+j));
            float back=base_types::convertor<float,half>::convert(val);
            if (std::isnan(back) ? !std::isnan(f[i+j]) :
                std::bit_cast<uint32_t>(back)!=std::bit_cast<uint32_t>(f[i+j]))
                throw std::runtime_error("FP16 expansion at "+std::to_string(i+j));
        }
    }
    std::cout<<"PASS FP16 host/device scalar/pair RNE cases="<<n<<"\n";
    return;
}

// All four waves stage the panel. Check both the physical XOR permutation
// and a deliberately unaligned subtile crossing 8-byte groups.
__global__ void half_transfer(view<half> input, uint16_t* physical, view<half> out) {
    __shared__ st_hf<64,32> tile;
    group<4>::load(tile,input,{0,0});
    group<4>::sync();
    for (int j=threadIdx.x; j<64*32; j+=256)
        physical[j]=std::bit_cast<uint16_t>(tile.data[j]);
    if (warpid()==0) {
        rt_hf<16,16> part;
        load(part,st_subtile<st_hf<64,32>,16,16>{tile,3,1});
        store(out,part,{0,0});
    }
    return;
}

void test_half_transfer() {
    for (int pad : {0,17}) {
        vector<half> data(64*32+pad);
        for (int j=0; j<64*32; ++j)
            data[j+pad]=std::bit_cast<half>(uint16_t(0x3800+j));
        buffer<half> input(data), out(256);
        buffer<uint16_t> raw(64*32);
        auto src=input.matrix(64,32,pad);
        if (group<4>::aligned(src,0)!=(pad==0)) throw std::runtime_error("FP16 alignment");
        half_transfer<<<1,256>>>(src,raw.ptr,out.matrix(16,16));
        finish();
        auto a=raw.read();
        auto b=out.read();
        for (int j=0; j<64*32; ++j)
            if (a[j^(((j/32)/2%8)*4)]!=0x3800+j) throw std::runtime_error("FP16 panel");
        for (int j=0; j<256; ++j)
            if (std::bit_cast<uint16_t>(b[j])!=0x3800+(3+j/16)*32+1+j%16)
                throw std::runtime_error("FP16 offset subtile");
        std::cout<<"PASS FP16 group transfer pad="<<pad<<" slots=2048 subtile=256\n";
    }
    return;
}

template<class T>
void test_fragments() {
    std::cout<<"Testing "<<(std::is_same_v<T,half> ? "FP16" : "BF16")<<" fragments\n";
    test_layout<T>(false);
    test_layout<T>(true);
    test_shared_slots<T,16,16>();
    test_shared_slots<T,32,32>();
    test_shared_slots<T,64,32>();
    check_wave<T,16>();
    check_wave<T,32>();
    check_wave<T,64>();
    return;
}

int main() try {
#ifdef KITTENS_GFX936
    test_exchange();
    test_device_bits();
#endif
    test_host_bf16();
    test_fragments<bf16>();
    test_fragments<half>();
    test_fp16_bits();
    test_half_transfer();
    std::cout<<"PASS wave=48 layout=4 failed=0 skipped=0\n";
    return 0;
} catch (const std::exception& e) {
    std::cerr<<"FAIL "<<e.what()<<"\n";
    return 1;
}
