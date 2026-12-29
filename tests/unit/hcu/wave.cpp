// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.

#include "tests/common/test.hpp"
#include "integer.hpp"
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

// Logical order is checked separately from the physical lane-slot order.
template<class T> using word = std::conditional_t<sizeof(T)==4,uint32_t,uint16_t>;

template<class T> vector<T> patterns(int n) {
    constexpr uint32_t tags[] = {0,0x80000000,0x7f800001,0xff812345,0x7fc12345,0xffc12345,
                                 0x8000,0x7f81,0xff81,0x7fc5,0xffc1,0x7c01,0xfc03,0x7e01,0xfe05};
    vector<T> data(n);
    for (int i=0; i<n; ++i) {
        uint32_t bits = i%256<int(std::size(tags)) ? tags[i%256] : 0x6ac9b53du*i;
        data[i] = std::bit_cast<T>(word<T>(bits));
    }
    return data;
}

template<class T, int R, int C, class L>
__device__ void dump_slots(word<T>* out, const rt<T,R,C,L>& x) {
#pragma unroll
    for (int i=0; i<R/16; ++i)
#pragma unroll
        for (int j=0; j<C/16; ++j)
#pragma unroll
            for (int s=0; s<4; ++s)
                out[256*(i*(C/16)+j)+4*laneid()+s] = std::bit_cast<word<T>>(x.tiles[i][j].slot(s));
    return;
}

template<class T, int R, int C, class L>
__global__ void layouts(view<T> src, view<T> out, word<T>* raw) {
    using Other = typename ducks::rt_layout::transpose<L>::type;
    constexpr int n = R*C;
    rt<T,R,C,L> x;
    load(x,src,{0,0});
    dump_slots(raw,x);
    store(out,x,{0,0});
    rt<T,R,C,Other> y;
    swap_layout(y,x);
    dump_slots(raw+n,y);
    rt<T,R,C,L> restored;
    swap_layout(restored,y);
    dump_slots(raw+2*n,restored);
    auto& flipped = swap_layout_inplace(x);
    dump_slots(raw+3*n,flipped);
    auto& original = swap_layout_inplace(flipped);
    dump_slots(raw+4*n,original);
    rt<T,C,R,Other> t;
    transpose(t,original);
    dump_slots(raw+5*n,t);
    transpose(restored,t);
    dump_slots(raw+6*n,restored);
    rt<T,C,R,L> same;
    transpose_sep(same,original);
    dump_slots(raw+7*n,same);
    transpose_sep(restored,same);
    dump_slots(raw+8*n,restored);
    if constexpr (R==C) {
        transpose_inplace(restored);
        dump_slots(raw+9*n,restored);
        transpose_inplace(restored);
        dump_slots(raw+10*n,restored);
        // The inactive member supplies storage. transpose starts its lifetime.
        union Storage { rt<T,R,C,L> in; rt<T,R,C,Other> result; };
        Storage u{original};
        transpose(u.result,u.in);
        dump_slots(raw+11*n,u.result);
        transpose(u.in,u.result);
        dump_slots(raw+12*n,u.in);
    }
    return;
}

int logical_index(int k, int cols, bool column) {
    int f=k/256, lane=k/4%64;
    int x=lane%16, y=4*(lane/16)+k%4;
    int row=16*(f/(cols/16))+(column?y:x);
    int col=16*(f%(cols/16))+(column?x:y);
    return row*cols+col;
}

template<class T, int R, int C, class L>
void check_layouts() {
    constexpr int n=R*C, stages=R==C?13:9;
    auto data=patterns<T>(n);
    buffer<T> src(data), out(n);
    buffer<word<T>> raw(n*stages);
    layouts<T,R,C,L><<<1,64>>>(src.matrix(R,C),out.matrix(R,C),raw.ptr);
    finish();
    auto slots=raw.read();
    auto written=out.read();
    for (int k=0; k<n; ++k) {
        if (std::bit_cast<word<T>>(written[k])!=std::bit_cast<word<T>>(data[k]))
            throw std::runtime_error("global store bit mismatch");
        for (int i=0; i<stages; ++i) {
            bool flip=i==1 || i==3 || i==5 || i==11;
            bool trans=i==5 || i==7 || i==9 || i==11;
            int j=logical_index(k,trans?R:C,std::is_same_v<L,col_l> != flip);
            int pos=trans ? j%R*C+j/R : j;
            if (slots[i*n+k]!=std::bit_cast<word<T>>(data[pos]))
                throw std::runtime_error("layout stage "+std::to_string(i)+" slot "+std::to_string(k));
        }
    }
    return;
}

// Exercise RNE in both halves of a pair. Same-type copies also preserve NaN payloads.
template<class D, class S, class L>
__global__ void copied(view<S> in, view<D> out) {
    rt<S,32,16,L> src;
    rt<D,32,16,L> dst;
    load(src,in,{0,0});
    const auto& read = src;
    copy(subtile_inplace<16>(dst,1),subtile_inplace<16>(read,0));
    copy(subtile_inplace<16>(dst,0),subtile_inplace<16>(read,1));
    store(out,dst,{0,0});
    return;
}

template<class T> T rounded(float x) {
    if constexpr (std::is_same_v<T,bf16>) return quantize(x);
    else if constexpr (std::is_same_v<T,half>) return std::bit_cast<half>(fp16_reference_bits(x));
    else return x;
}

template<class D, class S, class L>
void check_copy() {
    auto data=patterns<S>(512);
    if constexpr (!std::is_same_v<D,S>) {
        constexpr float ties[]={1.00390625f,1.01171875f,1.00048828125f,1.00146484375f,
                                -0.f,0x1p-24f,65504.f,65520.f};
        for (int i=0; i<512; ++i)
            data[i]=rounded<S>(i<8?ties[i]:(i-256)*0.137f);
    }
    buffer<S> src(data);
    buffer<D> dst(512);
    copied<D,S,L><<<1,64>>>(src.matrix(32,16),dst.matrix(32,16));
    finish();
    auto got=dst.read();
    for (int i=0; i<512; ++i) {
        auto x=data[i^256];
        D ref;
        if constexpr (std::is_same_v<D,S>) ref=x;
        else ref=rounded<D>(expand(x));
        if (std::bit_cast<word<D>>(got[i])!=std::bit_cast<word<D>>(ref))
            throw std::runtime_error("copy / row slice at "+std::to_string(i));
    }
    return;
}

template<class T, class L>
void test_registers() {
    check_layouts<T,16,16,L>();
    check_layouts<T,32,32,L>();
    check_layouts<T,16,32,L>();
    check_layouts<T,32,48,L>();
    check_copy<bf16,T,L>();
    check_copy<half,T,L>();
    check_copy<float,T,L>();
    return;
}

template<class T, class U, class L, int R, int C>
__global__ void shared_io(view<U> src, uint16_t* raw) {
    __shared__ st<T,R,C> sm;
    rt<U,R,C,L> x;
    load(x,src,{0,0});
    store(sm,x);
    __syncthreads();
    for (int i=laneid(); i<R*C; i+=64) raw[i]=std::bit_cast<uint16_t>(sm.data[i]);
    rt<T,R,C,col_l> y;
    load(y,sm);
    dump_slots(raw+R*C,y);
    if constexpr (C==32) {
        rt<T,16,16,col_l> sub;
        load(sub,subtile_inplace<16,16>(sm,{1,1}));
        dump_slots(raw+2*R*C,sub);
        load(sub,st_subtile<st<T,R,C>,16,16>{sm,3,1});
        dump_slots(raw+2*R*C+256,sub);
    }
    return;
}

template<class T, class U, class L, int R, int C>
void check_shared() {
    constexpr int n=R*C;
    auto input=patterns<U>(n);
    vector<uint16_t> expected(n);
    for (int i=0; i<n; ++i) {
        if constexpr (std::is_same_v<U,float>) {
            input[i]=float(i-n/2)*0.127f;
            expected[i]=std::bit_cast<uint16_t>(rounded<T>(input[i]));
        } else expected[i]=std::bit_cast<uint16_t>(input[i]);
    }
    buffer<U> src(input);
    buffer<uint16_t> out(2*n+512);
    shared_io<T,U,L,R,C><<<1,64>>>(src.matrix(R,C),out.ptr);
    finish();
    auto got=out.read();
    for (int i=0; i<n; ++i) {
        int physical=C==32 ? i^((i/C/2%8)*4) : i;
        if (got[physical]!=expected[i] || got[n+i]!=expected[logical_index(i,C,true)])
            throw std::runtime_error("shared store / column load "+std::to_string(i));
    }
    if constexpr (C==32) {
        for (int i=0; i<256; ++i) {
            int j=logical_index(i,16,true), k=j/16*C+j%16;
            if (got[2*n+i]!=expected[k+16*C+16] || got[2*n+256+i]!=expected[k+3*C+1])
                throw std::runtime_error("shared offset column load "+std::to_string(i));
        }
    }
    return;
}

template<class T, int R, int C>
void shared_cases() {
    check_shared<T,T,row_l,R,C>();
    check_shared<T,T,col_l,R,C>();
    check_shared<T,float,row_l,R,C>();
    check_shared<T,float,col_l,R,C>();
    return;
}

template<class T, bool At, bool Bt, int M, int N, int K>
__global__ void product(view<T> a, view<T> b, view<float> initial, view<float> out, bool inplace) {
    using A = std::conditional_t<At,rt<T,K,M,col_l>,rt<T,M,K,row_l>>;
    using B = std::conditional_t<Bt,rt<T,N,K,row_l>,rt<T,K,N,col_l>>;
    A x;
    B y;
    rt_fl<M,N,col_l> c,d;
    load(x,a,{0,0});
    load(y,b,{0,0});
    load(c,initial,{0,0});
    auto run = [&](auto& result) {
        if constexpr (At && Bt) mma_AtBt(result,x,y,c);
        else if constexpr (At) mma_AtB(result,x,y,c);
        else if constexpr (Bt) mma_ABt(result,x,y,c);
        else mma_AB(result,x,y,c);
        store(out,result,{0,0});
        return;
    };
    if (inplace) run(c);
    else run(d);
    return;
}

template<class T>
vector<T> transposed(const vector<T>& src, int r, int c) {
    vector<T> dst(r*c);
    for (int i=0; i<r*c; ++i) dst[i%c*r+i/c]=src[i];
    return dst;
}

template<class T, bool At, bool Bt, int M=32, int N=48, int K=32>
void check_product() {
    vector<T> a(M*K), b(N*K);
    fill(a,b,K,2);
    vector<float> init(M*N);
    for (int i=0; i<M*N; ++i) init[i]=float(i%37-18)*0.0625f+0.03125f;
    auto ref=reference(a,b,M,N,K,init);
    buffer<T> x(At?transposed(a,M,K):a),y(Bt?b:transposed(b,N,K));
    buffer<float> c(init);
    for (bool inplace : {false,true}) {
        buffer<float> out(vector<float>(M*N,NAN));
        product<T,At,Bt,M,N,K><<<1,64>>>(x.matrix(At?K:M,At?M:K),y.matrix(Bt?N:K,Bt?K:N),
                                          c.matrix(M,N),out.matrix(M,N),inplace);
        finish();
        std::cout<<"product "<<(At?"At":"A")<<(Bt?"Bt":"B")<<" inplace="<<inplace;
        compare(out.read(),ref,N,false);
    }
    return;
}

// GQA fragment dataflow without softmax: S=K Q^T, O^T=V^T round(S).
template<class T>
__global__ void attention_tiles(view<T> q, view<T> k, view<T> v, view<float> out) {
    __shared__ st<T,32,64> sm;
    for (int i=laneid(); i<32*64; i+=64) sm.data[i]=v[{i/64,i%64}];
    __syncthreads();
    rt<T,32,64> q0,k0;
    rt<T,64,32,col_l> qt,kt;
    load(q0,q,{0,0});
    load(k0,k,{0,0});
    transpose(qt,q0);
    transpose(kt,k0);
    rt_fl<32,32,col_l> scores;
    zero(scores);
    mma_AtB(scores,kt,qt,scores);
    rt<T,32,32,col_l> p;
    copy(p,scores);
    rt<T,32,64,col_l> values;
    load(values,sm);
    rt_fl<64,32,col_l> sum;
    zero(sum);
#pragma unroll
    for (int i=0; i<2; ++i)
        mma_AtB(sum,subtile_inplace<16>(values,i),subtile_inplace<16>(p,i),sum);
    rt_fl<32,64,row_l> result;
    transpose(result,sum);
    store(out,result,{0,0});
    return;
}

template<class T>
void check_attention_tiles() {
    vector<T> q(2048), k(2048), v(2048);
    std::mt19937 gen(7);
    for (auto* a : {&q,&k,&v})
        for (auto& value : *a) value=rounded<T>((int(gen()%49)-24)/16.f);
    auto scores=reference(q,k,32,32,64);
    vector<T> p(1024);
    for (int i=0; i<1024; ++i) p[i]=rounded<T>(scores[i]);
    auto ref=reference(p,transposed(v,32,64),32,64,32);
    buffer<T> x(q), y(k), z(v);
    buffer<float> out(vector<float>(2048,NAN));
    attention_tiles<T><<<1,64>>>(x.matrix(32,64),y.matrix(32,64),z.matrix(32,64),out.matrix(32,64));
    finish();
    std::cout<<"GQA tiles Q,K,V=32x64";
    compare(out.read(),ref,64,false);
    return;
}

template<class T>
void test_products() {
    std::cout<<(std::is_same_v<T,half>?"FP16":"BF16")<<" shared and matrix products\n";
    shared_cases<T,16,16>();
    shared_cases<T,32,32>();
    shared_cases<T,64,32>();
    check_product<T,false,false>();
    check_product<T,false,true>();
    check_product<T,true,false>();
    check_product<T,true,true>();
    check_attention_tiles<T>();
    return;
}

void test_tile_ops() {
    test_registers<bf16,row_l>();
    test_registers<bf16,col_l>();
    test_registers<half,row_l>();
    test_registers<half,col_l>();
    test_registers<float,row_l>();
    test_registers<float,col_l>();
    std::cout<<"PASS layouts=24 copies=18\n";
    test_products<bf16>();
    test_products<half>();
    std::cout<<"PASS shared_io=24 products=16 GQA=2\n";
    return;
}

namespace wave_ops {
using namespace kittens;
template<class T> void same(T got, T expected, const char* where) {
    if (std::bit_cast<word<T>>(got)!=std::bit_cast<word<T>>(expected)) {
        std::cerr<<where<<" got="<<expand(got)<<" ref="<<expand(expected)<<"\n";
        throw std::runtime_error(where);
    }
    return;
}

template<class V>
__device__ inline void arithmetic(V* dst, V x, V y, V z) {
    namespace op = base_ops;
    dst[0] = op::zero::op<V>();
    dst[1] = op::one::op<V>();
    dst[2] = op::pos_infty::op<V>();
    dst[3] = op::neg_infty::op<V>();
    dst[4] = op::copy::op(x);
    dst[5] = op::copy2::op(x,y);
    dst[6] = op::sum::op(x,y);
    dst[7] = op::sub::op(x,y);
    dst[8] = op::mul::op(x,y);
    dst[9] = op::div::op(x,y);
    dst[10] = op::max::op(x,y);
    dst[11] = op::min::op(x,y);
    dst[12] = op::abs::op(x);
    dst[13] = op::relu::op(x);
    dst[14] = op::exp::op(x);
    dst[15] = op::exp2::op(x);
    dst[16] = op::log::op(x);
    dst[17] = op::log2::op(x);
    dst[18] = op::fma_AxBtC::op(x,y,z);
    dst[19] = op::fma_AxCtB::op(x,y,z);
    dst[20] = op::max::op(x,dst[3]);
    dst[21] = op::max::op(dst[3],x);
    dst[22] = op::min::op(x,dst[2]);
    dst[23] = op::min::op(dst[2],x);
    return;
}

template<class T>
__global__ void arithmetic_kernel(const T* input, T* output) {
    using P = typename base_types::packing<T>::packed_type;
    int l = laneid();
    const T* x = input+2*l;
    T* y = output+96*l;
    arithmetic(y,x[0],x[128],x[256]);
    arithmetic(y+24,x[1],x[129],x[257]);
    P p[24];
    arithmetic(p,P{x[0],x[1]},P{x[128],x[129]},P{x[256],x[257]});
#pragma unroll
    for (int i=0; i<24; ++i) {
        y[48+i]=p[i].x;
        y[72+i]=p[i].y;
    }
    return;
}

template<class T> void test_arithmetic() {
    vector<T> input(384);
    const float edge[] = {0.f,-0.f,INFINITY,-INFINITY,NAN,-128,-1000,-149,-150,
        0x1p-24f,0x1p-133f,0x1p-149f,1.f,1.0078125f,1.f,1.0009765625f,65504,-1,2};
    for (int i=0; i<128; ++i) {
        input[i]=rounded<T>(i<int(std::size(edge)) ? edge[i] : (i-75)*0.125f);
        input[128+i]=rounded<T>(i<2 ? (i==0 ? -0.f : 0.f) : i==4 ? 3.f :
                              i==12 || i==13 ? 0x1p-8f : i==14 || i==15 ? 0x1p-11f :
                              i==17 ? NAN : (i%9-4)*0.25f);
        input[256+i]=rounded<T>((i%13-6)*0.5f);
    }
    buffer<T> src(input), dst(128*48);
    arithmetic_kernel<<<1,64>>>(src.ptr,dst.ptr);
    finish();
    auto out=dst.read();
    for (int i=0; i<128; ++i) {
        float a=expand(input[i]), b=expand(input[128+i]), c=expand(input[256+i]);
        bool nan=std::isnan(a)||std::isnan(b);
        float hi=nan ? NAN : (a==b ? (std::signbit(a)?b:a) : std::max(a,b));
        float lo=nan ? NAN : (a==b ? (std::signbit(a)?a:b) : std::min(a,b));
        float ref[]={0,1,INFINITY,-INFINITY,a,b,a+b,a-b,a*b,a/b,hi,lo,std::abs(a),
                     std::isnan(a)?a:std::max(0.f,a),std::exp(a),std::exp2(a),
                     std::log(a),std::log2(a),std::fma(a,b,c),std::fma(a,c,b),a,a,a,a};
        for (int k=0; k<24; ++k) {
            int offset=96*(i/2)+24*(i%2)+k;
            T scalar=out[offset], pair=out[offset+48], expected=rounded<T>(ref[k]);
            if (std::isnan(ref[k])) {
                if (!std::isnan(expand(scalar)) || !std::isnan(expand(pair)))
                    throw std::runtime_error("NaN propagation");
                continue;
            }
            same(pair,scalar,"packed arithmetic");
            if (k>=14 && k<=17 && std::isfinite(ref[k]) && ref[k]!=0 &&
                std::abs(ref[k])>=0x1p-126f && expand(expected)!=0.f) {
                auto u=std::bit_cast<word<T>>(scalar), v=std::bit_cast<word<T>>(expected);
                if (std::max(u,v)-std::min(u,v)<=2) continue;
            }
            same(scalar,expected,"scalar arithmetic");
        }
    }
    return;
}

// Three independently converted memory paths plus every destination layout.
template<class D, class L, class V>
__device__ void converted(view<D> out, int row, const V& x, D* slots) {
    rv<D,80,L> y;
    copy(y,x);
    store(out,y,{row,1});
    using Dest = decltype(y);
#pragma unroll
    for (int i=0; i<Dest::outer_dim; ++i)
#pragma unroll
        for (int s=0; s<Dest::slots; ++s)
            slots[64*(i*Dest::slots+s)+laneid()] = y.slot(i,s);
    return;
}

template<class S, class D, class L>
__global__ void vector_io(view<S> input, view<D> out, D* slots) {
    __shared__ sv<S,80> sm;
    __shared__ sv<D,80> converted_sm;
    rv<S,80,L> x;
    rv<D,80,L> y;
    load(x,input,{1,1});
    store(out,x,{0,1});
    store(sm,x);
    store(converted_sm,x);
    __syncthreads();
    load(y,sm);
    store(out,y,{1,1});
    load(y,converted_sm);
    store(out,y,{2,1});
    load(y,input,{1,1});
    store(out,y,{3,1});
    converted<D,naive_l>(out,4,x,slots+1280);
    converted<D,ortho_l>(out,5,x,slots+2560);
    converted<D,align_l>(out,6,x,slots+3840);
    using V = decltype(y);
#pragma unroll
    for (int i=0; i<V::outer_dim; ++i)
#pragma unroll
        for (int s=0; s<V::slots; ++s)
            slots[64*(i*V::slots+s)+laneid()]=y.slot(i,s);
    return;
}

template<class V> int physical(int i,int lane,int s) {
    if constexpr (V::is_naive) return 64*i+lane;
    if constexpr (V::is_ortho) return 16*i+lane%16;
    return 16*i+4*(lane/16)+s;
}

template<class S, class D, class L> void check_io() {
    using V = rv<D,80,L>;
    constexpr int stride=177;
    vector<S> src(2*stride,rounded<S>(-13));
    for (int j=0;j<80;++j) src[stride+80+j]=rounded<S>((j-31)*0.137f);
    buffer<S> a(src);
    buffer<D> b(vector<D>(7*stride,rounded<D>(-123))), slots(4*1280);
    vector_io<S,D,L><<<1,64>>>(a.matrix(2,stride),b.matrix(7,stride),slots.ptr);
    finish();
    auto y=b.read(), raw=slots.read();
    auto ref=[&](int j) { return rounded<D>(expand(src[stride+80+j])); };
    for (int i=0;i<7*stride;++i) {
        int j=i%stride-80;
        same(y[i],j>=0 && j<80 ? ref(j) : rounded<D>(-123),"vector storage/guard");
    }
    auto check=[&]<class W>(int start) {
        for (int i=0;i<W::outer_dim;++i)
            for (int s=0;s<W::slots;++s)
                for (int l=0;l<64;++l) {
                    int j=physical<W>(i,l,s);
                    same(raw[start+64*(i*W::slots+s)+l],j<80 ? ref(j) : rounded<D>(0),"vector slot");
                }
        return;
    };
    check.template operator()<V>(0);
    check.template operator()<rv<D,80,naive_l>>(1280);
    check.template operator()<rv<D,80,ortho_l>>(2560);
    check.template operator()<rv<D,80,align_l>>(3840);
    return;
}

template<class S, class D> void check_layouts() {
    check_io<S,D,naive_l>();
    check_io<S,D,ortho_l>();
    check_io<S,D,align_l>();
    return;
}

template<class V>
__global__ void vector_reduce_kernel(view<typename V::T> input, typename V::T* y) {
    using T = typename V::T;
    V x;
    load(x,input);
    // Poison inactive slots to detect reductions that include padding.
    if constexpr (V::is_naive && V::length%64!=0)
        if (laneid()>=V::length%64) x[V::outer_dim-1][0]=base_types::constants<T>::pos_infty();
    T a = base_types::convertor<T,float>::convert(2.f);
    y+=8*laneid();
    kittens::max(y[0],x); kittens::max(y[1],x,a);
    kittens::min(y[2],x); kittens::min(y[3],x,a);
    sum(y[4],x); sum(y[5],x,a);
    prod(y[6],x); prod(y[7],x,a);
    return;
}

template<class V> void check_reduction() {
    using T=typename V::T;
    int n=V::length;
    for (int mode=0;mode<3;++mode) {
        vector<T> x(n,rounded<T>(mode==1 ? -0.f : 1.f));
        if (mode==0) {
            x[0]=rounded<T>(-1);
            x[n-1]=rounded<T>(0.5f);
            x[n/2]=rounded<T>(4);
        }
        if (mode==2) x[n-1]=rounded<T>(NAN);
        buffer<T> a(x), b(64*8);
        vector_reduce_kernel<V><<<1,64>>>(a.matrix(1,n),b.ptr);
        finish();
        auto result=b.read();
        float total=n+0.5f;
        float ref[]={4,4,-1,-1,total,total+2,-2,-4};
        float zeros[]={-0.f,2,-0.f,-0.f,-0.f,2,0.f,0.f};
        for (int i=0;i<64*8;++i) {
            same(result[i],result[i%8],"wave broadcast");
            if (mode==2) {
                if (!std::isnan(expand(result[i]))) throw std::runtime_error("wave NaN");
            } else same(result[i],rounded<T>((mode ? zeros : ref)[i%8]),"vector reduce");
        }
    }
    return;
}

template<class T, int N> void check_lengths() {
    check_reduction<rv<T,N,naive_l>>();
    check_reduction<rv<T,N,align_l>>();
    check_reduction<rv<T,N,ortho_l>>();
    return;
}

template<int Axis>
__global__ void axis_io(view<float> a, view<float> b) {
    rt_fl<16,16,col_l> x;
    load<Axis>(x,a,{1,1,1,1});
    store<Axis>(b,x,{1,1,1,1});
    return;
}
template<int Axis> void check_axis() {
    const int b=Axis==0?32:2,d=Axis==1?32:2,r=Axis==2?32:2,n=b*d*r*32;
    vector<float> data(n);
    for (int i=0;i<n;++i) data[i]=float(i);
    buffer<float> in(data),out(vector<float>(n,-1));
    axis_io<Axis><<<1,64>>>({in.ptr,b,d,r,32},{out.ptr,b,d,r,32});
    finish();
    auto y=out.read();
    for (int i=0;i<n;++i) {
        bool valid=i%32>=16 && (i/32)%r>=r/2 && (i/32/r)%d>=d/2 && i/32/r/d>=b/2;
        same(y[i],valid ? float(i) : -1.f,"tile axes");
    }
    return;
}

template<class S> void test_vectors() {
    test_arithmetic<S>();
    check_layouts<S,bf16>();
    check_layouts<S,half>();
    check_layouts<S,float>();
    check_lengths<S,16>();
    check_lengths<S,32>();
    check_lengths<S,48>();
    check_lengths<S,64>();
    check_lengths<S,80>();
    check_lengths<S,96>();
    check_lengths<S,128>();
    return;
}

template<class V> __device__ void save_vector(typename V::T* out, const V& v, int op) {
#pragma unroll
    for (int i=0; i<V::outer_dim; ++i)
#pragma unroll
        for (int s=0; s<V::slots; ++s)
            out[768*op+64*(i*V::slots+s)+laneid()] = v.slot(i,s);
    return;
}

template<class X>
__global__ void axes(view<typename X::T> input, typename X::T* y) {
    X x;
    load(x,input,{0,0});
    typename X::col_vec r, ra;
    typename X::row_vec c, ca;
    one(ra); add(ra,ra,ra);
    one(ca); add(ca,ca,ca);
    row_max(r,x); save_vector(y,r,0);
    row_max(r,x,ra); save_vector(y,r,1);
    row_min(r,x); save_vector(y,r,2);
    row_min(r,x,ra); save_vector(y,r,3);
    row_sum(r,x); save_vector(y,r,4);
    row_sum(r,x,ra); save_vector(y,r,5);
    row_prod(r,x); save_vector(y,r,6);
    row_prod(r,x,ra); save_vector(y,r,7);
    col_max(c,x); save_vector(y,c,8);
    col_max(c,x,ca); save_vector(y,c,9);
    col_min(c,x); save_vector(y,c,10);
    col_min(c,x,ca); save_vector(y,c,11);
    col_sum(c,x); save_vector(y,c,12);
    col_sum(c,x,ca); save_vector(y,c,13);
    col_prod(c,x); save_vector(y,c,14);
    col_prod(c,x,ca); save_vector(y,c,15);
    auto part = subtile_inplace<16>(x,1);
    typename decltype(part)::col_vec sub;
    row_sum(sub,part);
    save_vector(y,sub,16);
    col_sum(c,part);
    save_vector(y,c,17);
    return;
}

template<class X>
__global__ void affine(view<typename X::T> input, view<typename X::T> rows,
                       view<typename X::T> cols, view<typename X::T> out) {
    X x, y;
    typename X::col_vec r;
    typename X::row_vec c;
    load(x,input,{0,0});
    load(r,rows); load(c,cols);
    broadcast_row(y,r); store(out,y,{0,0});
    broadcast_col(y,c); store(out,y,{1,0});
    add_row(y,x,r); store(out,y,{2,0});
    sub_row(y,x,r); store(out,y,{3,0});
    mul_row(y,x,r); store(out,y,{4,0});
    div_row(y,x,r); store(out,y,{5,0});
    add_col(y,x,c); store(out,y,{6,0});
    sub_col(y,x,c); store(out,y,{7,0});
    mul_col(y,x,c); store(out,y,{8,0});
    div_col(y,x,c); store(out,y,{9,0});
    row_map<base_ops::fma_AxCtB>(y,x,x,r); store(out,y,{10,0});
    col_map<base_ops::fma_AxBtC>(y,x,x,c); store(out,y,{11,0});
    ones(y);
    auto lower = subtile_inplace<16>(x,1);
    add_col(subtile_inplace<16>(y,1),lower,c);
    store(out,y,{12,0});
    return;
}

template<class V> void check_slots(const vector<typename V::T>& raw, int op, const vector<float>& data,
                                    int first=0, int end=32) {
    bool row=op<8 || op==16;
    for (int i=0;i<V::outer_dim;++i)
        for (int s=0;s<V::slots;++s)
            for (int l=0;l<64;++l) {
                int index=physical<V>(i,l,s);
                float hi=-INFINITY,lo=INFINITY,total=0,product=1;
                for (int k=0;k<(row?48:end-first);++k) {
                    float a=data[row ? (first+index)*48+k : (first+k)*48+index];
                    hi=std::max(hi,a); lo=std::min(lo,a);
                    total+=a; product*=a;
                }
                float values[]={hi,std::max(hi,2.f),lo,std::min(lo,2.f),total,total+2,product,product*2};
                float ref=op>=16 ? total : values[op%8];
                same(raw[768*op+64*(i*V::slots+s)+l],rounded<typename V::T>(ref),"axis slot");
            }
    return;
}

template<class T, class L> void check_tile() {
    using X=rt<T,32,48,L>;
    constexpr int n=32*48;
    vector<T> input(n),r(32),c(48);
    vector<float> data(n);
    for (int i=0;i<32;++i) r[i]=rounded<T>(1+i%5);
    for (int j=0;j<48;++j) c[j]=rounded<T>(2+j%7);
    for (int i=0;i<n;++i) {
        int m=i/48,j=i%48;
        data[i]=(i%11==0 ? -1.f : 1.f)*(j==(m*7)%48 ? 4.f : m==(j*5)%32 ? 0.5f : 1.f);
        input[i]=rounded<T>(data[i]);
    }
    buffer<T> a(input), rows(r), cols(c), result(18*768), y(13*n);
    axes<X><<<1,64>>>(a.matrix(32,48),result.ptr);
    finish();
    auto raw=result.read();
    for (int i=0;i<8;++i) {
        check_slots<typename X::col_vec>(raw,i,data);
        check_slots<typename X::row_vec>(raw,i+8,data);
    }
    check_slots<rv<T,16,typename X::col_vec_layout>>(raw,16,data,16);
    check_slots<typename X::row_vec>(raw,17,data,16);
    affine<X><<<1,64>>>(a.matrix(32,48),rows.matrix(1,32),cols.matrix(1,48),y.matrix(13*32,48));
    finish();
    auto out=y.read();
    for (int i=0;i<n;++i) {
        float x=data[i], u=expand(r[i/48]), v=expand(c[i%48]);
        float ref[]={u,v,x+u,x-u,x*u,x/u,x+v,x-v,x*v,x/v,x*u+x,x*x+v,i<n/2?1.f:x+v};
        for (int j=0;j<13;++j) same(out[j*n+i],rounded<T>(ref[j]),"axis map");
    }
    return;
}

// Keep unrelated maps in separate kernels so their results do not all stay live.
template<class X, int Group>
__global__ void maps_kernel(view<typename X::T> input, view<typename X::T> out) {
    X x,y,z;
    if constexpr (ducks::rv::all<X>) load(x,input);
    else load(x,input,{0,0});
    using C=base_types::constants<typename X::T>;
    auto scalar=C::one();
    auto emit=[&](int k) {
        store(out,y,{k,0});
        return;
    };
    if constexpr (Group==0) {
        zero(y); emit(0);
        ones(y); emit(1);
        pos_infty(y); emit(2);
        neg_infty(y); emit(3);
    } else if constexpr (Group==1) {
        kittens::abs(y,x); emit(4);
        relu(y,x); emit(5);
    } else if constexpr (Group==2) {
        one(z);
        kittens::max(y,x,z); emit(6);
    } else if constexpr (Group==3) {
        kittens::min(y,x,scalar); emit(7);
    } else if constexpr (Group==4) {
        one(z);
        auto pair=base_types::packing<typename X::T>::pack(scalar,C::zero());
        add(y,x,pair); emit(8);
        sub(y,x,z); emit(9);
        mul(y,x,x); emit(10);
        kittens::div(y,x,scalar); emit(11);
    } else {
        zero(z);
        kittens::exp(y,z); emit(12);
        kittens::log(y,y); emit(13);
        kittens::exp2(y,y); emit(14);
        kittens::log2(y,y); emit(15);
    }
    return;
}
template<class X> void check_maps(int rows,int cols) {
    using T=typename X::T;
    int n=rows*cols;
    vector<T> data(n);
    for (int i=0;i<n;++i) data[i]=rounded<T>((i%17-8)*0.25f);
    buffer<T> in(data), out(vector<T>(16*n,rounded<T>(-123)));
    maps_kernel<X,0><<<1,64>>>(in.matrix(rows,cols),out.matrix(16*rows,cols));
    maps_kernel<X,1><<<1,64>>>(in.matrix(rows,cols),out.matrix(16*rows,cols));
    maps_kernel<X,2><<<1,64>>>(in.matrix(rows,cols),out.matrix(16*rows,cols));
    maps_kernel<X,3><<<1,64>>>(in.matrix(rows,cols),out.matrix(16*rows,cols));
    maps_kernel<X,4><<<1,64>>>(in.matrix(rows,cols),out.matrix(16*rows,cols));
    maps_kernel<X,5><<<1,64>>>(in.matrix(rows,cols),out.matrix(16*rows,cols));
    finish();
    auto result=out.read();
    for (int i=0;i<n;++i) {
        float a=expand(data[i]);
        int p=i%2;
        if constexpr (std::is_same_v<typename X::layout,col_l>) p=(i/cols)%2;
        float ref[]={0,1,INFINITY,-INFINITY,std::abs(a),std::max(0.f,a),
                     std::max(a,1.f),std::min(a,1.f),a+(1-p),a-1,a*a,a,1,0,1,0};
        for (int k=0;k<16;++k) same(result[k*n+i],rounded<T>(ref[k]),"maps");
    }
    return;
}
template<class T> void test_maps() {
    check_maps<rv<T,80,naive_l>>(1,80);
    check_maps<rv<T,80,ortho_l>>(1,80);
    check_maps<rv<T,80,align_l>>(1,80);
    check_maps<rt<T,32,48,row_l>>(32,48);
    check_maps<rt<T,32,48,col_l>>(32,48);
    check_tile<T,row_l>();
    check_tile<T,col_l>();
    return;
}

template<class T>
__global__ void rope(view<T> in, view<float> table, view<T> out) {
    using X=rt_fl<32,64>;
    rt<T,32,64> part;
    X a,b,t,u;
    X::row_vec cs,sn;
    load(cs,table,{0,0}); load(sn,table,{1,0});
    load(part,in,{0,0}); copy(a,part);
    load(part,in,{0,1}); copy(b,part);
    mul_col(t,a,cs); mul_col(u,b,sn);
    sub(t,t,u); store(out,t,{0,0});
    mul_col(t,b,cs);
    col_map<base_ops::fma_AxCtB>(u,a,t,sn);
    store(out,u,{0,1});
    return;
}

template<class T>
__global__ void softmax(view<T> input, view<T> out) {
    rt<T,32,128> raw;
    rt_fl<32,128> x;
    decltype(x)::col_vec stats;
    load(raw,input,{0,0});
    copy(x,raw);
    row_max(stats,x);
    sub_row(x,x,stats);
    kittens::exp(x,x);
    row_sum(stats,x);
    div_row(x,x,stats);
    store(out,x,{0,0});
    return;
}

template<class T, int N, bool Center>
__global__ void normalize(view<T> x, view<T> residual, view<float> weight, view<T> out) {
    rv_fl<N> a,b;
    load(a,x);
    load(b,residual);
    add(a,a,b);
    if constexpr (Center) {
        float total;
        sum(total,a);
        sub(a,a,total/N);
    }
    mul(b,a,a);
    float squares;
    sum(squares,b);
    mul(a,a,rsqrtf(squares/N+1e-5f));
    load(b,weight,{0,0});
    mul(a,a,b);
    if constexpr (Center) {
        load(b,weight,{1,0});
        add(a,a,b);
    }
    store(out,a);
    return;
}

template<class T> void validate_chain(const char* name, const vector<T>& result,
                                      const vector<double>& ref) {
    // Compare rounded outputs against an independent double precision reference.
    double max_abs=0;
    constexpr double tol=std::is_same_v<T,bf16> ? 0.008 :
                         std::is_same_v<T,half> ? 0.001 : 2e-6;
    for (size_t i=0;i<ref.size();++i) {
        double expected=expand(rounded<T>(float(ref[i])));
        double diff=std::abs(expected-expand(result[i]));
        max_abs=std::max(max_abs,diff);
        if (!(diff<=2e-6+tol*std::abs(expected))) {
            std::cerr<<name<<" i="<<i<<" got="<<expand(result[i])<<" ref="<<expected<<"\n";
            throw std::runtime_error("wave chain");
        }
    }
    std::cout<<"PASS "<<name<<" n="<<ref.size()<<" max_abs="<<max_abs<<"\n";
    return;
}

template<class T, int N> void check_norm() {
    vector<T> x(N),r(N);
    vector<float> w(2*N);
    vector<double> z(N),ref(N);
    double mean=0;
    for (int i=0;i<N;++i) {
        x[i]=rounded<T>(float((i*19)%71-14)/8);
        r[i]=rounded<T>(float((i*13)%23-11)/16);
        z[i]=double(expand(x[i]))+expand(r[i]);
        mean+=z[i]/N;
        w[i]=float(9+i%13)/16;
        w[N+i]=float(i%7-3)/8;
    }
    buffer<T> a(x), b(r), y(N);
    buffer<float> weight(w);
    for (bool center : {false,true}) {
        if (center) normalize<T,N,true><<<1,64>>>(a.matrix(1,N),b.matrix(1,N),weight.matrix(2,N),y.matrix(1,N));
        else normalize<T,N,false><<<1,64>>>(a.matrix(1,N),b.matrix(1,N),weight.matrix(2,N),y.matrix(1,N));
        finish();
        double variance=0;
        for (int i=0;i<N;++i) {
            ref[i]=z[i]-(center ? mean : 0);
            variance+=ref[i]*ref[i]/N;
        }
        for (int i=0;i<N;++i)
            ref[i]=ref[i]/std::sqrt(variance+1e-5)*w[i]+(center ? w[N+i] : 0);
        validate_chain(center?"LayerNorm":"RMSNorm",y.read(),ref);
    }
    return;
}

template<class T> void check_chains() {
    constexpr int n=32*128;
    std::cout<<(std::is_same_v<T,bf16>?"BF16":std::is_same_v<T,half>?"FP16":"FP32")<<" chains\n";
    vector<T> input(n);
    vector<double> ref(n);
    buffer<T> y(n);
    if constexpr (!std::is_same_v<T,float>) {
        vector<float> table(128);
        for (int i=0;i<64;++i) {
            table[i]=std::cos(i*0.13);
            table[64+i]=std::sin(i*0.13);
        }
        for (int i=0;i<n;++i) input[i]=rounded<T>(float((i*17)%67-33)/8);
        buffer<T> x(input);
        buffer<float> cs(table);
        rope<<<1,64>>>(x.matrix(32,128),cs.matrix(2,64),y.matrix(32,128));
        finish();
        for (int i=0;i<n;++i) {
            int j=i%64;
            ref[i]=double(expand(input[i]))*table[j]+
                   (i%128<64 ? -1 : 1)*double(expand(input[i^64]))*table[64+j];
        }
        validate_chain("RoPE",y.read(),ref);
        check_norm<T,128>();
        check_norm<T,2048>();
    }
    for (int i=0;i<32;++i) {
        double high=-INFINITY, total=0;
        for (int j=0;j<128;++j) {
            float v=(i%3-1)*10000.f+((17*j+3*i)%103-51)*0.5f;
            input[128*i+j]=rounded<T>(j==i ? -INFINITY : j==127 ? v-1000 : v);
            high=std::max(high,double(expand(input[128*i+j])));
        }
        for (int j=0;j<128;++j) total+=(ref[128*i+j]=std::exp(expand(input[128*i+j])-high));
        for (int j=0;j<128;++j) ref[128*i+j]/=total;
    }
    buffer<T> x(input);
    softmax<<<1,64>>>(x.matrix(32,128),y.matrix(32,128));
    finish();
    validate_chain("Softmax",y.read(),ref);
    return;
}

template<class T, class L>
__global__ void masks(view<T> input, view<T> output, const int* cuts) {
    int b=blockIdx.x, op=b%8, cut=cuts[b/16];
    rt<T,32,32,L> x;
    load(x,input,{0,0});
    auto apply = [&](auto&& dst, const auto& src, auto... value) {
        switch (op) {
        case 0: make_causal(dst,src,value...); break;
        case 1: make_causal_t(dst,src,value...); break;
        case 2: tril(dst,src,cut,value...); break;
        case 3: triu(dst,src,cut,value...); break;
        case 4: right_fill(dst,src,cut,value...); break;
        case 5: left_fill(dst,src,cut,value...); break;
        case 6: upper_fill(dst,src,cut,value...); break;
        case 7: lower_fill(dst,src,cut,value...); break;
        }
    };
    if (b&8) {
        apply(subtile_inplace<16>(x,1),subtile_inplace<16>(x,1),-INFINITY);
    } else {
        rt<T,16,32,L> src,dst;
        load(src,input,{1,0});
        apply(dst,src);
        copy(subtile_inplace<16>(x,1),dst);
    }
    store(output,x,{b,0});
    return;
}

template<class T, class L> void check_masks() {
    vector<int> cuts={-2147483647-1,2147483647};
    for (int i=-33;i<=33;++i) cuts.push_back(i);
    vector<T> src(1024);
    for (int i=0;i<1024;++i) src[i]=rounded<T>(float(i%127+1));
    const int blocks=16*int(cuts.size());
    buffer<T> x(src), y(1024*blocks);
    buffer<int> bounds(cuts);
    masks<T,L><<<blocks,64>>>(x.matrix(32,32),y.matrix(32*blocks,32),bounds.ptr);
    finish();
    auto out=y.read();
    for (int b=0;b<blocks;++b)
        for (int i=0;i<1024;++i) {
            int r=i/32-16, c=i%32, n=cuts[b/16];
            bool masked[]={r<c,r>c,r-c<n,r-c>n,c>=n,c<n,r<n,r>=n};
            T expected=r>=0 && masked[b%8] ? rounded<T>(b&8 ? -INFINITY : 0.f) : src[i];
            same(out[b*1024+i],expected,"mask/view");
        }
    return;
}

// Four query heads share two KV heads. The last KV tile is padded with NaNs.
template<class T>
__global__ void online(view<T> q, view<T> k, view<T> v, view<float> out, float* lse,
                       bool causal, int offset) {
    int h=blockIdx.x;
    rt<T,16,16> x;
    rt_fl<16,16,col_l> o;
    rv_fl<16,align_l> high,total;
    load(x,q,{h,0});
    zero(o);
    neg_infty(high);
    zero(total);
#pragma unroll 1
    for (int t=0;t<3;++t) {
        rt<T,16,16> key,prob;
        rt<T,16,16,col_l> value,narrow;
        rt_fl<16,16,col_l> scores;
        load(key,k,{h/2*3+t,0});
        load(value,v,{h/2*3+t,0});
        lower_fill(key,key,37-16*t);
        lower_fill(value,value,37-16*t);
        zero(scores);
        mma_ABt(scores,x,key,scores);
        mul(scores,scores,0.25f);
        right_fill(scores,scores,37-16*t,-INFINITY);
        if (causal) tril(scores,scores,16*t-offset,-INFINITY);

        rv_fl<16,align_l> next,alpha,safe;
        row_max(next,scores,high);
#pragma unroll
        for (int s=0;s<4;++s) {
            float a=high.slot(0,s), b=next.slot(0,s);
            alpha.slot(0,s)=a==b ? 1.f : expf(a-b);
            safe.slot(0,s)=b==-INFINITY ? 0.f : b;
        }
        high=next;
        mul(total,total,alpha);
        mul_row(o,o,alpha);
        sub_row(scores,scores,safe);
        kittens::exp(scores,scores);
        row_sum(total,scores,total);
        copy(narrow,scores);
        swap_layout(prob,narrow);
        mma_AB(o,prob,value,o);
    }
#pragma unroll
    for (int s=0;s<4;++s) {
        float& z=total.slot(0,s);
        if (laneid()%16==0)
            lse[h*16+laneid()/16*4+s]=z==0 ? -INFINITY : high.slot(0,s)+logf(z);
        if (z==0) z=1;
    }
    div_row(o,o,total);
    store(out,o,{h,0});
    return;
}

template<class T> void check_online() {
    vector<T> q(64*16),k(96*16),v(96*16);
    for (int i=0;i<64*16;++i) q[i]=rounded<T>(float(i*13%31-15)/8);
    for (int i=0;i<96*16;++i) {
        k[i]=rounded<T>(i/16%48<37 ? float(i*11%37-18)/8 : NAN);
        v[i]=rounded<T>(i/16%48<37 ? float(i*5%23-11)/16 : NAN);
    }
    buffer<T> a(q),b(k),c(v);
    buffer<float> y(64*16),stats(64);
    for (int offset : {-3,0,21,37}) {
        bool causal=offset!=37;
        online<<<4,64>>>(a.matrix(64,16),b.matrix(96,16),c.matrix(96,16),
                         y.matrix(64,16),stats.ptr,causal,offset);
        finish();
        auto out=y.read(),lse=stats.read();
        for (int i=0;i<64;++i) {
            int n=causal ? std::clamp(i%16+offset+1,0,37) : 37, base=i/32*48;
            double scores[37]={}, m=-INFINITY, z=0;
            for (int j=0;j<n;++j) {
                for (int d=0;d<16;++d)
                    scores[j]+=expand(q[i*16+d])*expand(k[(base+j)*16+d])*0.25;
                m=std::max(m,scores[j]);
            }
            for (int j=0;j<n;++j) z+=(scores[j]=std::exp(scores[j]-m));
            if (!(n ? std::abs(lse[i]-m-std::log(z))<2e-6 : lse[i]==-INFINITY))
                throw std::runtime_error("online LSE");
            for (int d=0;d<16;++d) {
                double ref=0;
                for (int j=0;j<n;++j) ref+=scores[j]*expand(v[(base+j)*16+d])/z;
                double tol=std::is_same_v<T,bf16> ? 0.004 : 0.0005;
                if (!(std::abs(out[i*16+d]-ref)<=(n ? tol : 0)))
                    throw std::runtime_error("online GQA");
            }
        }
    }
    return;
}

} // namespace wave_ops

#ifdef KITTENS_GFX938
namespace fp8_tests {
template<class T>
__global__ void codes(const uint32_t* input, int n, uint32_t* decoded, uint8_t* result) {
    int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i<256) decoded[i] = std::bit_cast<uint32_t>(arch::decode_fp8(T{uint8_t(i)}));
    if (i<n) {
        float x = std::bit_cast<float>(input[i]);
        result[2*i] = base_types::convertor<T,float>::convert(x).bits;
        result[2*i+1] = arch::encode_fp8<T,false>(x).bits;
    }
    return;
}

// Positive lattice including the next bin beyond the largest finite code.
vector<float> lattice(bool e5, bool uz) {
    const int m = e5 ? 2 : 3, bias = (e5 ? 15 : 7)+uz;
    vector<float> values;
    for (int i=0; i<=(uz ? 127 : e5 ? 123 : 126); ++i) {
        int e = i>>m;
        values.push_back(std::ldexp(float((e ? 1<<m : 0)+(i%(1<<m))),std::max(e,1)-bias-m));
    }
    values.push_back(e5 ? 65536.f : uz ? 256.f : 480.f);
    return values;
}

template<class T>
void check_codes() {
    constexpr bool e5 = std::is_same_v<T,bf8>;
    vector<uint32_t> input;
    for (uint32_t sign : {0u,0x80000000u}) {
        for (uint32_t b : {0u,1u,0x7f7fffffu,0x7f800000u,0x7f800001u,0x7fc00000u,0x7fffffffu})
            input.push_back(sign|b);
        for (bool f : {false,true}) for (bool uz : {false,true}) {
            auto values = lattice(f,uz);
            for (size_t i=1; i<values.size(); ++i) {
                float a=values[i-1], b=values[i];
                for (float x : {a,(a+b)/2,b}) {
                    int bits = std::bit_cast<int>(x);
                    for (int j=std::max(0,bits-1); j<=bits+1; ++j) input.push_back(sign|j);
                }
            }
        }
    }
    std::sort(input.begin(),input.end());
    input.erase(std::unique(input.begin(),input.end()),input.end());
    if (input.size()!=2312) throw std::runtime_error("FP8 grid");
    buffer<uint32_t> in(input), dec(256);
    buffer<uint8_t> enc(2*input.size());
    codes<T><<<(input.size()+63)/64,64>>>(in.ptr,input.size(),dec.ptr,enc.ptr);
    finish();
    auto got=dec.read();
    auto bytes=enc.read();
    auto grid=lattice(e5,false);
    int last=int(grid.size())-2;
    for (int i=0; i<256; ++i) {
        int m=i&127;
        uint32_t expected = m<=last ? std::bit_cast<uint32_t>(grid[m]) :
            !e5 ? 0x7ff00000u : m==124 ? 0x7f800000u : 0x7fc00000u|((m&1)<<21);
        expected |= uint32_t(i>>7)<<31;
        if (got[i]!=expected || std::bit_cast<uint32_t>(arch::decode_fp8(T{uint8_t(i)}))!=expected)
            throw std::runtime_error("FP8 decode "+std::to_string(i));
    }
    for (size_t i=0; i<input.size(); ++i) {
        float x=std::bit_cast<float>(input[i]);
        float a=std::abs(x);
        int j=0;
        while (j<=last && (a>(grid[j]+grid[j+1])/2 || (j%2 && a==(grid[j]+grid[j+1])/2))) ++j;
        for (int mode=0; mode<2; ++mode) {
            int v = std::isnan(x) ? (e5 ? 126|((input[i]>>21)&1) : 127) : mode ? j : std::min(j,last);
            int expected = v|((input[i]>>24)&128);
            T host=mode ? arch::encode_fp8<T,false>(x) : arch::encode_fp8<T>(x);
            if (bytes[2*i+mode]!=expected || host.bits!=expected)
                throw std::runtime_error("FP8 encode "+std::to_string(input[i]));
        }
    }
    return;
}

template<class T, class L>
__global__ void io(view<T> input, view<T> output) {
    __shared__ st<T,64,64> panel;
    __shared__ st<T,32,64> scratch[4];
    int w=warpid();
    group<4>::load(panel,input,{0,0,0,0});
    __syncthreads();
    rt<T,32,64,L> a;
    load(a,subtile_inplace<32,64>(panel,{w%2,0}));
    store(scratch[w],a);
    __syncthreads();
    rt<T,32,32,L> x;
    load(x,st_subtile<st<T,32,64>,32,32>{scratch[w],0,1});
    store(output,x,{0,0,w,0});
    load(x,input,{0,0,w/2,w%2});
    rt<T,32,32,detail::opposite<L>> y;
    swap_layout(y,x);
    store(output,y,{0,0,4+w,0});
    transpose_inplace(x);
    store(output,swap_layout_inplace(x),{0,0,8+w,0});
    return;
}

template<class T, class U, class L>
__global__ void cast(view<T> input, view<float> output, view<T> roundtrip) {
    rt<T,32,32,L> x;
    rt<U,32,32,L> mid;
    rt_fl<32,32,L> expanded;
    load(x,input,{0,0,0,0});
    copy(mid,x);
    copy(x,mid);
    store(roundtrip,x,{0,0,0,0});
    copy(expanded,x);
    store(output,expanded,{0,0,0,0});
    copy_nonsat(x,expanded);
    store(roundtrip,x,{0,0,1,0});
    return;
}

template<class T, class U, class L>
void check_cast() {
    vector<T> src(1024);
    for (int i=0; i<1024; ++i) src[i]=arch::encode_fp8<T>(float((i*23+i/17)%89-44)/8);
    buffer<T> in(src), out(2048);
    buffer<float> f(1024);
    cast<T,U,L><<<1,64>>>(in.matrix(32,32),f.matrix(32,32),out.matrix(64,32));
    finish();
    auto bytes=out.read();
    auto values=f.read();
    for (int i=0; i<1024; ++i) {
        U mid=base_types::convertor<U,T>::convert(src[i]);
        T v=base_types::convertor<T,U>::convert(mid);
        if (bytes[i].bits!=v.bits || bytes[i+1024].bits!=v.bits || values[i]!=arch::decode_fp8(v))
            throw std::runtime_error("FP8 copy "+std::to_string(i));
    }
    return;
}

template<class T, class L>
void check_io() {
    for (int start : {0,17}) {
        vector<T> src(4096+start);
        for (int i=0; i<4096; ++i) src[start+i].bits=uint8_t(i*37+i/64);
        buffer<T> in(src), out(12*1024);
        io<T,L><<<1,256>>>(in.matrix(64,64,start),out.matrix(384,32));
        finish();
        auto bytes=out.read();
        for (int w=0; w<4; ++w) for (int i=0; i<32; ++i) for (int j=0; j<32; ++j) {
            int p=1024*w+32*i+j, base=start+2048*(w/2)+32*(w%2);
            if (bytes[p].bits!=src[start+2048*(w%2)+64*i+j+1].bits ||
                bytes[p+4096].bits!=src[base+64*i+j].bits || bytes[p+8192].bits!=src[base+64*j+i].bits)
                throw std::runtime_error("FP8 IO/layout "+std::to_string(p));
        }
    }
    check_cast<T,float,L>();
    check_cast<T,bf16,L>();
    check_cast<T,half,L>();
    check_cast<T,std::conditional_t<std::is_same_v<T,bf8>,fp8e4m3,bf8>,L>();
    return;
}

template<class A, class B>
__global__ void products(view<A> a, view<B> b, view<float> c, view<float> d) {
    rt<A,32,64> x;
    rt<B,32,64> y;
    rt<A,64,32,col_l> xt;
    rt<B,64,32,col_l> yt;
    rt_fl<16,32,col_l> init, out;
    load(x,a,{0,0,0,0});
    load(y,b,{0,0,0,0});
    load(init,c,{0,0,0,0});
    transpose(xt,x);
    transpose(yt,y);
    auto row=subtile_inplace<16>(x,1);
    rt<A,64,16,col_l> at;
    for (int i=0; i<2; ++i) at.tiles[i][0]=xt.tiles[i][1];
    mma_AB(out,row,yt,init);
    store(d,out,{0,0,0,0});
    mma_ABt(out,row,y,init);
    store(d,out,{0,0,1,0});
    mma_AtB(out,at,yt,init);
    store(d,out,{0,0,2,0});
    mma_AtBt(init,at,y,init);
    store(d,init,{0,0,3,0});
    return;
}

template<class A, class B>
void check_products() {
    vector<A> a(2048);
    vector<B> b(2048);
    vector<float> c(512);
    for (int i=0; i<2048; ++i) {
        a[i]=arch::encode_fp8<A>(float((i*17+i/64)%23-11)/4);
        b[i]=arch::encode_fp8<B>(float((i*7+i/64)%13-6)/8);
    }
    for (int i=0; i<512; ++i) c[i]=(i+1)/16.f;
    buffer<A> x(a);
    buffer<B> y(b);
    buffer<float> z(c), d(2048);
    products<A,B><<<1,64>>>(x.matrix(32,64),y.matrix(32,64),z.matrix(16,32),d.matrix(64,32));
    finish();
    auto got=d.read();
    for (int i=0; i<512; ++i) {
        float v=c[i];
        for (int k=0; k<64; ++k)
            v+=arch::decode_fp8(a[64*(16+i/32)+k])*arch::decode_fp8(b[64*(i%32)+k]);
        for (int j=0; j<4; ++j)
            if (got[512*j+i]!=v) throw std::runtime_error("FP8 MMAC "+std::to_string(i));
    }
    return;
}

template<class T>
void check() {
    check_codes<T>();
    check_io<T,row_l>();
    check_io<T,col_l>();
    check_products<T,fp8e4m3>();
    check_products<T,bf8>();
    return;
}
} // namespace fp8_tests
#endif

int main() try {
    integer_tests::rounding();
    integer_tests::check<int8>();
    integer_tests::check<uint8>();
    integer_tests::check<int32>();
    using cv = base_types::convertor<int8,float>;
    if (cv::convert(2.5f)!=2 || cv::convert(-3.5f)!=-4 || cv::convert(NAN)!=0 ||
        cv::convert(INFINITY)!=127 || cv::convert(-INFINITY)!=-128)
        throw std::runtime_error("integer rounding");
    std::cout<<"PASS integer rounding=10 MMA=8 panel=3 layout=3 vector=3\n";
#ifdef KITTENS_GFX938
    fp8_tests::check<fp8e4m3>();
    fp8_tests::check<bf8>();
    std::cout<<"PASS FP8 formats=2 codes=256 boundaries=2312 modes=2 IO=8 copy=16 MMA=16\n";
#endif
    wave_ops::check_masks<bf16,row_l>();
    wave_ops::check_masks<bf16,col_l>();
    wave_ops::check_masks<half,row_l>();
    wave_ops::check_masks<half,col_l>();
    wave_ops::check_masks<float,row_l>();
    wave_ops::check_masks<float,col_l>();
    wave_ops::check_online<bf16>();
    wave_ops::check_online<half>();
    std::cout<<"PASS masks=8 layouts=2 types=3 boundaries=69 online_gqa=8\n";
    wave_ops::check_axis<0>();
    wave_ops::check_axis<1>();
    wave_ops::check_axis<2>();
    wave_ops::test_vectors<float>();
    wave_ops::test_vectors<bf16>();
    wave_ops::test_vectors<half>();
    std::cout<<"PASS arithmetic=6 vector_io=27 vector_copy=81 reductions=63 axes=3\n";
    wave_ops::test_maps<float>();
    wave_ops::test_maps<bf16>();
    wave_ops::test_maps<half>();
    std::cout<<"PASS maps=15 tile_axes=6\n";
    wave_ops::check_chains<bf16>();
    wave_ops::check_chains<half>();
    wave_ops::check_chains<float>();
    test_tile_ops();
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
