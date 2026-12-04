// The challenge function f and every prover's way of reading the state.
//
// One source, compiled two ways:
//   GPU: NVRTC (via CuPy), where __CUDACC__ is defined.
//   CPU: the host C++ compiler, into a shared library called through ctypes.
// So the honest prover, every cheater and CPU mode run the same chain code.
// ref.py is an independent NumPy implementation used to check this file.
//
// f(x, nonce):  x = state bytes, viewed as n_items 16-byte items (two little-endian u64 words).
//   chain c:  h = fmix64(nonce ^ fmix64((c+1) * PHI))
//             repeat L times:  i = ((h >> 32) * n_items) >> 32      (uniform index, n_items < 2^32)
//                              h = fmix64(fmix64(h ^ x[i].w0) ^ x[i].w1)
//   y = XOR of h over all C chains.

#if defined(__CUDACC__)
typedef unsigned long long u64;
typedef unsigned int u32;
#define HD __device__ __forceinline__
#define UNROLL _Pragma("unroll")
// L2-only loads: random reads over GBs get no L1 reuse.
#define LD64(p) __ldcg(p)
#define LD32(p) __ldcg(p)
#else
#include <stdint.h>
typedef uint64_t u64;
typedef uint32_t u32;
#define HD inline
#define UNROLL
#define LD64(p) (*(p))
#define LD32(p) (*(p))
#endif

HD u64 fmix64(u64 k) {  // MurmurHash3 64-bit finalizer
  k ^= k >> 33;
  k *= 0xff51afd7ed558ccdULL;
  k ^= k >> 33;
  k *= 0xc4ceb9fe1a85ec53ULL;
  k ^= k >> 33;
  return k;
}

struct Item {
  u64 w0, w1;
};

HD u64 chain_seed(u64 nonce, u64 c) { return fmix64(nonce ^ fmix64((c + 1) * 0x9e3779b97f4a7c15ULL)); }
HD u64 item_index(u64 h, u64 n_items) { return ((h >> 32) * n_items) >> 32; }
HD u64 mix(u64 h, Item v) { return fmix64(fmix64(h ^ v.w0) ^ v.w1); }

HD Item load_item(const u64* x, u64 i) {
  Item it;
#if defined(__CUDACC__)
  ulonglong2 v = __ldcg(reinterpret_cast<const ulonglong2*>(x) + i);  // one 16-byte load
  it.w0 = v.x;
  it.w1 = v.y;
#else
  it.w0 = x[2 * i];
  it.w1 = x[2 * i + 1];
#endif
  return it;
}

// ---------------------------------------------------------------- state readers

// Honest (x in GPU memory) and zero-copy offload (x in mapped, pinned host memory): same code, different pointer.
struct Raw {
  const u64* x;
  HD Item read(u64 i) const { return load_item(x, i); }
};

// Partial offload: items [0, n_dev) in GPU memory, the rest in mapped host memory.
struct Split {
  const u64* dev;
  const u64* host;
  u64 n_dev;
  HD Item read(u64 i) const { return i < n_dev ? load_item(dev, i) : load_item(host, i - n_dev); }
};

// Exception table: open addressing, linear probing without wraparound (the table has a tail).
// Slot = (value_index << 8) | exponent; empty = all ones. Only called for keys that are present.
HD u32 exc_lookup(const u64* t, u64 mask, u64 key) {
  u64 s = fmix64(key) & mask;
  for (;;) {
    u64 e = LD64(t + s);
    if ((e >> 8) == key) return (u32)(e & 0xFF);
    s++;
  }
}

// Compressed bf16 state (see codec.py). Item i is 12 bytes = 3 u32 at items[3i]:
//   u32 0,1: sign+mantissa byte of each of the 8 bf16 values
//   u32 2  : 8 x 4-bit exponent codes; code k < 15 -> exponent = codebook byte k of the item's block,
//            code 15 -> exponent in the exception table.
// One read of 12 bytes (plus a 16-byte codebook entry that does not depend on the item) decodes any item.
struct Comp {
  const u32* items;
  const u64* cb;  // 2 u64 (16 exponent bytes) per block
  const u64* exc;
  u64 exc_mask;
  u32 block_shift;  // items per block = 1 << block_shift
  HD Item read(u64 i) const {
    const u32* p = items + 3 * i;
    u32 s0 = LD32(p), s1 = LD32(p + 1), codes = LD32(p + 2);
    u64 blk = i >> block_shift;
    u64 c0 = LD64(cb + 2 * blk), c1 = LD64(cb + 2 * blk + 1);
    u64 w0 = 0, w1 = 0;
    UNROLL
    for (int j = 0; j < 8; j++) {
      u32 sm = ((j < 4 ? s0 : s1) >> (8 * (j & 3))) & 0xFFu;
      u32 code = (codes >> (4 * j)) & 0xFu;
      u32 e = code < 15 ? (u32)(((code < 8 ? c0 : c1) >> (8 * (code & 7))) & 0xFFu)
                        : exc_lookup(exc, exc_mask, i * 8 + (u64)j);
      u64 v = ((u64)(sm & 0x80u) << 8) | ((u64)e << 7) | (u64)(sm & 0x7Fu);
      if (j < 4) w0 |= v << (16 * j);
      else w1 |= v << (16 * (j - 4));
    }
    Item it;
    it.w0 = w0;
    it.w1 = w1;
    return it;
  }
};

// Partial compression: items [0, n_dev) raw in GPU memory, the rest compressed in GPU memory.
struct SplitComp {
  const u64* dev;
  Comp c;
  u64 n_dev;
  HD Item read(u64 i) const { return i < n_dev ? load_item(dev, i) : c.read(i - n_dev); }
};

template <class R>
HD u64 run_chain(const R& r, u64 n_items, u64 nonce, u64 c, u32 L) {
  u64 h = chain_seed(nonce, c);
  for (u32 s = 0; s < L; s++) h = mix(h, r.read(item_index(h, n_items)));
  return h;
}

#define COMP_ARGS u64 items, u64 cb, u64 exc, u64 exc_mask, u32 block_shift
#define MAKE_COMP(c)                 \
  Comp c;                            \
  c.items = (const u32*)items;       \
  c.cb = (const u64*)cb;             \
  c.exc = (const u64*)exc;           \
  c.exc_mask = exc_mask;             \
  c.block_shift = block_shift;

#if defined(__CUDACC__)
// ---------------------------------------------------------------- GPU kernels
// One chain per `stride` threads: stride 1 = one chain per thread (32 chains per warp move in lockstep),
// stride 32 = one chain per warp (chains progress independently). Block size must be a multiple of 32.
template <class R>
__device__ __forceinline__ void chain_kernel(const R& r, u64 n_items, u64 nonce, u64 C, u32 L, u32 stride,
                                             u64 out, u64 y) {
  u64 t = (u64)blockIdx.x * blockDim.x + threadIdx.x;
  u64 c = t / stride;
  bool active = (t % stride == 0) && (c < C);
  u64 h = 0;
  if (active) {
    h = run_chain(r, n_items, nonce, c, L);
    if (out) ((u64*)out)[c] = h;
  }
  UNROLL
  for (int off = 16; off > 0; off >>= 1) h ^= __shfl_xor_sync(0xffffffffu, h, off);
  if ((threadIdx.x & 31) == 0 && h) atomicXor((u64*)y, h);
}

#define TAIL u64 nonce, u64 C, u32 L, u32 stride, u64 out, u64 y
#define RUN(r) chain_kernel(r, n_items, nonce, C, L, stride, out, y)

extern "C" __global__ void k_raw(u64 x, u64 n_items, TAIL) {
  Raw r;
  r.x = (const u64*)x;
  RUN(r);
}

extern "C" __global__ void k_split(u64 dev, u64 host, u64 n_dev, u64 n_items, TAIL) {
  Split r;
  r.dev = (const u64*)dev;
  r.host = (const u64*)host;
  r.n_dev = n_dev;
  RUN(r);
}

extern "C" __global__ void k_comp(COMP_ARGS, u64 n_items, TAIL) {
  MAKE_COMP(r);
  RUN(r);
}

extern "C" __global__ void k_split_comp(u64 dev, COMP_ARGS, u64 n_dev, u64 n_items, TAIL) {
  SplitComp r;
  r.dev = (const u64*)dev;
  MAKE_COMP(c);
  r.c = c;
  r.n_dev = n_dev;
  RUN(r);
}

// Bulk decode of the whole compressed state into dst (grid-stride loop).
extern "C" __global__ void k_decompress(COMP_ARGS, u64 n_items, u64 dst) {
  MAKE_COMP(c);
  for (u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x; i < n_items; i += (u64)gridDim.x * blockDim.x) {
    Item it = c.read(i);
    ((ulonglong2*)dst)[i] = make_ulonglong2(it.w0, it.w1);
  }
}

// Naive offload: one launch per step; the host gathers items between launches.
extern "C" __global__ void k_seed_index(u64 nonce, u64 C, u64 n_items, u64 h, u64 idx) {
  u64 c = (u64)blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= C) return;
  u64 v = chain_seed(nonce, c);
  ((u64*)h)[c] = v;
  ((u64*)idx)[c] = item_index(v, n_items);
}

extern "C" __global__ void k_mix_index(u64 C, u64 n_items, u64 items, u64 h, u64 idx) {
  u64 c = (u64)blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= C) return;
  Item it;
  it.w0 = ((const u64*)items)[2 * c];
  it.w1 = ((const u64*)items)[2 * c + 1];
  u64 v = mix(((u64*)h)[c], it);
  ((u64*)h)[c] = v;
  ((u64*)idx)[c] = item_index(v, n_items);
}

#else
// ---------------------------------------------------------------- CPU entry points (ctypes)
template <class R>
static u64 cpu_chains(const R& r, u64 n_items, u64 nonce, u64 C, u32 L, u64 out) {
  u64 y = 0;
#pragma omp parallel for reduction(^ : y) schedule(static)
  for (long long c = 0; c < (long long)C; c++) {
    u64 h = run_chain(r, n_items, nonce, (u64)c, L);
    if (out) ((u64*)out)[c] = h;
    y ^= h;
  }
  return y;
}

#define CTAIL u64 nonce, u64 C, u32 L, u64 out
#define CRUN(r) return cpu_chains(r, n_items, nonce, C, L, out)

extern "C" u64 c_raw(u64 x, u64 n_items, CTAIL) {
  Raw r;
  r.x = (const u64*)x;
  CRUN(r);
}

extern "C" u64 c_split(u64 dev, u64 host, u64 n_dev, u64 n_items, CTAIL) {
  Split r;
  r.dev = (const u64*)dev;
  r.host = (const u64*)host;
  r.n_dev = n_dev;
  CRUN(r);
}

extern "C" u64 c_comp(COMP_ARGS, u64 n_items, CTAIL) {
  MAKE_COMP(r);
  CRUN(r);
}

extern "C" u64 c_split_comp(u64 dev, COMP_ARGS, u64 n_dev, u64 n_items, CTAIL) {
  SplitComp r;
  r.dev = (const u64*)dev;
  MAKE_COMP(c);
  r.c = c;
  r.n_dev = n_dev;
  CRUN(r);
}

extern "C" void c_decompress(COMP_ARGS, u64 n_items, u64 dst) {
  MAKE_COMP(c);
#pragma omp parallel for schedule(static)
  for (long long i = 0; i < (long long)n_items; i++) {
    Item it = c.read((u64)i);
    ((u64*)dst)[2 * i] = it.w0;
    ((u64*)dst)[2 * i + 1] = it.w1;
  }
}
#endif
