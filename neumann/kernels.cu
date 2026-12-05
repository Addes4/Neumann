// The challenge function f, the state mask, and every prover's way of reading the state.
//
// One source, compiled two ways:
//   GPU: NVRTC (via CuPy), where __CUDACC__ is defined.
//   CPU: the host C++ compiler, into a shared library called through ctypes.
// So the honest prover, every cheater and CPU mode run the same chain code.
// ref.py is an independent NumPy implementation used to check this file.
//
// f(x, nonce):  x = state bytes, viewed as n_items lines of ITEM_U64 little-endian u64 words
//               (default 8 words = 64 bytes = 16 x 32-bit words).
//   chain c:  h = fmix64(nonce ^ fmix64((c+1) * PHI))
//             repeat L times:  i = (h * n_items) >> 64              (high half of the 128-bit product)
//                              for each word w of line i:  h = fmix64(h ^ w)
//   y = XOR of h over all C chains.
//
// Mask (PRD addendum v2, C.1): 32-bit word g of the state is XORed with
//   m = mix32(g ^ seed), then m = mix32(m ^ r) for r = 1..R-1        (mix32 = MurmurHash3 fmix32)
// The honest prover stores the masked bytes and runs f over them unchanged.

#ifndef ITEM_U64
#define ITEM_U64 8
#endif
#define ITEM_VALUES (4 * ITEM_U64)       // bf16 values per line
#define REC_BYTES (6 * ITEM_U64)         // compressed record: 1 sign+mantissa byte + 4-bit code per value
#define REC_U32 (REC_BYTES / 4)

#if defined(__CUDACC__)
typedef unsigned long long u64;
typedef unsigned int u32;
#define HD __device__ __forceinline__
#define UNROLL _Pragma("unroll")
// L2-only loads: random reads over GBs get no L1 reuse.
#define LD64(p) __ldcg(p)
#define LD32(p) __ldcg(p)
#define LDRO64(p) __ldg(p)  // small, hot, read-only tables (codebooks): L1-cached
#else
#include <stdint.h>
typedef uint64_t u64;
typedef uint32_t u32;
#define HD inline
#define UNROLL
#define LD64(p) (*(p))
#define LD32(p) (*(p))
#define LDRO64(p) (*(p))
#endif

HD u64 fmix64(u64 k) {  // MurmurHash3 64-bit finalizer
  k ^= k >> 33;
  k *= 0xff51afd7ed558ccdULL;
  k ^= k >> 33;
  k *= 0xc4ceb9fe1a85ec53ULL;
  k ^= k >> 33;
  return k;
}

HD u32 mix32(u32 h) {  // MurmurHash3 32-bit finalizer
  h ^= h >> 16;
  h *= 0x85ebca6bu;
  h ^= h >> 13;
  h *= 0xc2b2ae35u;
  h ^= h >> 16;
  return h;
}

HD u32 mask_word(u64 g, u32 seed, u32 rounds) {
  u32 m = mix32((u32)g ^ seed);
  for (u32 r = 1; r < rounds; r++) m = mix32(m ^ r);
  return m;
}

#if defined(__CUDACC__)
HD uint4 mask_words4(u64 first_word, u32 seed, u32 rounds) {
  // Cast before adding so consecutive word indices also wrap modulo 2^32.
  u32 word = (u32)first_word;
  u32 mask_x = mix32(word ^ seed);
  u32 mask_y = mix32((word + 1u) ^ seed);
  u32 mask_z = mix32((word + 2u) ^ seed);
  u32 mask_w = mix32((word + 3u) ^ seed);
  // Advance independent dependency chains together instead of running four loops.
  for (u32 round = 1; round < rounds; round++) {
    mask_x = mix32(mask_x ^ round);
    mask_y = mix32(mask_y ^ round);
    mask_z = mix32(mask_z ^ round);
    mask_w = mix32(mask_w ^ round);
  }
  return make_uint4(mask_x, mask_y, mask_z, mask_w);
}
#endif

struct Item {
  u64 w[ITEM_U64];
};

HD u64 chain_seed(u64 nonce, u64 c) { return fmix64(nonce ^ fmix64((c + 1) * 0x9e3779b97f4a7c15ULL)); }
HD u64 item_index(u64 h, u64 n_items) {  // floor(h * n / 2^64): every line gets an equal share of hash values
#if defined(__CUDACC__)
  return __umul64hi(h, n_items);
#else
  return (u64)(((unsigned __int128)h * n_items) >> 64);
#endif
}
HD u64 mix(u64 h, const Item& v) {
  UNROLL
  for (int j = 0; j < ITEM_U64; j++) h = fmix64(h ^ v.w[j]);
  return h;
}

HD Item load_item(const u64* x, u64 i) {
  Item it;
#if defined(__CUDACC__)
  const ulonglong2* p = reinterpret_cast<const ulonglong2*>(x + (u64)ITEM_U64 * i);
  UNROLL
  for (int j = 0; j < ITEM_U64 / 2; j++) {  // independent 16-byte loads from one line
    ulonglong2 v = __ldcg(p + j);
    it.w[2 * j] = v.x;
    it.w[2 * j + 1] = v.y;
  }
#else
  for (int j = 0; j < ITEM_U64; j++) it.w[j] = x[(u64)ITEM_U64 * i + j];
#endif
  return it;
}

// ---------------------------------------------------------------- state readers

// Honest (x in GPU memory) and zero-copy offload (x in mapped, pinned host memory): same code, different pointer.
#if defined(__CUDACC__)
#define PREFETCH(p)
#else
#define PREFETCH(p) __builtin_prefetch((const void*)(p))
#endif

#if defined(__CUDACC__)
// One 16-byte quarter of a 64-byte line (for the lane-cooperative layout).
HD ulonglong2 load_quarter(const u64* x, u64 i, u32 q) {
  return __ldcg(reinterpret_cast<const ulonglong2*>(x + (u64)ITEM_U64 * i) + q);
}
#define QUARTER(...) HD ulonglong2 quarter(__VA_ARGS__) const
#endif

struct Raw {
  const u64* x;
  HD Item read(u64 i) const { return load_item(x, i); }
#if defined(__CUDACC__)
  QUARTER(u64 i, u32 q) { return load_quarter(x, i, q); }
#endif
  HD void prefetch(u64 i) const { PREFETCH(x + (u64)ITEM_U64 * i); }
};

// Partial offload: lines [0, n_dev) in GPU memory, the rest in mapped host memory.
struct Split {
  const u64* dev;
  const u64* host;
  u64 n_dev;
  HD Item read(u64 i) const { return i < n_dev ? load_item(dev, i) : load_item(host, i - n_dev); }
  HD void prefetch(u64 i) const { PREFETCH(i < n_dev ? dev + (u64)ITEM_U64 * i : host + (u64)ITEM_U64 * (i - n_dev)); }
#if defined(__CUDACC__)
  QUARTER(u64 i, u32 q) { return i < n_dev ? load_quarter(dev, i, q) : load_quarter(host, i - n_dev, q); }
#endif
};

// Reuse a peer's differently masked copy of the same raw state. The tail pointer addresses the peer's
// first nonlocal line, as in Split; masks use the global line index, not the tail-relative load index.
// Round 0 denotes unmasked bytes. Distinct known seeds add computation, without another stored copy.
struct SplitRemask {
  const u64* dev;
  const u64* peer_tail;
  u64 n_dev;
  u32 source_seed, source_rounds, target_seed, target_rounds;

  HD Item read(u64 i) const {
    if (i < n_dev) return load_item(dev, i);
    Item value = load_item(peer_tail, i - n_dev);
    if (source_seed == target_seed && source_rounds == target_rounds) return value;
    UNROLL
    for (int j = 0; j < ITEM_U64; j++) {
      u64 first = i * (2 * ITEM_U64) + 2 * j;
      if (source_rounds)
        value.w[j] ^= (u64)mask_word(first, source_seed, source_rounds)
                      | ((u64)mask_word(first + 1, source_seed, source_rounds) << 32);
      if (target_rounds)
        value.w[j] ^= (u64)mask_word(first, target_seed, target_rounds)
                      | ((u64)mask_word(first + 1, target_seed, target_rounds) << 32);
    }
    return value;
  }

  HD void prefetch(u64 i) const {
    PREFETCH(i < n_dev ? dev + (u64)ITEM_U64 * i : peer_tail + (u64)ITEM_U64 * (i - n_dev));
  }

#if defined(__CUDACC__) && ITEM_U64 == 8
  QUARTER(u64 i, u32 q) {
    if (i < n_dev) return load_quarter(dev, i, q);
    ulonglong2 value = load_quarter(peer_tail, i - n_dev, q);
    if (source_seed == target_seed && source_rounds == target_rounds) return value;
    u64 first = i * 16 + q * 4;
    if (source_rounds) {
      uint4 mask = mask_words4(first, source_seed, source_rounds);
      value.x ^= (u64)mask.x | ((u64)mask.y << 32);
      value.y ^= (u64)mask.z | ((u64)mask.w << 32);
    }
    if (target_rounds) {
      uint4 mask = mask_words4(first, target_seed, target_rounds);
      value.x ^= (u64)mask.x | ((u64)mask.y << 32);
      value.y ^= (u64)mask.z | ((u64)mask.w << 32);
    }
    return value;
  }
#endif
};

#define REMASK_ARGS u64 dev, u64 peer_tail, u64 n_dev, u64 n_items, \
                    u32 source_seed, u32 source_rounds, u32 target_seed, u32 target_rounds
#define MAKE_REMASK(r) \
  SplitRemask r; \
  r.dev = (const u64*)dev; \
  r.peer_tail = (const u64*)peer_tail; \
  r.n_dev = n_dev; \
  r.source_seed = source_seed; \
  r.source_rounds = source_rounds; \
  r.target_seed = target_seed; \
  r.target_rounds = target_rounds;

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

// Compressed bf16 state (see codec.py). Line i is a REC_BYTES record at items + i * REC_BYTES:
//   bytes [0, V)       sign+mantissa byte of each of the V bf16 values
//   bytes [V, 1.5 V)   4-bit exponent code per value (value j in nibble j); code k < 15 -> exponent =
//                      codebook byte k of the line's block, code 15 -> exponent in the exception table.
// One read of the record (plus a 16-byte codebook entry that does not depend on the line) decodes any line.
struct Comp {
  const u32* items;
  const u64* cb;  // 2 u64 (16 exponent bytes) per block
  const u64* exc;
  u64 exc_mask;
  u32 block_shift;  // lines per block = 1 << block_shift
  HD Item read(u64 i) const {
    u32 rec[REC_U32];
    const u32* p = items + (u64)REC_U32 * i;
#if defined(__CUDACC__) && (REC_BYTES % 16 == 0)
    UNROLL
    for (int k = 0; k < REC_U32 / 4; k++) {
      uint4 v = __ldcg(reinterpret_cast<const uint4*>(p) + k);
      rec[4 * k] = v.x;
      rec[4 * k + 1] = v.y;
      rec[4 * k + 2] = v.z;
      rec[4 * k + 3] = v.w;
    }
#else
    UNROLL
    for (int k = 0; k < REC_U32; k++) rec[k] = LD32(p + k);
#endif
    u64 blk = i >> block_shift;
    u64 c0 = LDRO64(cb + 2 * blk), c1 = LDRO64(cb + 2 * blk + 1);
    Item it;
    UNROLL
    for (int j = 0; j < ITEM_U64; j++) it.w[j] = 0;
    UNROLL
    for (int j = 0; j < ITEM_VALUES; j++) {
      u32 sm = (rec[j >> 2] >> (8 * (j & 3))) & 0xFFu;
      u32 code = (rec[ITEM_VALUES / 4 + (j >> 3)] >> (4 * (j & 7))) & 0xFu;
      u32 e = code < 15 ? (u32)(((code < 8 ? c0 : c1) >> (8 * (code & 7))) & 0xFFu)
                        : exc_lookup(exc, exc_mask, i * ITEM_VALUES + (u64)j);
      u64 v = ((u64)(sm & 0x80u) << 8) | ((u64)e << 7) | (u64)(sm & 0x7Fu);
      it.w[j >> 2] |= v << (16 * (j & 3));
    }
    return it;
  }
  HD void prefetch(u64 i) const { PREFETCH(items + (u64)REC_U32 * i); }
#if defined(__CUDACC__) && ITEM_U64 == 8
  QUARTER(u64 line_index, u32 quarter_index) {
    const u32* record = items + (u64)REC_U32 * line_index;
    u32 sign_mantissa[2];
    sign_mantissa[0] = LD32(record + 2 * quarter_index);
    sign_mantissa[1] = LD32(record + 2 * quarter_index + 1);
    u32 codes = LD32(record + 8 + quarter_index);
    u64 block_index = line_index >> block_shift;
    u64 codebook_low = LDRO64(cb + 2 * block_index);
    u64 codebook_high = LDRO64(cb + 2 * block_index + 1);
    ulonglong2 decoded = make_ulonglong2(0, 0);
    UNROLL
    for (int j = 0; j < 8; j++) {
      u32 packed = (sign_mantissa[j >> 2] >> (8 * (j & 3))) & 0xFFu;
      u32 code = (codes >> (4 * j)) & 0xFu;
      u32 exponent;
      if (code < 15) {
        u64 codebook = code < 8 ? codebook_low : codebook_high;
        exponent = (u32)((codebook >> (8 * (code & 7))) & 0xFFu);
      } else {
        exponent = exc_lookup(exc, exc_mask, line_index * ITEM_VALUES + 8 * quarter_index + j);
      }
      u64 value = ((u64)(packed & 0x80u) << 8) | ((u64)exponent << 7) | (packed & 0x7Fu);
      if (j < 4) decoded.x |= value << (16 * j);
      else decoded.y |= value << (16 * (j - 4));
    }
    return decoded;
  }
#endif
};

// Partial compression: lines [0, n_dev) raw in GPU memory, the rest compressed in GPU memory.
struct SplitComp {
  const u64* dev;
  Comp c;
  u64 n_dev;
  HD Item read(u64 i) const { return i < n_dev ? load_item(dev, i) : c.read(i - n_dev); }
  HD void prefetch(u64 i) const {
    if (i < n_dev) PREFETCH(dev + (u64)ITEM_U64 * i);
    else c.prefetch(i - n_dev);
  }
};

// Compressed on the GPU, the rest in host RAM: lines [0, n_dev) compressed in GPU memory, the rest raw in
// mapped host memory (zero-copy). Frees more than compression alone while paying PCIe only on the tail.
struct CompHost {
  Comp c;
  const u64* host;
  u64 n_dev;
  HD Item read(u64 i) const { return i < n_dev ? c.read(i) : load_item(host, i - n_dev); }
  HD void prefetch(u64 i) const {
    if (i < n_dev) c.prefetch(i);
    else PREFETCH(host + (u64)ITEM_U64 * (i - n_dev));
  }
};

// Mask regenerated per read: the cheater holds the RAW state (here compressed) plus the seed, and
// applies the mask only to the words it actually reads.
struct CompMasked {
  Comp c;
  u32 seed, rounds;
  HD Item read(u64 i) const {
    Item it = c.read(i);
    u64 g = i * (2 * ITEM_U64);
    UNROLL
    for (int j = 0; j < ITEM_U64; j++)
      it.w[j] ^= (u64)mask_word(g + 2 * j, seed, rounds) | ((u64)mask_word(g + 2 * j + 1, seed, rounds) << 32);
    return it;
  }
  HD void prefetch(u64 i) const { c.prefetch(i); }
#if defined(__CUDACC__) && ITEM_U64 == 8
  QUARTER(u64 line_index, u32 quarter_index) {
    ulonglong2 decoded = c.quarter(line_index, quarter_index);
    u64 first_word = line_index * 16 + quarter_index * 4;
    uint4 mask = mask_words4(first_word, seed, rounds);
    decoded.x ^= (u64)mask.x | ((u64)mask.y << 32);
    decoded.y ^= (u64)mask.z | ((u64)mask.w << 32);
    return decoded;
  }
#endif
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

#if ITEM_U64 == 8
// Lane-cooperative layout ("stride 4"): 4 lanes carry the same chain; each fetches one 16-byte quarter of the
// line, so the 64-byte line is one coalesced request (instead of four from one thread), then the lanes share
// the words by shuffles. Matters most for reads over PCIe (zero-copy).
template <class R>
__device__ __forceinline__ void chain_kernel_q4(const R& r, u64 n_items, u64 nonce, u64 C, u32 L, u64 out, u64 y) {
  u64 t = (u64)blockIdx.x * blockDim.x + threadIdx.x;
  u64 c = t >> 2;
  u32 q = threadIdx.x & 3, base = threadIdx.x & 28;
  bool active = c < C;
  u64 h = active ? chain_seed(nonce, c) : 0;
  for (u32 s = 0; s < L; s++) {
    ulonglong2 v = make_ulonglong2(0, 0);
    if (active) v = r.quarter(item_index(h, n_items), q);
    Item it;
    UNROLL
    for (int j = 0; j < 4; j++) {
      it.w[2 * j] = __shfl_sync(0xffffffffu, v.x, base + j);
      it.w[2 * j + 1] = __shfl_sync(0xffffffffu, v.y, base + j);
    }
    h = mix(h, it);
  }
  if (active && q == 0 && out) ((u64*)out)[c] = h;
  h = (active && q == 0) ? h : 0;
  UNROLL
  for (int off = 16; off > 0; off >>= 1) h ^= __shfl_xor_sync(0xffffffffu, h, off);
  if ((threadIdx.x & 31) == 0 && h) atomicXor((u64*)y, h);
}
#define RUNQ(r) chain_kernel_q4(r, n_items, nonce, C, L, out, y)
#endif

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

extern "C" __global__ void k_split_remask(REMASK_ARGS, TAIL) {
  MAKE_REMASK(r);
  RUN(r);
}

#if ITEM_U64 == 8
extern "C" __global__ void k_raw_q4(u64 x, u64 n_items, TAIL) {
  Raw r;
  r.x = (const u64*)x;
  RUNQ(r);
}

extern "C" __global__ void k_split_q4(u64 dev, u64 host, u64 n_dev, u64 n_items, TAIL) {
  Split r;
  r.dev = (const u64*)dev;
  r.host = (const u64*)host;
  r.n_dev = n_dev;
  RUNQ(r);
}

extern "C" __global__ void k_split_remask_q4(REMASK_ARGS, TAIL) {
  MAKE_REMASK(r);
  RUNQ(r);
}
#endif

extern "C" __global__ void k_comp(COMP_ARGS, u64 n_items, TAIL) {
  MAKE_COMP(r);
  RUN(r);
}

#if ITEM_U64 == 8
extern "C" __global__ void k_comp_q4(COMP_ARGS, u64 n_items, TAIL) {
  MAKE_COMP(reader);
  RUNQ(reader);
}

extern "C" __global__ void k_comp_masked_q4(COMP_ARGS, u32 seed, u32 rounds, u64 n_items, TAIL) {
  CompMasked reader;
  MAKE_COMP(compressed);
  reader.c = compressed;
  reader.seed = seed;
  reader.rounds = rounds;
  RUNQ(reader);
}
#endif

extern "C" __global__ void k_split_comp(u64 dev, COMP_ARGS, u64 n_dev, u64 n_items, TAIL) {
  SplitComp r;
  r.dev = (const u64*)dev;
  MAKE_COMP(c);
  r.c = c;
  r.n_dev = n_dev;
  RUN(r);
}

extern "C" __global__ void k_comp_host(COMP_ARGS, u64 host, u64 n_dev, u64 n_items, TAIL) {
  CompHost r;
  MAKE_COMP(c);
  r.c = c;
  r.host = (const u64*)host;
  r.n_dev = n_dev;
  RUN(r);
}

// Calibration, not a prover: the same number of random line reads as the honest kernel (C x L), but with
// independent addresses, so loads overlap freely. Its rate is the random-read ceiling of this GPU.
extern "C" __global__ void k_gather(u64 x, u64 n_items, u64 nonce, u64 C, u32 L, u64 y) {
  u64 c = (u64)blockIdx.x * blockDim.x + threadIdx.x;
  u64 acc = 0;
  if (c < C) {
#pragma unroll 8
    for (u32 s = 0; s < L; s++) {
      Item it = load_item((const u64*)x, item_index(fmix64(nonce ^ (c * L + s)), n_items));
      UNROLL
      for (int j = 0; j < ITEM_U64; j++) acc ^= it.w[j];
    }
  }
  UNROLL
  for (int off = 16; off > 0; off >>= 1) acc ^= __shfl_xor_sync(0xffffffffu, acc, off);
  if ((threadIdx.x & 31) == 0 && acc) atomicXor((u64*)y, acc);
}

extern "C" __global__ void k_comp_masked(COMP_ARGS, u32 seed, u32 rounds, u64 n_items, TAIL) {
  CompMasked r;
  MAKE_COMP(c);
  r.c = c;
  r.seed = seed;
  r.rounds = rounds;
  RUN(r);
}

// Bulk decode of the whole compressed state into dst (grid-stride loop).
extern "C" __global__ void k_decompress(COMP_ARGS, u64 n_items, u64 dst) {
  MAKE_COMP(c);
  for (u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x; i < n_items; i += (u64)gridDim.x * blockDim.x) {
    Item it = c.read(i);
    ulonglong2* d = (ulonglong2*)dst + (u64)(ITEM_U64 / 2) * i;
    UNROLL
    for (int j = 0; j < ITEM_U64 / 2; j++) d[j] = make_ulonglong2(it.w[2 * j], it.w[2 * j + 1]);
  }
}

// XOR the mask into a buffer of n_words 32-bit words, in place (masking and unmasking are the same op).
extern "C" __global__ void k_mask_apply(u64 buf, u64 n_words, u32 seed, u32 rounds) {
  uint4* b = (uint4*)buf;
  u64 thread = (u64)blockIdx.x * blockDim.x + threadIdx.x;
  u64 n4 = n_words / 4;
  for (u64 q = thread; q < n4; q += (u64)gridDim.x * blockDim.x) {
    uint4 value = b[q];
    uint4 mask = mask_words4(4 * q, seed, rounds);
    value.x ^= mask.x;
    value.y ^= mask.y;
    value.z ^= mask.z;
    value.w ^= mask.w;
    b[q] = value;
  }
  if (thread < n_words % 4) {
    u64 word = 4 * n4 + thread;
    ((u32*)buf)[word] ^= mask_word(word, seed, rounds);
  }
}

// Mask generation throughput, compute only (no state traffic): XOR of all mask words -> *out.
extern "C" __global__ void k_mask_gen(u64 n_words, u32 seed, u32 rounds, u64 out) {
  u32 acc = 0;
  u64 thread = (u64)blockIdx.x * blockDim.x + threadIdx.x;
  u64 n4 = n_words / 4;
  for (u64 q = thread; q < n4; q += (u64)gridDim.x * blockDim.x) {
    uint4 mask = mask_words4(4 * q, seed, rounds);
    acc ^= mask.x ^ mask.y ^ mask.z ^ mask.w;
  }
  if (thread < n_words % 4) acc ^= mask_word(4 * n4 + thread, seed, rounds);
  UNROLL
  for (int off = 16; off > 0; off >>= 1) acc ^= __shfl_xor_sync(0xffffffffu, acc, off);
  if ((threadIdx.x & 31) == 0) atomicXor((u32*)out, acc);
}

// Streaming unmask, as an honest inference workload would do it: read every masked word, unmask, reduce.
extern "C" __global__ void k_mask_stream(u64 buf, u64 n_words, u32 seed, u32 rounds, u64 out) {
  const uint4* b = (const uint4*)buf;
  u32 acc = 0;
  u64 thread = (u64)blockIdx.x * blockDim.x + threadIdx.x;
  u64 n4 = n_words / 4;
  for (u64 q = thread; q < n4; q += (u64)gridDim.x * blockDim.x) {
    uint4 v = __ldcs(b + q);
    uint4 mask = mask_words4(4 * q, seed, rounds);
    acc ^= (v.x ^ mask.x) + (v.y ^ mask.y) + (v.z ^ mask.z) + (v.w ^ mask.w);
  }
  // Treat a partial final group like a full group padded with unmasked zeros.
  if (thread == 0 && n_words % 4) {
    u32 tail_sum = 0;
    for (u64 word = 4 * n4; word < n_words; word++) {
      tail_sum += ((const u32*)buf)[word] ^ mask_word(word, seed, rounds);
    }
    acc ^= tail_sum;
  }
  UNROLL
  for (int off = 16; off > 0; off >>= 1) acc ^= __shfl_xor_sync(0xffffffffu, acc, off);
  if ((threadIdx.x & 31) == 0) atomicXor((u32*)out, acc);
}

// Naive offload: one launch per step; the host gathers lines between launches.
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
  UNROLL
  for (int j = 0; j < ITEM_U64; j++) it.w[j] = ((const u64*)items)[(u64)ITEM_U64 * c + j];
  u64 v = mix(((u64*)h)[c], it);
  ((u64*)h)[c] = v;
  ((u64*)idx)[c] = item_index(v, n_items);
}

#else
// ---------------------------------------------------------------- CPU entry points (ctypes)
#ifdef _OPENMP
#include <omp.h>
#endif

// Chains [c0, C). Each thread advances a group of up to 32 chains together and prefetches every chain's next
// line, so many cache misses are in flight per core (a single dependent chain would leave one).
template <class R>
static u64 cpu_chains(const R& r, u64 n_items, u64 nonce, u64 c0, u64 C, u32 L, u64 out) {
  if (C <= c0) return 0;
  u64 n = C - c0;
#ifdef _OPENMP
  u64 threads = (u64)omp_get_max_threads();
#else
  u64 threads = 1;
#endif
  u64 G = n / threads;
  G = G < 1 ? 1 : (G > 32 ? 32 : G);
  long long groups = (long long)((n + G - 1) / G);
  u64 y = 0;
#pragma omp parallel for reduction(^ : y) schedule(dynamic, 1)
  for (long long g = 0; g < groups; g++) {
    u64 base = c0 + (u64)g * G;
    int k = (int)(C - base < G ? C - base : G);
    u64 h[32], idx[32];
    for (int j = 0; j < k; j++) {
      h[j] = chain_seed(nonce, base + j);
      idx[j] = item_index(h[j], n_items);
      r.prefetch(idx[j]);
    }
    for (u32 s = 0; s < L; s++)
      for (int j = 0; j < k; j++) {
        h[j] = mix(h[j], r.read(idx[j]));
        idx[j] = item_index(h[j], n_items);
        r.prefetch(idx[j]);
      }
    for (int j = 0; j < k; j++) {
      if (out) ((u64*)out)[base + j - c0] = h[j];
      y ^= h[j];
    }
  }
  return y;
}

#define CTAIL u64 nonce, u64 c0, u64 C, u32 L, u64 out
#define CRUN(r) return cpu_chains(r, n_items, nonce, c0, C, L, out)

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

extern "C" u64 c_split_remask(REMASK_ARGS, CTAIL) {
  MAKE_REMASK(r);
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

extern "C" u64 c_comp_host(COMP_ARGS, u64 host, u64 n_dev, u64 n_items, CTAIL) {
  CompHost r;
  MAKE_COMP(c);
  r.c = c;
  r.host = (const u64*)host;
  r.n_dev = n_dev;
  CRUN(r);
}

extern "C" int c_threads(void) {
#ifdef _OPENMP
  return omp_get_max_threads();
#else
  return 1;
#endif
}

extern "C" u64 c_comp_masked(COMP_ARGS, u32 seed, u32 rounds, u64 n_items, CTAIL) {
  CompMasked r;
  MAKE_COMP(c);
  r.c = c;
  r.seed = seed;
  r.rounds = rounds;
  CRUN(r);
}

extern "C" void c_decompress(COMP_ARGS, u64 n_items, u64 dst) {
  MAKE_COMP(c);
#pragma omp parallel for schedule(static)
  for (long long i = 0; i < (long long)n_items; i++) {
    Item it = c.read((u64)i);
    for (int j = 0; j < ITEM_U64; j++) ((u64*)dst)[(u64)ITEM_U64 * i + j] = it.w[j];
  }
}

extern "C" void c_mask_apply(u64 buf, u64 n_words, u32 seed, u32 rounds) {
  u32* b = (u32*)buf;
#pragma omp parallel for schedule(static)
  for (long long g = 0; g < (long long)n_words; g++) b[g] ^= mask_word((u64)g, seed, rounds);
}

extern "C" int c_item_u64(void) { return ITEM_U64; }
#endif

// === redteam ===
// A compressed suffix keeps its local codec indices but uses global mask indices.
struct RedteamSplitMasked {
  const u64* dev;
  Comp compressed;
  u64 n_dev;
  u32 seed, rounds;

  HD Item read(u64 i) const {
    if (i < n_dev) return load_item(dev, i);
    Item value = compressed.read(i - n_dev);
    if (rounds) {
      UNROLL
      for (int j = 0; j < ITEM_U64; j++) {
        u64 first = i * (2 * ITEM_U64) + 2 * j;
        value.w[j] ^= (u64)mask_word(first, seed, rounds)
                      | ((u64)mask_word(first + 1, seed, rounds) << 32);
      }
    }
    return value;
  }

  HD void prefetch(u64 i) const {
    if (i < n_dev) PREFETCH(dev + i * ITEM_U64);
    else compressed.prefetch(i - n_dev);
  }

#if defined(__CUDACC__) && ITEM_U64 == 8
  QUARTER(u64 i, u32 q) {
    if (i < n_dev) return load_quarter(dev, i, q);
    ulonglong2 value = compressed.quarter(i - n_dev, q);
    if (rounds) {
      uint4 mask = mask_words4(i * 16 + q * 4, seed, rounds);
      value.x ^= (u64)mask.x | ((u64)mask.y << 32);
      value.y ^= (u64)mask.z | ((u64)mask.w << 32);
    }
    return value;
  }

  HD u64 word(u64 i, u32 word_index) const {
    if (i < n_dev) return LD64(dev + i * 8 + word_index);
    u64 local = i - n_dev;
    const u32* record = compressed.items + local * REC_U32;
    u32 payload = LD32(record + word_index);
    u32 codes = LD32(record + 8 + word_index / 2) >> (16 * (word_index & 1));
    u64 block = local >> compressed.block_shift;
    u64 low = LDRO64(compressed.cb + 2 * block);
    u64 high = LDRO64(compressed.cb + 2 * block + 1);
    u64 value = 0;
    UNROLL
    for (int j = 0; j < 4; j++) {
      u32 packed = (payload >> (8 * j)) & 255u;
      u32 code = (codes >> (4 * j)) & 15u;
      u32 exponent;
      if (code < 15) {
        u64 book = code < 8 ? low : high;
        exponent = (book >> (8 * (code & 7))) & 255u;
      } else {
        exponent = exc_lookup(compressed.exc, compressed.exc_mask, local * 32 + word_index * 4 + j);
      }
      u64 decoded = ((u64)(packed & 128u) << 8) | ((u64)exponent << 7) | (packed & 127u);
      value |= decoded << (16 * j);
    }
    if (rounds) {
      u64 first = i * 16 + word_index * 2;
      value ^= (u64)mask_word(first, seed, rounds) | ((u64)mask_word(first + 1, seed, rounds) << 32);
    }
    return value;
  }

  template <int PartBits>
  HD u32 part(u64 i, u32 part_index) const {
    const int values_per_part = PartBits / 16;
    u32 first = part_index * values_per_part;
    if (i < n_dev) {
      u32 packed = LD32((const u32*)dev + i * 16 + first / 2);
      if (PartBits == 16) return (packed >> (16 * (first & 1))) & 65535u;
      return packed;
    }
    u64 local = i - n_dev;
    const u32* record = compressed.items + local * REC_U32;
    u32 payload = LD32(record + first / 4);
    u32 codes = LD32(record + 8 + first / 8);
    u64 block = local >> compressed.block_shift;
    u64 low = LDRO64(compressed.cb + 2 * block);
    u64 high = LDRO64(compressed.cb + 2 * block + 1);
    u32 value = 0;
    UNROLL
    for (int j = 0; j < values_per_part; j++) {
      u32 index = first + j;
      u32 packed = (payload >> (8 * (index & 3))) & 255u;
      u32 code = (codes >> (4 * (index & 7))) & 15u;
      u32 exponent;
      if (code < 15) {
        u64 book = code < 8 ? low : high;
        exponent = (book >> (8 * (code & 7))) & 255u;
      } else {
        exponent = exc_lookup(compressed.exc, compressed.exc_mask, local * 32 + index);
      }
      u32 decoded = ((packed & 128u) << 8) | (exponent << 7) | (packed & 127u);
      value |= decoded << (16 * j);
    }
    if (rounds) {
      u32 mask = mask_word(i * 16 + first / 2, seed, rounds);
      if (PartBits == 16) mask = (mask >> (16 * (first & 1))) & 65535u;
      value ^= mask;
    }
    return value;
  }
#endif
};

#define REDTEAM_ARGS u64 dev, COMP_ARGS, u64 n_dev, u32 seed, u32 rounds, u64 n_items
#define REDTEAM_READER \
  RedteamSplitMasked reader; \
  MAKE_COMP(compressed); \
  reader.dev = (const u64*)dev; \
  reader.compressed = compressed; \
  reader.n_dev = n_dev; \
  reader.seed = seed; \
  reader.rounds = rounds;

#if defined(__CUDACC__)
extern "C" __global__ void k_redteam_split(REDTEAM_ARGS, TAIL) {
  REDTEAM_READER;
  RUN(reader);
}

#if ITEM_U64 == 8
extern "C" __global__ void k_redteam_split_q4(REDTEAM_ARGS, TAIL) {
  REDTEAM_READER;
  RUNQ(reader);
}

// Keep the rarely used decoder out of the hot raw-load path.
__device__ __noinline__ ulonglong2 redteam_decode_cold(
    RedteamSplitMasked reader, u64 line, u32 quarter) {
  return reader.quarter(line, quarter);
}

struct RedteamColdSplit : RedteamSplitMasked {
  QUARTER(u64 i, u32 q) {
    if (i < n_dev) return load_quarter(dev, i, q);
    return redteam_decode_cold(*this, i, q);
  }
};

extern "C" __global__ void k_redteam_cold_q4(REDTEAM_ARGS, TAIL) {
  RedteamColdSplit reader;
  MAKE_COMP(compressed);
  reader.dev = (const u64*)dev;
  reader.compressed = compressed;
  reader.n_dev = n_dev;
  reader.seed = seed;
  reader.rounds = rounds;
  RUNQ(reader);
}

struct RedteamRawWord {
  const u64* dev;
  HD u64 word(u64 i, u32 word_index) const { return LD64(dev + i * 8 + word_index); }
};

template <class Reader>
__device__ __forceinline__ void redteam_chain8(
    const Reader& reader, u64 n_items, u64 nonce, u64 C, u32 L, u64 out, u64 y) {
  u64 thread = (u64)blockIdx.x * blockDim.x + threadIdx.x;
  u64 chain = thread >> 3;
  u32 lane = threadIdx.x & 7;
  u32 base = threadIdx.x & 24;
  bool active = chain < C;
  u64 hash = active ? chain_seed(nonce, chain) : 0;
  for (u32 step = 0; step < L; step++) {
    u64 value = active ? reader.word(item_index(hash, n_items), lane) : 0;
    UNROLL
    for (int j = 0; j < 8; j++) {
      u64 next = __shfl_sync(0xffffffffu, value, base + j);
      hash = fmix64(hash ^ next);
    }
  }
  if (active && lane == 0 && out) ((u64*)out)[chain] = hash;
  hash = active && lane == 0 ? hash : 0;
  UNROLL
  for (int offset = 16; offset > 0; offset >>= 1) hash ^= __shfl_xor_sync(0xffffffffu, hash, offset);
  if ((threadIdx.x & 31) == 0 && hash) atomicXor((u64*)y, hash);
}

extern "C" __global__ void k_redteam_split8(REDTEAM_ARGS, TAIL) {
  REDTEAM_READER;
  redteam_chain8(reader, n_items, nonce, C, L, out, y);
}

extern "C" __global__ void k_redteam_raw8(u64 dev, u64 n_items, TAIL) {
  RedteamRawWord reader;
  reader.dev = (const u64*)dev;
  redteam_chain8(reader, n_items, nonce, C, L, out, y);
}

struct RedteamRawPart {
  const u32* dev;
  template <int PartBits>
  HD u32 part(u64 i, u32 part_index) const {
    if (PartBits == 16) {
      u32 packed = LD32(dev + i * 16 + part_index / 2);
      return (packed >> (16 * (part_index & 1))) & 65535u;
    }
    return LD32(dev + i * 16 + part_index);
  }
};

template <int Lanes, class Reader>
__device__ __forceinline__ void redteam_chain_wide(
    const Reader& reader, u64 n_items, u64 nonce, u64 C, u32 L, u64 out, u64 y) {
  const int part_bits = 512 / Lanes;
  const int parts_per_word = 64 / part_bits;
  u64 thread = (u64)blockIdx.x * blockDim.x + threadIdx.x;
  u64 chain = thread / Lanes;
  u32 lane = threadIdx.x & (Lanes - 1);
  u32 base = (threadIdx.x & 31) & ~(Lanes - 1);
  bool active = chain < C;
  u64 hash = active ? chain_seed(nonce, chain) : 0;
  for (u32 step = 0; step < L; step++) {
    u32 part = active ? reader.template part<part_bits>(item_index(hash, n_items), lane) : 0;
    UNROLL
    for (int j = 0; j < 8; j++) {
      u64 word = 0;
      UNROLL
      for (int k = 0; k < parts_per_word; k++) {
        u32 next = __shfl_sync(0xffffffffu, part, base + j * parts_per_word + k);
        word |= (u64)next << (part_bits * k);
      }
      hash = fmix64(hash ^ word);
    }
  }
  if (active && lane == 0 && out) ((u64*)out)[chain] = hash;
  hash = active && lane == 0 ? hash : 0;
  UNROLL
  for (int offset = 16; offset > 0; offset >>= 1) hash ^= __shfl_xor_sync(0xffffffffu, hash, offset);
  if ((threadIdx.x & 31) == 0 && hash) atomicXor((u64*)y, hash);
}

extern "C" __global__ void k_redteam_split16(REDTEAM_ARGS, TAIL) {
  REDTEAM_READER;
  redteam_chain_wide<16>(reader, n_items, nonce, C, L, out, y);
}

extern "C" __global__ void k_redteam_split32(REDTEAM_ARGS, TAIL) {
  REDTEAM_READER;
  redteam_chain_wide<32>(reader, n_items, nonce, C, L, out, y);
}

extern "C" __global__ void k_redteam_raw16(u64 dev, u64 n_items, TAIL) {
  RedteamRawPart reader;
  reader.dev = (const u32*)dev;
  redteam_chain_wide<16>(reader, n_items, nonce, C, L, out, y);
}

extern "C" __global__ void k_redteam_raw32(u64 dev, u64 n_items, TAIL) {
  RedteamRawPart reader;
  reader.dev = (const u32*)dev;
  redteam_chain_wide<32>(reader, n_items, nonce, C, L, out, y);
}
#else
extern "C" __global__ void k_redteam_split8(REDTEAM_ARGS, TAIL) {
  REDTEAM_READER;
  RUN(reader);
}

extern "C" __global__ void k_redteam_raw8(u64 dev, u64 n_items, TAIL) {
  Raw reader;
  reader.x = (const u64*)dev;
  RUN(reader);
}

extern "C" __global__ void k_redteam_split16(REDTEAM_ARGS, TAIL) {
  REDTEAM_READER;
  RUN(reader);
}

extern "C" __global__ void k_redteam_split32(REDTEAM_ARGS, TAIL) {
  REDTEAM_READER;
  RUN(reader);
}

extern "C" __global__ void k_redteam_raw16(u64 dev, u64 n_items, TAIL) {
  Raw reader;
  reader.x = (const u64*)dev;
  RUN(reader);
}

extern "C" __global__ void k_redteam_raw32(u64 dev, u64 n_items, TAIL) {
  Raw reader;
  reader.x = (const u64*)dev;
  RUN(reader);
}
#endif
#else
extern "C" u64 c_redteam_split(REDTEAM_ARGS, CTAIL) {
  REDTEAM_READER;
  CRUN(reader);
}

extern "C" u64 c_redteam_split8(REDTEAM_ARGS, CTAIL) {
  REDTEAM_READER;
  CRUN(reader);
}

extern "C" u64 c_redteam_raw8(u64 dev, u64 n_items, CTAIL) {
  Raw reader;
  reader.x = (const u64*)dev;
  CRUN(reader);
}

extern "C" u64 c_redteam_split16(REDTEAM_ARGS, CTAIL) {
  REDTEAM_READER;
  CRUN(reader);
}

extern "C" u64 c_redteam_split32(REDTEAM_ARGS, CTAIL) {
  REDTEAM_READER;
  CRUN(reader);
}

extern "C" u64 c_redteam_raw16(u64 dev, u64 n_items, CTAIL) {
  Raw reader;
  reader.x = (const u64*)dev;
  CRUN(reader);
}

extern "C" u64 c_redteam_raw32(u64 dev, u64 n_items, CTAIL) {
  Raw reader;
  reader.x = (const u64*)dev;
  CRUN(reader);
}
#endif
