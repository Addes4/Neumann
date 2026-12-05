"""Isolated experimental GPU readers for codec_lines; no backend registry changes.

Each module appends to backend.SRC and reuses its chain/hash templates. Ordinary
records never consult an exception table. Empty arrays use a null pointer rather
than a dummy allocation. Resident bytes include device()'s minimum allocation;
CuPy pool rounding, shared backend scratch, and module storage are excluded.
"""

import hashlib

import numpy as np

from . import backend
from .methods import Method


CUDA = r"""
struct CompLinesReader {
  const u32* items;
  const u64* cb;
  const u64* raw;
  u32 block_shift;

  HD u64 raw_index(const u32* record) const {
    // A 12-byte record is only 4-byte aligned, even when its base is aligned.
    u32 low = LD32(record);
    u32 high = LD32(record + 1);
    return (u64)low | ((u64)high << 32);
  }

  HD u64 value(u32 packed, u32 code, u64 low, u64 high) const {
    u64 book = code < 8 ? low : high;
    u32 exponent = (u32)((book >> (8 * (code & 7))) & 0xffu);
    return ((u64)(packed & 0x80u) << 8) | ((u64)exponent << 7) | (packed & 0x7fu);
  }

  HD Item read(u64 index) const {
    const u32* record = items + index * REC_U32;
    u32 first_codes = LD32(record + ITEM_VALUES / 4);
    if ((first_codes & 15u) == 15u) return load_item(raw, raw_index(record));
    u32 words[REC_U32];
    UNROLL
    for (int j = 0; j < REC_U32; j++) words[j] = LD32(record + j);
    u64 block = index >> block_shift;
    u64 low = LDRO64(cb + 2 * block);
    u64 high = LDRO64(cb + 2 * block + 1);
    Item result;
    UNROLL
    for (int j = 0; j < ITEM_U64; j++) result.w[j] = 0;
    UNROLL
    for (int j = 0; j < ITEM_VALUES; j++) {
      u32 packed = (words[j >> 2] >> (8 * (j & 3))) & 255u;
      u32 code = (words[ITEM_VALUES / 4 + (j >> 3)] >> (4 * (j & 7))) & 15u;
      result.w[j >> 2] |= value(packed, code, low, high) << (16 * (j & 3));
    }
    return result;
  }

#if ITEM_U64 == 8
  QUARTER(u64 index, u32 quarter_index) {
    const u32* record = items + index * REC_U32;
    if ((LD32(record + ITEM_VALUES / 4) & 15u) == 15u) {
      return load_quarter(raw, raw_index(record), quarter_index);
    }
    u32 packed[2];
    packed[0] = LD32(record + 2 * quarter_index);
    packed[1] = LD32(record + 2 * quarter_index + 1);
    u32 codes = LD32(record + ITEM_VALUES / 4 + quarter_index);
    u64 block = index >> block_shift;
    u64 low = LDRO64(cb + 2 * block);
    u64 high = LDRO64(cb + 2 * block + 1);
    ulonglong2 result = make_ulonglong2(0, 0);
    UNROLL
    for (int j = 0; j < 8; j++) {
      u32 sm = (packed[j >> 2] >> (8 * (j & 3))) & 255u;
      u64 decoded = value(sm, (codes >> (4 * j)) & 15u, low, high);
      if (j < 4) result.x |= decoded << (16 * j);
      else result.y |= decoded << (16 * (j - 4));
    }
    return result;
  }
#else
  HD u32 quarter32(u64 index, u32 quarter_index) const {
    const u32* record = items + index * REC_U32;
    u32 codes = LD32(record + ITEM_VALUES / 4);
    if ((codes & 15u) == 15u) {
      return LD32((const u32*)raw + raw_index(record) * 4 + quarter_index);
    }
    u32 packed = LD32(record + (quarter_index >> 1));
    packed >>= 16 * (quarter_index & 1);
    codes >>= 8 * quarter_index;
    u64 block = index >> block_shift;
    u64 low = LDRO64(cb + 2 * block);
    u64 high = LDRO64(cb + 2 * block + 1);
    return (u32)value(packed & 255u, codes & 15u, low, high)
         | ((u32)value((packed >> 8) & 255u, (codes >> 4) & 15u, low, high) << 16);
  }
#endif
};

#define LINE_ARGS u64 items, u64 cb, u64 raw, u32 block_shift, u64 n_items
#define MAKE_LINES CompLinesReader reader{(const u32*)items, (const u64*)cb, (const u64*)raw, block_shift}

extern "C" __global__ void k_lines(LINE_ARGS, TAIL) {
  MAKE_LINES;
  RUN(reader);
}

#if ITEM_U64 == 2
// The existing q4 template is 64-byte-only. Here each lane supplies four bytes,
// then the unchanged mix/run-chain semantics consume the assembled 16-byte Item.
template <class R>
__device__ __forceinline__ void lines_chain_q4_16(
    const R& reader, u64 n_items, u64 nonce, u64 C, u32 L, u64 out, u64 y) {
  u64 thread = (u64)blockIdx.x * blockDim.x + threadIdx.x;
  u64 chain = thread >> 2;
  u32 quarter_index = threadIdx.x & 3;
  u32 base = threadIdx.x & 28;
  bool active = chain < C;
  u64 hash = active ? chain_seed(nonce, chain) : 0;
  for (u32 step = 0; step < L; step++) {
    u32 word = 0;
    if (active) word = reader.quarter32(item_index(hash, n_items), quarter_index);
    u32 first = __shfl_sync(0xffffffffu, word, base);
    u32 second = __shfl_sync(0xffffffffu, word, base + 1);
    u32 third = __shfl_sync(0xffffffffu, word, base + 2);
    u32 fourth = __shfl_sync(0xffffffffu, word, base + 3);
    Item item;
    item.w[0] = (u64)first | ((u64)second << 32);
    item.w[1] = (u64)third | ((u64)fourth << 32);
    hash = mix(hash, item);
  }
  if (active && quarter_index == 0 && out) ((u64*)out)[chain] = hash;
  hash = active && quarter_index == 0 ? hash : 0;
  UNROLL
  for (int offset = 16; offset > 0; offset >>= 1) {
    hash ^= __shfl_xor_sync(0xffffffffu, hash, offset);
  }
  if ((threadIdx.x & 31) == 0 && hash) atomicXor((u64*)y, hash);
}
#endif

extern "C" __global__ void k_lines_q4(LINE_ARGS, TAIL) {
  MAKE_LINES;
#if ITEM_U64 == 8
  RUNQ(reader);
#else
  lines_chain_q4_16(reader, n_items, nonce, C, L, out, y);
#endif
}

extern "C" __global__ void k_lines_decompress(LINE_ARGS, u64 destination) {
  MAKE_LINES;
  for (u64 index = (u64)blockIdx.x * blockDim.x + threadIdx.x;
       index < n_items; index += (u64)gridDim.x * blockDim.x) {
    Item item = reader.read(index);
    UNROLL
    for (int j = 0; j < ITEM_U64; j++) {
      ((u64*)destination)[index * ITEM_U64 + j] = item.w[j];
    }
  }
}

extern "C" __global__ void k_lines_check(LINE_ARGS, u64 reference, u64 mismatches) {
  MAKE_LINES;
  u64 count = 0;
  for (u64 index = (u64)blockIdx.x * blockDim.x + threadIdx.x;
       index < n_items; index += (u64)gridDim.x * blockDim.x) {
    Item item = reader.read(index);
    bool different = false;
    UNROLL
    for (int j = 0; j < ITEM_U64; j++) {
      different |= item.w[j] != LD64((const u64*)reference + index * ITEM_U64 + j);
    }
    count += different;
  }
  if (count) atomicAdd((u64*)mismatches, count);
}
"""


def source_sha256():
    return hashlib.sha256((backend.SRC + CUDA).encode()).hexdigest()


class LinesModule:
    """Own RawModule, with the ordinary backend used only for allocation/results."""

    def __init__(self, be):
        if be.kind != "gpu" or be.item_bytes not in (16, 64):
            raise ValueError("codec_lines requires a GPU backend with 16- or 64-byte lines")
        self.be = be
        self.module = be.cp.RawModule(
            code=backend.SRC + CUDA,
            options=("--std=c++17", f"-DITEM_U64={be.item_bytes // 8}"),
        )
        names = ["k_lines", "k_lines_q4", "k_lines_decompress", "k_lines_check"]
        self.functions = {name: self.module.get_function(name) for name in names}

    def kernel_info(self):
        return {name: dict(function.attributes) for name, function in self.functions.items()}


class CompLines(Method):
    name, family, variant = "compress_lines", "compress", "whole-line-fallback-scalar"
    notes = "Experimental exact fixed records with whole-line raw fallback; no per-value exception lookup."

    def __init__(self, be, compressed, stride=1, module=None):
        super().__init__(be)
        if compressed.item_bytes != be.item_bytes:
            raise ValueError("compressed item_bytes differs from backend")
        if stride not in (1, 4):
            raise ValueError("codec_lines supports stride 1 or 4")
        self.module = module or LinesModule(be)
        if self.module.be is not be:
            raise ValueError("module belongs to another backend")
        self.stride = stride
        self.n = compressed.n_items
        if stride == 4:
            self.name = "compress_lines_cooperative"
            self.variant = "whole-line-fallback-4-lane"
        addresses = []
        try:
            for array in (compressed.items, compressed.cb, compressed.raw_lines):
                if array.nbytes:
                    buf = self._buf(be.device(array.nbytes))
                    be.upload(buf, array)
                    addresses.append(buf.addr)
                    if be.kind == "gpu":
                        self.resident += max(buf.nbytes, 16)
                    else:
                        self.resident += buf.nbytes
                else:
                    addresses.append(0)
        except Exception:
            self.close()
            raise
        self.args = [
            *[np.uint64(address) for address in addresses],
            np.uint32(compressed.block_shift),
            np.uint64(self.n),
        ]
        self.extra = dict(
            n_fallback=compressed.n_fallback,
            fallback_fraction=compressed.n_fallback / self.n if self.n else 0.0,
            compressed_payload_bytes=compressed.nbytes,
            items_bytes=compressed.items.nbytes,
            codebook_bytes=compressed.cb.nbytes,
            raw_fallback_bytes=compressed.raw_lines.nbytes,
            allocation_padding_bytes=self.resident - compressed.nbytes,
            codec_lines_source_sha256=source_sha256(),
        )

    def launch(self, nonce, chains, length, out=0):
        if self.n == 0 and chains and length:
            raise ValueError("cannot read an empty state")
        be = self.be
        block = be.block_for(chains * self.stride)
        be.last_block = block
        grid = max(1, (chains * self.stride + block - 1) // block)
        tail = (
            np.uint64(nonce), np.uint64(chains), np.uint32(length),
            np.uint32(self.stride), np.uint64(out), np.uint64(be.y.data.ptr),
        )
        name = "k_lines_q4" if self.stride == 4 else "k_lines"
        self.module.functions[name]((grid,), (block,), (*self.args, *tail))

    def answer(self, nonce, chains, length):
        self.launch(nonce, chains, length)
        return self.be.result()

    def decompress(self, destination):
        """Decode into a caller-owned GPU buffer; not part of timed answering."""
        if destination.nbytes < self.n * self.be.item_bytes:
            raise ValueError("destination is too small")
        self.module.functions["k_lines_decompress"](
            self.be._grid(self.n), (self.be.block,),
            (*self.args, np.uint64(destination.addr)),
        )

    def check_equal(self, reference):
        """Compare every decoded byte on GPU, using only an eight-byte counter."""
        if reference.nbytes != self.n * self.be.item_bytes:
            raise ValueError("reference size differs from decoded state")
        counter = self.be.cp.zeros(1, dtype=self.be.cp.uint64)
        self.module.functions["k_lines_check"](
            self.be._grid(self.n), (self.be.block,),
            (*self.args, np.uint64(reference.addr), np.uint64(counter.data.ptr)),
        )
        return int(counter.get()[0]) == 0
