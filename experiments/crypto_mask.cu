// Each thread generates complete, independently addressable 64-byte IETF ChaCha
// blocks. The key and nonce are runtime data, including in the timed kernels.
using word = unsigned int;

__device__ __forceinline__ void quarter(word& a, word& b, word& c, word& d) {
  a += b;
  d ^= a;
  d = __funnelshift_l(d, d, 16);
  c += d;
  b ^= c;
  b = __funnelshift_l(b, b, 12);
  a += b;
  d ^= a;
  d = __funnelshift_l(d, d, 8);
  c += d;
  b ^= c;
  b = __funnelshift_l(b, b, 7);
}

__device__ __forceinline__ void chacha_block(const word* key_nonce, word counter, word (&state)[16]) {
  const word initial[16] = {
    0x61707865, 0x3320646e, 0x79622d32, 0x6b206574,
    key_nonce[0], key_nonce[1], key_nonce[2], key_nonce[3],
    key_nonce[4], key_nonce[5], key_nonce[6], key_nonce[7],
    counter, key_nonce[8], key_nonce[9], key_nonce[10]
  };
  #pragma unroll
  for (int i = 0; i < 16; ++i) state[i] = initial[i];
  #pragma unroll
  for (int i = 0; i < CHACHA_ROUNDS / 2; ++i) {
    quarter(state[0], state[4], state[8],  state[12]);
    quarter(state[1], state[5], state[9],  state[13]);
    quarter(state[2], state[6], state[10], state[14]);
    quarter(state[3], state[7], state[11], state[15]);
    quarter(state[0], state[5], state[10], state[15]);
    quarter(state[1], state[6], state[11], state[12]);
    quarter(state[2], state[7], state[8],  state[13]);
    quarter(state[3], state[4], state[9],  state[14]);
  }
  #pragma unroll
  for (int i = 0; i < 16; ++i) state[i] += initial[i];
}

extern "C" __global__ void block_vector(const word* key_nonce, word counter, word* output) {
  word state[16];
  chacha_block(key_nonce, counter + threadIdx.x, state);
  #pragma unroll
  for (int i = 0; i < 16; ++i) output[threadIdx.x * 16 + i] = state[i];
}

template<bool read_state>
__device__ __forceinline__ void throughput(const word* key_nonce, word first, word blocks,
                                           const uint4* input, word* checksum) {
  word acc = 0;
  for (word block = blockIdx.x * blockDim.x + threadIdx.x; block < blocks;
       block += gridDim.x * blockDim.x) {
    word mask[16];
    chacha_block(key_nonce, first + block, mask);
    #pragma unroll
    for (int i = 0; i < 16; i += 4) {
      if constexpr (read_state) {
        uint4 data = __ldcs(input + block * 4 + i / 4);
        acc ^= (data.x ^ mask[i]) + (data.y ^ mask[i + 1]) +
               (data.z ^ mask[i + 2]) + (data.w ^ mask[i + 3]);
      } else {
        acc ^= mask[i] ^ mask[i + 1] ^ mask[i + 2] ^ mask[i + 3];
      }
    }
  }
  #pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1)
    acc ^= __shfl_xor_sync(0xffffffffu, acc, offset);
  if ((threadIdx.x & 31) == 0) atomicXor(checksum, acc);
}

extern "C" __global__ void generate(const word* key_nonce, word first, word blocks, word* checksum) {
  throughput<false>(key_nonce, first, blocks, nullptr, checksum);
}

extern "C" __global__ void stream(const word* key_nonce, word first, word blocks,
                                  const uint4* input, word* checksum) {
  throughput<true>(key_nonce, first, blocks, input, checksum);
}
