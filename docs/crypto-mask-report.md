# Cryptographic mask speed

**Yes for reduced-round ChaCha8:** on the H100 it generates at 124.6% of peak memory bandwidth and streams at 99% of the fast hash’s fused read-and-unmask rate, while RFC 8439 ChaCha20 generates at only 48.9% of peak.

| Generator | GPU | Generation (GB/s) | Share of peak memory BW | Read + unmask (GB/s) |
|---|---|---:|---:|---:|
| mask_word R=1 | NVIDIA H100 80GB HBM3 | 7,382.6 | 220.2% | 3,060.9 |
| ChaCha8 | NVIDIA H100 80GB HBM3 | 4,177.6 | 124.6% | 3,029.7 |
| ChaCha20 | NVIDIA H100 80GB HBM3 | 1,640.7 | 48.9% | 1,610.5 |
| mask_word R=1 | Tesla T4 | 1,389.1 | 434.0% | 269.9 |
| ChaCha8 | Tesla T4 | 662.3 | 206.9% | 264.9 |
| ChaCha20 | Tesla T4 | 242.6 | 75.8% | 235.4 |

Median of five synchronized runs over 4,032 MiB on H100, 1,008 MiB on T4, matching each profile’s full KV byte count. As in `mask_throughput`, generation reduces the mask to a checksum without writing it to memory, so it can exceed 100% of theoretical bandwidth (`mask_vs_hbm`). The fused measurement reads a resident pseudorandom buffer, unmasks it and reduces it in the same pass.

Both GPUs matched the [ChaCha8 256-bit TC1 vectors](https://datatracker.ietf.org/doc/html/draft-strombergson-chacha-test-vectors-01#section-3) and the [ChaCha20 block vector](https://www.rfc-editor.org/rfc/rfc8439#section-2.3.2) byte for byte before timing. Raw timings: [H100 run](../results/crypto-mask/h100-2026-12-05T102125.json) · [T4 run](../results/crypto-mask/t4-2026-12-05T102129.json).
