Ceilings (measured): DRAM read 114.4 GB/s, FMA 3544 GFLOP/s, SIMD-group MMA 3640 GFLOP/s. Roof: min(FLOP/byte × DRAM, peak), the peak being the MMA ceiling for rows that dispatch any kernel named `*mma*` (`matmul_mma*`, `attention_mma*`) and the FMA ceiling otherwise; rows with no FLOPs against the bandwidth. µs is the median over runs of each run's median; the last two columns give each run's share and the spread of the run medians. ‡: the runs disagree by more than 1.15x, so the row's share is not a property of the kernel alone (docs/benchmarks.md: placement between processes).

| case | kernels | dtype | FLOP/byte | µs | GB/s | GFLOP/s | roof | share of roof | runs: share of roof | runs max / min |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `batch.attention.ctx128.n1.b16.f32` | `attention_fast_hd64_g3_vb8_r1` | f32 | 1.47 | 37.8 | 85.1 | 124.7 | 168 GFLOP/s | 74% | 74–74% | 1.00 |
| `batch.attention.ctx128.n1.b2.f32` | `attention_fast_hd64_g3_vb8_r1` + `attention_combine_hd64_g3` | f32 | 1.47 | 11.5 | 35.1 | 51.5 | 168 GFLOP/s | 31% | 31–31% | 1.01 |
| `batch.attention.ctx128.n1.b32.f32` | `attention_fast_hd64_g3_vb8_r1` | f32 | 1.47 | 71.0 | 90.7 | 132.9 | 168 GFLOP/s | 79% | 43–80% | 1.85 ‡ |
| `batch.attention.ctx128.n1.b4.f32` | `attention_fast_hd64_g3_vb8_r1` + `attention_combine_hd64_g3` | f32 | 1.47 | 16.8 | 48.0 | 70.3 | 168 GFLOP/s | 42% | 17–42% | 2.41 ‡ |
| `batch.attention.ctx128.n1.b8.f32` | `attention_fast_hd64_g3_vb8_r1` + `attention_combine_hd64_g3` | f32 | 1.47 | 31.0 | 51.8 | 76.0 | 168 GFLOP/s | 45% | 40–62% | 1.57 ‡ |
| `chunk.attention.ctx2048.n128.f32` | `attention_mma_hd64` | f32 | 156.67 | 315.2 | 11.8 | 1857.0 | 3640 GFLOP/s | 51% | 51–51% | 1.01 |
| `chunk.attention.ctx2048.n16.f32` | `attention_fast_hd64_g3_vb8_r2` | f32 | 23.36 | 155.2 | 20.8 | 484.7 | 2674 GFLOP/s | 18% | 18–18% | 1.00 |
| `chunk.attention.ctx2048.n32.f32` | `attention_mma_hd64` | f32 | 45.50 | 206.2 | 16.0 | 726.8 | 3640 GFLOP/s | 20% | 20–20% | 1.01 |
| `chunk.attention.ctx2048.n4.f32` | `attention_fast_hd64_g3_vb8_r1` + `attention_combine_hd64_g3` | f32 | 5.96 | 48.1 | 65.8 | 392.4 | 682 GFLOP/s | 58% | 57–58% | 1.01 |
| `chunk.attention.ctx2048.n64.f32` | `attention_mma_hd64` | f32 | 86.42 | 195.3 | 17.6 | 1523.0 | 3640 GFLOP/s | 42% | 18–42% | 2.31 ‡ |
| `chunk.attention.ctx512.n128.f32` | `attention_mma_hd64` | f32 | 96.11 | 78.9 | 17.4 | 1676.0 | 3640 GFLOP/s | 46% | 36–46% | 1.30 ‡ |
| `chunk.attention.ctx512.n16.f32` | `attention_fast_hd64_g3_vb8_r2` | f32 | 21.62 | 49.6 | 17.4 | 375.2 | 2474 GFLOP/s | 15% | 15–15% | 1.00 |
| `chunk.attention.ctx512.n32.f32` | `attention_mma_hd64` | f32 | 39.20 | 55.3 | 16.9 | 661.5 | 3640 GFLOP/s | 18% | 16–20% | 1.25 ‡ |
| `chunk.attention.ctx512.n4.f32` | `attention_fast_hd64_g3_vb8_r1` + `attention_combine_hd64_g3` | f32 | 5.85 | 18.1 | 44.4 | 259.4 | 669 GFLOP/s | 39% | 38–39% | 1.05 |
| `chunk.attention.ctx512.n64.f32` | `attention_mma_hd64` | f32 | 65.52 | 77.9 | 13.9 | 909.4 | 3640 GFLOP/s | 25% | 23–30% | 1.31 ‡ |
| `decode.attention.ctx128.n1.f32` | `attention_fast_hd64_g3_vb8_r1` + `attention_combine_hd64_g3` | f32 | 1.47 | 10.6 | 18.9 | 27.8 | 168 GFLOP/s | 17% | 17–17% | 1.00 |
| `decode.attention.ctx2048.n1.f32` | `attention_fast_hd64_g3_vb8_r1` + `attention_combine_hd64_g3` | f32 | 1.50 | 41.8 | 75.4 | 112.9 | 171 GFLOP/s | 66% | 66–66% | 1.00 |
| `decode.attention.ctx512.n1.f32` | `attention_fast_hd64_g3_vb8_r1` + `attention_combine_hd64_g3` | f32 | 1.49 | 16.3 | 48.4 | 72.2 | 171 GFLOP/s | 42% | 42–42% | 1.01 |
| `prefill.attention.ctx128.n128.f32` | `attention_mma_hd64` | f32 | 24.19 | 20.3 | 38.7 | 935.8 | 2768 GFLOP/s | 34% | 34–34% | 1.01 |
| `prefill.attention.ctx16.n16.f32` | `attention_mma_hd64` | f32 | 3.19 | 6.6 | 14.9 | 47.4 | 365 GFLOP/s | 13% | 13–13% | 1.00 |
| `prefill.attention.ctx256.n256.f32` | `attention_mma_hd64` | f32 | 48.19 | 76.2 | 20.6 | 994.7 | 3640 GFLOP/s | 27% | 27–29% | 1.09 |
| `prefill.attention.ctx512.n512.f32` | `attention_mma_hd64` | f32 | 96.19 | 157.5 | 20.0 | 1921.0 | 3640 GFLOP/s | 53% | 53–53% | 1.01 |
| `prefill.attention.ctx64.n64.f32` | `attention_mma_hd64` | f32 | 12.19 | 12.4 | 31.6 | 385.7 | 1395 GFLOP/s | 28% | 10–29% | 3.00 ‡ |
| `batch.down_proj.m2.bf16` | `matvec_add_bf16_m2` | bf16 | 1.98 | 19.2 | 93.5 | 184.7 | 226 GFLOP/s | 82% | 81–82% | 1.01 |
| `batch.down_proj.m2.f32` | `matvec_add_f32_m2` | f32 | 0.99 | 36.1 | 98.6 | 98.0 | 114 GFLOP/s | 86% | 80–86% | 1.07 |
| `batch.down_proj.m2.q8_0` | `matvec_add_q8_0_m2` | q8_0 | 3.68 | 14.4 | 66.7 | 245.6 | 421 GFLOP/s | 58% | 22–71% | 3.22 ‡ |
| `batch.down_proj.m4.bf16` | `matvec_add_bf16_m4` | bf16 | 3.91 | 24.2 | 75.0 | 292.8 | 447 GFLOP/s | 66% | 55–69% | 1.26 ‡ |
| `batch.down_proj.m4.f32` | `matvec_add_f32_m4` | f32 | 1.98 | 39.8 | 89.9 | 177.7 | 226 GFLOP/s | 79% | 68–81% | 1.19 ‡ |
| `batch.down_proj.m4.q8_0` | `matvec_add_q8_0_m4` | q8_0 | 7.20 | 40.7 | 24.1 | 173.9 | 824 GFLOP/s | 21% | 19–49% | 2.65 ‡ |
| `batch.down_proj.m8.bf16` | `matvec_add_bf16_m8` | bf16 | 7.63 | 37.1 | 50.0 | 381.3 | 873 GFLOP/s | 44% | 26–56% | 2.21 ‡ |
| `batch.down_proj.m8.f32` | `matvec_add_f32_m8` | f32 | 3.91 | 42.8 | 84.7 | 330.7 | 447 GFLOP/s | 74% | 73–74% | 1.01 |
| `batch.down_proj.m8.q8_0` | `matvec_add_q8_0_m8` | q8_0 | 13.80 | 26.8 | 38.3 | 528.8 | 1579 GFLOP/s | 33% | 33–34% | 1.00 |
| `batch.lm_head.m2.bf16` | `matvec_fast_bf16_m2` | bf16 | 1.99 | 531.2 | 107.4 | 213.2 | 227 GFLOP/s | 94% | 93–94% | 1.01 |
| `batch.lm_head.m2.f32` | `matvec_fast_f32_m2` | f32 | 1.00 | 1057.7 | 107.4 | 107.1 | 114 GFLOP/s | 94% | 94–94% | 1.00 |
| `batch.lm_head.m2.q8_0` | `matvec_fast_q8_0_m2` | q8_0 | 3.72 | 277.7 | 109.8 | 407.8 | 425 GFLOP/s | 96% | 91–96% | 1.06 |
| `batch.lm_head.m4.bf16` | `matvec_fast_bf16_m4` | bf16 | 3.94 | 549.8 | 104.4 | 412.0 | 451 GFLOP/s | 91% | 81–92% | 1.12 |
| `batch.lm_head.m4.f32` | `matvec_fast_f32_m4` | f32 | 1.99 | 1082.3 | 105.4 | 209.3 | 227 GFLOP/s | 92% | 92–92% | 1.00 |
| `batch.lm_head.m4.q8_0` | `matvec_fast_q8_0_m4` | q8_0 | 7.34 | 512.9 | 60.2 | 441.6 | 839 GFLOP/s | 53% | 23–53% | 2.34 ‡ |
| `batch.o_proj.m2.bf16` | `matvec_add_bf16_m2` | bf16 | 1.96 | 12.1 | 56.0 | 109.9 | 224 GFLOP/s | 49% | 34–58% | 1.73 ‡ |
| `batch.o_proj.m2.f32` | `matvec_add_f32_m2` | f32 | 0.99 | 15.0 | 89.5 | 88.6 | 113 GFLOP/s | 78% | 52–78% | 1.50 ‡ |
| `batch.o_proj.m2.q8_0` | `matvec_add_q8_0_m2` | q8_0 | 3.63 | 6.6 | 55.6 | 201.7 | 415 GFLOP/s | 49% | 49–49% | 1.00 |
| `batch.o_proj.m4.bf16` | `matvec_add_bf16_m4` | bf16 | 3.84 | 10.5 | 66.0 | 253.8 | 440 GFLOP/s | 58% | 47–58% | 1.23 ‡ |
| `batch.o_proj.m4.f32` | `matvec_add_f32_m4` | f32 | 1.96 | 22.3 | 60.7 | 119.0 | 224 GFLOP/s | 53% | 53–73% | 1.37 ‡ |
| `batch.o_proj.m4.q8_0` | `matvec_add_q8_0_m4` | q8_0 | 6.99 | 8.4 | 45.2 | 315.9 | 800 GFLOP/s | 40% | 39–40% | 1.00 |
| `batch.o_proj.m8.bf16` | `matvec_add_bf16_m8` | bf16 | 7.39 | 18.7 | 38.5 | 284.7 | 846 GFLOP/s | 34% | 34–34% | 1.00 |
| `batch.o_proj.m8.f32` | `matvec_add_f32_m8` | f32 | 3.84 | 32.0 | 43.2 | 166.0 | 440 GFLOP/s | 38% | 18–40% | 2.24 ‡ |
| `batch.o_proj.m8.q8_0` | `matvec_add_q8_0_m8` | q8_0 | 13.03 | 17.5 | 23.3 | 303.6 | 1491 GFLOP/s | 20% | 14–22% | 1.53 ‡ |
| `batch.qkv.m2.bf16` | `matvec_fast_bf16_m2` | bf16 | 1.98 | 13.0 | 86.3 | 170.8 | 226 GFLOP/s | 75% | 58–76% | 1.31 ‡ |
| `batch.qkv.m2.f32` | `matvec_fast_f32_m2` | f32 | 0.99 | 25.1 | 88.7 | 88.2 | 114 GFLOP/s | 78% | 77–79% | 1.03 |
| `batch.qkv.m2.q8_0` | `matvec_fast_q8_0_m2` | q8_0 | 3.69 | 8.5 | 70.5 | 260.0 | 422 GFLOP/s | 62% | 61–62% | 1.01 |
| `batch.qkv.m4.bf16` | `matvec_fast_bf16_m4` | bf16 | 3.91 | 14.8 | 76.6 | 299.9 | 448 GFLOP/s | 67% | 59–68% | 1.16 ‡ |
| `batch.qkv.m4.f32` | `matvec_fast_f32_m4` | f32 | 1.98 | 31.8 | 70.3 | 139.0 | 226 GFLOP/s | 61% | 60–79% | 1.31 ‡ |
| `batch.qkv.m4.q8_0` | `matvec_fast_q8_0_m4` | q8_0 | 7.23 | 10.7 | 57.4 | 414.7 | 827 GFLOP/s | 50% | 49–50% | 1.03 |
| `batch.qkv.m8.bf16` | `matvec_fast_bf16_m8` | bf16 | 7.66 | 34.8 | 33.2 | 254.0 | 876 GFLOP/s | 29% | 29–29% | 1.01 |
| `batch.qkv.m8.f32` | `matvec_fast_f32_m8` | f32 | 3.91 | 149.9 | 15.1 | 59.0 | 448 GFLOP/s | 13% | 12–49% | 4.17 ‡ |
| `batch.qkv.m8.q8_0` | `matvec_fast_q8_0_m8` | q8_0 | 13.90 | 28.2 | 22.6 | 314.0 | 1590 GFLOP/s | 20% | 15–20% | 1.36 ‡ |
| `batch.swiglu.m2.bf16` | `matvec_swiglu_bf16_m2` | bf16 | 1.99 | 37.9 | 93.7 | 186.9 | 228 GFLOP/s | 82% | 79–85% | 1.08 |
| `batch.swiglu.m2.f32` | `matvec_swiglu_f32_m2` | f32 | 1.00 | 69.6 | 101.9 | 101.9 | 114 GFLOP/s | 89% | 89–89% | 1.01 |
| `batch.swiglu.m2.q8_0` | `matvec_swiglu_q8_0_m2` | q8_0 | 3.74 | 71.5 | 26.5 | 99.2 | 428 GFLOP/s | 23% | 23–59% | 2.56 ‡ |
| `batch.swiglu.m4.bf16` | `matvec_swiglu_bf16_m4` | bf16 | 3.97 | 118.4 | 30.2 | 119.8 | 454 GFLOP/s | 26% | 21–51% | 2.45 ‡ |
| `batch.swiglu.m4.f32` | `matvec_swiglu_f32_m4` | f32 | 1.99 | 75.9 | 93.7 | 187.0 | 228 GFLOP/s | 82% | 74–82% | 1.11 |
| `batch.swiglu.m4.q8_0` | `matvec_swiglu_q8_0_m4` | q8_0 | 7.41 | 28.0 | 68.3 | 506.6 | 848 GFLOP/s | 60% | 59–60% | 1.02 |
| `decode.down_proj.m1.bf16` | `matvec_add_bf16_m1` | bf16 | 0.99 | 19.0 | 93.6 | 93.1 | 114 GFLOP/s | 82% | 82–83% | 1.01 |
| `decode.down_proj.m1.f32` | `matvec_add_f32_m1` | f32 | 0.50 | 36.1 | 98.2 | 49.0 | 57 GFLOP/s | 86% | 86–86% | 1.00 |
| `decode.down_proj.m1.q8_0` | `matvec_add_q8_0_m1` | q8_0 | 1.86 | 11.1 | 85.6 | 159.4 | 213 GFLOP/s | 75% | 75–75% | 1.00 |
| `decode.lm_head.m1.bf16` | `matvec_fast_bf16_m1` | bf16 | 1.00 | 527.4 | 107.7 | 107.4 | 114 GFLOP/s | 94% | 94–94% | 1.01 |
| `decode.lm_head.m1.f32` | `matvec_fast_f32_m1` | f32 | 0.50 | 1076.2 | 105.4 | 52.6 | 57 GFLOP/s | 92% | 92–93% | 1.01 |
| `decode.lm_head.m1.q8_0` | `matvec_fast_q8_0_m1` | q8_0 | 1.87 | 274.5 | 110.3 | 206.3 | 214 GFLOP/s | 96% | 96–96% | 1.00 |
| `decode.o_proj.m1.bf16` | `matvec_add_bf16_m1` | bf16 | 0.99 | 9.2 | 73.1 | 72.4 | 113 GFLOP/s | 64% | 63–72% | 1.14 |
| `decode.o_proj.m1.f32` | `matvec_add_f32_m1` | f32 | 0.50 | 14.4 | 92.7 | 46.2 | 57 GFLOP/s | 81% | 81–81% | 1.00 |
| `decode.o_proj.m1.q8_0` | `matvec_add_q8_0_m1` | q8_0 | 1.85 | 5.8 | 62.0 | 114.6 | 211 GFLOP/s | 54% | 54–54% | 1.00 |
| `decode.qkv.m1.bf16` | `matvec_fast_bf16_m1` | bf16 | 0.99 | 15.1 | 73.8 | 73.4 | 114 GFLOP/s | 65% | 51–80% | 1.57 ‡ |
| `decode.qkv.m1.f32` | `matvec_fast_f32_m1` | f32 | 0.50 | 24.9 | 89.1 | 44.4 | 57 GFLOP/s | 78% | 78–78% | 1.00 |
| `decode.qkv.m1.q8_0` | `matvec_fast_q8_0_m1` | q8_0 | 1.86 | 7.8 | 76.5 | 142.4 | 213 GFLOP/s | 67% | 50–67% | 1.33 ‡ |
| `decode.swiglu.m1.bf16` | `matvec_swiglu_bf16_m1` | bf16 | 1.00 | 35.2 | 100.7 | 100.7 | 114 GFLOP/s | 88% | 86–88% | 1.03 |
| `decode.swiglu.m1.f32` | `matvec_swiglu_f32_m1` | f32 | 0.50 | 68.9 | 102.9 | 51.5 | 57 GFLOP/s | 90% | 90–90% | 1.00 |
| `decode.swiglu.m1.q8_0` | `matvec_swiglu_q8_0_m1` | q8_0 | 1.88 | 20.6 | 91.9 | 172.6 | 215 GFLOP/s | 80% | 65–83% | 1.28 ‡ |
| `batch.down_proj.m16.bf16` | `matmul_mma_add_bf16_32x32` | bf16 | 14.59 | 83.2 | 23.3 | 340.2 | 1669 GFLOP/s | 20% | 20–20% | 1.00 |
| `batch.down_proj.m16.f32` | `matmul_mma_add_f32_32x32` | f32 | 7.63 | 91.2 | 40.7 | 310.6 | 873 GFLOP/s | 36% | 35–36% | 1.01 |
| `batch.down_proj.m16.q8_0` | `matmul_mma_add_q8_0_32x32` | q8_0 | 25.47 | 69.4 | 16.0 | 407.9 | 2914 GFLOP/s | 14% | 14–14% | 1.00 |
| `batch.down_proj.m32.bf16` | `matmul_mma_add_bf16_32x32` | bf16 | 26.80 | 101.0 | 20.9 | 560.8 | 3067 GFLOP/s | 18% | 18–19% | 1.03 |
| `batch.down_proj.m32.f32` | `matmul_mma_add_f32_32x32` | f32 | 14.59 | 108.1 | 35.9 | 523.9 | 1669 GFLOP/s | 31% | 31–32% | 1.01 |
| `batch.down_proj.m32.q8_0` | `matmul_mma_add_q8_0_32x32` | q8_0 | 44.11 | 84.9 | 15.1 | 667.1 | 3640 GFLOP/s | 18% | 18–18% | 1.00 |
| `batch.lm_head.m16.bf16` | `matmul_mma_bf16_32x32` | bf16 | 15.15 | 877.5 | 68.2 | 1032.0 | 1733 GFLOP/s | 60% | 59–60% | 1.01 |
| `batch.lm_head.m16.f32` | `matmul_mma_f32_32x32` | f32 | 7.78 | 1104.2 | 105.4 | 820.5 | 890 GFLOP/s | 92% | 91–92% | 1.02 |
| `batch.lm_head.m16.q8_0` | `matmul_mma_q8_0_32x32` | q8_0 | 27.24 | 837.6 | 39.7 | 1082.0 | 3117 GFLOP/s | 35% | 35–35% | 1.00 |
| `batch.lm_head.m32.bf16` | `matmul_mma_bf16_32x32` | bf16 | 28.77 | 942.9 | 66.8 | 1922.0 | 3292 GFLOP/s | 58% | 48–59% | 1.23 ‡ |
| `batch.lm_head.m32.f32` | `matmul_mma_f32_32x32` | f32 | 15.15 | 1191.2 | 100.4 | 1521.0 | 1733 GFLOP/s | 88% | 83–88% | 1.06 |
| `batch.lm_head.m32.q8_0` | `matmul_mma_q8_0_32x32` | q8_0 | 49.72 | 880.5 | 41.4 | 2058.0 | 3640 GFLOP/s | 57% | 57–57% | 1.01 |
| `batch.lm_head.m8.bf16` | `matmul_mma_bf16_32x32` | bf16 | 7.78 | 850.2 | 68.5 | 532.8 | 890 GFLOP/s | 60% | 42–60% | 1.42 ‡ |
| `batch.lm_head.m8.f32` | `matmul_mma_f32_32x32` | f32 | 3.94 | 1067.3 | 107.6 | 424.4 | 451 GFLOP/s | 94% | 94–94% | 1.00 |
| `batch.lm_head.m8.q8_0` | `matmul_mma_q8_0_32x32` | q8_0 | 14.30 | 816.6 | 38.8 | 554.7 | 1637 GFLOP/s | 34% | 34–34% | 1.00 |
| `batch.o_proj.m16.bf16` | `matmul_mma_add_bf16_32x32` | bf16 | 13.73 | 34.5 | 22.4 | 307.7 | 1571 GFLOP/s | 20% | 20–20% | 1.00 |
| `batch.o_proj.m16.f32` | `matmul_mma_add_f32_32x32` | f32 | 7.39 | 71.6 | 20.1 | 148.4 | 846 GFLOP/s | 18% | 16–37% | 2.39 ‡ |
| `batch.o_proj.m16.q8_0` | `matmul_mma_add_q8_0_32x32` | q8_0 | 22.95 | 29.0 | 16.0 | 366.3 | 2626 GFLOP/s | 14% | 14–14% | 1.03 |
| `batch.o_proj.m32.bf16` | `matmul_mma_add_bf16_32x32` | bf16 | 24.02 | 41.2 | 21.5 | 515.7 | 2749 GFLOP/s | 19% | 19–19% | 1.01 |
| `batch.o_proj.m32.f32` | `matmul_mma_add_f32_32x32` | f32 | 13.73 | 47.3 | 32.8 | 449.8 | 1571 GFLOP/s | 29% | 14–33% | 2.38 ‡ |
| `batch.o_proj.m32.q8_0` | `matmul_mma_add_q8_0_32x32` | q8_0 | 37.04 | 35.8 | 16.0 | 593.0 | 3640 GFLOP/s | 16% | 16–16% | 1.00 |
| `batch.qkv.m16.bf16` | `matmul_mma_bf16_32x32` | bf16 | 14.69 | 35.4 | 34.0 | 499.3 | 1681 GFLOP/s | 30% | 30–30% | 1.00 |
| `batch.qkv.m16.f32` | `matmul_mma_f32_32x32` | f32 | 7.66 | 38.1 | 60.6 | 463.9 | 876 GFLOP/s | 53% | 43–53% | 1.23 ‡ |
| `batch.qkv.m16.q8_0` | `matmul_mma_q8_0_32x32` | q8_0 | 25.80 | 29.5 | 23.2 | 599.8 | 2952 GFLOP/s | 20% | 20–20% | 1.01 |
| `batch.qkv.m32.bf16` | `matmul_mma_bf16_32x32` | bf16 | 27.17 | 41.3 | 31.6 | 857.9 | 3109 GFLOP/s | 28% | 28–28% | 1.01 |
| `batch.qkv.m32.f32` | `matmul_mma_f32_32x32` | f32 | 14.69 | 47.3 | 50.9 | 748.1 | 1681 GFLOP/s | 44% | 38–45% | 1.18 ‡ |
| `batch.qkv.m32.q8_0` | `matmul_mma_q8_0_32x32` | q8_0 | 45.13 | 35.7 | 21.9 | 990.1 | 3640 GFLOP/s | 27% | 27–27% | 1.01 |
| `batch.swiglu.m16.bf16` | `matmul_mma_bf16_32x32` + `matmul_mma_bf16_32x32` + `silu_mul_fast` | bf16 | 15.44 | 81.5 | 45.1 | 696.5 | 1767 GFLOP/s | 39% | 39–39% | 1.00 |
| `batch.swiglu.m16.f32` | `matmul_mma_f32_32x32` + `matmul_mma_f32_32x32` + `silu_mul_fast` | f32 | 7.87 | 304.0 | 23.7 | 186.7 | 900 GFLOP/s | 21% | 20–68% | 3.34 ‡ |
| `batch.swiglu.m16.q8_0` | `matmul_mma_q8_0_32x32` + `matmul_mma_q8_0_32x32` + `silu_mul_fast` | q8_0 | 28.16 | 76.7 | 26.3 | 739.9 | 3222 GFLOP/s | 23% | 23–23% | 1.01 |
| `batch.swiglu.m32.bf16` | `matmul_mma_bf16_32x32` + `matmul_mma_bf16_32x32` + `silu_mul_fast` | bf16 | 29.79 | 90.2 | 42.2 | 1258.0 | 3409 GFLOP/s | 37% | 37–37% | 1.01 |
| `batch.swiglu.m32.f32` | `matmul_mma_f32_32x32` + `matmul_mma_f32_32x32` + `silu_mul_fast` | f32 | 15.44 | 139.4 | 52.7 | 814.4 | 1767 GFLOP/s | 46% | 44–61% | 1.37 ‡ |
| `batch.swiglu.m32.q8_0` | `matmul_mma_q8_0_32x32` + `matmul_mma_q8_0_32x32` + `silu_mul_fast` | q8_0 | 52.78 | 79.8 | 26.9 | 1422.0 | 3640 GFLOP/s | 39% | 39–39% | 1.01 |
| `batch.swiglu.m8.bf16` | `matmul_mma_bf16_32x32` + `matmul_mma_bf16_32x32` + `silu_mul_fast` | bf16 | 7.87 | 78.7 | 45.8 | 360.6 | 900 GFLOP/s | 40% | 40–43% | 1.07 |
| `batch.swiglu.m8.f32` | `matmul_mma_f32_32x32` + `matmul_mma_f32_32x32` + `silu_mul_fast` | f32 | 3.97 | 87.7 | 81.5 | 323.6 | 454 GFLOP/s | 71% | 70–72% | 1.03 |
| `batch.swiglu.m8.q8_0` | `matmul_mma_q8_0_32x32` + `matmul_mma_q8_0_32x32` + `silu_mul_fast` | q8_0 | 14.57 | 74.5 | 26.1 | 380.7 | 1667 GFLOP/s | 23% | 23–23% | 1.01 |
| `prefill.down_proj.m128.bf16` | `matmul_mma_add_bf16_64x32` | bf16 | 72.02 | 148.1 | 21.2 | 1530.0 | 3640 GFLOP/s | 42% | 42–42% | 1.01 |
| `prefill.down_proj.m128.f32` | `matmul_mma_add_f32_64x32` | f32 | 46.09 | 152.3 | 32.3 | 1487.0 | 3640 GFLOP/s | 41% | 41–41% | 1.00 |
| `prefill.down_proj.m128.q8_0` | `matmul_mma_add_q8_0_64x32` | q8_0 | 97.81 | 132.0 | 17.5 | 1716.0 | 3640 GFLOP/s | 47% | 46–47% | 1.02 |
| `prefill.down_proj.m512.bf16` | `matmul_mma_add_bf16_64x64` | bf16 | 124.58 | 450.0 | 16.2 | 2014.0 | 3640 GFLOP/s | 55% | 55–55% | 1.00 |
| `prefill.down_proj.m512.f32` | `matmul_mma_add_f32_64x64` | f32 | 100.21 | 449.7 | 20.1 | 2015.0 | 3640 GFLOP/s | 55% | 55–55% | 1.00 |
| `prefill.down_proj.m512.q8_0` | `matmul_mma_add_q8_0_64x64` | q8_0 | 140.61 | 435.3 | 14.8 | 2082.0 | 3640 GFLOP/s | 57% | 57–57% | 1.00 |
| `prefill.o_proj.m128.bf16` | `matmul_mma_add_bf16_64x32` | bf16 | 54.90 | 63.0 | 24.6 | 1349.0 | 3640 GFLOP/s | 37% | 37–37% | 1.00 |
| `prefill.o_proj.m128.f32` | `matmul_mma_add_f32_64x32` | f32 | 38.43 | 63.8 | 34.7 | 1332.0 | 3640 GFLOP/s | 37% | 37–37% | 1.01 |
| `prefill.o_proj.m128.q8_0` | `matmul_mma_add_q8_0_64x32` | q8_0 | 68.71 | 55.2 | 22.4 | 1540.0 | 3640 GFLOP/s | 42% | 40–42% | 1.05 |
| `prefill.o_proj.m512.bf16` | `matmul_mma_add_bf16_64x64` | bf16 | 80.91 | 192.0 | 21.9 | 1771.0 | 3640 GFLOP/s | 49% | 48–50% | 1.04 |
| `prefill.o_proj.m512.f32` | `matmul_mma_add_f32_64x64` | f32 | 69.88 | 192.5 | 25.3 | 1766.0 | 3640 GFLOP/s | 49% | 36–49% | 1.35 ‡ |
| `prefill.o_proj.m512.q8_0` | `matmul_mma_add_q8_0_64x64` | q8_0 | 87.38 | 181.5 | 21.4 | 1873.0 | 3640 GFLOP/s | 51% | 51–51% | 1.00 |
| `prefill.qkv.m128.bf16` | `matmul_mma_bf16_64x32` | bf16 | 74.81 | 99.2 | 19.1 | 1427.0 | 3640 GFLOP/s | 39% | 39–39% | 1.01 |
| `prefill.qkv.m128.f32` | `matmul_mma_f32_64x32` | f32 | 47.21 | 102.8 | 29.2 | 1378.0 | 3640 GFLOP/s | 38% | 38–39% | 1.04 |
| `prefill.qkv.m128.q8_0` | `matmul_mma_q8_0_64x32` | q8_0 | 103.03 | 89.6 | 15.3 | 1579.0 | 3640 GFLOP/s | 43% | 43–43% | 1.00 |
| `prefill.qkv.m512.bf16` | `matmul_mma_bf16_64x64` | bf16 | 133.18 | 267.7 | 15.9 | 2115.0 | 3640 GFLOP/s | 58% | 58–59% | 1.01 |
| `prefill.qkv.m512.f32` | `matmul_mma_f32_64x64` | f32 | 105.69 | 274.5 | 19.5 | 2063.0 | 3640 GFLOP/s | 57% | 57–57% | 1.01 |
| `prefill.qkv.m512.q8_0` | `matmul_mma_q8_0_64x64` | q8_0 | 151.67 | 244.5 | 15.3 | 2316.0 | 3640 GFLOP/s | 64% | 64–64% | 1.00 |
| `prefill.swiglu.m128.bf16` | `matmul_mma_bf16_64x32` + `matmul_mma_bf16_64x32` + `silu_mul_fast` | bf16 | 98.26 | 249.4 | 18.5 | 1820.0 | 3640 GFLOP/s | 50% | 48–50% | 1.04 |
| `prefill.swiglu.m128.f32` | `matmul_mma_f32_64x32` + `matmul_mma_f32_64x32` + `silu_mul_fast` | f32 | 55.64 | 259.2 | 31.5 | 1751.0 | 3640 GFLOP/s | 48% | 48–48% | 1.01 |
| `prefill.swiglu.m128.q8_0` | `matmul_mma_q8_0_64x32` + `matmul_mma_q8_0_64x32` + `silu_mul_fast` | q8_0 | 153.29 | 248.0 | 11.9 | 1830.0 | 3640 GFLOP/s | 50% | 50–50% | 1.00 |
| `prefill.swiglu.m512.bf16` | `matmul_mma_bf16_64x64` + `matmul_mma_bf16_64x64` + `silu_mul_fast` | bf16 | 230.90 | 881.1 | 8.9 | 2061.0 | 3640 GFLOP/s | 57% | 56–57% | 1.01 |
| `prefill.swiglu.m512.f32` | `matmul_mma_f32_64x64` + `matmul_mma_f32_64x64` + `silu_mul_fast` | f32 | 159.24 | 887.6 | 12.8 | 2046.0 | 3640 GFLOP/s | 56% | 56–56% | 1.00 |
| `prefill.swiglu.m512.q8_0` | `matmul_mma_q8_0_64x64` + `matmul_mma_q8_0_64x64` + `silu_mul_fast` | q8_0 | 292.63 | 868.5 | 7.1 | 2091.0 | 3640 GFLOP/s | 57% | 57–57% | 1.00 |
| `batch.embedding.m16.bf16` | `embedding_fast_bf16` | bf16 | 0.00 | 1.7 | 33.4 | 0.0 | 114.4 GB/s | 29% | 29–30% | 1.02 |
| `batch.embedding.m16.f32` | `embedding_fast_f32` | f32 | 0.00 | 1.9 | 38.0 | 0.0 | 114.4 GB/s | 33% | 33–34% | 1.04 |
| `batch.embedding.m16.q8_0` | `embedding_fast_q8_0` | q8_0 | 0.00 | 2.3 | 20.0 | 0.0 | 114.4 GB/s | 17% | 16–19% | 1.19 ‡ |
| `batch.embedding.m2.bf16` | `embedding_fast_bf16` | bf16 | 0.00 | 1.4 | 5.0 | 0.0 | 114.4 GB/s | 4% | 2–5% | 2.19 ‡ |
| `batch.embedding.m2.f32` | `embedding_fast_f32` | f32 | 0.00 | 1.9 | 4.8 | 0.0 | 114.4 GB/s | 4% | 4–4% | 1.04 |
| `batch.embedding.m2.q8_0` | `embedding_fast_q8_0` | q8_0 | 0.00 | 1.4 | 4.1 | 0.0 | 114.4 GB/s | 4% | 4–4% | 1.08 |
| `batch.embedding.m32.bf16` | `embedding_fast_bf16` | bf16 | 0.00 | 2.3 | 47.4 | 0.0 | 114.4 GB/s | 41% | 34–49% | 1.45 ‡ |
| `batch.embedding.m32.f32` | `embedding_fast_f32` | f32 | 0.00 | 2.6 | 57.2 | 0.0 | 114.4 GB/s | 50% | 50–50% | 1.01 |
| `batch.embedding.m32.q8_0` | `embedding_fast_q8_0` | q8_0 | 0.00 | 2.0 | 47.7 | 0.0 | 114.4 GB/s | 42% | 23–42% | 1.86 ‡ |
| `batch.embedding.m4.bf16` | `embedding_fast_bf16` | bf16 | 0.00 | 1.4 | 9.9 | 0.0 | 114.4 GB/s | 9% | 9–9% | 1.01 |
| `batch.embedding.m4.f32` | `embedding_fast_f32` | f32 | 0.00 | 2.3 | 8.0 | 0.0 | 114.4 GB/s | 7% | 4–11% | 2.74 ‡ |
| `batch.embedding.m4.q8_0` | `embedding_fast_q8_0` | q8_0 | 0.00 | 1.5 | 8.0 | 0.0 | 114.4 GB/s | 7% | 7–7% | 1.04 |
| `batch.embedding.m8.bf16` | `embedding_fast_bf16` | bf16 | 0.00 | 1.5 | 18.6 | 0.0 | 114.4 GB/s | 16% | 16–16% | 1.01 |
| `batch.embedding.m8.f32` | `embedding_fast_f32` | f32 | 0.00 | 1.8 | 20.1 | 0.0 | 114.4 GB/s | 18% | 7–19% | 2.70 ‡ |
| `batch.embedding.m8.q8_0` | `embedding_fast_q8_0` | q8_0 | 0.00 | 1.5 | 15.2 | 0.0 | 114.4 GB/s | 13% | 13–13% | 1.01 |
| `batch.rmsnorm.m16.f32` | `rmsnorm_fast_vec4` | f32 | 0.48 | 7.2 | 10.5 | 5.1 | 55 GFLOP/s | 9% | 8–28% | 3.34 ‡ |
| `batch.rmsnorm.m2.f32` | `rmsnorm_fast_vec4` | f32 | 0.40 | 2.1 | 5.5 | 2.2 | 46 GFLOP/s | 5% | 5–5% | 1.15 ‡ |
| `batch.rmsnorm.m32.f32` | `rmsnorm_fast_vec4` | f32 | 0.49 | 2.8 | 54.0 | 26.6 | 56 GFLOP/s | 47% | 47–47% | 1.01 |
| `batch.rmsnorm.m4.f32` | `rmsnorm_fast_vec4` | f32 | 0.44 | 2.1 | 10.0 | 4.5 | 51 GFLOP/s | 9% | 8–9% | 1.05 |
| `batch.rmsnorm.m8.f32` | `rmsnorm_fast_vec4` | f32 | 0.47 | 2.0 | 20.0 | 9.4 | 54 GFLOP/s | 17% | 16–18% | 1.09 |
| `batch.rope_store_kv.m16.f32` | `rope_store_kv` | f32 | 0.30 | 2.6 | 46.7 | 14.0 | 34 GFLOP/s | 41% | 38–43% | 1.14 |
| `batch.rope_store_kv.m2.f32` | `rope_store_kv` | f32 | 0.30 | 1.7 | 9.1 | 2.7 | 34 GFLOP/s | 8% | 8–8% | 1.00 |
| `batch.rope_store_kv.m32.f32` | `rope_store_kv` | f32 | 0.30 | 3.5 | 70.8 | 21.2 | 34 GFLOP/s | 62% | 61–62% | 1.02 |
| `batch.rope_store_kv.m4.f32` | `rope_store_kv` | f32 | 0.30 | 1.8 | 17.5 | 5.2 | 34 GFLOP/s | 15% | 15–15% | 1.01 |
| `batch.rope_store_kv.m8.f32` | `rope_store_kv` | f32 | 0.30 | 1.7 | 35.6 | 10.7 | 34 GFLOP/s | 31% | 31–31% | 1.01 |
| `decode.embedding.m1.bf16` | `embedding_fast_bf16` | bf16 | 0.00 | 1.4 | 2.5 | 0.0 | 114.4 GB/s | 2% | 1–2% | 2.36 ‡ |
| `decode.embedding.m1.f32` | `embedding_fast_f32` | f32 | 0.00 | 2.4 | 1.9 | 0.0 | 114.4 GB/s | 2% | 1–3% | 1.99 ‡ |
| `decode.embedding.m1.q8_0` | `embedding_fast_q8_0` | q8_0 | 0.00 | 1.5 | 2.0 | 0.0 | 114.4 GB/s | 2% | 2–2% | 1.01 |
| `decode.rmsnorm.m1.f32` | `rmsnorm_fast_vec4` | f32 | 0.33 | 2.1 | 3.3 | 1.1 | 38 GFLOP/s | 3% | 3–3% | 1.00 |
| `decode.rope_store_kv.m1.f32` | `rope_store_kv` | f32 | 0.30 | 1.7 | 4.6 | 1.4 | 34 GFLOP/s | 4% | 4–4% | 1.01 |
| `prefill.embedding.m128.bf16` | `embedding_fast_bf16` | bf16 | 0.00 | 4.8 | 92.4 | 0.0 | 114.4 GB/s | 81% | 80–81% | 1.02 |
| `prefill.embedding.m128.f32` | `embedding_fast_f32` | f32 | 0.00 | 6.3 | 94.0 | 0.0 | 114.4 GB/s | 82% | 67–83% | 1.22 ‡ |
| `prefill.embedding.m128.q8_0` | `embedding_fast_q8_0` | q8_0 | 0.00 | 4.6 | 81.3 | 0.0 | 114.4 GB/s | 71% | 70–74% | 1.06 |
| `prefill.embedding.m512.bf16` | `embedding_fast_bf16` | bf16 | 0.00 | 17.3 | 102.1 | 0.0 | 114.4 GB/s | 89% | 45–90% | 2.01 ‡ |
| `prefill.embedding.m512.f32` | `embedding_fast_f32` | f32 | 0.00 | 22.7 | 103.8 | 0.0 | 114.4 GB/s | 91% | 65–91% | 1.40 ‡ |
| `prefill.embedding.m512.q8_0` | `embedding_fast_q8_0` | q8_0 | 0.00 | 15.8 | 94.9 | 0.0 | 114.4 GB/s | 83% | 81–84% | 1.03 |
| `prefill.rmsnorm.m128.f32` | `rmsnorm_fast_vec4` | f32 | 0.50 | 7.2 | 82.7 | 41.2 | 57 GFLOP/s | 72% | 72–73% | 1.01 |
| `prefill.rmsnorm.m512.f32` | `rmsnorm_fast_vec4` | f32 | 0.50 | 24.6 | 96.0 | 48.0 | 57 GFLOP/s | 84% | 59–84% | 1.42 ‡ |
| `prefill.rope_store_kv.m128.f32` | `rope_store_kv` | f32 | 0.30 | 10.5 | 93.8 | 28.1 | 34 GFLOP/s | 82% | 81–82% | 1.01 |
| `prefill.rope_store_kv.m512.f32` | `rope_store_kv` | f32 | 0.30 | 44.9 | 87.6 | 26.3 | 34 GFLOP/s | 77% | 38–78% | 2.08 ‡ |
