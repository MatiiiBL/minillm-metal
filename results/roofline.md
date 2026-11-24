Ceilings (measured): DRAM read 114.3 GB/s, FMA 3544 GFLOP/s, SIMD-group MMA 3640 GFLOP/s. Roof: MMA ceiling for rows that dispatch `matmul_mma*`, FMA ceiling otherwise; rows with no FLOPs against the bandwidth.

| case | kernels | dtype | FLOP/byte | µs | GB/s | GFLOP/s | roof | share of roof |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `batch.attention.ctx128.n1.b16.f32` | `attention_fast_hd64_g3_vb8_r1` | f32 | 1.47 | 38.0 | 84.8 | 124.2 | 168 GFLOP/s | 74% |
| `batch.attention.ctx128.n1.b2.f32` | `attention_fast_hd64_g3_vb8_r1` + `attention_combine_hd64_g3` | f32 | 1.47 | 11.4 | 35.2 | 51.5 | 168 GFLOP/s | 31% |
| `batch.attention.ctx128.n1.b32.f32` | `attention_fast_hd64_g3_vb8_r1` | f32 | 1.47 | 70.6 | 91.1 | 133.6 | 168 GFLOP/s | 80% |
| `batch.attention.ctx128.n1.b4.f32` | `attention_fast_hd64_g3_vb8_r1` + `attention_combine_hd64_g3` | f32 | 1.47 | 41.0 | 19.6 | 28.8 | 168 GFLOP/s | 17% |
| `batch.attention.ctx128.n1.b8.f32` | `attention_fast_hd64_g3_vb8_r1` + `attention_combine_hd64_g3` | f32 | 1.47 | 34.8 | 46.2 | 67.7 | 168 GFLOP/s | 40% |
| `chunk.attention.ctx2048.n128.f32` | `attention_mma_hd64` | f32 | 156.67 | 316.7 | 11.8 | 1848.0 | 3640 GFLOP/s | 51% |
| `chunk.attention.ctx2048.n16.f32` | `attention_fast_hd64_g3_vb8_r2` | f32 | 23.36 | 154.9 | 20.8 | 485.5 | 2671 GFLOP/s | 18% |
| `chunk.attention.ctx2048.n32.f32` | `attention_mma_hd64` | f32 | 45.50 | 210.6 | 15.6 | 711.5 | 3640 GFLOP/s | 20% |
| `chunk.attention.ctx2048.n4.f32` | `attention_fast_hd64_g3_vb8_r1` + `attention_combine_hd64_g3` | f32 | 5.96 | 48.1 | 65.7 | 391.7 | 682 GFLOP/s | 57% |
| `chunk.attention.ctx2048.n64.f32` | `attention_mma_hd64` | f32 | 86.42 | 278.6 | 12.3 | 1067.0 | 3640 GFLOP/s | 29% |
| `chunk.attention.ctx512.n128.f32` | `attention_mma_hd64` | f32 | 96.11 | 78.5 | 17.5 | 1684.0 | 3640 GFLOP/s | 46% |
| `chunk.attention.ctx512.n16.f32` | `attention_fast_hd64_g3_vb8_r2` | f32 | 21.62 | 49.6 | 17.3 | 374.7 | 2472 GFLOP/s | 15% |
| `chunk.attention.ctx512.n32.f32` | `attention_mma_hd64` | f32 | 39.20 | 50.4 | 18.5 | 726.1 | 3640 GFLOP/s | 20% |
| `chunk.attention.ctx512.n4.f32` | `attention_fast_hd64_g3_vb8_r1` + `attention_combine_hd64_g3` | f32 | 5.85 | 18.1 | 44.4 | 259.3 | 668 GFLOP/s | 39% |
| `chunk.attention.ctx512.n64.f32` | `attention_mma_hd64` | f32 | 65.52 | 81.0 | 13.3 | 874.5 | 3640 GFLOP/s | 24% |
| `decode.attention.ctx128.n1.f32` | `attention_fast_hd64_g3_vb8_r1` + `attention_combine_hd64_g3` | f32 | 1.47 | 10.6 | 18.9 | 27.8 | 168 GFLOP/s | 17% |
| `decode.attention.ctx2048.n1.f32` | `attention_fast_hd64_g3_vb8_r1` + `attention_combine_hd64_g3` | f32 | 1.50 | 41.8 | 75.3 | 112.8 | 171 GFLOP/s | 66% |
| `decode.attention.ctx512.n1.f32` | `attention_fast_hd64_g3_vb8_r1` + `attention_combine_hd64_g3` | f32 | 1.49 | 16.5 | 47.9 | 71.4 | 171 GFLOP/s | 42% |
| `prefill.attention.ctx128.n128.f32` | `attention_mma_hd64` | f32 | 24.19 | 20.2 | 38.9 | 941.6 | 2765 GFLOP/s | 34% |
| `prefill.attention.ctx16.n16.f32` | `attention_mma_hd64` | f32 | 3.19 | 6.6 | 14.9 | 47.5 | 364 GFLOP/s | 13% |
| `prefill.attention.ctx256.n256.f32` | `attention_mma_hd64` | f32 | 48.19 | 78.0 | 20.2 | 971.6 | 3640 GFLOP/s | 27% |
| `prefill.attention.ctx512.n512.f32` | `attention_mma_hd64` | f32 | 96.19 | 157.8 | 19.9 | 1918.0 | 3640 GFLOP/s | 53% |
| `prefill.attention.ctx64.n64.f32` | `attention_mma_hd64` | f32 | 12.19 | 12.2 | 32.2 | 393.1 | 1393 GFLOP/s | 28% |
| `batch.down_proj.m2.bf16` | `matvec_add_bf16_m2` | bf16 | 1.98 | 19.2 | 93.1 | 184.0 | 226 GFLOP/s | 81% |
| `batch.down_proj.m2.f32` | `matvec_add_f32_m2` | f32 | 0.99 | 36.2 | 98.4 | 97.8 | 114 GFLOP/s | 86% |
| `batch.down_proj.m2.q8_0` | `matvec_add_q8_0_m2` | q8_0 | 3.68 | 33.6 | 28.6 | 105.2 | 421 GFLOP/s | 25% |
| `batch.down_proj.m4.bf16` | `matvec_add_bf16_m4` | bf16 | 3.91 | 23.4 | 77.3 | 302.0 | 447 GFLOP/s | 68% |
| `batch.down_proj.m4.f32` | `matvec_add_f32_m4` | f32 | 1.98 | 40.9 | 87.6 | 173.1 | 226 GFLOP/s | 77% |
| `batch.down_proj.m4.q8_0` | `matvec_add_q8_0_m4` | q8_0 | 7.20 | 20.7 | 47.4 | 341.5 | 823 GFLOP/s | 41% |
| `batch.down_proj.m8.bf16` | `matvec_add_bf16_m8` | bf16 | 7.63 | 37.1 | 50.0 | 381.8 | 873 GFLOP/s | 44% |
| `batch.down_proj.m8.f32` | `matvec_add_f32_m8` | f32 | 3.91 | 42.8 | 84.7 | 330.7 | 447 GFLOP/s | 74% |
| `batch.down_proj.m8.q8_0` | `matvec_add_q8_0_m8` | q8_0 | 13.80 | 26.8 | 38.3 | 528.1 | 1578 GFLOP/s | 33% |
| `batch.lm_head.m2.bf16` | `matvec_fast_bf16_m2` | bf16 | 1.99 | 536.2 | 106.3 | 211.2 | 227 GFLOP/s | 93% |
| `batch.lm_head.m2.f32` | `matvec_fast_f32_m2` | f32 | 1.00 | 1060.8 | 107.1 | 106.8 | 114 GFLOP/s | 94% |
| `batch.lm_head.m2.q8_0` | `matvec_fast_q8_0_m2` | q8_0 | 3.72 | 278.5 | 109.5 | 406.7 | 425 GFLOP/s | 96% |
| `batch.lm_head.m4.bf16` | `matvec_fast_bf16_m4` | bf16 | 3.94 | 550.6 | 104.3 | 411.4 | 451 GFLOP/s | 91% |
| `batch.lm_head.m4.f32` | `matvec_fast_f32_m4` | f32 | 1.99 | 1080.3 | 105.6 | 209.7 | 227 GFLOP/s | 92% |
| `batch.lm_head.m4.q8_0` | `matvec_fast_q8_0_m4` | q8_0 | 7.34 | 335.2 | 92.1 | 675.7 | 839 GFLOP/s | 81% |
| `batch.o_proj.m2.bf16` | `matvec_add_bf16_m2` | bf16 | 1.96 | 9.4 | 72.1 | 141.4 | 224 GFLOP/s | 63% |
| `batch.o_proj.m2.f32` | `matvec_add_f32_m2` | f32 | 0.99 | 16.8 | 79.8 | 79.1 | 113 GFLOP/s | 70% |
| `batch.o_proj.m2.q8_0` | `matvec_add_q8_0_m2` | q8_0 | 3.63 | 6.6 | 55.5 | 201.3 | 415 GFLOP/s | 49% |
| `batch.o_proj.m4.bf16` | `matvec_add_bf16_m4` | bf16 | 3.84 | 14.8 | 46.8 | 179.9 | 439 GFLOP/s | 41% |
| `batch.o_proj.m4.f32` | `matvec_add_f32_m4` | f32 | 1.96 | 16.6 | 81.8 | 160.4 | 224 GFLOP/s | 72% |
| `batch.o_proj.m4.q8_0` | `matvec_add_q8_0_m4` | q8_0 | 6.99 | 8.5 | 45.0 | 314.1 | 799 GFLOP/s | 39% |
| `batch.o_proj.m8.bf16` | `matvec_add_bf16_m8` | bf16 | 7.39 | 18.6 | 38.6 | 285.2 | 845 GFLOP/s | 34% |
| `batch.o_proj.m8.f32` | `matvec_add_f32_m8` | f32 | 3.84 | 24.9 | 55.6 | 213.8 | 439 GFLOP/s | 49% |
| `batch.o_proj.m8.q8_0` | `matvec_add_q8_0_m8` | q8_0 | 13.03 | 17.6 | 23.2 | 301.8 | 1490 GFLOP/s | 20% |
| `batch.qkv.m2.bf16` | `matvec_fast_bf16_m2` | bf16 | 1.98 | 13.0 | 86.2 | 170.5 | 226 GFLOP/s | 75% |
| `batch.qkv.m2.f32` | `matvec_fast_f32_m2` | f32 | 0.99 | 25.2 | 88.2 | 87.7 | 114 GFLOP/s | 77% |
| `batch.qkv.m2.q8_0` | `matvec_fast_q8_0_m2` | q8_0 | 3.69 | 8.5 | 70.7 | 260.6 | 422 GFLOP/s | 62% |
| `batch.qkv.m4.bf16` | `matvec_fast_bf16_m4` | bf16 | 3.91 | 15.2 | 74.4 | 291.2 | 447 GFLOP/s | 65% |
| `batch.qkv.m4.f32` | `matvec_fast_f32_m4` | f32 | 1.98 | 27.1 | 82.4 | 163.0 | 226 GFLOP/s | 72% |
| `batch.qkv.m4.q8_0` | `matvec_fast_q8_0_m4` | q8_0 | 7.23 | 10.7 | 57.0 | 411.9 | 826 GFLOP/s | 50% |
| `batch.qkv.m8.bf16` | `matvec_fast_bf16_m8` | bf16 | 7.66 | 35.0 | 33.0 | 253.0 | 876 GFLOP/s | 29% |
| `batch.qkv.m8.f32` | `matvec_fast_f32_m8` | f32 | 3.91 | 62.8 | 36.0 | 141.0 | 447 GFLOP/s | 32% |
| `batch.qkv.m8.q8_0` | `matvec_fast_q8_0_m8` | q8_0 | 13.90 | 28.0 | 22.7 | 315.8 | 1589 GFLOP/s | 20% |
| `batch.swiglu.m2.bf16` | `matvec_swiglu_bf16_m2` | bf16 | 1.99 | 37.5 | 94.8 | 189.1 | 228 GFLOP/s | 83% |
| `batch.swiglu.m2.f32` | `matvec_swiglu_f32_m2` | f32 | 1.00 | 70.0 | 101.3 | 101.3 | 114 GFLOP/s | 89% |
| `batch.swiglu.m2.q8_0` | `matvec_swiglu_q8_0_m2` | q8_0 | 3.74 | 28.0 | 67.8 | 253.4 | 428 GFLOP/s | 59% |
| `batch.swiglu.m4.bf16` | `matvec_swiglu_bf16_m4` | bf16 | 3.97 | 60.3 | 59.2 | 235.3 | 454 GFLOP/s | 52% |
| `batch.swiglu.m4.f32` | `matvec_swiglu_f32_m4` | f32 | 1.99 | 75.5 | 94.2 | 188.0 | 228 GFLOP/s | 82% |
| `batch.swiglu.m4.q8_0` | `matvec_swiglu_q8_0_m4` | q8_0 | 7.41 | 40.9 | 46.8 | 347.1 | 848 GFLOP/s | 41% |
| `decode.down_proj.m1.bf16` | `matvec_add_bf16_m1` | bf16 | 0.99 | 19.3 | 92.1 | 91.5 | 114 GFLOP/s | 81% |
| `decode.down_proj.m1.f32` | `matvec_add_f32_m1` | f32 | 0.50 | 36.1 | 98.4 | 49.0 | 57 GFLOP/s | 86% |
| `decode.down_proj.m1.q8_0` | `matvec_add_q8_0_m1` | q8_0 | 1.86 | 11.1 | 85.3 | 158.8 | 213 GFLOP/s | 75% |
| `decode.lm_head.m1.bf16` | `matvec_fast_bf16_m1` | bf16 | 1.00 | 530.2 | 107.2 | 106.8 | 114 GFLOP/s | 94% |
| `decode.lm_head.m1.f32` | `matvec_fast_f32_m1` | f32 | 0.50 | 1127.1 | 100.7 | 50.2 | 57 GFLOP/s | 88% |
| `decode.lm_head.m1.q8_0` | `matvec_fast_q8_0_m1` | q8_0 | 1.87 | 274.2 | 110.4 | 206.5 | 214 GFLOP/s | 97% |
| `decode.o_proj.m1.bf16` | `matvec_add_bf16_m1` | bf16 | 0.99 | 8.2 | 81.9 | 81.1 | 113 GFLOP/s | 72% |
| `decode.o_proj.m1.f32` | `matvec_add_f32_m1` | f32 | 0.50 | 14.5 | 91.8 | 45.7 | 57 GFLOP/s | 80% |
| `decode.o_proj.m1.q8_0` | `matvec_add_q8_0_m1` | q8_0 | 1.85 | 5.8 | 62.0 | 114.5 | 211 GFLOP/s | 54% |
| `decode.qkv.m1.bf16` | `matvec_fast_bf16_m1` | bf16 | 0.99 | 12.2 | 91.0 | 90.5 | 114 GFLOP/s | 80% |
| `decode.qkv.m1.f32` | `matvec_fast_f32_m1` | f32 | 0.50 | 24.8 | 89.4 | 44.6 | 57 GFLOP/s | 78% |
| `decode.qkv.m1.q8_0` | `matvec_fast_q8_0_m1` | q8_0 | 1.86 | 7.8 | 76.3 | 142.1 | 213 GFLOP/s | 67% |
| `decode.swiglu.m1.bf16` | `matvec_swiglu_bf16_m1` | bf16 | 1.00 | 35.3 | 100.5 | 100.5 | 114 GFLOP/s | 88% |
| `decode.swiglu.m1.f32` | `matvec_swiglu_f32_m1` | f32 | 0.50 | 69.0 | 102.7 | 51.4 | 57 GFLOP/s | 90% |
| `decode.swiglu.m1.q8_0` | `matvec_swiglu_q8_0_m1` | q8_0 | 1.88 | 21.7 | 87.0 | 163.5 | 215 GFLOP/s | 76% |
| `batch.down_proj.m16.bf16` | `matmul_mma_add_bf16_32x32` | bf16 | 14.59 | 83.3 | 23.3 | 340.1 | 1668 GFLOP/s | 20% |
| `batch.down_proj.m16.f32` | `matmul_mma_add_f32_32x32` | f32 | 7.63 | 91.5 | 40.6 | 309.6 | 873 GFLOP/s | 35% |
| `batch.down_proj.m16.q8_0` | `matmul_mma_add_q8_0_32x32` | q8_0 | 25.47 | 69.5 | 16.0 | 407.6 | 2912 GFLOP/s | 14% |
| `batch.down_proj.m32.bf16` | `matmul_mma_add_bf16_32x32` | bf16 | 26.80 | 101.0 | 20.9 | 560.6 | 3064 GFLOP/s | 18% |
| `batch.down_proj.m32.f32` | `matmul_mma_add_f32_32x32` | f32 | 14.59 | 108.6 | 35.8 | 521.7 | 1668 GFLOP/s | 31% |
| `batch.down_proj.m32.q8_0` | `matmul_mma_add_q8_0_32x32` | q8_0 | 44.11 | 84.8 | 15.1 | 668.0 | 3640 GFLOP/s | 18% |
| `batch.lm_head.m16.bf16` | `matmul_mma_bf16_32x32` | bf16 | 15.15 | 885.9 | 67.5 | 1023.0 | 1732 GFLOP/s | 59% |
| `batch.lm_head.m16.f32` | `matmul_mma_f32_32x32` | f32 | 7.78 | 1108.0 | 105.1 | 817.7 | 890 GFLOP/s | 92% |
| `batch.lm_head.m16.q8_0` | `matmul_mma_q8_0_32x32` | q8_0 | 27.24 | 842.2 | 39.5 | 1076.0 | 3114 GFLOP/s | 35% |
| `batch.lm_head.m32.bf16` | `matmul_mma_bf16_32x32` | bf16 | 28.77 | 931.8 | 67.6 | 1945.0 | 3289 GFLOP/s | 59% |
| `batch.lm_head.m32.f32` | `matmul_mma_f32_32x32` | f32 | 15.15 | 1191.6 | 100.4 | 1521.0 | 1732 GFLOP/s | 88% |
| `batch.lm_head.m32.q8_0` | `matmul_mma_q8_0_32x32` | q8_0 | 49.72 | 880.8 | 41.4 | 2057.0 | 3640 GFLOP/s | 57% |
| `batch.lm_head.m8.bf16` | `matmul_mma_bf16_32x32` | bf16 | 7.78 | 850.8 | 68.4 | 532.5 | 890 GFLOP/s | 60% |
| `batch.lm_head.m8.f32` | `matmul_mma_f32_32x32` | f32 | 3.94 | 1071.4 | 107.2 | 422.8 | 451 GFLOP/s | 94% |
| `batch.lm_head.m8.q8_0` | `matmul_mma_q8_0_32x32` | q8_0 | 14.30 | 822.8 | 38.5 | 550.5 | 1635 GFLOP/s | 34% |
| `batch.o_proj.m16.bf16` | `matmul_mma_add_bf16_32x32` | bf16 | 13.73 | 34.6 | 22.4 | 306.8 | 1569 GFLOP/s | 20% |
| `batch.o_proj.m16.f32` | `matmul_mma_add_f32_32x32` | f32 | 7.39 | 34.9 | 41.2 | 304.4 | 845 GFLOP/s | 36% |
| `batch.o_proj.m16.q8_0` | `matmul_mma_add_q8_0_32x32` | q8_0 | 22.95 | 29.2 | 15.9 | 364.0 | 2623 GFLOP/s | 14% |
| `batch.o_proj.m32.bf16` | `matmul_mma_add_bf16_32x32` | bf16 | 24.02 | 41.3 | 21.4 | 514.2 | 2746 GFLOP/s | 19% |
| `batch.o_proj.m32.f32` | `matmul_mma_add_f32_32x32` | f32 | 13.73 | 44.0 | 35.2 | 483.2 | 1569 GFLOP/s | 31% |
| `batch.o_proj.m32.q8_0` | `matmul_mma_add_q8_0_32x32` | q8_0 | 37.04 | 35.8 | 16.0 | 593.4 | 3640 GFLOP/s | 16% |
| `batch.qkv.m16.bf16` | `matmul_mma_bf16_32x32` | bf16 | 14.69 | 35.2 | 34.2 | 503.3 | 1680 GFLOP/s | 30% |
| `batch.qkv.m16.f32` | `matmul_mma_f32_32x32` | f32 | 7.66 | 38.2 | 60.5 | 463.8 | 876 GFLOP/s | 53% |
| `batch.qkv.m16.q8_0` | `matmul_mma_q8_0_32x32` | q8_0 | 25.80 | 29.6 | 23.2 | 598.3 | 2950 GFLOP/s | 20% |
| `batch.qkv.m32.bf16` | `matmul_mma_bf16_32x32` | bf16 | 27.17 | 41.3 | 31.5 | 856.3 | 3106 GFLOP/s | 28% |
| `batch.qkv.m32.f32` | `matmul_mma_f32_32x32` | f32 | 14.69 | 47.3 | 50.9 | 747.5 | 1680 GFLOP/s | 44% |
| `batch.qkv.m32.q8_0` | `matmul_mma_q8_0_32x32` | q8_0 | 45.13 | 35.8 | 21.9 | 989.8 | 3640 GFLOP/s | 27% |
| `batch.swiglu.m16.bf16` | `matmul_mma_bf16_32x32` + `matmul_mma_bf16_32x32` + `silu_mul_fast` | bf16 | 15.44 | 82.0 | 44.8 | 692.2 | 1766 GFLOP/s | 39% |
| `batch.swiglu.m16.f32` | `matmul_mma_f32_32x32` + `matmul_mma_f32_32x32` + `silu_mul_fast` | f32 | 7.87 | 93.6 | 77.1 | 606.3 | 899 GFLOP/s | 67% |
| `batch.swiglu.m16.q8_0` | `matmul_mma_q8_0_32x32` + `matmul_mma_q8_0_32x32` + `silu_mul_fast` | q8_0 | 28.16 | 94.8 | 21.3 | 598.5 | 3220 GFLOP/s | 19% |
| `batch.swiglu.m32.bf16` | `matmul_mma_bf16_32x32` + `matmul_mma_bf16_32x32` + `silu_mul_fast` | bf16 | 29.79 | 90.3 | 42.2 | 1256.0 | 3406 GFLOP/s | 37% |
| `batch.swiglu.m32.f32` | `matmul_mma_f32_32x32` + `matmul_mma_f32_32x32` + `silu_mul_fast` | f32 | 15.44 | 137.0 | 53.6 | 828.5 | 1766 GFLOP/s | 47% |
| `batch.swiglu.m32.q8_0` | `matmul_mma_q8_0_32x32` + `matmul_mma_q8_0_32x32` + `silu_mul_fast` | q8_0 | 52.78 | 79.6 | 27.0 | 1427.0 | 3640 GFLOP/s | 39% |
| `batch.swiglu.m8.bf16` | `matmul_mma_bf16_32x32` + `matmul_mma_bf16_32x32` + `silu_mul_fast` | bf16 | 7.87 | 79.0 | 45.6 | 359.0 | 899 GFLOP/s | 40% |
| `batch.swiglu.m8.f32` | `matmul_mma_f32_32x32` + `matmul_mma_f32_32x32` + `silu_mul_fast` | f32 | 3.97 | 88.8 | 80.5 | 319.4 | 454 GFLOP/s | 70% |
| `batch.swiglu.m8.q8_0` | `matmul_mma_q8_0_32x32` + `matmul_mma_q8_0_32x32` + `silu_mul_fast` | q8_0 | 14.57 | 74.5 | 26.1 | 380.6 | 1666 GFLOP/s | 23% |
| `prefill.down_proj.m128.bf16` | `matmul_mma_add_bf16_64x32` | bf16 | 72.02 | 148.5 | 21.2 | 1526.0 | 3640 GFLOP/s | 42% |
| `prefill.down_proj.m128.f32` | `matmul_mma_add_f32_64x32` | f32 | 46.09 | 152.5 | 32.2 | 1486.0 | 3640 GFLOP/s | 41% |
| `prefill.down_proj.m128.q8_0` | `matmul_mma_add_q8_0_64x32` | q8_0 | 97.81 | 130.3 | 17.8 | 1739.0 | 3640 GFLOP/s | 48% |
| `prefill.down_proj.m512.bf16` | `matmul_mma_add_bf16_64x64` | bf16 | 124.58 | 450.5 | 16.1 | 2012.0 | 3640 GFLOP/s | 55% |
| `prefill.down_proj.m512.f32` | `matmul_mma_add_f32_64x64` | f32 | 100.21 | 450.8 | 20.1 | 2011.0 | 3640 GFLOP/s | 55% |
| `prefill.down_proj.m512.q8_0` | `matmul_mma_add_q8_0_64x64` | q8_0 | 140.61 | 436.8 | 14.8 | 2075.0 | 3640 GFLOP/s | 57% |
| `prefill.o_proj.m128.bf16` | `matmul_mma_add_bf16_64x32` | bf16 | 54.90 | 63.0 | 24.6 | 1349.0 | 3640 GFLOP/s | 37% |
| `prefill.o_proj.m128.f32` | `matmul_mma_add_f32_64x32` | f32 | 38.43 | 61.3 | 36.1 | 1387.0 | 3640 GFLOP/s | 38% |
| `prefill.o_proj.m128.q8_0` | `matmul_mma_add_q8_0_64x32` | q8_0 | 68.71 | 55.7 | 22.2 | 1527.0 | 3640 GFLOP/s | 42% |
| `prefill.o_proj.m512.bf16` | `matmul_mma_add_bf16_64x64` | bf16 | 80.91 | 192.1 | 21.9 | 1771.0 | 3640 GFLOP/s | 49% |
| `prefill.o_proj.m512.f32` | `matmul_mma_add_f32_64x64` | f32 | 69.88 | 280.2 | 17.4 | 1214.0 | 3640 GFLOP/s | 33% |
| `prefill.o_proj.m512.q8_0` | `matmul_mma_add_q8_0_64x64` | q8_0 | 87.38 | 181.8 | 21.4 | 1871.0 | 3640 GFLOP/s | 51% |
| `prefill.qkv.m128.bf16` | `matmul_mma_bf16_64x32` | bf16 | 74.81 | 99.3 | 19.1 | 1425.0 | 3640 GFLOP/s | 39% |
| `prefill.qkv.m128.f32` | `matmul_mma_f32_64x32` | f32 | 47.21 | 99.8 | 30.0 | 1418.0 | 3640 GFLOP/s | 39% |
| `prefill.qkv.m128.q8_0` | `matmul_mma_q8_0_64x32` | q8_0 | 103.03 | 89.4 | 15.4 | 1583.0 | 3640 GFLOP/s | 43% |
| `prefill.qkv.m512.bf16` | `matmul_mma_bf16_64x64` | bf16 | 133.18 | 267.0 | 15.9 | 2120.0 | 3640 GFLOP/s | 58% |
| `prefill.qkv.m512.f32` | `matmul_mma_f32_64x64` | f32 | 105.69 | 273.6 | 19.6 | 2069.0 | 3640 GFLOP/s | 57% |
| `prefill.qkv.m512.q8_0` | `matmul_mma_q8_0_64x64` | q8_0 | 151.67 | 331.4 | 11.3 | 1709.0 | 3640 GFLOP/s | 47% |
| `prefill.swiglu.m128.bf16` | `matmul_mma_bf16_64x32` + `matmul_mma_bf16_64x32` + `silu_mul_fast` | bf16 | 98.26 | 249.8 | 18.5 | 1817.0 | 3640 GFLOP/s | 50% |
| `prefill.swiglu.m128.f32` | `matmul_mma_f32_64x32` + `matmul_mma_f32_64x32` + `silu_mul_fast` | f32 | 55.64 | 261.9 | 31.1 | 1733.0 | 3640 GFLOP/s | 48% |
| `prefill.swiglu.m128.q8_0` | `matmul_mma_q8_0_64x32` + `matmul_mma_q8_0_64x32` + `silu_mul_fast` | q8_0 | 153.29 | 247.8 | 11.9 | 1832.0 | 3640 GFLOP/s | 50% |
| `prefill.swiglu.m512.bf16` | `matmul_mma_bf16_64x64` + `matmul_mma_bf16_64x64` + `silu_mul_fast` | bf16 | 230.90 | 890.4 | 8.8 | 2039.0 | 3640 GFLOP/s | 56% |
| `prefill.swiglu.m512.f32` | `matmul_mma_f32_64x64` + `matmul_mma_f32_64x64` + `silu_mul_fast` | f32 | 159.24 | 890.8 | 12.8 | 2038.0 | 3640 GFLOP/s | 56% |
| `prefill.swiglu.m512.q8_0` | `matmul_mma_q8_0_64x64` + `matmul_mma_q8_0_64x64` + `silu_mul_fast` | q8_0 | 292.63 | 871.4 | 7.1 | 2084.0 | 3640 GFLOP/s | 57% |
| `batch.embedding.m16.bf16` | `embedding_fast_bf16` | bf16 | 0.00 | 2.2 | 25.5 | 0.0 | 114.3 GB/s | 22% |
| `batch.embedding.m16.f32` | `embedding_fast_f32` | f32 | 0.00 | 1.9 | 38.1 | 0.0 | 114.3 GB/s | 33% |
| `batch.embedding.m16.q8_0` | `embedding_fast_q8_0` | q8_0 | 0.00 | 1.7 | 28.1 | 0.0 | 114.3 GB/s | 25% |
| `batch.embedding.m2.bf16` | `embedding_fast_bf16` | bf16 | 0.00 | 1.4 | 5.0 | 0.0 | 114.3 GB/s | 4% |
| `batch.embedding.m2.f32` | `embedding_fast_f32` | f32 | 0.00 | 2.0 | 4.5 | 0.0 | 114.3 GB/s | 4% |
| `batch.embedding.m2.q8_0` | `embedding_fast_q8_0` | q8_0 | 0.00 | 1.4 | 4.0 | 0.0 | 114.3 GB/s | 4% |
| `batch.embedding.m32.bf16` | `embedding_fast_bf16` | bf16 | 0.00 | 2.1 | 51.9 | 0.0 | 114.3 GB/s | 45% |
| `batch.embedding.m32.f32` | `embedding_fast_f32` | f32 | 0.00 | 2.6 | 57.6 | 0.0 | 114.3 GB/s | 50% |
| `batch.embedding.m32.q8_0` | `embedding_fast_q8_0` | q8_0 | 0.00 | 1.9 | 48.1 | 0.0 | 114.3 GB/s | 42% |
| `batch.embedding.m4.bf16` | `embedding_fast_bf16` | bf16 | 0.00 | 1.4 | 10.0 | 0.0 | 114.3 GB/s | 9% |
| `batch.embedding.m4.f32` | `embedding_fast_f32` | f32 | 0.00 | 1.8 | 10.4 | 0.0 | 114.3 GB/s | 9% |
| `batch.embedding.m4.q8_0` | `embedding_fast_q8_0` | q8_0 | 0.00 | 1.5 | 8.0 | 0.0 | 114.3 GB/s | 7% |
| `batch.embedding.m8.bf16` | `embedding_fast_bf16` | bf16 | 0.00 | 1.5 | 18.6 | 0.0 | 114.3 GB/s | 16% |
| `batch.embedding.m8.f32` | `embedding_fast_f32` | f32 | 0.00 | 1.6 | 22.8 | 0.0 | 114.3 GB/s | 20% |
| `batch.embedding.m8.q8_0` | `embedding_fast_q8_0` | q8_0 | 0.00 | 1.5 | 15.3 | 0.0 | 114.3 GB/s | 13% |
| `batch.rmsnorm.m16.f32` | `rmsnorm_fast_vec4` | f32 | 0.48 | 2.3 | 32.8 | 15.9 | 55 GFLOP/s | 29% |
| `batch.rmsnorm.m2.f32` | `rmsnorm_fast_vec4` | f32 | 0.40 | 2.1 | 5.5 | 2.2 | 46 GFLOP/s | 5% |
| `batch.rmsnorm.m32.f32` | `rmsnorm_fast_vec4` | f32 | 0.49 | 2.8 | 53.3 | 26.2 | 56 GFLOP/s | 47% |
| `batch.rmsnorm.m4.f32` | `rmsnorm_fast_vec4` | f32 | 0.44 | 2.0 | 10.2 | 4.5 | 51 GFLOP/s | 9% |
| `batch.rmsnorm.m8.f32` | `rmsnorm_fast_vec4` | f32 | 0.47 | 1.9 | 20.9 | 9.8 | 54 GFLOP/s | 18% |
| `batch.rope_store_kv.m16.f32` | `rope_store_kv` | f32 | 0.30 | 2.5 | 48.2 | 14.5 | 34 GFLOP/s | 42% |
| `batch.rope_store_kv.m2.f32` | `rope_store_kv` | f32 | 0.30 | 1.7 | 9.0 | 2.7 | 34 GFLOP/s | 8% |
| `batch.rope_store_kv.m32.f32` | `rope_store_kv` | f32 | 0.30 | 3.5 | 70.4 | 21.1 | 34 GFLOP/s | 62% |
| `batch.rope_store_kv.m4.f32` | `rope_store_kv` | f32 | 0.30 | 1.5 | 19.9 | 6.0 | 34 GFLOP/s | 17% |
| `batch.rope_store_kv.m8.f32` | `rope_store_kv` | f32 | 0.30 | 2.0 | 30.6 | 9.2 | 34 GFLOP/s | 27% |
| `decode.embedding.m1.bf16` | `embedding_fast_bf16` | bf16 | 0.00 | 1.4 | 2.5 | 0.0 | 114.3 GB/s | 2% |
| `decode.embedding.m1.f32` | `embedding_fast_f32` | f32 | 0.00 | 2.2 | 2.1 | 0.0 | 114.3 GB/s | 2% |
| `decode.embedding.m1.q8_0` | `embedding_fast_q8_0` | q8_0 | 0.00 | 1.5 | 2.0 | 0.0 | 114.3 GB/s | 2% |
| `decode.rmsnorm.m1.f32` | `rmsnorm_fast_vec4` | f32 | 0.33 | 2.1 | 3.3 | 1.1 | 38 GFLOP/s | 3% |
| `decode.rope_store_kv.m1.f32` | `rope_store_kv` | f32 | 0.30 | 1.7 | 4.6 | 1.4 | 34 GFLOP/s | 4% |
| `prefill.embedding.m128.bf16` | `embedding_fast_bf16` | bf16 | 0.00 | 4.8 | 92.3 | 0.0 | 114.3 GB/s | 81% |
| `prefill.embedding.m128.f32` | `embedding_fast_f32` | f32 | 0.00 | 6.3 | 94.4 | 0.0 | 114.3 GB/s | 83% |
| `prefill.embedding.m128.q8_0` | `embedding_fast_q8_0` | q8_0 | 0.00 | 4.4 | 84.7 | 0.0 | 114.3 GB/s | 74% |
| `prefill.embedding.m512.bf16` | `embedding_fast_bf16` | bf16 | 0.00 | 17.3 | 102.5 | 0.0 | 114.3 GB/s | 90% |
| `prefill.embedding.m512.f32` | `embedding_fast_f32` | f32 | 0.00 | 22.8 | 103.4 | 0.0 | 114.3 GB/s | 90% |
| `prefill.embedding.m512.q8_0` | `embedding_fast_q8_0` | q8_0 | 0.00 | 15.3 | 97.7 | 0.0 | 114.3 GB/s | 85% |
| `prefill.rmsnorm.m128.f32` | `rmsnorm_fast_vec4` | f32 | 0.50 | 7.1 | 83.0 | 41.4 | 57 GFLOP/s | 73% |
| `prefill.rmsnorm.m512.f32` | `rmsnorm_fast_vec4` | f32 | 0.50 | 24.6 | 96.2 | 48.0 | 57 GFLOP/s | 84% |
| `prefill.rope_store_kv.m128.f32` | `rope_store_kv` | f32 | 0.30 | 10.4 | 94.6 | 28.4 | 34 GFLOP/s | 83% |
| `prefill.rope_store_kv.m512.f32` | `rope_store_kv` | f32 | 0.30 | 43.4 | 90.6 | 27.2 | 34 GFLOP/s | 79% |
