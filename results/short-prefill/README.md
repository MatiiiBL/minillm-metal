# Short prefills: the evidence

The release build of commit `bcf06ad` (clean; minillm `bb17595`, clean),
the quoted commit, run by hand after the quoted run (2026-11-24, 09:55-10:03
UTC), each process after `tools/quiet_gate.sh all` with the thermal check
(nominal):

| file | what ran |
| --- | --- |
| `1-q8_0-n16-alone.out` | `mm_bench_model --dtype q8_0 --filter 'prefill.q8_0.n16$'` |
| `2-after-bf16-prefill.out` | `--dtype bf16,q8_0 --filter prefill`: BF16's five prefills, then Q8_0's |
| `3a-bf16-full.out`, `3b-q8_0-prefill-after-cooldown.out` | the quoted run's sequence: a whole `--dtype bf16` process, 60 s, the gate, then `--dtype q8_0 --filter prefill.q8_0.n` |

What they show: the GPU's 16- and 64-token prefills (7-12 ms of GPU work)
are bimodal from sample to sample. Within one process, Q8_0's samples span
1,487-2,294 tok/s at n = 16 and 4,309-6,463 at n = 64, and the median of 7
lands in either mode. In the quoted run Q8_0 at n = 16 measured 1,484-1,557
tok/s (0.92x the CPU); here 2,200-2,335 (1.34-1.41x). At n = 64, 5,578 in
the quoted run; here 6,310 and 4,759. The CPU rows and the GPU's prefills
from 128 tokens on repeat within a few percent. docs/roofline.md quotes the
short-prefill ratios with this caveat.
