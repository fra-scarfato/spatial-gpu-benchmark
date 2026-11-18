# Periodic loads

The networks released like cameras instead of back to back, on partitions of the GPU (MPS static) and
on the shared GPU (MPS default, and no MPS): GPU time, response time and its queueing, the highest load
every network sustains within its latency budget, and the energy at equal work; at the maximum and at
two lower GPU clocks. The schedule is `Periodic` in `include/config.hpp`; the families are described in
`measure/lib/matrix.sh`, the analysis in `analysis/periodic.py`.

```sh
# 1. Each network alone on the whole GPU (about 3 h)
POWER=1 RUN_TIMEOUT=900 ./measure/sweep.sh --exp periodic-alone16 --static-chunks 8
python3 analysis/periodic.py periodic-alone16

# 2. Two networks at three GPU clocks, on 8+8 and on the shared GPU (about 3 h per clock). The clock is
#    locked by root before each block, and GPU_FREQ makes the guard refuse any other.
sudo ./measure/gpu-freq.sh 1300500000
GPU_FREQ=1300500000 POWER=1 RUN_TIMEOUT=900 ./measure/sweep.sh --exp periodic-freq --only "-f1300$" --static-chunks 8
sudo ./measure/gpu-freq.sh 816000000
GPU_FREQ=816000000 POWER=1 RUN_TIMEOUT=900 ./measure/sweep.sh --exp periodic-freq --only "-f816$" --static-chunks 8
sudo ./measure/gpu-freq.sh 612000000
GPU_FREQ=612000000 POWER=1 RUN_TIMEOUT=900 ./measure/sweep.sh --exp periodic-freq --only "-f612$" --static-chunks 8
sudo jetson_clocks
python3 analysis/periodic.py periodic-freq

# 3. The pairs on 8+8 and the shared GPU (about 25 h), then the triples on 8+4+4 (about 27 h)
POWER=1 RUN_TIMEOUT=900 ./measure/sweep.sh --exp periodic-88 --static-chunks 8
python3 analysis/periodic.py periodic-88
POWER=1 RUN_TIMEOUT=900 ./measure/sweep.sh --exp periodic-844 --static-chunks 8
python3 analysis/periodic.py periodic-844

# 4. Each network alone on 8 and on 4 SMs: the base of the models with periodic requests (about 2.5 h
#    each)
POWER=1 RUN_TIMEOUT=900 ./measure/sweep.sh --exp periodic-alone8 --static-chunks 8
python3 analysis/periodic.py periodic-alone8
POWER=1 RUN_TIMEOUT=900 ./measure/sweep.sh --exp periodic-alone4 --static-chunks 8
python3 analysis/periodic.py periodic-alone4

# 5. The pairs of step 2 without MPS, with 8+8 at the maximum clock again as the reference
#    (periodic-clock), and back to back, each network completing 10 000 inferences, on 8+8, MPS default,
#    no MPS and alone on 16 SMs (energy-clock), at the three clocks (about 4 h at the maximum clock, 3 h at
#    each lower one). Run all of it in one session: energies of different sessions are not compared.
for F in 1300500000:1300 816000000:816 612000000:612; do
    sudo ./measure/gpu-freq.sh ${F%%:*}
    GPU_FREQ=${F%%:*} POWER=1 RUN_TIMEOUT=900 ./measure/sweep.sh --exp periodic-clock --only "-f${F#*:}$" --static-chunks 8
    GPU_FREQ=${F%%:*} POWER=1 MIN_INF=10000 MIN_DUR=0 RUN_TIMEOUT=1200 ./measure/sweep.sh --exp energy-clock \
        --only "-f${F#*:}$" --static-chunks 8
done
sudo jetson_clocks
python3 analysis/periodic.py periodic-clock
python3 analysis/geometry.py tenants-clock

# 6. The four networks on 4+4+4+4 and on the shared GPU (about 4 h)
POWER=1 RUN_TIMEOUT=900 ./measure/sweep.sh --exp periodic-4444 --static-chunks 8
python3 analysis/periodic.py periodic-4444

# 7. The summaries across families, the tables of the thesis that no family prints alone (alone by size,
#    energy, p99 at 30 Hz, the models, the clock); the models' inputs come from the catalog
python3 analysis/catalog.py
python3 analysis/periodic.py tables
```

The budgets come from the networks alone on the whole GPU in `../partition-sizes/` (energy-tenants).
