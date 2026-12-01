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

# 8. The GPU power gating (ELPG), which root switches with
#    echo <0|1> > /sys/devices/platform/17000000.gpu/elpg_enable, and ELPG=<0|1> makes the guard check.
#    MobileNet alone with ELPG off at every rate (one run, about 10 min); then MobileNet and ResNet alone
#    at 30, 120 and 480 Hz for 60 s, ELPG off and on alternating run by run, ten runs each (about 3.5 h,
#    in one session: energies of different sessions are not compared)
ELPG=0 POWER=1 RUN_TIMEOUT=900 ./measure/sweep.sh --exp periodic-elpg --only "^periodic-elpg_mobilenet$" --static-chunks 8 --runs 1
python3 analysis/periodic.py periodic-elpg
for r in $(seq 1 10); do
    order="0 1"; [ $((r % 2)) = 0 ] && order="1 0"
    for v in $order; do
        arm=off; [ "$v" = 1 ] && arm=on
        # root: echo $v > /sys/devices/platform/17000000.gpu/elpg_enable
        ELPG=$v POWER=1 RUN_TIMEOUT=900 ./measure/sweep.sh --exp elpg-energy --only "^elpg-energy_.*-$arm\$" \
            --static-chunks 8 --runs $r
    done
done
python3 analysis/periodic.py elpg-energy
python3 analysis/periodic.py elpg

# 9. With ELPG off, the reference from here on (root, after every boot:
#    echo 0 > /sys/devices/platform/17000000.gpu/elpg_enable). The pairs of step 3 again (about 25 h);
#    then one network periodic at 15, 30 or 60 Hz for 60 s next to one back to back, the six pairs in both
#    directions, on 8+8, MPS default and no MPS (about 14 h); then the models with them
POWER=1 RUN_TIMEOUT=900 ./measure/sweep.sh --exp periodic-off-88 --only "^periodic-off-88_" --static-chunks 8 --runs 5
python3 analysis/periodic.py periodic-off-88
POWER=1 RUN_TIMEOUT=900 ./measure/sweep.sh --exp mixed-88 --only "^mixed-88_" --static-chunks 8 --runs 5
python3 analysis/periodic.py mixed-88
python3 analysis/periodic.py tables

# 10. With ELPG off, the two pairs of steps 2 and 5 at the three clocks, on 8+8, MPS default and no MPS
#     (about 4 h per clock). Run all of it in one session: energies of different sessions are not compared.
for F in 1300500000:1300 816000000:816 612000000:612; do
    sudo ./measure/gpu-freq.sh ${F%%:*}
    GPU_FREQ=${F%%:*} POWER=1 RUN_TIMEOUT=900 ./measure/sweep.sh --exp periodic-off-clock \
        --only "^periodic-off-clock_.*-f${F#*:}$" --static-chunks 8 --runs 5
done
sudo jetson_clocks
python3 analysis/periodic.py periodic-off-clock
python3 analysis/periodic.py tables

# 11. With ELPG off (the professor, 2026-12-01; about 24 h): Dynamic on the splits it selects, every pair on
#     14+2 in both placements and Inception with MobileNet on 6+6, one network periodic at 15, 30 or 60 Hz
#     next to the other back to back (about 10 h), and seven synchronized ladders on 14+2, 12+4 and 10+6
#     (about 5 h); then the approximations of the periodic truth on 8+8: the phase of the second network
#     (about 6 h), two networks at different rates (about 1.7 h) and a network joining one already running
#     (about 1.1 h)
POWER=1 RUN_TIMEOUT=900 ./measure/sweep.sh --exp mixed-split --only "^mixed-split_" --static-chunks 8 --runs 5
POWER=1 RUN_TIMEOUT=900 ./measure/sweep.sh --exp periodic-off-split --only "^periodic-off-split_" --static-chunks 8 --runs 5
POWER=1 RUN_TIMEOUT=900 ./measure/sweep.sh --exp periodic-off-phase --only "^periodic-off-phase_" --static-chunks 8 --runs 5
POWER=1 RUN_TIMEOUT=900 ./measure/sweep.sh --exp periodic-off-rates --only "^periodic-off-rates_" --static-chunks 8 --runs 5
CO_LEAD=20 ORIGIN_DELAY_S=50 POWER=1 RUN_TIMEOUT=900 ./measure/sweep.sh --exp periodic-off-join \
    --only "^periodic-off-join_" --static-chunks 8 --runs 5
for f in mixed-split periodic-off-split periodic-off-phase periodic-off-rates periodic-off-join; do
    python3 analysis/periodic.py $f
done
python3 analysis/catalog.py
python3 analysis/periodic.py tables

# 12. The Energy Saving profile at 816 MHz, ELPG off (the professor, 2026-12-01; about 12 h, one session): the
#     alone anchors at the maximum clock first, then at 816 MHz each network alone on every size, the pairs
#     on 8+8 back to back, the idle power, the pairs with synchronized frames and the mixed pairs
GPU_FREQ=1300500000 POWER=1 RUN_TIMEOUT=900 ./measure/sweep.sh --exp clock-alone --only "^clock-alone_.*-f1300$" \
    --static-chunks 8 --runs 5
sudo ./measure/gpu-freq.sh 816000000
GPU_FREQ=816000000 POWER=1 RUN_TIMEOUT=900 ./measure/sweep.sh --exp clock-alone --only "^clock-alone_.*-f816$" \
    --static-chunks 8 --runs 5
for F in clock-pairs clock-idle periodic-off-816 mixed-816; do
    GPU_FREQ=816000000 POWER=1 RUN_TIMEOUT=900 ./measure/sweep.sh --exp $F --only "^${F}_" --static-chunks 8 --runs 5
done
sudo ./measure/gpu-freq.sh 1300500000
python3 analysis/periodic.py periodic-off-816
python3 analysis/periodic.py mixed-816
```

The budgets come from the networks alone on the whole GPU in `../partition-sizes/` (energy-tenants).
