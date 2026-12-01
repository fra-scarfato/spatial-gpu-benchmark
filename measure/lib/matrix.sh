#!/bin/bash
# The run matrix: one `add` per arm, and the loops that generate the families.
# Sourced by sweep.sh after the command line, because some arms are conditional on it.
#
# A job is a name plus a spec of the form
#      kind | mps | envA | envB | cmdA | cmdB | ratio
#   kind : solo (one process) | pair (two processes) | itf (one measured, one co-runner)
#   mps  : off | on | static   (static also creates the partitions)
#   env* : extra environment for that client
#   cmd* : the invocation, without the protocol flags, which the driver adds
#   ratio: the target's percentage; the static arms use it to size the partitions, and a
#          colon ratio places three of them
#
# Pipe-separated and read back with `read`, which keeps empty fields unambiguous.

declare -a JOB_NAME=() JOB_SPEC=()
add() { JOB_NAME+=("$1"); JOB_SPEC+=("$2"); }

# Experiment 1: one network, isolated.
# `whole` is the baseline; `gc100` is NOT redundant — it is the control that
# proves the green-context mechanism itself costs nothing, so a slowdown at 75%
# cannot be blamed on the mechanism.
for net in mobilenet resnet; do
    if [ "$net" = mobilenet ]; then eng="$MOB"; else eng="$RES"; fi
    add "isolated-scaling_${net}_whole" "solo|off|||$RUNNER $eng $DS --allocation whole|"
    for p in 100 75 50 25; do
        add "isolated-scaling_${net}_gc${p}" \
            "solo|off|||$RUNNER $eng $DS --allocation greenctx --sm-percent $p|"
    done
done

# Experiment 2: two networks in ONE process, disjoint green contexts.
#
# `--submit-threads 2` is stated rather than left to the default. The runner's
# default is now ONE submitting thread, because that is the configuration that
# removes the host-side tail; the pair jobs here are the two-thread case that
# those results were measured with, and a re-run must reproduce them, not
# quietly measure something else.
#
# MobileNet + ResNet rather than mob-mob/res-res: that is the deployment being
# studied (a scheduler co-locates *different* workloads), and the mixed pair
# yields each network's co-run latency at 4, 8 and 12 SMs — exactly the points
# Experiment 1 measures in isolation.
add "isolated-scaling_inception_whole"      "solo|off|||$RUNNER $INC  $DS --allocation whole|"
add "isolated-scaling_inception_aux1_whole" "solo|off|||$RUNNER $INC1 $DS --allocation whole|"
add "isolated-scaling_inception_aux5_whole" "solo|off|||$RUNNER $INC5 $DS --allocation whole|"
add "isolated-scaling_vit_whole"            "solo|off|||$RUNNER $VIT  $DS --allocation whole|"
add "isolated-scaling_retinanet_whole"      "solo|off|||$RUNNER $RN  $DS --allocation whole|"
add "isolated-scaling_retinanet_aux1_whole" "solo|off|||$RUNNER $RN1 $DS --allocation whole|"
add "isolated-scaling_retinanet_aux8_whole" "solo|off|||$RUNNER $RN8 $DS --allocation whole|"
add "isolated-scaling_inception_aux2_whole"  "solo|off|||$RUNNER $INC2 $DS --allocation whole|"
add "isolated-scaling_inception_aux4_whole"  "solo|off|||$RUNNER $INC4 $DS --allocation whole|"
add "isolated-scaling_retinanet_aux16_whole" "solo|off|||$RUNNER $RN16 $DS --allocation whole|"

add "pair-greenctx-2submit_baseline" \
    "solo|off|||$RUNNER --submit-threads 2 --dataset $DS --allocation whole --net $MOB:100:mobilenet --net $RES:100:resnet|"

for split in 50:50 75:25 25:75; do
    mp="${split%%:*}"; rp="${split##*:}"
    add "pair-greenctx-2submit_${mp}_${rp}" \
        "solo|off|||$RUNNER --submit-threads 2 --dataset $DS --allocation greenctx --net $MOB:$mp:mobilenet --net $RES:$rp:resnet|"
done

# Experiment 3: MPS, TWO processes.
#
# Phase 1, the minimal comparison plus the control that makes it readable:
#   mps_single : one process under MPS, vs the isolated `whole` run
#   mps_off    : two processes, no MPS                  -> the 2-process baseline
#   mps_default: two processes under MPS                -> the co-scheduling effect
#
# On alignment: the two processes have no shared memory to rendezvous in, so
# each starts its timed phase when its own warm-up ends. The skew is the
# difference in pre-timed work — about 0.16 s (200 inferences: 0.11 s MobileNet
# vs 0.27 s ResNet) out of a 30 s window, so roughly 0.5%. A `--start-at`
# deadline would make it exact; it is not needed to see an effect of the size
# MPS would have to show in order to matter.
add "pair-mpsstatic-2submit_mps_single"  "solo|on|||$RUNNER $MOB $DS --allocation whole|"
add "pair-mpsstatic-2submit_mps_off"     "pair|off|||$RUNNER $MOB $DS --allocation whole|$RUNNER $RES $DS --allocation whole"
add "pair-mpsstatic-2submit_mps_default" "pair|on|||$RUNNER $MOB $DS --allocation whole|$RUNNER $RES $DS --allocation whole"

# Phase 2: active thread percentage. This is NOT spatial partitioning. ATP
# limits the fraction of the SM's thread slots a client may occupy, which scales
# throughput but does not reserve particular SMs.
for split in 50:50 75:25 25:75; do
    mp="${split%%:*}"; rp="${split##*:}"
    add "pair-mpsstatic-2submit_mps_atp_${mp}_${rp}" \
        "pair|on|CUDA_MPS_ACTIVE_THREAD_PERCENTAGE=$mp|CUDA_MPS_ACTIVE_THREAD_PERCENTAGE=$rp|$RUNNER $MOB $DS --allocation whole|$RUNNER $RES $DS --allocation whole"
done

# Phase 3: static SM partitions, the actual spatial analogue of green contexts
# and the only part with an unknown. Documented behaviour: partitions are
# exclusive to their clients and cannot be over-allocated, and a client that
# does not set CUDA_MPS_SM_PARTITION FAILS to create a context — so a
# misconfigured run dies loudly instead of silently measuring nothing.
#
# Only added when --static-chunks is given, because the chunk count has to be
# read off `lspart` on the real board first.
if [ "$STATIC_CHUNKS" -gt 0 ]; then
    for split in 50:50 75:25 25:75; do
        mp="${split%%:*}"; rp="${split##*:}"
        add "pair-mpsstatic-2submit_mps_static_${mp}_${rp}" \
            "pair|static|||$RUNNER $MOB $DS --allocation whole|$RUNNER $RES $DS --allocation whole|$mp"
    done
fi

# The work queue experiment: Experiment 2's setup with the work queue half of
# the green context descriptor set EXPLICITLY instead of inherited.
#
# Experiment 2 never put a work queue resource in the descriptor at all, so every
# run of it used the driver default: all contexts sharing one set of queues, with
# a concurrency limit of CUDA_DEVICE_MAX_CONNECTIONS. Measured on this board that
# default is 8 normally and 2 under MPS — they are not the same, which is why
# this is an experiment rather than an assumption.
#
# The hypothesis is the guide's own warning: independent work on different
# streams that maps to the SAME work queue acquires a false dependence and is
# serialised even when SMs are free. MobileNet's kernels are short and numerous,
# so it submits far more often per unit of work than ResNet, and it is the
# network that should show the effect.
#
# Three knobs have to be distinguished, and only two of them are runner options:
#   --wq-scope  how the driver shares queues between contexts
#   --wq-limit  the concurrency declared to the driver as a HINT (not a stream
#               limit, and not a cap on anything)
#   CUDA_DEVICE_MAX_CONNECTIONS is a different thing again: it bounds how many
#   queues exist at all, is read from the environment before CUDA initialises,
#   and therefore lives in the env field of the spec. Both knobs are pinned in
#   every arm so the arms stay comparable.
#
# Five arms x two splits = the 2x2 factorial on (scope, limit) plus the
# limit-1 negative control. `devctx_8` must reproduce Experiment 2's numbers; if
# it does not, the code path is wrong and the rest is uninterpretable.
#
# Select with:  ./measure/sweep.sh --exp wq
for split in 50:50 75:25; do
    mp="${split%%:*}"; rp="${split##*:}"
    for arm in devctx:8:device_ctx balanced:8:green_ctx_balanced \
               devctx:2:device_ctx balanced:2:green_ctx_balanced \
               devctx:1:device_ctx; do
        tag="${arm%%:*}"; rest="${arm#*:}"
        lim="${rest%%:*}"; scope="${rest##*:}"
        add "pair-greenctx-workqueue-2submit_${tag}_${lim}_${mp}_${rp}" \
            "solo|off|CUDA_DEVICE_MAX_CONNECTIONS=$lim||$RUNNER --submit-threads 2 --dataset $DS --allocation greenctx --wq-scope $scope --wq-limit $lim --net $MOB:$mp:mobilenet --net $RES:$rp:resnet|"
    done
done

# The unpartitioned pair: no green context, so no scope applies and only the
# queue BUDGET is set. These are Experiment 2's `baseline` run twice — once at
# the limit Experiment 2 actually had (8) and once at the one Experiment 3 had
# (2). That pair measures the process model with the budget held equal, which the
# Exp 2 versus Exp 3 comparison cannot do because those two differ in both at
# once. It is the cleanest pair in the whole matrix and it costs 10 runs.
for lim in 8 2; do
    add "pair-greenctx-workqueue-2submit_unpart_${lim}" \
        "solo|off|CUDA_DEVICE_MAX_CONNECTIONS=$lim||$RUNNER --submit-threads 2 --dataset $DS --allocation whole --net $MOB:100:mobilenet --net $RES:100:resnet|"
done

# The auxiliary-stream family: Experiment 2's pair again, but with ResNet built
# to allow one auxiliary stream, so it issues two streams of its own.
#
# ResNet is the only engine here with any intra-network parallelism: TensorRT
# says so in its build log ("Number of aux streams is 1", 7 events per
# inference) and measured against a trace the two streams overlap only about
# 4.5% of the time. MobileNet reports "cannot find an opportunity to leverage
# it" under every cap, so it never has more than one stream.
#
# That gives the pair three concurrent stream-ordered workloads - ResNet's two
# plus MobileNet's one - so the declared concurrency can finally be chosen from
# the measured parallelism rather than guessed. The family is built around three
# questions:
#   - the sharing scope at the coherent concurrency (limit 3), which is the
#     controlled comparison the whole work queue argument rests on;
#   - the same comparison at the per-client reading of coherence (limit 2), to
#     settle whether the hint is read per context or device-wide;
#   - the sweep he asked for: 1, the observed concurrency, and the device's
#     default (8) and maximum (32).
# Limit 8 at device_ctx is the attribution arm: it meets Experiment 4's
# devctx_8 rows at the same limit, scope and ratio, so the difference there is
# the auxiliary stream and nothing else.
for split in 50:50 75:25; do
    mp="${split%%:*}"; rp="${split##*:}"
    for arm in devctx:3:device_ctx balanced:3:green_ctx_balanced \
               devctx:2:device_ctx balanced:2:green_ctx_balanced \
               balanced:1:green_ctx_balanced balanced:8:green_ctx_balanced \
               balanced:32:green_ctx_balanced devctx:8:device_ctx; do
        tag="${arm%%:*}"; rest="${arm#*:}"
        lim="${rest%%:*}"; scope="${rest##*:}"
        add "pair-greenctx-auxstreams-2submit_${tag}_${lim}_${mp}_${rp}" \
            "solo|off|CUDA_DEVICE_MAX_CONNECTIONS=$lim||$RUNNER --submit-threads 2 --dataset $DS --allocation greenctx --wq-scope $scope --wq-limit $lim --net $MOB:$mp:mobilenet --net $RESAUX:$rp:resnet|"
    done
done

# The aux-enabled engine on its own, no green context and nothing else changed:
# the reference its own pair rows are read against, and the row that says whether
# permitting the auxiliary stream changed ResNet's own latency at all.
add "pair-greenctx-auxstreams-2submit_aux1_whole" \
    "solo|off|CUDA_DEVICE_MAX_CONNECTIONS=8||$RUNNER $RESAUX $DS --allocation whole|"

# ---------------------------------------------------------------------------
# The same three intra-process families, measured with ONE submitting
# thread.
#
# The pair has so far always been submitted by two threads, one per network.
# That is the naive application and it stays: every table above is built on it.
# It is also the source of the MobileNet tail, because two threads contend in
# the launch path of one CUDA context, a launch is occasionally delayed, and the
# GPU then idles inside the event window. MPS never showed the tail for the
# mirror-image reason: it is two processes, and two processes do not share that
# path.
#
# These arms change exactly one thing. A single thread drives both networks'
# timed loops, keeping one inference in flight per network — the same depth the
# threaded path has — so the two sets differ in the submitter and in nothing
# else: same engines, same green contexts, same joint SM split, same queue
# settings, same protocol. Measured effect on the pair at 75/25: MobileNet's
# tail falls from 0.348 to 0.050 ms and its median improves slightly, while
# throughput does not move.
#
# Select with:  ./measure/sweep.sh --exp 1t
ST="--submit-threads 1"

for split in 50:50 75:25 25:75; do
    mp="${split%%:*}"; rp="${split##*:}"
    add "pair-greenctx-1submit_${mp}_${rp}" \
        "solo|off|||$RUNNER --dataset $DS --allocation greenctx $ST --net $MOB:$mp:mobilenet --net $RES:$rp:resnet|"
done
add "pair-greenctx-1submit_baseline" \
    "solo|off|||$RUNNER --dataset $DS --allocation whole $ST --net $MOB:100:mobilenet --net $RES:100:resnet|"

for split in 50:50 75:25; do
    mp="${split%%:*}"; rp="${split##*:}"
    for arm in devctx:8:device_ctx balanced:8:green_ctx_balanced \
               devctx:2:device_ctx balanced:2:green_ctx_balanced \
               devctx:1:device_ctx; do
        tag="${arm%%:*}"; rest="${arm#*:}"
        lim="${rest%%:*}"; scope="${rest##*:}"
        add "pair-greenctx-workqueue-1submit_${tag}_${lim}_${mp}_${rp}" \
            "solo|off|CUDA_DEVICE_MAX_CONNECTIONS=$lim||$RUNNER --dataset $DS --allocation greenctx $ST --wq-scope $scope --wq-limit $lim --net $MOB:$mp:mobilenet --net $RES:$rp:resnet|"
    done
done
for lim in 8 2; do
    add "pair-greenctx-workqueue-1submit_unpart_${lim}" \
        "solo|off|CUDA_DEVICE_MAX_CONNECTIONS=$lim||$RUNNER --dataset $DS --allocation whole $ST --net $MOB:100:mobilenet --net $RES:100:resnet|"
done

for split in 50:50 75:25; do
    mp="${split%%:*}"; rp="${split##*:}"
    for arm in devctx:3:device_ctx balanced:3:green_ctx_balanced \
               devctx:2:device_ctx balanced:2:green_ctx_balanced \
               balanced:1:green_ctx_balanced balanced:8:green_ctx_balanced \
               balanced:32:green_ctx_balanced devctx:8:device_ctx; do
        tag="${arm%%:*}"; rest="${arm#*:}"
        lim="${rest%%:*}"; scope="${rest##*:}"
        add "pair-greenctx-auxstreams-1submit_${tag}_${lim}_${mp}_${rp}" \
            "solo|off|CUDA_DEVICE_MAX_CONNECTIONS=$lim||$RUNNER --dataset $DS --allocation greenctx $ST --wq-scope $scope --wq-limit $lim --net $MOB:$mp:mobilenet --net $RESAUX:$rp:resnet|"
    done
done
# One network, so this arm has a single submitting thread in both sets; it is
# repeated here only so the one-thread family stands on its own.
add "pair-greenctx-auxstreams-1submit_aux1_whole" \
    "solo|off|CUDA_DEVICE_MAX_CONNECTIONS=8||$RUNNER $RESAUX $DS --allocation whole|"

# The submission model. One process, two networks, green contexts, 75/25 -- the
# split where the two-thread tail is largest. Four arms, one question: where do the
# submitting threads run, and at what priority.
#
#   t1_unpinned    a single submitter, no affinity            (the restructuring)
#   t1_pinfifo99   a single submitter on core 6, SCHED_FIFO 99
#   t2_unpinned    one thread per network, no affinity        (the naive application)
#   t2_core67      both submitters allowed cores 6 and 7
#
# `--cpu` and `--priority` are applied from INSIDE the process, so they confine the
# submitting thread alone; `taskset` confines every thread the process has, the CUDA
# driver's included. The mixture is deliberate: the two-thread arm is what an
# application can do with a stock tool, and the pinned one-thread arm is what it
# cannot, which is why that one is a flag here.
add "submission-model_t2_unpinned" \
    "solo|off|||$RUNNER --submit-threads 2 --dataset $DS --allocation greenctx --net $MOB:75:mobilenet --net $RES:25:resnet|"
add "submission-model_t1_unpinned" \
    "solo|off|||$RUNNER --submit-threads 1 --dataset $DS --allocation greenctx --net $MOB:75:mobilenet --net $RES:25:resnet|"
add "submission-model_t2_core67" \
    "solo|off|||taskset -c $SUBMIT_CORE,$SUBMIT_CORE_B $RUNNER --submit-threads 2 --dataset $DS --allocation greenctx --net $MOB:75:mobilenet --net $RES:25:resnet|"

# The pinned-and-prioritised arm. 99 is the maximum RT priority the kernel offers;
# the submitting thread blocks on events rather than scpu-affinity, so it never approaches
# the RT runtime throttle, and the run records the policy it was actually granted.
if [ "$WITH_PRIORITY" = 1 ]; then
    add "submission-model_t1_pinfifo99" \
        "solo|off|||$RUNNER --submit-threads 1 --cpu $SUBMIT_CORE --priority fifo:99 --dataset $DS --allocation greenctx --net $MOB:75:mobilenet --net $RES:25:resnet|"
fi

# The one MPS arm. MPS runs one process per network, so each has exactly one
# submitter and the 1-thread/2-thread axis does not exist there. What can vary across
# processes is where each submitter runs: giving each its own core is the
# cross-process analogue of the green-context cpu-affinity, and that is the whole of it.
#
# Needs --static-chunks, like every static arm: the partition count is read off
# lspart on the real board, so it cannot be assumed.
if [ "$STATIC_CHUNKS" -gt 0 ]; then
    add "submission-model_mps_owncores" \
        "pair|static|||taskset -c $SUBMIT_CORE $RUNNER $MOB $DS --allocation whole --submit-threads 1|taskset -c $SUBMIT_CORE_B $RUNNER $RES $DS --allocation whole --submit-threads 1|75"
fi


# The declared-concurrency block. The subject is RetinaNet's aux8 build, the only
# engine in the corpus whose stream demand (9) exceeds the platform's default
# declaration (8), and therefore the only one where the work-queue half of a green
# context descriptor can bind. MobileNet is the co-runner: one stream, so it never
# competes for the declaration, and it is the network whose tail is best characterised.
#
# The three rows walk the ladder 8 -> 10, and then hold the number and change the
# scope, so each step varies exactly one thing.
add "workqueue-declaration_pair-sms-only" \
    "solo|off|||$RUNNER --submit-threads 1 --dataset $DS --allocation greenctx --net $MOB:50:mobilenet --net $RN8:50:retinanet|"
add "workqueue-declaration_pair-device-ctx-10" \
    "solo|off|||$RUNNER --submit-threads 1 --dataset $DS --allocation greenctx --wq-scope device_ctx --wq-limit 10 --net $MOB:50:mobilenet --net $RN8:50:retinanet|"
add "workqueue-declaration_pair-balanced-10" \
    "solo|off|||$RUNNER --submit-threads 1 --dataset $DS --allocation greenctx --wq-scope green_ctx_balanced --wq-limit 10 --net $MOB:50:mobilenet --net $RN8:50:retinanet|"

# The gain attempt: three clients in one split, whose streams together ask for more
# concurrency than the platform declares by default (1 + 3 + 9 = 13 against 8). The
# split rounds up to 6 + 6 + 4 SMs, which is 16: percentages are rounded up to the
# 2-SM alignment, so 40/30/30 would ask for 20 SMs and be refused.
# declaration is worth anything, this is where it should show, because a gain is only
# possible where the default budget is exceeded.
add "workqueue-three-clients_three-clients-default" \
    "solo|off|||$RUNNER --submit-threads 1 --dataset $DS --allocation greenctx --net $MOB:35:mobilenet --net $INC2:35:inception --net $RN8:25:retinanet|"
add "workqueue-three-clients_three-clients-balanced-13" \
    "solo|off|||$RUNNER --submit-threads 1 --dataset $DS --allocation greenctx --wq-scope green_ctx_balanced --wq-limit 13 --net $MOB:35:mobilenet --net $INC2:35:inception --net $RN8:25:retinanet|"
add "workqueue-three-clients_three-clients-device-ctx-13" \
    "solo|off|||$RUNNER --submit-threads 1 --dataset $DS --allocation greenctx --wq-scope device_ctx --wq-limit 13 --net $MOB:35:mobilenet --net $INC2:35:inception --net $RN8:25:retinanet|"

# Memory contention, block 1: the target's partition is FIXED at 8 SMs and only the
# co-runner's budget varies, so the three rows differ in the co-runner alone.
#
#   mobilenet_gc50 alone            exp1, already measured
#   mobilenet 50 + resnet 25        this arm: 8 + 4 SMs, four left idle
#   mobilenet 50 + resnet 50        exp2-1t 50_50, already measured
#
# The residual is then the target's concurrent latency over its isolated latency at the
# SAME SM count, and the question is whether it grows with the co-runner's budget.
add "memory-budget-greenctx_mobilenet8-resnet4" \
    "solo|off|||$RUNNER --submit-threads 1 --dataset $DS --allocation greenctx --net $MOB:50:mobilenet --net $RES:25:resnet|"

# The interferer matrix. The target holds 8 SMs in every row — the same partition as the
# isolated reference and as the 8+4 and 8+8 rows of the budget arm — and the participant is
# a third client in the same joint split, doing one kind of work at one of two budgets.
#
#   mem_saxpy    256 MB buffers, three times its working set per pass: memory-bound, its
#                arithmetic negligible
#   compute_gemm 512 cubed fp32 with three 1 MB operands resident in L2: arithmetic-bound,
#                its DRAM traffic negligible
#
# The run's own log carries the participant's report — units, bytes, FLOPs and the rates
# they imply — so each row records not only what the target lost but how much load was
# actually applied to make it lose it.
add "memory-interferers_memsaxpy-4sm" \
    "solo|off|||$RUNNER --submit-threads 1 --dataset $DS --allocation greenctx --net $MOB:50:mobilenet --interferer mem_saxpy:25|"
add "memory-interferers_memsaxpy-8sm" \
    "solo|off|||$RUNNER --submit-threads 1 --dataset $DS --allocation greenctx --net $MOB:50:mobilenet --interferer mem_saxpy:50|"
add "memory-interferers_computegemm-4sm" \
    "solo|off|||$RUNNER --submit-threads 1 --dataset $DS --allocation greenctx --net $MOB:50:mobilenet --interferer compute_gemm:25|"
add "memory-interferers_computegemm-8sm" \
    "solo|off|||$RUNNER --submit-threads 1 --dataset $DS --allocation greenctx --net $MOB:50:mobilenet --interferer compute_gemm:50|"
# spin keeps one register-only kernel resident in its partition and touches no memory: what a
# co-runner costs by merely executing, with no traffic and almost no launches.
add "memory-interferers_spin-4sm" \
    "solo|off|||$RUNNER --submit-threads 1 --dataset $DS --allocation greenctx --net $MOB:50:mobilenet --interferer spin:25|"
add "memory-interferers_spin-8sm" \
    "solo|off|||$RUNNER --submit-threads 1 --dataset $DS --allocation greenctx --net $MOB:50:mobilenet --interferer spin:50|"

# The same two kinds of co-runner, in a separate process under MPS static partitions.
#
# Partitions cover the whole device in two parts, so the split the daemon can express is
# 50/50: MobileNet confined to 8 SMs through its own partition and the co-runner to the
# other 8. Those are exactly the shares of the two green-context rows already measured
# (`mem_saxpy` at 8 SMs and `compute_gemm` at 8 SMs), so the process model is the only
# difference between the two sets of rows.
#
# The co-runner is probes/corunner: the same work as the in-process interferer, written as
# its own program, because a co-tenant is a process and not a thread. Same kernels, same
# buffer sizes, same reporting, so its own log states the load it applied.
#
# `mps_alone` is the reference that separates the cost of the mechanism from the cost of
# the co-runner: the same target, in the same 8-SM partition, with the other partition idle.
add "memory-mps-interferers_mps-alone" \
    "solo|static|||$RUNNER --submit-threads 1 --dataset $DS --allocation whole --net $MOB:50:mobilenet||50"
add "memory-mps-interferers_mps-memsaxpy-8sm" \
    "itf|static|||$RUNNER --submit-threads 1 --dataset $DS --allocation whole --net $MOB:50:mobilenet|$ROOT/probes/corunner mem_saxpy|50"
add "memory-mps-interferers_mps-computegemm-8sm" \
    "itf|static|||$RUNNER --submit-threads 1 --dataset $DS --allocation whole --net $MOB:50:mobilenet|$ROOT/probes/corunner compute_gemm|50"

# The fixed-budget measurement under MPS static partitions: MobileNet holds 8 SMs and ResNet
# is varied, the same two rows the green-context arm measures. A static partition set covers
# the device in two parts, so the 50:25 split is expressed as three partitions and the last
# quarter of the device is left unassigned, which is what the green-context arm does with its
# unused SMs. Both processes run their own submitter, as the frozen submission model requires.
add "memory-mps-budget_mps-mobilenet8-resnet4" \
    "pair|static|||$RUNNER --submit-threads 1 --dataset $DS --allocation whole --net $MOB:50:mobilenet|$RUNNER --submit-threads 1 --dataset $DS --allocation whole --net $RES:25:resnet|50:25"
add "memory-mps-budget_mps-mobilenet8-resnet8" \
    "pair|static|||$RUNNER --submit-threads 1 --dataset $DS --allocation whole --net $MOB:50:mobilenet|$RUNNER --submit-threads 1 --dataset $DS --allocation whole --net $RES:50:resnet|50:50"

# The 4-SM participants of the interferer matrix, under MPS static partitions. The ratio
# 50:25 creates three partitions - 8 SMs to the target, 4 to the participant, 4 unassigned -
# so the participant budget matches the green-context row it is paired with.
add "memory-mps-interferers-4sm_mps-memsaxpy-4sm" \
    "itf|static|||$RUNNER --submit-threads 1 --dataset $DS --allocation whole --net $MOB:50:mobilenet|$ROOT/probes/corunner mem_saxpy|50:25"
add "memory-mps-interferers-4sm_mps-computegemm-4sm" \
    "itf|static|||$RUNNER --submit-threads 1 --dataset $DS --allocation whole --net $MOB:50:mobilenet|$ROOT/probes/corunner compute_gemm|50:25"

# The two-thread check on the tail. One measured client with the interferer inside its own
# process, two submitting threads, both pinned. The tail of this arm says whether the pathology
# the submission model removed returns when a computing participant shares the process.
add "memory-two-threads_computegemm-8sm-two-threads" \
    "solo|off|||taskset -c $SUBMIT_CORE,$SUBMIT_CORE_B $RUNNER --submit-threads 2 --dataset $DS --allocation greenctx --net $MOB:50:mobilenet --interferer compute_gemm:50|"

# ---------------------------------------------------------------------------
# The work-queue descriptor, on engines that have streams to declare.
#
# RetinaNet aux8 runs nine streams (one main, eight auxiliary) and Inception aux2 three, so the
# descriptor's queue half is exercised here in a way it was not on the earlier pair, whose engines
# adopted almost none. Per client set: the SMs-only control, then the declared concurrency at the
# heaviest single client's stream count (9) and at the sum of all clients' streams, each under
# both sharing scopes. The declaration is a hint to the driver, not a cap, so a null result is a
# statement about this stack.
WQAUX="$RUNNER --submit-threads 1 --dataset $DS --allocation greenctx"

add "workqueue-aux-streams_retinanet-retinanet-sms-only" \
    "solo|off|||$WQAUX --net $RN8:50:retinanet_a --net $RN8:50:retinanet_b|"
add "workqueue-aux-streams_retinanet-retinanet-device-ctx-9" \
    "solo|off|||$WQAUX --wq-scope device_ctx --wq-limit 9 --net $RN8:50:retinanet_a --net $RN8:50:retinanet_b|"
add "workqueue-aux-streams_retinanet-retinanet-balanced-9" \
    "solo|off|||$WQAUX --wq-scope green_ctx_balanced --wq-limit 9 --net $RN8:50:retinanet_a --net $RN8:50:retinanet_b|"
add "workqueue-aux-streams_retinanet-retinanet-device-ctx-18" \
    "solo|off|||$WQAUX --wq-scope device_ctx --wq-limit 18 --net $RN8:50:retinanet_a --net $RN8:50:retinanet_b|"
add "workqueue-aux-streams_retinanet-retinanet-balanced-18" \
    "solo|off|||$WQAUX --wq-scope green_ctx_balanced --wq-limit 18 --net $RN8:50:retinanet_a --net $RN8:50:retinanet_b|"

add "workqueue-aux-streams_retinanet-inception-sms-only" \
    "solo|off|||$WQAUX --net $RN8:50:retinanet --net $INC2:50:inception|"
add "workqueue-aux-streams_retinanet-inception-device-ctx-9" \
    "solo|off|||$WQAUX --wq-scope device_ctx --wq-limit 9 --net $RN8:50:retinanet --net $INC2:50:inception|"
add "workqueue-aux-streams_retinanet-inception-balanced-9" \
    "solo|off|||$WQAUX --wq-scope green_ctx_balanced --wq-limit 9 --net $RN8:50:retinanet --net $INC2:50:inception|"
add "workqueue-aux-streams_retinanet-inception-device-ctx-12" \
    "solo|off|||$WQAUX --wq-scope device_ctx --wq-limit 12 --net $RN8:50:retinanet --net $INC2:50:inception|"
add "workqueue-aux-streams_retinanet-inception-balanced-12" \
    "solo|off|||$WQAUX --wq-scope green_ctx_balanced --wq-limit 12 --net $RN8:50:retinanet --net $INC2:50:inception|"

add "workqueue-aux-streams_retinanet-retinanet-inception-sms-only" \
    "solo|off|||$WQAUX --net $RN8:35:retinanet_a --net $RN8:35:retinanet_b --net $INC2:25:inception|"
add "workqueue-aux-streams_retinanet-retinanet-inception-device-ctx-9" \
    "solo|off|||$WQAUX --wq-scope device_ctx --wq-limit 9 --net $RN8:35:retinanet_a --net $RN8:35:retinanet_b --net $INC2:25:inception|"
add "workqueue-aux-streams_retinanet-retinanet-inception-balanced-9" \
    "solo|off|||$WQAUX --wq-scope green_ctx_balanced --wq-limit 9 --net $RN8:35:retinanet_a --net $RN8:35:retinanet_b --net $INC2:25:inception|"
add "workqueue-aux-streams_retinanet-retinanet-inception-device-ctx-21" \
    "solo|off|||$WQAUX --wq-scope device_ctx --wq-limit 21 --net $RN8:35:retinanet_a --net $RN8:35:retinanet_b --net $INC2:25:inception|"
add "workqueue-aux-streams_retinanet-retinanet-inception-balanced-21" \
    "solo|off|||$WQAUX --wq-scope green_ctx_balanced --wq-limit 21 --net $RN8:35:retinanet_a --net $RN8:35:retinanet_b --net $INC2:25:inception|"

# ---------------------------------------------------------------------------
# Additivity: one target at 8 SMs (50 %), two co-runners at 4 SMs each (25 % + 25 %), so the
# device is fully used. The question is whether the interference a target takes from two
# co-runners is the sum of what each introduces alone.
#
# The triple {MobileNet, RetinaNet, Inception} is balanced: each is the target once, each pair is
# co-runners once. RetinaNet and Inception differ most of any pair available - 10 ms against
# 1.6 ms per inference, 480x640 against 299x299, ten outputs against one - which is what makes a
# sum worth reading. ResNet is a fourth target against the same pair, to compare with the 14.3 %
# and 25.9 % the corpus has for the 8/8 MobileNet-ResNet pair.
ADDT="$RUNNER --submit-threads 1 --dataset $DS --allocation greenctx"

add "interference-additivity_mobilenet-alone" \
    "solo|off|||$ADDT --net $MOB:50:mobilenet|"
add "interference-additivity_mobilenet+retinanet" \
    "solo|off|||$ADDT --net $MOB:50:mobilenet --net $RN:25:retinanet|"
add "interference-additivity_mobilenet+inception" \
    "solo|off|||$ADDT --net $MOB:50:mobilenet --net $INC:25:inception|"
add "interference-additivity_mobilenet+retinanet+inception" \
    "solo|off|||$ADDT --net $MOB:50:mobilenet --net $RN:25:retinanet --net $INC:25:inception|"

add "interference-additivity_retinanet-alone" \
    "solo|off|||$ADDT --net $RN:50:retinanet|"
add "interference-additivity_retinanet+mobilenet" \
    "solo|off|||$ADDT --net $RN:50:retinanet --net $MOB:25:mobilenet|"
add "interference-additivity_retinanet+inception" \
    "solo|off|||$ADDT --net $RN:50:retinanet --net $INC:25:inception|"
add "interference-additivity_retinanet+mobilenet+inception" \
    "solo|off|||$ADDT --net $RN:50:retinanet --net $MOB:25:mobilenet --net $INC:25:inception|"

add "interference-additivity_inception-alone" \
    "solo|off|||$ADDT --net $INC:50:inception|"
add "interference-additivity_inception+mobilenet" \
    "solo|off|||$ADDT --net $INC:50:inception --net $MOB:25:mobilenet|"
add "interference-additivity_inception+retinanet" \
    "solo|off|||$ADDT --net $INC:50:inception --net $RN:25:retinanet|"
add "interference-additivity_inception+mobilenet+retinanet" \
    "solo|off|||$ADDT --net $INC:50:inception --net $MOB:25:mobilenet --net $RN:25:retinanet|"

add "interference-additivity_resnet-alone" \
    "solo|off|||$ADDT --net $RES:50:resnet|"
add "interference-additivity_resnet+retinanet" \
    "solo|off|||$ADDT --net $RES:50:resnet --net $RN:25:retinanet|"
add "interference-additivity_resnet+inception" \
    "solo|off|||$ADDT --net $RES:50:resnet --net $INC:25:inception|"
add "interference-additivity_resnet+retinanet+inception" \
    "solo|off|||$ADDT --net $RES:50:resnet --net $RN:25:retinanet --net $INC:25:inception|"


# The stress model, under MPS static partitions only (MEASUREMENTS.md, "The stress model").
#
# stress-sensitivity: each target on 8 SMs, alone and beside the throttled SAXPY on the other 8 SMs
# at levels 0 ... 1, finer below 0.2 where the networks fall (corunner saxpy --level, achieved
# bandwidth as a fraction of full speed).
# The target's slowdown against its alone row, per level, is its sensitivity curve.
#
# stress-validation: each target on 8 SMs beside each other network on 4 SMs, as a separate process.
# These pairs are the ground truth of the prediction and never enter the model: the model is built
# from the reporter (measure/reporter.sh) and from stress-sensitivity alone.
#
# A network co-runner runs long enough to outlast the target and is stopped by the sweep; its CSVs go
# to shared memory, never to the working directory.
STRESS_TARGETS="mobilenet:$MOB resnet:$RES inception:$INC retinanet:$RN"
stress_target() { echo "$RUNNER --submit-threads 1 --dataset $DS --allocation whole --net $2:50:$1"; }
for t in $STRESS_TARGETS; do
    tn="${t%%:*}"; te="${t#*:}"
    add "stress-sensitivity_${tn}-alone" "solo|static|||$(stress_target "$tn" "$te")||50"
    for p in 000 002 004 006 008 010 015 020 030 040 050 060 070 080 090 100; do
        add "stress-sensitivity_${tn}-saxpy-L$p" \
            "itf|static|||$(stress_target "$tn" "$te")|$ROOT/probes/corunner saxpy --level $((10#$p / 100)).$(printf '%02d' $((10#$p % 100)))|50:50"
    done
    # The same curves with the stressor on 4 SMs, the co-runner geometry of stress-validation
    # (target {0,1,4,5}, stressor {2,6}), and their own alone baseline.
    add "stress-sensitivity-4sm_${tn}-alone" "solo|static|||$(stress_target "$tn" "$te")||50"
    for p in 000 002 004 006 008 010 015 020 030 040 050 060 070 080 090 100; do
        add "stress-sensitivity-4sm_${tn}-saxpy-L$p" \
            "itf|static|||$(stress_target "$tn" "$te")|$ROOT/probes/corunner saxpy --level $((10#$p / 100)).$(printf '%02d' $((10#$p % 100)))|50:25"
    done
    # The baseline: the same target beside time-based SAXPY on 8 SMs (all threads on for D of every
    # 1 ms), D = 0 ... 1.0, and its own alone row.
    add "stress-sensitivity-tb_${tn}-alone" "solo|static|||$(stress_target "$tn" "$te")||50"
    add "stress-sensitivity-tb_${tn}-tb-D000" \
        "itf|static|||$(stress_target "$tn" "$te")|$ROOT/probes/corunner saxpy --level 0|50:50"
    for d in 010 020 030 040 050 060 070 080 090 100; do
        add "stress-sensitivity-tb_${tn}-tb-D$d" \
            "itf|static|||$(stress_target "$tn" "$te")|$ROOT/probes/corunner saxpy --period-us 1000 --duty $((10#$d / 100)).$(printf '%02d' $((10#$d % 100)))|50:50"
    done
    # The same time-based SAXPY with its lines scrambled within 2 MB windows: the same bytes, less
    # DRAM-row locality, no extra page misses (scrambling the whole buffer is translation-bound:
    # 12 against 189 GB/s). Its own alone row and D = 0 (the resident kernel, as tb-D000).
    add "stress-sensitivity-tbs_${tn}-alone" "solo|static|||$(stress_target "$tn" "$te")||50"
    add "stress-sensitivity-tbs_${tn}-tbs-D000" \
        "itf|static|||$(stress_target "$tn" "$te")|$ROOT/probes/corunner saxpy --level 0|50:50"
    for d in 010 020 030 040 050 060 070 080 090 100; do
        add "stress-sensitivity-tbs_${tn}-tbs-D$d" \
            "itf|static|||$(stress_target "$tn" "$te")|$ROOT/probes/corunner saxpy --period-us 1000 --duty $((10#$d / 100)).$(printf '%02d' $((10#$d % 100))) --scramble-kb 2048|50:50"
    done
    for c in $STRESS_TARGETS; do
        cn="${c%%:*}"; ce="${c#*:}"
        [ "$cn" = "$tn" ] && continue
        add "stress-validation_${tn}+${cn}" \
            "itf|static|||$(stress_target "$tn" "$te")|$RUNNER --submit-threads 1 --dataset $DS --fixed 32 --allocation whole --net $ce:100:$cn --min-inferences 100 --min-duration 600 --csv /dev/shm/fs-stress-co-$cn|50:25"
        # Daniel's starting configuration (2026-10-10): the co-runner network on 8 SMs too (8 + 8),
        # the geometry of block 2's stressor, so ruler and co-runner have the same footprint.
        add "stress-validation-8_${tn}+${cn}" \
            "itf|static|||$(stress_target "$tn" "$te")|$RUNNER --submit-threads 1 --dataset $DS --fixed 32 --allocation whole --net $ce:100:$cn --min-inferences 100 --min-duration 600 --csv /dev/shm/fs-stress-co-$cn|50:50"
    done
done


# The L2 chapter (Daniel, 2026-10-10): separating a co-runner's presence from its use of the L2.
# Every co-runner is a corunner process on 4 SMs beside the target on 8 (shares 50:25, the geometry of
# stress-validation), so the rows compare directly with the measured pairs.
#
# l2-presence: does the presence cost depend on the co-runner's launch rate, or only on a kernel of
# its executing? spin keeps a register-only kernel resident for K us: back to back at K = 27000, 1000,
# 100 and 10 us (about 37 to 77 000 launches a second, always resident), and at K = 100 us launched
# every 200 or 1000 us (resident half and a tenth of the time). All four targets, so the cost can be
# set against each target's number of kernel boundaries.
#
# l2-gemm-sets: one fixed 288-cubed SGEMM cycling over N distinct matrix sets, so the working set grows
# (0.95 MB per set, past the 4 MB L2 at N = 5) while the work per kernel stays the same; a launch every
# GEMM_PERIOD_US for every N, so the launch rate is the same too. MobileNet only.
#
# l2-read: a kernel that re-reads a 1 MB array through the L2 for 100 us at a level of its full read
# rate, against spin with the same kernel length and launch rate: the difference is the L2 traffic.
# MobileNet only.
#
# l2-vs-dram: two co-runners that use the L2 (compute_gemm, and the 288-cubed SGEMM over 8 sets) each
# against a Steady SAXPY moving the same DRAM traffic, so the rows differ in L2 pressure only. The
# match is to the DRAM traffic each adds beside MobileNet (soc-l2 counters, minus the spin arm:
# 22.3 and 8.0 GB/s), at the level giving that rate on these 4 SMs (91.8 GB/s per unit, 2026-10-10).
# Checklist: a new family also needs lib/families.py and aggregate.py's target-first list.
# The period: on 4 SMs beside MobileNet the 288-cubed SGEMM took 102 us at N = 1 and 104 us at N = 8
# in a smoke run, but about 151 us in the sweep itself, so the 115 us period ran them back to back.
# The rate still came out the same for every N (6530 to 6670 launches a second), which is what the
# family needs. GEMM_PERIOD_US=0 runs them back to back explicitly.
GEMM_PERIOD_US="${GEMM_PERIOD_US:-115}"
for t in $STRESS_TARGETS; do
    tn="${t%%:*}"; te="${t#*:}"
    add "l2-presence_${tn}-alone" "solo|static|||$(stress_target "$tn" "$te")||50"
    for k in 27000 1000 100 10; do
        add "l2-presence_${tn}-spin-K$k" \
            "itf|static|||$(stress_target "$tn" "$te")|$ROOT/probes/corunner spin --kernel-us $k|50:25"
    done
    for p in 200 1000; do
        add "l2-presence_${tn}-spin-K100-P$p" \
            "itf|static|||$(stress_target "$tn" "$te")|$ROOT/probes/corunner spin --kernel-us 100 --period-us $p|50:25"
    done
done
t="mobilenet:$MOB"; tn="${t%%:*}"; te="${t#*:}"
add "l2-gemm-sets_${tn}-alone" "solo|static|||$(stress_target "$tn" "$te")||50"
for n in 1 2 3 4 5 8; do
    pace=""; [ "$GEMM_PERIOD_US" != 0 ] && pace=" --period-us $GEMM_PERIOD_US"
    add "l2-gemm-sets_${tn}-gemm-N$n" \
        "itf|static|||$(stress_target "$tn" "$te")|$ROOT/probes/corunner gemm --side 288 --sets $n$pace|50:25"
done
add "l2-read_${tn}-alone" "solo|static|||$(stress_target "$tn" "$te")||50"
add "l2-read_${tn}-spin-K100" \
    "itf|static|||$(stress_target "$tn" "$te")|$ROOT/probes/corunner spin --kernel-us 100|50:25"
for l in 000 025 050 100; do
    add "l2-read_${tn}-l2read-L$l" \
        "itf|static|||$(stress_target "$tn" "$te")|$ROOT/probes/corunner l2read --kernel-us 100 --level $((10#$l / 100)).$(printf '%02d' $((10#$l % 100)))|50:25"
done
add "l2-vs-dram_${tn}-alone" "solo|static|||$(stress_target "$tn" "$te")||50"
for c in "spin-K100:spin --kernel-us 100" "computegemm:compute_gemm" "saxpy-L0243:saxpy --level 0.243" \
         "gemm-N8:gemm --side 288 --sets 8 --period-us $GEMM_PERIOD_US" "saxpy-L0087:saxpy --level 0.087"; do
    add "l2-vs-dram_${tn}-${c%%:*}" \
        "itf|static|||$(stress_target "$tn" "$te")|$ROOT/probes/corunner ${c#*:}|50:25"
done


# dispatch-count (2026-10-13): does the presence cost grow with the number of co-runners, or is it
# paid once? MobileNet on 8 SMs beside two spins (resident, no memory traffic, 100 us kernels), each on
# its own 4 SMs. Read against l2-presence_mobilenet-spin-K100, the same spin alone on 4 SMs (50:25).
SPIN="$ROOT/probes/corunner spin --kernel-us"
add "dispatch-count_mobilenet-spin4x2" "itf|static|||$(stress_target mobilenet "$MOB")|$SPIN 100;$SPIN 100|50:25:25"

# stress-onoff (Daniel, 2026-10-10): does the temporal distribution of the DRAM traffic matter at the
# same mean bandwidth? Each target on 8 SMs next to SAXPY on 8 (50:50, the symmetric geometry), in two
# distributions: ON/OFF, whole full-speed units during the first D of every 400 ms period and nothing
# resident in the rest (D = 25, 50, 75, 100 %), and uniform, the same mode with 32 MB units over ~3 ms
# periods, set to the same mean GB/s (32.5, 67.1, 99.7 against 32.3, 66.7, 99.5 measured alone).
# corunner logs every ON span on CLOCK_MONOTONIC, the clock of the runner's t_start_ns / t_end_ns, so
# each inference can be placed in ON, OFF or across a transition.
# smooth (2026-10-11): the uniform distribution at the reporter's time scale. The time-based SAXPY with
# a 100 us period and a clock check every 2 elements per thread: every 0.3 ms reporter window sees the
# same pulses, at any duty (the 32 MB uniform units still filled whole windows, and the reporter's p99
# read their intensity, not their rate). Full speed is 115 GB/s here, against 135 for the plain unit.
# peak (2026-10-12): does the length of a peak matter at the same height and mean? The smooth kernel at
# duty 10 %, its ON part lasting 10, 100, 300, 1000 or 3000 us (T<us>); all move 11.3-11.8 GB/s alone.
# Hypothesis: a target inference feels the co-runner traffic averaged over its own length, so its p99
# grows with the peak length until a peak outlasts an inference.
# The spin configuration is level 0 of both rulers (2026-10-11): a co-runner resident on the 8 SMs that
# moves no data, so the zero carries the cost of a co-runner's presence and no DRAM traffic.
for t in $STRESS_TARGETS; do
    tn="${t%%:*}"; te="${t#*:}"
    add "stress-onoff_${tn}-alone" "solo|static|||$(stress_target "$tn" "$te")||50"
    add "stress-onoff_${tn}-spin" \
        "itf|static|||$(stress_target "$tn" "$te")|$ROOT/probes/corunner spin --kernel-us 100|50:50"
    for c in "onoff-D025:--onoff-ms 400 --duty 0.25" \
         "onoff-D050:--onoff-ms 400 --duty 0.50" \
         "onoff-D075:--onoff-ms 400 --duty 0.75" \
         "onoff-D100:--onoff-ms 400 --duty 1.00" \
         "uniform-D025:--mb 32 --onoff-ms 3.1 --duty 0.312" \
         "uniform-D050:--mb 32 --onoff-ms 3.0 --duty 0.537" \
         "uniform-D075:--mb 32 --onoff-ms 3.03 --duty 0.744" \
         "smooth-D025:--period-us 100 --duty 0.25 --burst 2" \
         "smooth-D050:--period-us 100 --duty 0.50 --burst 2" \
         "smooth-D075:--period-us 100 --duty 0.75 --burst 2" \
         "smooth-D100:--period-us 100 --duty 1.00 --burst 2" \
         "peak-T0010:--period-us 100 --duty 0.10 --burst 2" \
         "peak-T0100:--period-us 1000 --duty 0.10 --burst 2" \
         "peak-T0300:--period-us 3000 --duty 0.10 --burst 2" \
         "peak-T1000:--period-us 10000 --duty 0.10 --burst 2" \
         "peak-T3000:--period-us 30000 --duty 0.10 --burst 2"; do
        add "stress-onoff_${tn}-${c%%:*}" \
            "itf|static|||$(stress_target "$tn" "$te")|$ROOT/probes/corunner saxpy ${c#*:}|50:50"
    done
done


# The validation set of the p99 models (Daniel, 2026-10-13). The models were built on the four networks
# above (exp23, exp24); these runs test them on networks they never saw, and are taken after the models
# are frozen. The networks: the four in INT8 (other kernels, less memory traffic), EfficientNet-B0 (a
# CNN like the four, the easy test) and the ViT (another architecture, the hard one). Labels have no
# hyphen: aggregate.py reads the target as the configuration name up to the first - or +.
#
# stress-new: each new network's sensitivity curve, as stress-onoff's for the four (alone, the resident
# spin as level 0, smooth SAXPY at four duties), and the alone rows of the four FP16 networks, which are
# targets in the new pairs and need an alone row from the same session.
# stress-validation-new: 30 pairs of 8 + 8 (agreed with the user): the INT8 networks among themselves
# (12), EfficientNet and the ViT against each FP16 network in both roles (16), and with each other (2).
NEW_TARGETS="mobilenetint8:$MOBQ resnetint8:$RESQ inceptionint8:$INCQ retinanetint8:$RNQ efficientnet:$EFF vit:$VIT"
for t in $NEW_TARGETS; do
    tn="${t%%:*}"; te="${t#*:}"
    add "stress-new_${tn}-alone" "solo|static|||$(stress_target "$tn" "$te")||50"
    add "stress-new_${tn}-spin" \
        "itf|static|||$(stress_target "$tn" "$te")|$ROOT/probes/corunner spin --kernel-us 100|50:50"
    for d in 025 050 075 100; do
        add "stress-new_${tn}-smooth-D$d" \
            "itf|static|||$(stress_target "$tn" "$te")|$ROOT/probes/corunner saxpy --period-us 100 --duty $((10#$d / 100)).$(printf '%02d' $((10#$d % 100))) --burst 2|50:50"
    done
done
for t in $STRESS_TARGETS; do
    add "stress-new_${t%%:*}-alone" "solo|static|||$(stress_target "${t%%:*}" "${t#*:}")||50"
done
new_pair() {   # target name, engine, co-runner name, engine: the co-runner as in stress-validation-8
    add "stress-validation-new_${1}+${3}" \
        "itf|static|||$(stress_target "$1" "$2")|$RUNNER --submit-threads 1 --dataset $DS --fixed 32 --allocation whole --net $4:100:$3 --min-inferences 100 --min-duration 600 --csv /dev/shm/fs-stress-co-$3|50:50"
}
INT8_TARGETS="mobilenetint8:$MOBQ resnetint8:$RESQ inceptionint8:$INCQ retinanetint8:$RNQ"
for t in $INT8_TARGETS; do
    for c in $INT8_TARGETS; do
        [ "$t" = "$c" ] || new_pair "${t%%:*}" "${t#*:}" "${c%%:*}" "${c#*:}"
    done
done
for n in "efficientnet:$EFF" "vit:$VIT"; do
    for f in $STRESS_TARGETS; do
        new_pair "${n%%:*}" "${n#*:}" "${f%%:*}" "${f#*:}"
        new_pair "${f%%:*}" "${f#*:}" "${n%%:*}" "${n#*:}"
    done
done
new_pair efficientnet "$EFF" vit "$VIT"
new_pair vit "$VIT" efficientnet "$EFF"


# Geometry (the user, 2026-10-28): the L2 counter model, frozen on the 8 + 8 pairs, tested unchanged on
# other splits and with two co-runners. The four development networks plus EfficientNet and the ViT
# (option C), so the test covers a new geometry and new networks at once.
#
# stress-split-412 / -610 / -124: the target on 4, 6 or 12 SMs (shares 25, 37, 75; 2-SM chunks round
# 37 to 3 chunks) and the co-runner on the rest. Each target alone (the rest empty), beside spin (the
# dispatch cost with no traffic, against the model's p_t on that partition) and beside every other
# network: all 30 ordered pairs of the six.
# stress-sizes: each network alone on 8 and 10 SMs. With the alone rows of the splits (4, 6, 12 SMs)
# they give the inference rate at every size, which scales the frozen 8-SM L to the other sizes.
# stress-triple: 8 + 4 + 4. Each target alone, beside one spin on 4 SMs and two spins on 4 + 4 (the
# growth of the dispatch cost, checked per target against the 1.59 measured on MobileNet), beside each
# single network on 4 SMs (all 30 ordered pairs at 8 + 4), and beside two different networks: every
# development target with each pair of the other three and with EfficientNet + ViT, and EfficientNet
# (ViT) as target with ViT (EfficientNet) and each development network. 24 triples.
# power-check-off / -on: MobileNet alone on 8 SMs, run once with POWER=0 and once with POWER=1, to see
# that the hwmon sampler does not move the p99.
GEO_NETS="$STRESS_TARGETS efficientnet:$EFF vit:$VIT"
geo_co() { echo "$RUNNER --submit-threads 1 --dataset $DS --fixed 32 --allocation whole --net $2:100:$1 --min-inferences 100 --min-duration 600 --csv /dev/shm/fs-stress-co-$1"; }
eng_of() { local n; for n in $GEO_NETS; do [ "${n%%:*}" = "$1" ] && echo "${n#*:}"; done; }
for sp in 412:25 610:37 124:75; do
    for t in $GEO_NETS; do
        tn="${t%%:*}"; te="${t#*:}"
        add "stress-split-${sp%%:*}_${tn}-alone" "solo|static|||$(stress_target "$tn" "$te")||${sp#*:}"
        add "stress-split-${sp%%:*}_${tn}-spin" "itf|static|||$(stress_target "$tn" "$te")|$SPIN 100|${sp#*:}"
        for c in $GEO_NETS; do
            [ "$c" = "$t" ] && continue
            add "stress-split-${sp%%:*}_${tn}+${c%%:*}" \
                "itf|static|||$(stress_target "$tn" "$te")|$(geo_co "${c%%:*}" "${c#*:}")|${sp#*:}"
        done
    done
done
for t in $GEO_NETS; do
    add "stress-sizes_${t%%:*}-alone08" "solo|static|||$(stress_target "${t%%:*}" "${t#*:}")||50"
    add "stress-sizes_${t%%:*}-alone10" "solo|static|||$(stress_target "${t%%:*}" "${t#*:}")||63"
done
for t in $GEO_NETS; do
    tn="${t%%:*}"; te="${t#*:}"
    add "stress-triple_${tn}-alone" "solo|static|||$(stress_target "$tn" "$te")||50"
    add "stress-triple_${tn}-spin4" "itf|static|||$(stress_target "$tn" "$te")|$SPIN 100|50:25"
    add "stress-triple_${tn}-spin4x2" "itf|static|||$(stress_target "$tn" "$te")|$SPIN 100;$SPIN 100|50:25:25"
    for c in $GEO_NETS; do
        [ "$c" = "$t" ] && continue
        add "stress-triple_${tn}+${c%%:*}" \
            "itf|static|||$(stress_target "$tn" "$te")|$(geo_co "${c%%:*}" "${c#*:}")|50:25"
    done
done
geo_triple() {  # target, co-runner a, co-runner b
    add "stress-triple_${1}+${2}+${3}" \
        "itf|static|||$(stress_target "$1" "$(eng_of "$1")")|$(geo_co "$2" "$(eng_of "$2")");$(geo_co "$3" "$(eng_of "$3")")|50:25:25"
}
DEV="mobilenet resnet inception retinanet"
for t in $DEV; do
    others=(); for c in $DEV; do [ "$c" = "$t" ] || others+=("$c"); done
    geo_triple "$t" "${others[0]}" "${others[1]}"
    geo_triple "$t" "${others[0]}" "${others[2]}"
    geo_triple "$t" "${others[1]}" "${others[2]}"
    geo_triple "$t" efficientnet vit
done
for c in $DEV; do
    geo_triple efficientnet vit "$c"
    geo_triple vit efficientnet "$c"
done
add "power-check-off_mobilenet-alone" "solo|static|||$(stress_target mobilenet "$MOB")||50"
add "power-check-on_mobilenet-alone" "solo|static|||$(stress_target mobilenet "$MOB")||50"

# Final check (the user, 2026-11-09): the normalized model, s - 1 = p_t + (b0 + b1 (8/n) L_t) L_c, on
# splits never measured, in a new session; the generalization to other sizes only, so no configuration
# with two co-runners. stress-sizes-check runs first: each network alone on 2, 6, 8 and 14 SMs (shares
# 12, 37, 50, 88; the rest of the device is an empty partition). geometry.py check-predict freezes the
# predictions from these rows before any other row of the check exists. stress-split-check-214 / -142 /
# -66: the target on 2, 14 or 6 SMs and the co-runner on 14, 2 or 6 (6+6 leaves 2 SMs unassigned); each
# target beside spin and beside every other network, all 30 ordered pairs. The families are also
# declared in analysis/lib/families.py.
for t in $GEO_NETS; do
    for s in 02:12 06:37 08:50 14:88; do
        add "stress-sizes-check_${t%%:*}-alone${s%%:*}" "solo|static|||$(stress_target "${t%%:*}" "${t#*:}")||${s#*:}"
    done
done
for sp in 214:12 142:88 66:37:37; do
    for t in $GEO_NETS; do
        tn="${t%%:*}"; te="${t#*:}"
        add "stress-split-check-${sp%%:*}_${tn}-spin" "itf|static|||$(stress_target "$tn" "$te")|$SPIN 100|${sp#*:}"
        for c in $GEO_NETS; do
            [ "$c" = "$t" ] && continue
            add "stress-split-check-${sp%%:*}_${tn}+${c%%:*}" \
                "itf|static|||$(stress_target "$tn" "$te")|$(geo_co "${c%%:*}" "${c#*:}")|${sp#*:}"
        done
    done
done

# Energy at equal work (the professor, 2026-11-09: the same number of inferences of each network, and the
# total energy consumed). energy-alone-16: each network alone on the whole GPU, one static partition of all
# 16 SMs ("100:", a one-share list), standard protocol, for its power, throughput and energy per inference
# there. energy-same-n, run with MIN_INF=10000 MIN_DUR=0 so that every network stops by itself after the
# same 10000 inferences: four pairs on 8+4 launched together (kind pair: both start at once and the sweep
# waits for both; POWER=1 samples until the last exits), and each of their networks alone on its partition
# and on the whole GPU. The pairs span the saving computed from the 30 s runs: inception+efficientnet (the
# largest), resnet+mobilenet, mobilenet+resnet (the thesis example) and mobilenet+retinanet (the smallest).
# The families are also declared in analysis/lib/families.py.
for en_t in $GEO_NETS; do
    add "energy-alone-16_${en_t%%:*}-alone16" "solo|static|||$(stress_target "${en_t%%:*}" "${en_t#*:}")||100:"
done
for en_p in inception:efficientnet resnet:mobilenet mobilenet:resnet mobilenet:retinanet; do
    en_a=${en_p%%:*} en_b=${en_p#*:}
    add "energy-same-n_${en_a}+${en_b}" \
        "pair|static|||$(stress_target "$en_a" "$(eng_of "$en_a")")|$(stress_target "$en_b" "$(eng_of "$en_b")")|50:25"
done
energy_share() { case "$1" in 04) echo 25 ;; 08) echo 50 ;; 16) echo "100:" ;; esac; }
for en_s in mobilenet:08 mobilenet:04 resnet:08 resnet:04 retinanet:04 inception:08 efficientnet:04 \
            mobilenet:16 resnet:16 retinanet:16 inception:16 efficientnet:16; do
    add "energy-same-n_${en_s%%:*}-alone${en_s#*:}" \
        "solo|static|||$(stress_target "${en_s%%:*}" "$(eng_of "${en_s%%:*}")")||$(energy_share "${en_s#*:}")"
done

# Tenants (the professor, 2026-11-09): split the 16 SMs hierarchically, 16 -> 8+8 -> 8+4+4 -> 4+4+4+4, and
# find how far adding tenants pays in time and energy. energy-tenants is run like energy-same-n
# (MIN_INF=10000 MIN_DUR=0, POWER=1): k of the four development networks launched together on the
# k-tenant layout, each stopping after the same 10000 inferences and keeping its partition until then
# (running tenants are never resized). Two tenants: the 6 pairs on 8+8. Three: each network on 8 SMs (the
# first one named) with each pair of the other three on 4+4, 12 layouts. Four: all four on 4+4+4+4. Each
# network alone on the whole GPU, in the same session, is the baseline. The family is also declared in
# analysis/lib/families.py.
et_cmd() { stress_target "$1" "$(eng_of "$1")"; }
et_dev=($DEV)
for et_t in $DEV; do
    add "energy-tenants_${et_t}-alone16" "solo|static|||$(et_cmd "$et_t")||100:"
done
for et_i in 0 1 2; do
    for et_j in $(seq $((et_i + 1)) 3); do
        add "energy-tenants_${et_dev[$et_i]}+${et_dev[$et_j]}" \
            "pair|static|||$(et_cmd "${et_dev[$et_i]}")|$(et_cmd "${et_dev[$et_j]}")|50"
    done
done
for et_t in $DEV; do
    et_o=(); for et_c in $DEV; do [ "$et_c" = "$et_t" ] || et_o+=("$et_c"); done
    for et_p in 0:1 0:2 1:2; do
        et_a=${et_o[${et_p%:*}]} et_b=${et_o[${et_p#*:}]}
        add "energy-tenants_${et_t}+${et_a}+${et_b}" \
            "pair|static|||$(et_cmd "$et_t")|$(et_cmd "$et_a");$(et_cmd "$et_b")|50:25:25"
    done
done
add "energy-tenants_${et_dev[0]}+${et_dev[1]}+${et_dev[2]}+${et_dev[3]}" \
    "pair|static|||$(et_cmd "${et_dev[0]}")|$(et_cmd "${et_dev[1]}");$(et_cmd "${et_dev[2]}");$(et_cmd "${et_dev[3]}")|25:25:25:25"

# Tenants on the shared GPU (the professor, 2026-11-10): the sets of energy-tenants launched together with
# no static partition, every network free to use all 16 SMs: energy-tenants-mpsdefault under the MPS daemon
# with no partitions, energy-tenants-nomps with no daemon, where the driver time-slices the processes.
# Without partitions the position of a network no longer matters, so the three networks of a triple are
# one configuration, not three layouts: 6 pairs, 4 triples and the quad. energy-tenants-mpsdefault also
# re-runs the four networks alone on the whole GPU, with the same command as energy-tenants, so that both
# arms have a baseline from their own session. Run like energy-tenants; also declared in
# analysis/lib/families.py.
for et_arm in mpsdefault:on nomps:off; do
    et_f="energy-tenants-${et_arm%%:*}" et_m="${et_arm#*:}"
    if [ "$et_m" = on ]; then
        for et_t in $DEV; do
            add "${et_f}_${et_t}-alone16" "solo|static|||$(et_cmd "$et_t")||100:"
        done
    fi
    for et_i in 0 1 2; do
        for et_j in $(seq $((et_i + 1)) 3); do
            add "${et_f}_${et_dev[$et_i]}+${et_dev[$et_j]}" \
                "pair|$et_m|||$(et_cmd "${et_dev[$et_i]}")|$(et_cmd "${et_dev[$et_j]}")|"
        done
    done
    for et_x in 3 2 1 0; do          # each triple is the four networks less one
        et_o=(); for et_k in 0 1 2 3; do [ "$et_k" = "$et_x" ] || et_o+=("${et_dev[$et_k]}"); done
        add "${et_f}_${et_o[0]}+${et_o[1]}+${et_o[2]}" \
            "pair|$et_m|||$(et_cmd "${et_o[0]}")|$(et_cmd "${et_o[1]}");$(et_cmd "${et_o[2]}")|"
    done
    add "${et_f}_${et_dev[0]}+${et_dev[1]}+${et_dev[2]}+${et_dev[3]}" \
        "pair|$et_m|||$(et_cmd "${et_dev[0]}")|$(et_cmd "${et_dev[1]}");$(et_cmd "${et_dev[2]}");$(et_cmd "${et_dev[3]}")|"
done

# Periodic loads (the professor, 2026-11-10): the networks released like cameras (runner --levels; the
# schedule is Periodic in include/config.hpp) instead of back to back, at ascending loads in one process:
# the classification networks from 15 to 960 Hz in steps of sqrt 2 (15, 30 and 60 are the camera rates),
# RetinaNet on every third tick (5 to 320 Hz), 2000 ticks per level. Releases synchronized (sync: every
# process at offset 0) or staggered (stag: the i-th of k at i/k of a tick). No job is dropped: the budget,
# gamma x the p99 alone on 16 SMs, is applied by analysis/periodic.py. Every family runs with POWER=1 and
# RUN_TIMEOUT=900 (a sweep is about 8 minutes). Also declared in analysis/lib/families.py.
#   periodic-alone16  each development network alone on the whole GPU
#   periodic-freq     resnet+inception and mobilenet+retinanet, synchronized, on 8+8 (static) and on the
#                     shared GPU (MPS default), at three locked GPU clocks: the suffix f<MHz> names the
#                     clock, which measure/gpu-freq.sh sets (root) and GPU_FREQ=<Hz> makes the guard check
#   periodic-88       the 6 pairs, sync and stag, on 8+8 (static), MPS default and no MPS
#   periodic-844      the 12 static layouts of 8+4+4, and the 4 triples on MPS default and no MPS, sync
#                     and stag
PER_LEVELS="15,21.21,30,42.43,60,84.85,120,169.71,240,339.41,480,678.82,960"
per_cmd() {  # $1 = network, $2 = its first release in ticks after the window start
    local every=1; [ "$1" = retinanet ] && every=3
    echo "$(et_cmd "$1") --levels $PER_LEVELS --jobs-per-level 2000 --every $every --offset-frac $2"
}
for pt in $DEV; do
    add "periodic-alone16_${pt}" "solo|static|||$(per_cmd "$pt" 0)||100:"
done
for pf in 1300 816 612; do
    for pp in resnet:inception mobilenet:retinanet; do
        pa=${pp%%:*} pb=${pp#*:}
        add "periodic-freq_${pa}+${pb}-static-f$pf" "pair|static|||$(per_cmd "$pa" 0)|$(per_cmd "$pb" 0)|50"
        add "periodic-freq_${pa}+${pb}-mpsdefault-f$pf" "pair|on|||$(per_cmd "$pa" 0)|$(per_cmd "$pb" 0)|"
    done
done
for pi in 0 1 2; do
    for pj in $(seq $((pi + 1)) 3); do
        pa=${et_dev[$pi]} pb=${et_dev[$pj]}
        for pr in sync:0 stag:0.5; do
            pn="${pa}+${pb}" po="${pr#*:}" ps="${pr%%:*}"
            add "periodic-88_${pn}-static-$ps" "pair|static|||$(per_cmd "$pa" 0)|$(per_cmd "$pb" "$po")|50"
            add "periodic-88_${pn}-mpsdefault-$ps" "pair|on|||$(per_cmd "$pa" 0)|$(per_cmd "$pb" "$po")|"
            add "periodic-88_${pn}-nomps-$ps" "pair|off|||$(per_cmd "$pa" 0)|$(per_cmd "$pb" "$po")|"
        done
    done
done
for pr in sync:0:0 stag:0.3333:0.6667; do
    ps=${pr%%:*} po=${pr#*:}; po1=${po%%:*} po2=${po#*:}
    for pt in $DEV; do
        et_o=(); for et_c in $DEV; do [ "$et_c" = "$pt" ] || et_o+=("$et_c"); done
        for et_p in 0:1 0:2 1:2; do
            pa=${et_o[${et_p%:*}]} pb=${et_o[${et_p#*:}]}
            add "periodic-844_${pt}+${pa}+${pb}-static-$ps" \
                "pair|static|||$(per_cmd "$pt" 0)|$(per_cmd "$pa" "$po1");$(per_cmd "$pb" "$po2")|50:25:25"
        done
    done
    for et_x in 3 2 1 0; do
        et_o=(); for et_k in 0 1 2 3; do [ "$et_k" = "$et_x" ] || et_o+=("${et_dev[$et_k]}"); done
        pn="${et_o[0]}+${et_o[1]}+${et_o[2]}"
        pc="$(per_cmd "${et_o[0]}" 0)|$(per_cmd "${et_o[1]}" "$po1");$(per_cmd "${et_o[2]}" "$po2")"
        add "periodic-844_${pn}-mpsdefault-$ps" "pair|on|||$pc|"
        add "periodic-844_${pn}-nomps-$ps" "pair|off|||$pc|"
    done
done

# Completing the periodic and clock tables (the user, 2026-11-17).
#   periodic-alone8, periodic-alone4  each development network alone on 8 and on 4 SMs with periodic
#                     requests: its light-load p99 on the partition it gets, the base a prediction (and a
#                     budget) would need there; periodic-alone16 has only the whole GPU
#   periodic-clock    the no-MPS arm of periodic-freq at the three clocks, and 8+8 at the maximum clock
#                     again as the same-session reference of the energy. Not "periodic-freq-...": --exp
#                     matches by prefix, and periodic-freq's own commands would pick it up
#   energy-clock      the back-to-back counterpart of periodic-freq: the same two pairs, each network
#                     completing 10000 inferences, on 8+8, MPS default and no MPS, and each network alone
#                     on the whole GPU (one after the other), at the three clocks. Run like energy-tenants
#                     (POWER=1 MIN_INF=10000 MIN_DUR=0 RUN_TIMEOUT=1200), with GPU_FREQ
#   periodic-4444     the four networks together, sync and stag (the i-th of four at i/4 of a tick), on
#                     4+4+4+4 (static), MPS default and no MPS
for pt in $DEV; do
    add "periodic-alone8_${pt}" "solo|static|||$(per_cmd "$pt" 0)||50"
    add "periodic-alone4_${pt}" "solo|static|||$(per_cmd "$pt" 0)||25"
done
for pp in resnet:inception mobilenet:retinanet; do
    pa=${pp%%:*} pb=${pp#*:}
    add "periodic-clock_${pa}+${pb}-static-f1300" "pair|static|||$(per_cmd "$pa" 0)|$(per_cmd "$pb" 0)|50"
    for pf in 1300 816 612; do
        add "periodic-clock_${pa}+${pb}-nomps-f$pf" "pair|off|||$(per_cmd "$pa" 0)|$(per_cmd "$pb" 0)|"
    done
done
for pf in 1300 816 612; do
    for pt in $DEV; do
        add "energy-clock_${pt}-alone16-f$pf" "solo|static|||$(et_cmd "$pt")||100:"
    done
    for pp in resnet:inception mobilenet:retinanet; do
        pa=${pp%%:*} pb=${pp#*:}
        add "energy-clock_${pa}+${pb}-static-f$pf" "pair|static|||$(et_cmd "$pa")|$(et_cmd "$pb")|50"
        add "energy-clock_${pa}+${pb}-mpsdefault-f$pf" "pair|on|||$(et_cmd "$pa")|$(et_cmd "$pb")|"
        add "energy-clock_${pa}+${pb}-nomps-f$pf" "pair|off|||$(et_cmd "$pa")|$(et_cmd "$pb")|"
    done
done
pn="${et_dev[0]}+${et_dev[1]}+${et_dev[2]}+${et_dev[3]}"
for pr in sync:0:0:0 stag:0.25:0.5:0.75; do
    ps=${pr%%:*} po=${pr#*:}; po1=${po%%:*} po=${po#*:}; po2=${po%%:*} po3=${po#*:}
    pc="$(per_cmd "${et_dev[0]}" 0)|$(per_cmd "${et_dev[1]}" "$po1");$(per_cmd "${et_dev[2]}" "$po2");$(per_cmd "${et_dev[3]}" "$po3")"
    add "periodic-4444_${pn}-static-$ps" "pair|static|||$pc|25:25:25:25"
    add "periodic-4444_${pn}-mpsdefault-$ps" "pair|on|||$pc|"
    add "periodic-4444_${pn}-nomps-$ps" "pair|off|||$pc|"
done

# The light-load slowdown (the professor, 2026-11-18): alone with periodic requests, a job after an idle
# gap longer than about 10 ms takes a constant 0.33-0.39 ms more GPU time, on every network and size. The
# clocks are locked, so the suspect is the GPU power gating (ELPG, adaptive on board 1), which root
# switches in /sys/devices/platform/17000000.gpu/elpg_enable; ELPG=0 makes the guard check it is off.
#   periodic-elpg     periodic-alone16 with ELPG off. Not "periodic-alone16-...": --exp matches by prefix
for pt in $DEV; do
    add "periodic-elpg_${pt}" "solo|static|||$(per_cmd "$pt" 0)||100:"
done

# The energy of the GPU power gating (the professor, 2026-11-19): MobileNet and ResNet alone on the whole
# GPU at 30, 120 and 480 Hz, 60 s of frames each (one level per run), with ELPG off and on: the p99 and
# the energy of the same work in the same time. 30 Hz is the camera rate (every job after a long idle),
# 120 Hz the transition, 480 Hz the control (ELPG never engages, so a difference there is drift). The
# arms alternate run by run in one session (off on on off ...), the queue switching elpg_enable itself
# (group-writable for the session, a root step) with ELPG=<0|1> for the guard.
#   elpg-energy       <network>-<rate>hz-<off|on>
for ea in off on; do
    for pt in mobilenet resnet; do
        for eh in 30 120 480; do
            add "elpg-energy_${pt}-${eh}hz-${ea}" \
                "solo|static|||$(et_cmd "$pt") --levels $eh --jobs-per-level $((eh * 60)) --every 1 --offset-frac 0||100:"
        done
    done
done

# ELPG off, the reference from 2026-11-19 (the professor): the admission controller's periodic data measured
# again, and the mixed workloads he asked for, with ELPG=0 (the guard's default).
#   mixed-88          one network periodic (named first, the target) next to one back to back (a co-runner
#                     that outlasts it, its rows kept as r<k>_co1.csv), both directions of the 6 pairs, at
#                     the camera rates 15, 30 and 60 Hz (RetinaNet on every third tick), 60 s of frames per
#                     run, on 8+8 (static), MPS default and no MPS. No release phase: the back-to-back
#                     network has no frames.
#   periodic-off-88   periodic-88 with ELPG off. Not "periodic-88-...": --exp matches by prefix
#   periodic-off-844, periodic-off-4444   periodic-844 and periodic-4444 with ELPG off
#   periodic-off-clock  periodic-freq and periodic-clock with ELPG off, in one family: the two pairs on 8+8,
#                     MPS default and no MPS at the three clocks (GPU_FREQ), all in one session, so 8+8
#                     at 1300.5 MHz is the energy reference of every arm
mixed_co() { echo "$RUNNER --submit-threads 1 --dataset $DS --fixed 32 --allocation whole --net $(eng_of "$1"):100:$1 --min-inferences 100 --min-duration 600 --csv /dev/shm/fs-mixed-co-$1"; }
for ma in $DEV; do
    for mb in $DEV; do
        [ "$ma" = "$mb" ] && continue
        me=1; [ "$ma" = retinanet ] && me=3
        for mh in 15 30 60; do
            mc="$(et_cmd "$ma") --levels $mh --jobs-per-level $((mh * 60)) --every $me --offset-frac 0"
            add "mixed-88_${ma}+${mb}-${mh}hz-static" "itf|static|||$mc|$(mixed_co "$mb")|50:50"
            add "mixed-88_${ma}+${mb}-${mh}hz-mpsdefault" "itf|on|||$mc|$(mixed_co "$mb")|"
            add "mixed-88_${ma}+${mb}-${mh}hz-nomps" "itf|off|||$mc|$(mixed_co "$mb")|"
        done
    done
done
for pi in 0 1 2; do
    for pj in $(seq $((pi + 1)) 3); do
        pa=${et_dev[$pi]} pb=${et_dev[$pj]}
        for pr in sync:0 stag:0.5; do
            pn="${pa}+${pb}" po="${pr#*:}" ps="${pr%%:*}"
            add "periodic-off-88_${pn}-static-$ps" "pair|static|||$(per_cmd "$pa" 0)|$(per_cmd "$pb" "$po")|50"
            add "periodic-off-88_${pn}-mpsdefault-$ps" "pair|on|||$(per_cmd "$pa" 0)|$(per_cmd "$pb" "$po")|"
            add "periodic-off-88_${pn}-nomps-$ps" "pair|off|||$(per_cmd "$pa" 0)|$(per_cmd "$pb" "$po")|"
        done
    done
done
for pr in sync:0:0 stag:0.3333:0.6667; do
    ps=${pr%%:*} po=${pr#*:}; po1=${po%%:*} po2=${po#*:}
    for pt in $DEV; do
        et_o=(); for et_c in $DEV; do [ "$et_c" = "$pt" ] || et_o+=("$et_c"); done
        for et_p in 0:1 0:2 1:2; do
            pa=${et_o[${et_p%:*}]} pb=${et_o[${et_p#*:}]}
            add "periodic-off-844_${pt}+${pa}+${pb}-static-$ps" \
                "pair|static|||$(per_cmd "$pt" 0)|$(per_cmd "$pa" "$po1");$(per_cmd "$pb" "$po2")|50:25:25"
        done
    done
    for et_x in 3 2 1 0; do
        et_o=(); for et_k in 0 1 2 3; do [ "$et_k" = "$et_x" ] || et_o+=("${et_dev[$et_k]}"); done
        pn="${et_o[0]}+${et_o[1]}+${et_o[2]}"
        pc="$(per_cmd "${et_o[0]}" 0)|$(per_cmd "${et_o[1]}" "$po1");$(per_cmd "${et_o[2]}" "$po2")"
        add "periodic-off-844_${pn}-mpsdefault-$ps" "pair|on|||$pc|"
        add "periodic-off-844_${pn}-nomps-$ps" "pair|off|||$pc|"
    done
done
pn="${et_dev[0]}+${et_dev[1]}+${et_dev[2]}+${et_dev[3]}"
for pr in sync:0:0:0 stag:0.25:0.5:0.75; do
    ps=${pr%%:*} po=${pr#*:}; po1=${po%%:*} po=${po#*:}; po2=${po%%:*} po3=${po#*:}
    pc="$(per_cmd "${et_dev[0]}" 0)|$(per_cmd "${et_dev[1]}" "$po1");$(per_cmd "${et_dev[2]}" "$po2");$(per_cmd "${et_dev[3]}" "$po3")"
    add "periodic-off-4444_${pn}-static-$ps" "pair|static|||$pc|25:25:25:25"
    add "periodic-off-4444_${pn}-mpsdefault-$ps" "pair|on|||$pc|"
    add "periodic-off-4444_${pn}-nomps-$ps" "pair|off|||$pc|"
done
for pf in 1300 816 612; do
    for pp in resnet:inception mobilenet:retinanet; do
        pa=${pp%%:*} pb=${pp#*:}
        add "periodic-off-clock_${pa}+${pb}-static-f$pf" "pair|static|||$(per_cmd "$pa" 0)|$(per_cmd "$pb" 0)|50"
        add "periodic-off-clock_${pa}+${pb}-mpsdefault-f$pf" "pair|on|||$(per_cmd "$pa" 0)|$(per_cmd "$pb" 0)|"
        add "periodic-off-clock_${pa}+${pb}-nomps-f$pf" "pair|off|||$(per_cmd "$pa" 0)|$(per_cmd "$pb" 0)|"
    done
done

# Dynamic on the splits it selects (the professor, 2026-12-01: 14+2 first, where the L2 model under-predicts the
# 14-SM tenant, then 6+10, 4+12 and 6+6; a few workloads and rates, the configurations the controller selects
# and those near the admission threshold). The units come from the admission-controller simulator (commit
# 214bdbb, main.py periodic: the runs that settle the most of Dynamic's unknown decisions per board minute,
# distinct networks, 12 h), made regular: every pair on 14+2 in both placements, each network periodic next
# to the other back to back, and Inception with MobileNet on 6+6; three synchronized ladders it picked; and two
# ladders each on 6+10 and 4+12, near the threshold, for the model check (the user, 2026-12-01). Static, ELPG
# off. A configuration name carries the sizes, <network>@<SMs>, the periodic network first (mixed-split) or
# the larger partition first (periodic-off-split). Shares: 2, 6, 8, 14 SMs as stress-sizes-check (12, 37, 50,
# 88 %), 4, 10, 12 SMs = 25, 63, 75 %; 6+6 leaves 4 SMs unassigned.
#   mixed-split          one network periodic at 15, 30 or 60 Hz for 60 s next to one back to back, as mixed-88
#   periodic-off-split   two networks with synchronized frames up the whole ladder, as periodic-off-88 sync
share_of() { case "$1" in 2) echo 12;; 4) echo 25;; 6) echo 37;; 8) echo 50;; 10) echo 63;; 12) echo 75;; 14) echo 88;; esac; }
mixed_split() {  # $1 = the periodic network, $2 = its SMs, $3 = the network back to back, $4 = its SMs
    local me=1 mh; [ "$1" = retinanet ] && me=3
    for mh in 15 30 60; do
        add "mixed-split_$1@$2+$3@$4-${mh}hz-static" \
            "itf|static|||$(et_cmd "$1") --levels $mh --jobs-per-level $((mh * 60)) --every $me --offset-frac 0|$(mixed_co "$3")|$(share_of "$2"):$(share_of "$4")"
    done
}
for ma in $DEV; do
    for mb in $DEV; do
        [ "$ma" = "$mb" ] && continue
        mixed_split "$ma" 14 "$mb" 2
        mixed_split "$ma" 2 "$mb" 14
    done
done
mixed_split inception 6 mobilenet 6
mixed_split mobilenet 6 inception 6
for sp in inception@14+mobilenet@2 retinanet@14+mobilenet@2 resnet@14+retinanet@2 \
          retinanet@12+mobilenet@4 inception@12+resnet@4 inception@10+retinanet@6 mobilenet@10+resnet@6; do
    pa=${sp%%+*} pb=${sp#*+}
    add "periodic-off-split_${sp}-static-sync" \
        "pair|static|||$(per_cmd "${pa%@*}" 0)|$(per_cmd "${pb%@*}" 0)|$(share_of "${pa#*@}"):$(share_of "${pb#*@}")"
done

# The approximations of the periodic truth (the professor, 2026-12-01), on 8+8, static, ELPG off, for the two
# pairs where staggered frames came closest to synchronized ones in periodic-off-88 (mobilenet+retinanet,
# resnet+retinanet, within 0.2 %) and the one where the phase mattered most (resnet+inception):
#   periodic-off-phase   the second network released a quarter, three quarters or a random fraction of a tick
#                        after the first (q1, q3, r1-r3; half a tick is periodic-off-88's stag), and with it
#                        (s0, synchronized: the same-session reference, the user 2026-12-01), at the camera
#                        rates 15, 30 and 60 Hz with 2000 frames each, as the ladders.
#                        r1-r3 drawn once: python3 -c "import random; r = random.Random(20261201);
#                        print([round(r.random(), 4) for _ in range(3)])"
#   periodic-off-rates   both periodic at different rates, 15+30 and 30+60 Hz in both orders, 60 s of frames
#   periodic-off-join    the second-named network periodic at 30 Hz is already running (a co-runner whose
#                        frames start 1 s after its warm-up, 120 s of them), and the first-named joins it 20 s
#                        later, periodic at 30 Hz for 60 s: the transient of an admission and the steady state
#                        after it. Run with CO_LEAD=20 ORIGIN_DELAY_S=50, so the newcomer still has the usual
#                        30 s from its launch to its first frame
per_cam() {  # $1 = network, $2 = its first release in ticks: the camera rates only, 2000 frames each
    local every=1; [ "$1" = retinanet ] && every=3
    echo "$(et_cmd "$1") --levels 15,30,60 --jobs-per-level 2000 --every $every --offset-frac $2"
}
per_one() {  # $1 = network, $2 = rate (Hz), $3 = seconds of frames: one rate, first release at the window start
    local every=1; [ "$1" = retinanet ] && every=3
    echo "$(et_cmd "$1") --levels $2 --jobs-per-level $(($2 * $3)) --every $every --offset-frac 0"
}
for pp in mobilenet:retinanet resnet:retinanet resnet:inception; do
    pa=${pp%%:*} pb=${pp#*:}
    for ph in s0:0 q1:0.25 q3:0.75 r1:0.1418 r2:0.9672 r3:0.1489; do
        add "periodic-off-phase_${pa}+${pb}-static-${ph%%:*}" "pair|static|||$(per_cam "$pa" 0)|$(per_cam "$pb" "${ph#*:}")|50"
    done
    for pr in 15:30 30:15 30:60 60:30; do
        add "periodic-off-rates_${pa}+${pb}-${pr%%:*}+${pr#*:}hz-static" \
            "pair|static|||$(per_one "$pa" "${pr%%:*}" 60)|$(per_one "$pb" "${pr#*:}" 60)|50"
    done
    for pj in "$pa:$pb" "$pb:$pa"; do
        jn=${pj%%:*} jr=${pj#*:}
        add "periodic-off-join_${jn}+${jr}-30hz-static" \
            "itf|static|||$(per_one "$jn" 30 60)|$(per_one "$jr" 30 120) --fixed 32 --csv /dev/shm/fs-join-co-$jr|50:50"
    done
done

# The Energy Saving profile (the professor, 2026-12-01: two or three static GPU clocks, ELPG off, the controller
# optimizing SMs and energy within the chosen one; the user chose 1300.5 MHz, Performance, and 816 MHz, Energy
# Saving): what the admission controller needs at 816 MHz for the four development networks, and the runs that
# judge its decisions there (16 and 8+8). Run with GPU_FREQ=816000000 after root locks the clock, except the
# -f1300 anchors (GPU_FREQ=1300500000): the alone rows of the catalog again at the maximum clock in the same
# session, to bound the drift between sessions of the power and rate the profiles are compared with.
#   clock-alone        each network alone back to back on 2-16 SMs (p99, rate, power: the profile, and L and
#                      p scaled as at 1300.5 MHz, geometry.inputs), and on 8 and 16 SMs at 1300.5 MHz
#   clock-pairs        the 12 ordered pairs on 8+8 back to back, the co-runner's rows kept (the counter model's
#                      check at 816 MHz; B and u_1 of the energy model)
#   clock-idle         MobileNet and ResNet alone on 16 SMs at 30, 120 and 480 Hz for 60 s (P0, as elpg-energy)
#   periodic-off-816   the six pairs on 8+8 with synchronized frames up the ladder (as periodic-off-88 sync)
#   mixed-816          one network periodic at 15, 30 or 60 Hz next to one back to back on 8+8 (as mixed-88)
for t in $DEV; do
    for n in 2 4 6 8 10 12 14 16; do
        sh=$(share_of $n); [ $n = 16 ] && sh="100:"
        add "clock-alone_${t}-alone$(printf %02d $n)-f816" "solo|static|||$(et_cmd "$t")||$sh"
    done
    add "clock-alone_${t}-alone08-f1300" "solo|static|||$(et_cmd "$t")||50"
    add "clock-alone_${t}-alone16-f1300" "solo|static|||$(et_cmd "$t")||100:"
    for c in $DEV; do
        [ "$c" = "$t" ] && continue
        add "clock-pairs_${t}+${c}" "itf|static|||$(et_cmd "$t")|$(geo_co "$c" "$(eng_of "$c")")|50:50"
    done
done
for pt in mobilenet resnet; do
    for eh in 30 120 480; do
        add "clock-idle_${pt}-${eh}hz" \
            "solo|static|||$(et_cmd "$pt") --levels $eh --jobs-per-level $((eh * 60)) --every 1 --offset-frac 0||100:"
    done
done
for pi in 0 1 2; do
    for pj in $(seq $((pi + 1)) 3); do
        pa=${et_dev[$pi]} pb=${et_dev[$pj]}
        add "periodic-off-816_${pa}+${pb}-static-sync" "pair|static|||$(per_cmd "$pa" 0)|$(per_cmd "$pb" 0)|50"
    done
done
for ma in $DEV; do
    for mb in $DEV; do
        [ "$ma" = "$mb" ] && continue
        me=1; [ "$ma" = retinanet ] && me=3
        for mh in 15 30 60; do
            add "mixed-816_${ma}+${mb}-${mh}hz-static" \
                "itf|static|||$(et_cmd "$ma") --levels $mh --jobs-per-level $((mh * 60)) --every $me --offset-frac 0|$(mixed_co "$mb")|50:50"
        done
    done
done
