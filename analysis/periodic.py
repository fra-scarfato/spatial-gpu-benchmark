#!/usr/bin/env python3
"""periodic.py - the networks released like cameras instead of back to back (the professor, 2026-11-10).

    python3 analysis/periodic.py <family>         per configuration and load level: each network's p99 GPU
                                                  time, response and wait, the miss share, the energy and
                                                  the GPU clock of the level; the highest level all the
                                                  networks sustain, per gamma, on the p99 GPU time and
                                                  on the p99 response
    python3 analysis/periodic.py tables           the summaries of sec:stress-periodic across families:
                                                  alone by size, energy, p99 at 30 Hz, the models, the
                                                  clock (after every family and catalog.py)
    python3 analysis/periodic.py elpg             the GPU power gating (ELPG) off against on: MobileNet
                                                  alone at every rate, and the energy campaign (after
                                                  periodic.py periodic-elpg and elpg-energy)
    python3 analysis/periodic.py energy-model     the energy model with periodic requests, ELPG off: its
                                                  idle power, its error on every level, and the choice
                                                  of the cheapest configuration (after the ELPG-off
                                                  families, elpg-energy and catalog.py)
    python3 analysis/periodic.py approx           the approximations of the admission simulator's truth: the
                                                  phase, two rates, a network joining one already running
                                                  (after periodic-off-phase, -rates and -join)
    python3 analysis/periodic.py check <prefix>   the structure of one run (the queues' smoke step)
    python3 analysis/periodic.py selftest

A periodic run (runner --levels; the schedule is Periodic in include/config.hpp) has one process per
network, each stepping through the same ascending load levels: a window of release ticks, then a 1 s gap.
Every job has a release, a start and an end on CLOCK_MONOTONIC and a GPU time on its stream (gpu_ms):

    response = end - release     what a camera frame waits for its result
    wait     = start - release   the time in the network's FIFO, behind its own previous job
    GPU time = gpu_ms            the inference itself, slowed by the other networks

No job is ever dropped, so the deadline is applied here, at any value. Each network's budget is
D = gamma x its p99 GPU time alone on the whole GPU, back to back (the alone runs of energy-tenants), the
same at every level. The deadline is on the p99 GPU time (the professor, 2026-12-01: the work is about GPU
interference, and nothing here optimizes the CPU side). A level passes when, for every network, the median
over the runs of the p99 GPU time is within D and the network keeps up: the median p99 wait stays below
WAIT_MS, since a network falling behind grows a queue while its GPU time may still look fine. The p99
response, the GPU time plus the wait and the host's work around the inference, is the complementary
metric: its median within D, with no wait rule, since a queue already shows in it. The highest level a
configuration sustains is the last one before the first that fails (a level a network never reached,
because it stopped on overload, fails). The miss share (jobs over D) and
the stretching it implies are the metrics of Zahaf et al., RTNS 2026, Section 8.2. The energy of a level
is the rails integrated over its window, from the first release to the last end of any network: every
arm of a family releases the same jobs in the same windows, so the energies are at equal work.

In mixed-88 the second network runs back to back next to the periodic first one, a co-runner of the sweep
that starts 3 s earlier and is stopped after it, its rows in r<k>_co1.csv. Its inferences inside a level's
window count for that level, each released when it starts: wait 0, response its own time.
"""
import csv
import functools
import glob
import os
import statistics as st
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import geometry as G

GAMMAS = (2, 3, 5)      # the budgets shown; the thesis's gamma is the user's and the professor's choice
WAIT_MS = 1.0           # a network keeps up at a level while its median p99 wait stays below this


def periodic_jobs(path):
    """{level Hz: [(release, start, end, gpu_ms)]} of one latency CSV written under --levels, its "bench"
    rows, times in seconds of CLOCK_MONOTONIC; {} for a closed-loop file (level_hz 0 or absent)."""
    out = {}
    for r in csv.DictReader(open(path)):
        hz = float(r.get("level_hz") or 0)
        if r["phase"] == "bench" and hz > 0:
            out.setdefault(hz, []).append((int(r["t_release_ns"]) / 1e9, int(r["t_start_ns"]) / 1e9,
                                           int(r["t_end_ns"]) / 1e9, float(r["gpu_ms"])))
    return out


def run_networks(prefix):
    """{network: periodic_jobs} of one run: <prefix>_<network>_latencies.csv, or <prefix>_latencies.csv
    named after its configuration (a solo run)."""
    run, cfg = os.path.basename(prefix), os.path.basename(os.path.dirname(prefix))
    return {os.path.basename(f)[len(run) + 1:-len("_latencies.csv")] or nets_of(cfg)[0]: periodic_jobs(f)
            for f in sorted(glob.glob(prefix + "_*latencies.csv"))}


def corunner_jobs(prefix):
    """{network: [(start, end, gpu_ms)]} of the back-to-back co-runners of one run (mixed-88): the k-th
    co-runner's rows, <prefix>_co<k>.csv, under the (k+1)-th network of the configuration; {} without."""
    cfg, out = os.path.basename(os.path.dirname(prefix)), {}
    for k, net in enumerate(nets_of(cfg)[1:], 1):
        f = "%s_co%d.csv" % (prefix, k)
        if os.path.exists(f):
            out[net] = [(int(r["t_start_ns"]) / 1e9, int(r["t_end_ns"]) / 1e9, float(r["gpu_ms"]))
                        for r in csv.DictReader(open(f)) if r["phase"] == "bench"]
    return out


def check(prefix):
    """The structure of one periodic run: per network and level, releases evenly spaced (to the 1 ns of
    rounding), no job starting before its release or ending before it starts, and each level's first
    release at least the 1 s gap after the previous level's last. Prints the jobs and the p99 wait per
    level; AssertionError on a violation."""
    nets = run_networks(prefix)
    assert nets and all(nets.values()), "no periodic rows for " + prefix
    for net, jobs in nets.items():
        last = None
        for hz in sorted(jobs):
            rel = np.array([j[0] for j in jobs[hz]])
            if len(rel) > 1:
                gaps = np.diff(rel)
                assert gaps.max() - gaps.min() < 3e-9, "%s %g Hz: uneven releases" % (net, hz)
            assert all(r <= s < e for r, s, e, g in jobs[hz]), "%s %g Hz: a job before its release" % (net, hz)
            assert last is None or rel[0] - last >= 1.0, "%s %g Hz: no gap before the level" % (net, hz)
            last = rel[-1]
            wait = [1e3 * (s - r) for r, s, e, g in jobs[hz]]
            print("  %-10s %7.2f Hz  %5d jobs  p99 wait %.3f ms" % (net, hz, len(jobs[hz]), np.percentile(wait, 99)))


def clock_log(path):
    """[(uptime_s, GPU Hz)] from a _power.log that records the clock (9 columns, since 2026-11-10)."""
    out = []
    for line in open(path, errors="replace"):
        f = line.split()
        if len(f) == 9 and f[0][0].isdigit():
            out.append((float(f[0]), float(f[7])))
    return out


def level_rows(fam):
    """One row per configuration, run, level and network of a periodic family (bench/<fam>/<cfg>/r*)."""
    c99 = {n: v[2] for n, v in G.tenants_alone("energy-tenants").items()}
    d = os.path.join(G.P.BENCH, fam)
    if not os.path.isdir(d):
        sys.exit("no %s runs in %s" % (fam, d))
    rows = []
    for cfg in sorted(os.listdir(d)):
        # The periodic families always run with POWER=1, so each run is the prefix of its power log.
        prefixes = sorted(f[:-len("_power.log")] for f in glob.glob(os.path.join(d, cfg, "r*_power.log")))
        for pre in prefixes:
            nets = run_networks(pre)
            if not nets or not all(nets.values()):
                continue
            power = G.power_log(pre + "_power.log")
            clock = clock_log(pre + "_power.log")
            co = corunner_jobs(pre)
            for hz in sorted({h for jobs in nets.values() for h in jobs}):
                t0 = min(j[0] for jobs in nets.values() for j in jobs.get(hz, []))
                t1 = max(j[2] for jobs in nets.values() for j in jobs.get(hz, []))
                clk = [c for t, c in clock if t0 <= t <= t1]
                level = {net: jobs.get(hz) for net, jobs in nets.items()}
                level.update({net: [(s, s, e, g) for s, e, g in js if t0 <= s and e <= t1] for net, js in co.items()})
                for net, js in level.items():
                    if not js:
                        continue
                    resp = np.array([1e3 * (e - r) for r, s, e, g in js])
                    row = dict(family=fam, config=cfg, run=os.path.basename(pre), level_hz=hz, network=net,
                               jobs=len(js), gpu_p99_ms=round(float(np.percentile([g for r, s, e, g in js], 99)), 4),
                               resp_p99_ms=round(float(np.percentile(resp, 99)), 4),
                               wait_p99_ms=round(float(np.percentile([1e3 * (s - r) for r, s, e, g in js], 99)), 4),
                               level_s=round(t1 - t0, 3), level_J=round(G.rails_energy(power, t0, t1), 2),
                               clk_min_MHz=round(min(clk) / 1e6, 1) if clk else "",
                               clk_max_MHz=round(max(clk) / 1e6, 1) if clk else "")
                    for g in GAMMAS:
                        row["miss_g%d" % g] = round(float(np.mean(resp > g * c99[net])), 5)
                    rows.append(row)
    return rows, c99


def level_passes(med, nets, D):
    """Does every network meet its budget D[net] at a level? {"gpu": on the p99 GPU time, keeping up,
    "resp": on the p99 response}, med(net, column) being the median over the runs of that column."""
    return dict(gpu=all(med(n, "wait_p99_ms") < WAIT_MS and med(n, "gpu_p99_ms") <= D[n] for n in nets),
                resp=all(med(n, "resp_p99_ms") <= D[n] for n in nets))


def cmd_family(fam):
    rows, c99 = level_rows(fam)
    G.write("periodic-%s.csv" % fam, rows)
    print("budgets: D = gamma x p99 alone on 16 SMs, back to back: " +
          "  ".join("%s %.2f ms" % (n, v) for n, v in sorted(c99.items())))
    by = {}
    for r in rows:
        by.setdefault(r["config"], {}).setdefault(r["level_hz"], {}).setdefault(r["network"], []).append(r)
    for cfg, levels in by.items():
        nets = sorted({n for lv in levels.values() for n in lv})
        runs = len({r["run"] for r in rows if r["config"] == cfg})
        print("\n%s (%d runs): per network p99 GPU / response / wait (ms), medians of the runs; level energy, clock" % (cfg, runs))
        ok_until = {(k, g): None for k in ("gpu", "resp") for g in GAMMAS}
        failed = set()
        for hz in sorted(levels):
            lv = levels[hz]
            med = lambda n, k: st.median(r[k] for r in lv[n])
            cells = "  ".join("%s %.2f/%.2f/%.2f" % (n, med(n, "gpu_p99_ms"), med(n, "resp_p99_ms"), med(n, "wait_p99_ms"))
                              if n in lv else "%s -" % n for n in nets)
            every = [r for n in lv for r in lv[n]]
            energy = st.median(r["level_J"] for r in lv[nets[0]]) if nets[0] in lv else float("nan")
            clk = [r for r in every if r["clk_min_MHz"] != ""]
            clock = "%.1f-%.1f MHz" % (min(r["clk_min_MHz"] for r in clk), max(r["clk_max_MHz"] for r in clk)) if clk else "clock ?"
            complete = all(n in lv and len(lv[n]) == runs for n in nets)
            for g in GAMMAS:
                passes = level_passes(med, nets, {n: g * c99[n] for n in nets}) if complete else {}
                for k in ("gpu", "resp"):
                    if passes.get(k) and (k, g) not in failed:
                        ok_until[(k, g)] = hz
                    elif not passes.get(k):
                        failed.add((k, g))
            print("  %7.2f Hz  %s  | %6.0f J  %s" % (hz, cells, energy, clock))
        top = lambda k, g: "%g Hz" % ok_until[(k, g)] if ok_until[(k, g)] else "none"
        print("  highest level sustained, p99 GPU time (p99 response): " + "  ".join(
            "gamma %d: %s (%s)" % (g, top("gpu", g), top("resp", g)) for g in GAMMAS))


# ------------------------------------------------------------------ the thesis tables
#
# What no single family prints: each network alone on 16, 8 and 4 SMs; the energy and the p99 at 30 Hz of
# every configuration against the others of its set; the p99 models against the partitions; the energy at
# the lower clocks. Everything is read from the CSVs cmd_family writes, and, for the models, from the
# catalog catalog.py exports for the admission-controller simulator (the models' inputs and frozen
# outputs, made by the functions behind the model chapters). A level counts for a configuration only
# where every network keeps up: every run reached it and the median p99 wait is below 1 ms.

SIZES = {2: (8, 8), 3: (8, 4, 4), 4: (4, 4, 4, 4)}      # a static layout: the first-named network on the largest
ALONE = {16: "periodic-alone16", 8: "periodic-alone8", 4: "periodic-alone4"}
NETS = ("mobilenet", "resnet", "inception", "retinanet")
LIGHT, BUSY = 170, 240     # up to 170 Hz the GPU idles between frames; from 240 Hz it hardly does
F = 1.27                   # the counter model's composition factor with two co-runners (tab:stress-triple-norm)


@functools.lru_cache(None)
def medians(fam):
    """{(config, Hz, network): dict(gpu, resp, wait, J, ok)} of periodic-<fam>.csv, medians over the runs;
    ok: the network keeps up at that level."""
    path = os.path.join(G.C.AGG, "periodic-%s.csv" % fam)
    if not os.path.exists(path):
        sys.exit("no %s: run periodic.py %s first" % (path, fam))
    by, runs = {}, {}
    for r in csv.DictReader(open(path)):
        by.setdefault((r["config"], float(r["level_hz"]), r["network"]), []).append(r)
        runs.setdefault(r["config"], set()).add(r["run"])
    out = {}
    for (cfg, hz, net), rs in by.items():
        m = {k: st.median(float(r[c]) for r in rs) for k, c in
             (("gpu", "gpu_p99_ms"), ("resp", "resp_p99_ms"), ("wait", "wait_p99_ms"), ("J", "level_J"))}
        m["ok"] = len(rs) == len(runs[cfg]) and m["wait"] < WAIT_MS
        out[(cfg, hz, net)] = m
    return out


def nets_of(cfg):
    return [t.split("@")[0] for t in cfg.split("-")[0].split("+")]


def sizes_of(cfg):
    """The SMs of each tenant of a static configuration: in its name, <network>@<SMs> (the split families of
    2026-12-01), or else the layout SIZES gives its number of tenants."""
    ts = cfg.split("-")[0].split("+")
    return [int(t.split("@")[1]) for t in ts] if "@" in ts[0] else list(SIZES[len(ts)])


def keeps_up(m, cfg, hz):
    return all(m.get((cfg, hz, n), {}).get("ok") for n in nets_of(cfg))


def span(v):
    return "%.2f (%.2f-%.2f)" % (st.median(v), min(v), max(v)) if v else "-"


def catalog():
    """The catalog's networks {(net, SMs): row}, 8 + 8 members {(target, co-runner): row}, constants, and
    the measured p99 back to back {(configuration, net): ms} (each tenant's worst, as the simulator)."""
    rows = lambda name: list(csv.DictReader(open(os.path.join(G.C.AGG, "catalog-%s.csv" % name))))
    if not os.path.exists(os.path.join(G.C.AGG, "catalog-networks.csv")):
        sys.exit("no catalog in %s: run catalog.py first" % G.C.AGG)
    num = lambda r: {k: float(v) if v not in ("", None) and k not in ("net", "target", "corunner") else v
                     for k, v in r.items()}
    nets = {(r["net"], int(r["sms"])): num(r) for r in rows("networks")}
    pairs = {(r["target"], r["corunner"]): num(r) for r in rows("pairs88")}
    const = {r["name"]: float(r["value"]) for r in rows("constants")}
    meas = {}
    for r in rows("measured"):
        k = (r["config"], r["net"])
        meas[k] = max(meas.get(k, 0.0), float(r["p99_ms"]))
    return nets, pairs, const, meas


def table_alone(nets):
    print("\nalone (tab:stress-periodic-alone-sizes): p99 GPU time (ms) back to back, and periodic, the median over"
          " the levels of 15-120 Hz it keeps up at")
    for net in NETS:
        for n, fam in ALONE.items():
            v = [x["gpu"] for (c, hz, x_net), x in medians(fam).items() if x_net == net and hz <= 120.01 and x["ok"]]
            b = nets[(net, n)]["p99_ms"]
            print("  %-10s %2d SMs  back to back %6.2f  15-120 Hz %6.2f  ratio %.2f" % (net, n, b, st.median(v),
                                                                                       st.median(v) / b))


def table_energy():
    print("\nenergy (tab:stress-periodic-energy): each level over the partitions with synchronized frames (the"
          " layout with the least energy at that level), at the levels every configuration of the set keeps up"
          " at; median (range) over the sets, layouts and levels")
    for fam in ("periodic-88", "periodic-844", "periodic-4444"):
        m, sets, out = medians(fam), {}, {}
        for c, _, _ in m:
            sets.setdefault(frozenset(nets_of(c)), set()).add(c)
        for cfgs in sets.values():
            for hz in sorted({h for c, h, _ in m if c in cfgs}):
                if not all(keeps_up(m, c, hz) for c in cfgs):
                    continue
                J = lambda c: m[(c, hz, nets_of(c)[0])]["J"]
                ref = min(J(c) for c in cfgs if c.split("-")[1:] == ["static", "sync"])
                for c in cfgs:
                    out.setdefault(tuple(c.split("-")[1:]), []).append(J(c) / ref)
        for k in sorted(out):
            print("  %-14s %-12s %s" % (fam, " ".join(k), span(out[k])))


def table_p99(hz=30.0):
    print("\np99 response (ms) at %g Hz (tab:stress-periodic-p99): range over the sets and layouts" % hz)
    for n, fam in ALONE.items():
        if n == 16:
            print("  %-36s %s" % ("alone on 16 SMs", "  ".join("%s %.2f" % (x, medians(fam)[(x, hz, x)]["resp"])
                                                              for x in NETS)))
    for fams in (("periodic-88", "periodic-844"), ("periodic-4444",)):
        rows = {}
        for fam in fams:
            for (c, h, net), x in medians(fam).items():
                nets, (mode, rel) = nets_of(c), c.split("-")[1:3]
                if h == hz:
                    where = "partition of %d SMs" % SIZES[len(nets)][nets.index(net)] if mode == "static" else mode
                    rows.setdefault((where, rel), {}).setdefault(net, []).append(x["resp"])
        for (where, rel), v in sorted(rows.items()):
            print("  %-36s %s" % ("%s: %s, %s" % ("+".join(fams), where, rel), "  ".join(
                "%s %.2f-%.2f" % (x, min(v[x]), max(v[x])) if x in v else "%s -" % x for x in NETS)))


def l2(nets, const, config, i):
    """The normalized counter model (geometry.normalized), with f and g when two or more co-runners run."""
    net, n = config[i]
    load = sum(nets[t]["L"] for j, t in enumerate(config) if j != i)
    many = len(config) > 2
    return G.predict((const["b0"], const["b1"]), nets[(net, n)]["p"], 8.0 * nets[(net, n)]["L"] / n, load,
                     g=const["g"] if many else 1.0, f=F if many else 1.0)


def ensemble(pairs, const, config, i):
    """The maximum of the three corrected models (sec:stress-bound): 8 + 8 only."""
    m = pairs[(config[i][0], config[1 - i][0])]
    return max(m["smooth"] + const["shift_smooth"], m["temporal"] + const["shift_temporal"],
               m["l2"] + const["shift_l2"])


def model_errors(nets, slowdown, fam, sms, releases, hz_ok, periodic_base, margin):
    """[(network, error)] of every tenant on `sms` SMs of the static configurations of fam, at the levels
    hz_ok accepts that every network keeps up at; in mixed-88 the releases are "periodic" (the first network)
    and "b2b" (the second, back to back). The prediction is base x (slowdown + margin), base the
    p99 alone on the same SMs back to back or periodic at the same level; the error, predicted minus
    measured p99 GPU time, is in points of the p99 alone back to back on those SMs."""
    m, out = medians(fam), []
    for (c, hz, net), x in sorted(m.items()):
        nets_c, (mode, rel) = nets_of(c), c.split("-")[1:3]
        if fam.startswith("mixed"):     # <periodic>+<back to back>-<rate>-<mode>: the release is the role
            mode, rel = c.split("-")[2], "periodic" if net == nets_c[0] else "b2b"
        if mode != "static" or rel not in releases or not hz_ok(hz) or not keeps_up(m, c, hz):
            continue
        config = list(zip(nets_c, sizes_of(c)))
        i = nets_c.index(net)
        if config[i][1] != sms:
            continue
        b2b = nets[config[i]]["p99_ms"]
        base = medians(ALONE[sms])[(net, hz, net)]["gpu"] if periodic_base else b2b
        out.append((net, 100 * (base * (slowdown(config, i) + margin) - x["gpu"]) / b2b))
    return out


def table_models(nets, pairs, const, meas):
    print("\nmodels (tab:stress-periodic-models): error in points; n, mean e, mean |e|, under, mean under, worst")
    L2 = lambda config, i: l2(nets, const, config, i)
    MAX = lambda config, i: ensemble(pairs, const, config, i)
    rows = [("L2", L2, "periodic-88", 8), ("L2", L2, "periodic-844", 8), ("L2", L2, "periodic-844", 4),
            ("Max", MAX, "periodic-88", 8)]
    light, busy = (lambda hz: hz <= LIGHT + 0.01), (lambda hz: hz >= BUSY - 0.01)

    def show(label, e):
        e = [x for _, x in e]
        under = [x for x in e if x < 0]
        print("  %-44s %4d %+7.1f %6.1f %4d %6s %7s" % (label, len(e), st.mean(e), st.mean(map(abs, e)), len(under),
              "%.1f" % -st.mean(under) if under else "-", "%.1f" % min(e) if under else "-"))

    for title, hz_ok, base, releases in (("up to %d Hz, base back to back" % LIGHT, light, False, ("sync", "stag")),
                                         ("up to %d Hz, base periodic" % LIGHT, light, True, ("sync", "stag")),
                                         ("from %d Hz, base back to back" % BUSY, busy, False, (("sync", "stag"),))):
        print("  " + title)
        for name, model, fam, sms in rows:
            for rel in releases:
                rel = rel if isinstance(rel, tuple) else (rel,)
                show("%s %s on %d, %s" % (name, fam, sms, "+".join(rel)),
                     model_errors(nets, model, fam, sms, rel, hz_ok, base, 0.03))
    # The prose of the thesis: the counter model on 8 + 8 by network, its own margin of 9 points
    # (tab:stress-pessimism), and the slowdown measured back to back with no margin.
    e = model_errors(nets, L2, "periodic-88", 8, ("sync", "stag"), light, False, 0.03)
    print("  L2 8+8 up to %d Hz, base back to back, under by network: " % LIGHT + "  ".join(
        "%s %d/%d" % (n, sum(x < 0 for m, x in e if m == n), sum(m == n for m, x in e)) for n in NETS))
    for base in (False, True):
        e = [x for _, _, fam, sms in rows[:3] for x in model_errors(nets, L2, fam, sms, ("sync", "stag"), light,
                                                                     base, 0.09)]
        show("L2 + 9 points, all layouts, base %s" % ("periodic" if base else "back to back"), e)
    key = lambda config: "+".join(sorted("%s@%d" % t for t in config))
    measured = lambda config, i: meas[(key(config), config[i][0])] / nets[config[i]]["p99_ms"]
    show("measured slowdown back to back, no margin, 8+8",
         model_errors(nets, measured, "periodic-88", 8, ("sync", "stag"), light, False, 0.0))
    # ELPG off (the reference from 2026-11-19), base back to back: 8 + 8 so far, the pairs and the mixed
    # workloads, whose rates (15-60 Hz) are all light.
    print("  ELPG off, up to %d Hz" % LIGHT)
    off = (("periodic-off-88", "sync"), ("periodic-off-88", "stag"), ("mixed-88", "periodic"), ("mixed-88", "b2b"))
    for name, model in (("L2", L2), ("Max", MAX)):
        for fam, rel in off:
            show("%s %s on 8, %s" % (name, fam, rel), model_errors(nets, model, fam, 8, (rel,), light, False, 0.03))
    print("  ELPG off, from %d Hz" % BUSY)
    for name, model in (("L2", L2), ("Max", MAX)):
        show("%s periodic-off-88 on 8, sync+stag" % name,
             model_errors(nets, model, "periodic-off-88", 8, ("sync", "stag"), busy, False, 0.03))
    for name, model, margin in (("L2 + 9 points", L2, 0.09), ("measured slowdown back to back, no margin", measured, 0.0)):
        for fam, rel in off:
            show("%s, %s %s" % (name, fam, rel), model_errors(nets, model, fam, 8, (rel,), light, False, margin))


def table_clock():
    print("\nclock (tab:stress-periodic-clock): energy over 8+8 at 1300.5 MHz of the same family (session), at the"
          " levels every configuration of the pair in that family keeps up at; median (range)")
    for pair in ("resnet+inception", "mobilenet+retinanet"):
        for fam in ("periodic-freq", "periodic-clock", "periodic-off-clock"):
            m = medians(fam)
            cfgs = sorted({c for c, _, _ in m if c.startswith(pair + "-")})
            ref = pair + "-static-f1300"
            ok = [hz for hz in sorted({h for _, h, _ in m}) if all(keeps_up(m, c, hz) for c in cfgs)]
            print("  %s, %s: %g-%g Hz" % (pair, fam, ok[0], ok[-1]))
            for c in cfgs:
                J = lambda cfg, hz: m[(cfg, hz, nets_of(cfg)[0])]["J"]
                print("    %-40s %s" % (c, span([J(c, hz) / J(ref, hz) for hz in ok])))


# ------------------------------------------------------------------ the approximations of the truth
#
# The admission simulator judges what no run measured with bounds (the user's option C, 2026-11-21): one
# rate, any phase -> the run with synchronized frames; two rates on partitions -> each network's mixed run,
# periodic next to the other back to back. The professor (2026-12-01) asked to check them, and what an
# admission does to a network already running. All on 8+8, static, ELPG off, against the runs the simulator
# uses (periodic-off-88, mixed-88), measured in an earlier session.

def table_approx():
    print("\napproximations: p99 GPU time over the bound the simulator uses, per network and rate (medians of the"
          " runs); n, over 1, max ratio (where), and the same for the p99 response")
    sync, mixed = medians("periodic-off-88"), medians("mixed-88")

    def show(label, ratios):
        for k in ("gpu", "resp"):
            r = [(x[k], w) for x, w in ratios]
            worst = max(r) if r else (float("nan"), "")
            print("  %-34s %-4s n %3d  over 1: %3d  max %.3f (%s)" % (label, k, len(r), sum(v > 1 for v, _ in r), *worst))

    # Phases: every phase against synchronized frames, both networks, wherever every run keeps up; the
    # reference is the run the simulator uses, and the synchronized arm of the same session (s0)
    m = medians("periodic-off-phase")
    for pair in sorted({c.split("-")[0] for c, _, _ in m}):
        for label, ref_of in (("sync 19-20 Nov", lambda hz, net: sync.get((pair + "-static-sync", hz, net))),
                              ("sync same session", lambda hz, net: m.get((pair + "-static-s0", hz, net)))):
            ratios = []
            for (c, hz, net), x in m.items():
                ref = ref_of(hz, net)
                if c.startswith(pair + "-") and not c.endswith("-s0") and ref and keeps_up(m, c, hz) and x["ok"]:
                    ratios.append(({k: x[k] / ref[k] for k in ("gpu", "resp")},
                                   "%s %g Hz %s" % (c.split("-")[-1], hz, net)))
            show("phase %s, %s" % (pair, label), ratios)
    # Different rates: each network against its mixed run at its own rate
    m = medians("periodic-off-rates")
    for pair in sorted({c.split("-")[0] for c, _, _ in m}):
        ratios = []
        for (c, hz, net), x in m.items():
            if not c.startswith(pair + "-") or not x["ok"]:
                continue
            other = [n for n in nets_of(c) if n != net][0]
            ref = mixed.get(("%s+%s-%dhz-static" % (net, other, hz), hz, net))
            if ref:
                ratios.append(({k: x[k] / ref[k] for k in ("gpu", "resp")}, "%s %g Hz %s" % (c.split("-")[1], hz, net)))
        show("rates " + pair, ratios)
    table_join()


def join_windows(prefix, lead_s=10.0, settle_s=2.0):
    """One periodic-off-join run: {window: p99 GPU time (ms)} of the network already running (its rows in
    <prefix>_co1.csv) before the newcomer (its frames released until lead_s before the newcomer's first
    inference, warm-up included: the engine load comes before that), in the transient (until settle_s after
    the newcomer's first frame) and in the steady state (until the newcomer's last frame ends); and of the
    newcomer, its warm-up and first settle_s of frames against its steady state. None if a file is missing."""
    co, new = prefix + "_co1.csv", glob.glob(prefix + "_latencies.csv")
    if not os.path.exists(co) or not new:
        return None
    rows = lambda f: [r for r in csv.DictReader(open(f))]
    inc = [(int(r["t_release_ns"]) / 1e9, float(r["gpu_ms"])) for r in rows(co) if r["phase"] == "bench"]
    nr = rows(new[0])
    t_join = min(int(r["t_start_ns"]) / 1e9 for r in nr)
    bench = [(int(r["t_release_ns"]) / 1e9, int(r["t_end_ns"]) / 1e9, float(r["gpu_ms"])) for r in nr
             if r["phase"] == "bench"]
    t_frames, t_end = min(b[0] for b in bench), max(b[1] for b in bench)
    p99 = lambda v: float(np.percentile(v, 99)) if len(v) else float("nan")
    return dict(
        before=p99([g for t, g in inc if t < t_join - lead_s]),
        transient=p99([g for t, g in inc if t_join - lead_s <= t < t_frames + settle_s]),
        steady=p99([g for t, g in inc if t_frames + settle_s <= t <= t_end]),
        new_warmup_max=max(float(r["gpu_ms"]) for r in nr if r["phase"] != "bench"),
        new_first=p99([g for t, _, g in bench if t < t_frames + settle_s]),
        new_steady=p99([g for t, _, g in bench if t >= t_frames + settle_s]))


def table_join():
    print("\njoin: the running network's p99 GPU time (ms) before the newcomer, in the transient and in the steady"
          " state, against its synchronized 8+8 run at 30 Hz; the newcomer's largest warm-up inference, first"
          " 2 s and steady state; medians of the runs")
    d = os.path.join(G.P.BENCH, "periodic-off-join")
    sync = medians("periodic-off-88")
    for cfg in sorted(os.listdir(d)) if os.path.isdir(d) else []:
        ws = [w for w in (join_windows(p[:-len("_power.log")]) for p in sorted(glob.glob(os.path.join(d, cfg, "r*_power.log"))))
              if w]
        if not ws:
            continue
        newcomer, running = nets_of(cfg)
        pair = "+".join(n for n in NETS if n in (newcomer, running))
        ref = sync.get((pair + "-static-sync", 30.0, running), {}).get("gpu", float("nan"))
        med = lambda k: st.median(w[k] for w in ws)
        print("  %-36s %d runs  %s %.2f / %.2f / %.2f (sync %.2f)  %s warm-up max %.2f, first %.2f, steady %.2f" % (
            cfg, len(ws), running, med("before"), med("transient"), med("steady"), ref, newcomer,
            med("new_warmup_max"), med("new_first"), med("new_steady")))


# ------------------------------------------------------------------ the GPU power gating
#
# With ELPG on (the Jetson default), a job after about 10 ms of idle GPU waits ~0.4 ms for the wake-up.
# periodic-elpg is periodic-alone16 with ELPG off (one run of MobileNet). elpg-energy runs MobileNet and
# ResNet alone on 16 SMs at 30, 120 and 480 Hz, 60 s per run, ELPG off and on alternating run by run
# (off-on, on-off, ...), ten runs per arm in one session, so that the drift of the energy between sessions
# cancels: the energies are compared only as off over on of the same round.


def table_elpg():
    on, off = medians("periodic-alone16"), medians("periodic-elpg")
    print("\nELPG, MobileNet alone on 16 SMs (tab:stress-periodic-elpg): p99 GPU time / response (ms), ELPG on "
          "(periodic-alone16, median of the runs) and off (periodic-elpg)")
    for k in sorted(off, key=lambda k: k[1]):
        if k in on:
            print("  %7.2f Hz  on %.3f / %.3f   off %.3f / %.3f" % (k[1], on[k]["gpu"], on[k]["resp"],
                                                                off[k]["gpu"], off[k]["resp"]))


def table_elpg_energy():
    by = {}         # (network, Hz) -> arm -> run -> {gpu, resp, J, W}
    for r in csv.DictReader(open(os.path.join(G.C.AGG, "periodic-elpg-energy.csv"))):
        v = dict(gpu=float(r["gpu_p99_ms"]), resp=float(r["resp_p99_ms"]), J=float(r["level_J"]))
        v["W"] = v["J"] / float(r["level_s"])
        by.setdefault((r["network"], float(r["level_hz"])), {}).setdefault(r["config"].rsplit("-", 1)[1], {})[r["run"]] = v
    print("\nELPG energy (tab:stress-periodic-elpg-energy): alone on 16 SMs, ELPG off / on, medians of the runs: "
          "p99 GPU time and response (ms), range of the on arm's p99 GPU time, power (W); energy off over on, "
          "paired by round, median (range)")
    for (net, hz), arms in sorted(by.items()):
        off, on = arms["off"], arms["on"]
        med = lambda d, k: st.median(x[k] for x in d.values())
        ratio = [off[r]["J"] / on[r]["J"] for r in sorted(off.keys() & on.keys())]
        gon = [x["gpu"] for x in on.values()]
        print("  %-9s %3g Hz  GPU %.3f / %.3f (on %.3f-%.3f)  resp %.3f / %.3f  %.2f / %.2f W  energy %.3f (%.3f-%.3f), %d pairs" % (
            net, hz, med(off, "gpu"), med(on, "gpu"), min(gon), max(gon), med(off, "resp"), med(on, "resp"),
            med(off, "W"), med(on, "W"), st.median(ratio), min(ratio), max(ratio), len(ratio)))


# ------------------------------------------------------------------ the energy model with periodic requests
#
# The additive model (geometry.py energy-model, sec:stress-energy-model) has every network busy all the time:
# P = sum_i W_i - (k - 1) B. With periodic requests network i is busy for the share b_i = f_i / r_i(n_i) of
# the time, f_i its frames per second and r_i(n_i) its inferences per second alone on its SMs (b_i = 1 back
# to back), and in between the module draws its idle power P0:
#
#     P = P0 + sum_i b_i (W_i - P0) - (B - P0) O
#
# the time average of the instants when the module is idle (P0), runs one network (W_i), or runs several
# (the sum of their W_i minus B for each beyond the first). O is the mean number of networks busy beyond the
# first, from the release pattern over one cycle of three ticks (RetinaNet gets every third), each burst
# lasting 1 / r_i, with no queue and no slowdown. All busy (b_i = 1, O = k - 1) gives back the additive model.
# Every input is the additive model's (catalog-networks, B) except P0, fitted on the networks alone with ELPG
# off (the off arm of elpg-energy): the 1 s pauses between rates do not show it, since a pause reads within
# about 0.2 W of the rate before it. With ELPG on the idle GPU is gated, another P0: ELPG-off families only.
# Checklist: the simulator's energy.periodic_power is the same equation; a change here goes there too.
ENERGY_FAMS = ("periodic-off-88", "periodic-off-844", "periodic-off-4444", "mixed-88")


def idle_power(rate16, w16):
    """P0 (W): the least squares fit of P = P0 + b (W - P0) on the off arm of elpg-energy, each network alone
    on 16 SMs at each rate; P the median over the runs of the rate's power, b = Hz / the rate alone (rate16),
    W its power alone back to back (w16), both {network: value}."""
    by = {}
    for r in csv.DictReader(open(os.path.join(G.C.AGG, "periodic-elpg-energy.csv"))):
        if r["config"].endswith("-off"):
            by.setdefault((r["network"], float(r["level_hz"])), []).append(float(r["level_J"]) / float(r["level_s"]))
    pts = [(hz / rate16[n], w16[n], st.median(v)) for (n, hz), v in by.items()]
    return sum((p - b * w) * (1 - b) for b, w, p in pts) / sum((1 - b) ** 2 for b, w, p in pts)


def overlap(bursts, cycle):
    """The mean number of bursts beyond the first that run at the same time, over a cycle (s); bursts
    [(start, length)], a burst past the end of the cycle wrapping to its start."""
    ev = []
    for s, d in bursts:
        s, d = s % cycle, min(d, cycle)
        ev += [(s, 1), (s + d, -1)] if s + d <= cycle else [(s, 1), (cycle, -1), (0.0, 1), (s + d - cycle, -1)]
    n = last = o = 0.0
    for t, x in sorted(ev):
        o += max(0.0, n - 1) * (t - last)
        n, last = n + x, t
    return o / cycle


def periodic_power(nets, B, p0, tenants, hz, rel):
    """Predicted power (W) of the module: tenants [(net, SMs, every)], every the ticks between two frames
    (RetinaNet 3) or 0 back to back; hz the tick rate; rel sync (frames released together) or stag (spread
    evenly over the period, in the tenants' order). nets {(net, SMs): catalog row with rate and W}."""
    period, cycle = 1.0 / hz, 3.0 / hz
    bursts, p = [], p0
    for i, (net, n, every) in enumerate(tenants):
        rate, w = nets[(net, n)]["rate"], nets[(net, n)]["W"]
        if every == 0:
            bursts.append((0.0, cycle))
            b = 1.0
        else:
            offset = i * period / len(tenants) if rel == "stag" else 0.0
            bursts += [(k * period + offset, 1.0 / rate) for k in range(0, 3, every)]
            b = hz / every / rate
        p += b * (w - p0)
    return p - (B - p0) * overlap(bursts, cycle)


def level_power(fam):
    """{(config, Hz): median over the runs of the level's power (W)}, at the levels every network keeps up."""
    m, rows = medians(fam), {}
    for r in csv.DictReader(open(os.path.join(G.C.AGG, "periodic-%s.csv" % fam))):
        rows.setdefault((r["config"], float(r["level_hz"]), r["run"]), float(r["level_J"]) / float(r["level_s"]))
    out = {}
    for (cfg, hz, _), w in rows.items():
        if keeps_up(m, cfg, hz):
            out.setdefault((cfg, hz), []).append(w)
    return {k: st.median(v) for k, v in out.items()}


def energy_model_tables(nets, const):
    """tab:stress-periodic-energy-model and tab:stress-periodic-energy-choice."""
    p0 = idle_power({n: nets[(n, 16)]["rate"] for n in NETS}, {n: nets[(n, 16)]["W"] for n in NETS})
    print("\nenergy model with periodic requests, ELPG off: P0 %.2f W (fitted on elpg-energy, off arm), B %.2f W"
          % (p0, const["B"]))

    def predict(fam, cfg):
        nets_c, mode = nets_of(cfg), cfg.split("-")[2] if fam == "mixed-88" else cfg.split("-")[1]
        sizes = SIZES[len(nets_c)] if mode == "static" else [16] * len(nets_c)
        rel = "sync" if fam == "mixed-88" else cfg.split("-")[2]
        every = [0 if fam == "mixed-88" and i == 1 else 3 if n == "retinanet" else 1 for i, n in enumerate(nets_c)]
        return mode, rel, lambda hz: periodic_power(nets, const["B"], p0, list(zip(nets_c, sizes, every)), hz, rel)

    print("model (tab:stress-periodic-energy-model): (predicted - measured) / measured power per level, %; n,"
          " mean, mean |e|, max |e|, levels over 5 %")
    meas, groups = {}, {}
    for fam in ENERGY_FAMS:
        for (cfg, hz), w in level_power(fam).items():
            mode, rel, f = predict(fam, cfg)
            meas[(fam, cfg, hz)] = w
            groups.setdefault((fam, mode, "mixed" if fam == "mixed-88" else rel), []).append(100 * (f(hz) / w - 1))
    for k, e in sorted(groups.items()):
        print("  %-18s %-10s %-6s %4d %+6.1f %5.1f %5.1f %4d" % (*k, len(e), st.mean(e), st.mean(map(abs, e)),
                                                             max(map(abs, e)), sum(abs(x) > 5 for x in e)))
    # Over every level: the mean |e| and percentiles of |e| beside the signed mean, so that over- and
    # under-predictions cannot cancel (the professor, 2026-12-01)
    e = [x for v in groups.values() for x in v]
    a = np.abs(e)
    print("  all %d levels: mean %+.1f, mean |e| %.1f, |e| p50 %.1f p90 %.1f p95 %.1f max %.1f, over 5 %%: %d" % (
        len(e), st.mean(e), a.mean(), *np.percentile(a, (50, 90, 95)), a.max(), sum(a > 5)))

    print("choice (tab:stress-periodic-energy-choice): per set, frames and level where every configuration keeps"
          " up, the least predicted against the least measured: cases, right, extra energy of the pick median /"
          " max %, spread median / max %")
    sets = {}
    for (fam, cfg, hz), w in meas.items():
        if fam != "mixed-88":
            sets.setdefault((fam, frozenset(nets_of(cfg)), cfg.split("-")[2]), {}).setdefault(cfg, {})[hz] = w
    res = {}
    for (fam, _, rel), cfgs in sets.items():
        for hz in sorted({h for v in cfgs.values() for h in v}):
            if len(cfgs) < 2 or not all(hz in v for v in cfgs.values()):
                continue
            pick = min(cfgs, key=lambda c: predict(fam, c)[2](hz))
            best, worst = min(v[hz] for v in cfgs.values()), max(v[hz] for v in cfgs.values())
            res.setdefault((fam, rel), []).append((cfgs[pick][hz] == best, 100 * (cfgs[pick][hz] / best - 1),
                                                   100 * (worst / best - 1)))
    for k, v in sorted(res.items()):
        x, sp = [r[1] for r in v], [r[2] for r in v]
        print("  %-18s %-5s %4d %4d   %4.1f / %4.1f   %4.1f / %4.1f" % (*k, len(v), sum(r[0] for r in v),
                                                                      st.median(x), max(x), st.median(sp), max(sp)))


def tables():
    nets, pairs, const, meas = catalog()
    table_alone(nets)
    table_energy()
    table_p99()
    table_models(nets, pairs, const, meas)
    table_clock()
    energy_model_tables(nets, const)


def selftest():
    import tempfile
    hdr = "phase,index,image,prep_ms,wall_ms,gpu_ms,t_start_ns,t_end_ns,level_hz,t_release_ns\n"
    with tempfile.TemporaryDirectory() as d:
        # two levels, 10 Hz then 20 Hz, 3 jobs each, the second window 1.2 s after the first one's end
        rows = ["warmup,0,x,0,1,1,1000,2000,0,1000"]
        for i, (hz, rel) in enumerate([(10, 100.0), (10, 100.1), (10, 100.2), (20, 101.5), (20, 101.55), (20, 101.6)]):
            r = round(rel * 1e9)
            rows.append("bench,%d,x,0,1,%g,%d,%d,%g,%d" % (i, 1 + i, r + 50000, r + 2000000, hz, r))
        p = os.path.join(d, "cfg", "r1")
        os.makedirs(os.path.dirname(p))
        open(p + "_a_latencies.csv", "w").write(hdr + "\n".join(rows) + "\n")
        nets = run_networks(p)
        assert sorted(nets["a"]) == [10.0, 20.0] and len(nets["a"][20.0]) == 3
        assert abs(nets["a"][10.0][1][0] - 100.1) < 1e-9
        check(p)
        # a back-to-back co-runner, named second in the configuration, cut to the windows
        open(p + "_co1.csv", "w").write("phase,index,image,prep_ms,wall_ms,gpu_ms,t_start_ns,t_end_ns\n"
                                        "bench,0,x,0,1,3,99000000000,99500000000\n"
                                        "bench,1,x,0,1,4,100050000000,100150000000\n")
        os.rename(os.path.join(d, "cfg"), os.path.join(d, "a+b-x"))
        p = os.path.join(d, "a+b-x", "r1")
        assert corunner_jobs(p) == {"b": [(99.0, 99.5, 3.0), (100.05, 100.15, 4.0)]}
        assert run_networks(p).keys() == {"a"}
        os.rename(os.path.join(d, "a+b-x"), os.path.join(d, "cfg"))
        p = os.path.join(d, "cfg", "r1")
        os.remove(p + "_co1.csv")
        # an uneven release must fail the check
        open(p + "_a_latencies.csv", "w").write(hdr + "\n".join(rows[:2] + [rows[2].replace("100100000000", "100120000000")] + rows[3:]) + "\n")
        try:
            check(p)
            raise SystemExit("check missed an uneven release")
        except AssertionError:
            pass
        open(os.path.join(d, "r1_power.log"), "w").write(
            "uptime_s a b c d e f gpu_hz gpu_mC\n100.0 5000 2000 0 0 0 0 1300500000 45000\n100.2 5000 2000 0 0 0 0 816000000 45000\n")
        assert clock_log(os.path.join(d, "r1_power.log")) == [(100.0, 1300500000.0), (100.2, 816000000.0)]
        assert len(G.power_log(os.path.join(d, "r1_power.log"))) == 2      # nine columns still read
    # The energy model. a: 100 inferences/s at 30 W, b: 50/s at 40 W; B 16, P0 12. Back to back it is the
    # additive model, 30 + 40 - 16; at 10 Hz a is busy 0.1 and b 0.2: 12 + 0.1 x 18 + 0.2 x 28 = 19.4
    # staggered, and synchronized the 10 ms of a overlap b's 20 ms every 100 ms, O = 0.1: 19.4 - 4 x 0.1
    assert abs(overlap([(0.0, 0.5), (0.0, 0.25)], 1.0) - 0.25) < 1e-12 and overlap([(0.9, 0.2)], 1.0) == 0.0
    nt = {("a", 8): dict(rate=100.0, W=30.0), ("b", 8): dict(rate=50.0, W=40.0)}
    pw = lambda every, rel: periodic_power(nt, 16.0, 12.0, [("a", 8, every), ("b", 8, every)], 10.0, rel)
    assert abs(pw(0, "sync") - 54.0) < 1e-9 and abs(pw(1, "stag") - 19.4) < 1e-9 and abs(pw(1, "sync") - 19.0) < 1e-9
    # Configuration names: the sizes are written in the split families, implied by the count elsewhere
    assert nets_of("resnet@14+retinanet@2-60hz-static") == ["resnet", "retinanet"]
    assert sizes_of("resnet@14+retinanet@2-static-sync") == [14, 2] and sizes_of("a+b+c-static-sync") == [8, 4, 4]
    # The deadline: a within D on GPU time but not with the host's work in its response; b within D on
    # both, yet falling behind (p99 wait 1.2 ms), so it fails on GPU time
    lv = dict(a=dict(gpu_p99_ms=1.0, resp_p99_ms=2.5, wait_p99_ms=0.1), b=dict(gpu_p99_ms=1.0, resp_p99_ms=1.5,
                                                                             wait_p99_ms=1.2))
    med = lambda n, k: lv[n][k]
    assert level_passes(med, ["a"], dict(a=2.0)) == dict(gpu=True, resp=False)
    assert level_passes(med, ["b"], dict(b=2.0)) == dict(gpu=False, resp=True)
    assert level_passes(med, ["a", "b"], dict(a=2.0, b=2.0)) == dict(gpu=False, resp=False)
    print("  selftest passed")


if __name__ == "__main__":
    if len(sys.argv) == 2 and sys.argv[1] == "selftest":
        selftest()
    elif len(sys.argv) == 2 and sys.argv[1] == "tables":
        tables()
    elif len(sys.argv) == 2 and sys.argv[1] == "energy-model":
        nets, _, const, _ = catalog()
        energy_model_tables(nets, const)
    elif len(sys.argv) == 2 and sys.argv[1] == "approx":
        table_approx()
    elif len(sys.argv) == 2 and sys.argv[1] == "elpg":
        table_elpg()
        table_elpg_energy()
    elif len(sys.argv) == 3 and sys.argv[1] == "check":
        check(sys.argv[2])
        print("  check passed")
    elif len(sys.argv) == 2:
        cmd_family(sys.argv[1])
    else:
        sys.exit(__doc__)
