"""Small open-loop CUDA serving replay with fixed per-request recurrent layouts."""
import argparse
import json
import time
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from .cuda_screen import cache_for, compare_values, request
from .phase2_state import emit, prepare
from .phase3_profile import model_for
from .phase3_pause import load, pack

SLO = {"ttft": .350, "e2e": .900, "tpot": .012}


@dataclass
class Arrival:
    at: float
    prefill: int
    steps: int
    first: float = 0.
    done: float = 0.
    slot: int = -1
    executed: int = 0
    checkpoint: bool = False


def trace(kind, seed, pause_every=0):
    rng = np.random.default_rng(seed)
    count = 48
    if kind == "burst":
        offsets = np.repeat([0., .25, .50], 16)
    else:
        rate = {"low": 8, "high": 40}[kind]
        offsets = np.r_[0., rng.exponential(1/rate, count-1).cumsum()]
    return [Arrival(float(at), *[(128, 32), (256, 64)][i % 2],
                    checkpoint=bool(pause_every and i % pause_every == 0)) for i, at in enumerate(offsets)]


def state_bytes(cache):
    return sum(t.untyped_storage().nbytes() for pair in cache.key_value_memory_dict.values() for t in pair)


class Arena:
    def __init__(self, model, count, slot):
        self.model = model
        self.count = count
        self.cache = cache_for(model, count, 320)
        self.token = torch.full((count, 1), slot, dtype=torch.long, device="cuda")
        self.free = list(reversed(range(count)))
        self.active = {}
        self.copy_ms = 0.
        self.workspace_peak = 0
        self.max_active = 0
        self.paused = []
        self.restore_ms = 0.
        self.offload_ms = 0.
        self.peak_paused = 0
        self.cache.seqlen_offset = 1
        model(self.token, inference_params=self.cache, num_last_tokens=1)
        torch.cuda.synchronize()
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            self.logits = model(self.token, inference_params=self.cache, num_last_tokens=1).logits
        self.graph.replay()
        torch.cuda.synchronize()
        ids = tuple(self.graph.pool())
        self.graph_bytes = sum(s["total_size"] for s in torch.cuda.memory_snapshot()
                               if tuple(s.get("segment_pool_id", ())) == ids)
        # Decode overwrites inactive rows. Admission replaces both states before use.

    def admit(self, job, start):
        job.slot = self.free.pop()
        seed = self.token[job.slot, :1].clone()
        ids = (torch.arange(job.prefill, device="cuda") + seed)[None, :]
        temp = cache_for(self.model, 1, 320)
        self.workspace_peak = max(self.workspace_peak, state_bytes(temp))
        logits = self.model(ids, inference_params=temp, num_last_tokens=1).logits
        a = torch.cuda.Event(enable_timing=True)
        b = torch.cuda.Event(enable_timing=True)
        a.record()
        for key, pair in temp.key_value_memory_dict.items():
            for dst, src in zip(self.cache.key_value_memory_dict[key], pair):
                dst[job.slot:job.slot+1].copy_(src)
        b.record()
        b.synchronize()
        self.copy_ms += a.elapsed_time(b)
        job.first = time.perf_counter() - start
        self.active[job.slot] = job
        self.max_active = max(self.max_active, len(self.active))
        return logits

    def row_cache(self, slot):
        rows = {i: tuple(t[slot:slot+1] for t in pair)
                for i, pair in self.cache.key_value_memory_dict.items()}
        return SimpleNamespace(key_value_memory_dict=rows)

    def pause(self, job, policy, start):
        del self.active[job.slot]
        payload = None
        if policy == "host":
            clock = time.perf_counter()
            payload = pack(self.row_cache(job.slot), "host")
            torch.cuda.synchronize()
            self.offload_ms += 1000*(time.perf_counter()-clock)
            self.free.append(job.slot)
        self.paused.append((time.perf_counter()-start+.1, job, payload))
        self.peak_paused = max(self.peak_paused,len(self.paused))

    def resume(self, now):
        while self.paused and self.paused[0][0] <= now:
            _, job, payload = self.paused[0]
            if payload is not None:
                if not self.free:
                    break
                job.slot = self.free.pop()
                clock = time.perf_counter()
                load(payload,self.row_cache(job.slot),"host")
                torch.cuda.synchronize()
                self.restore_ms += 1000*(time.perf_counter()-clock)
            self.active[job.slot] = job
            self.max_active = max(self.max_active,len(self.active))
            self.paused.pop(0)

    def tick(self, start):
        if not self.active:
            return
        self.graph.replay()
        torch.cuda.synchronize()
        now = time.perf_counter() - start
        for j, job in list(self.active.items()):
            job.executed += 1
            if job.executed == job.steps:
                job.done = now
                self.free.append(j)
                del self.active[j]


def arena_gate(arena):
    job = Arrival(0., 12, 1)
    prefill = arena.admit(job, time.perf_counter())
    prefix = tuple(tuple(t[job.slot:job.slot+1].clone() for t in pair)
                   for pair in arena.cache.key_value_memory_dict.values())
    arena.tick(time.perf_counter())
    tail = tuple(tuple(t[job.slot:job.slot+1].clone() for t in pair)
                 for pair in arena.cache.key_value_memory_dict.values())
    single = arena.token[job.slot, :].clone()
    ids = torch.cat((torch.arange(12, device="cuda") + single, single))[None, :]
    a, b, before, after = request(arena.model, ids, 12)
    return compare_values((prefill, arena.logits[job.slot:job.slot+1], prefix, tail),
                          (a[:, -1:], b, before, after))


def evaluate_jobs(jobs, elapsed):
    values = {"ttft": [], "e2e": [], "tpot": []}
    for job in jobs:
        values["ttft"].append(job.first - job.at)
        values["e2e"].append(job.done - job.at)
        values["tpot"].append((job.done - job.first) / job.steps)
    accepted = sum(all(values[key][i] <= cutoff for key, cutoff in SLO.items()) for i in range(len(jobs)))
    return {"elapsed_s": elapsed, "completed": len(jobs), "slo_completed": accepted,
            "goodput": accepted / elapsed, "request_per_s": len(jobs)/elapsed,
            "decode_tokens_per_s": sum(job.steps for job in jobs)/elapsed,
            "percentiles_ms": {name: [1000*float(x) for x in np.quantile(v, [.5,.95,.99])]
                               for name, v in values.items()},
            "request_metrics_seconds": values}


def replay_gpu(arenas, jobs, mode, peak_start, pause_policy):
    start = time.perf_counter()
    cursor, step = 0, 0
    while cursor < len(jobs) or any(a.active or a.paused for a in arenas):
        for arena in arenas:
            arena.resume(time.perf_counter()-start)
        active = any(a.active for a in arenas)
        may_admit = not active or (mode == "continuous" and step % 8 == 0)
        if may_admit:
            while cursor < len(jobs) and time.perf_counter() - start >= jobs[cursor].at:
                arena = arenas[cursor % len(arenas)]
                if not arena.free:
                    break
                job = jobs[cursor]
                arena.admit(job, start)
                if job.checkpoint:
                    arena.pause(job,pause_policy,start)
                cursor += 1
        for arena in arenas:
            arena.tick(start)
        if not any(a.active for a in arenas):
            next_ready = [a.paused[0][0] for a in arenas if a.paused]
            if cursor < len(jobs) and arenas[cursor % len(arenas)].free:
                next_ready.append(jobs[cursor].at)
            if next_ready:
                time.sleep(max(0.,min(next_ready)-(time.perf_counter()-start)))
        step += 1
    row = evaluate_jobs(jobs, time.perf_counter() - start)
    row.update({"arena_cache_bytes": sum(state_bytes(a.cache) for a in arenas),
                "graph_pool_bytes": sum(a.graph_bytes for a in arenas),
                "batch_slots": [a.count for a in arenas], "peak_active_by_tier": [a.max_active for a in arenas],
                "prefill_staging_cache_bytes": max(a.workspace_peak for a in arenas),
                "state_copy_device_ms": sum(a.copy_ms for a in arenas),
                "pause_policy": pause_policy, "peak_paused": max(a.peak_paused for a in arenas),
                "host_offload_ms": sum(a.offload_ms for a in arenas),
                "host_restore_ms": sum(a.restore_ms for a in arenas),
                "admission": mode, "position_varying": False, "peak_start": peak_start,
                "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
                "peak_reserved_bytes": torch.cuda.max_memory_reserved()})
    return row


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "basis", "plans", "packed-source", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--tier", choices=("PackedFull", "BASS112", "SPAR112", "BASS112Joint", "SPAR112Joint", "SPAR112Native128", "mixed"), required=True)
    parser.add_argument("--mode", choices=("fixed", "fcfs", "continuous"), required=True)
    parser.add_argument("--budget-mib", type=int, default=256)
    parser.add_argument("--workloads", nargs="+", default=["low","high","burst"])
    parser.add_argument("--rounds", type=int, default=2)
    parser.add_argument("--pause-every", type=int, default=0)
    parser.add_argument("--pause-policy", choices=("resident","host"), default="resident")
    parser.add_argument("--allocator-limit-mib", type=int)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.allocator_limit_mib is not None:
        torch.cuda.set_per_process_memory_fraction(args.allocator_limit_mib*2**20 /
                                                    torch.cuda.get_device_properties(0).total_memory)
    base, shape = prepare(args.model)
    q = torch.load(args.basis, weights_only=True, map_location="cpu")["q_dt"]
    plans = json.loads(args.plans.read_text())
    names = ["Full", "BASS112"] if args.tier == "mixed" else [args.tier]
    models = [model_for(base, shape, q, plans, None, args.packed_source, tier) for tier in names]
    costs = [state_bytes(cache_for(m, 1, 320)) for m in models]
    params = {x.untyped_storage().data_ptr(): x.untyped_storage().nbytes()
              for m in models for x in (*m.parameters(), *m.buffers())}
    del base
    caps = [(args.budget_mib*2**20//len(models))//cost for cost in costs]
    if len(models) == 2:
        caps[1] = (args.budget_mib*2**20-caps[0]*costs[0])//costs[1]
    if args.mode == "fcfs":
        caps = [1]*len(caps)
    if any(n < 1 for n in caps):
        raise ValueError("cache budget cannot host every tier")
    for workload in args.workloads:
        for round_id in range(args.rounds):
            arenas = [Arena(m,n,i+1) for i,(m,n) in enumerate(zip(models,caps))]
            if workload == args.workloads[0] and round_id == 0:
                gates = [arena_gate(a) for a in arenas]
                emit(args.output, f"{args.tier}-{args.mode}-{args.budget_mib}-gate", gates)
                if not all(g["pass"] for g in gates):
                    raise ValueError("scheduled Graph failed the FP32 recurrent gate")
            for a in arenas:
                for length in (128,256):
                    a.admit(Arrival(0.,length,1), time.perf_counter())
                    a.tick(time.perf_counter())
                a.max_active = 0
                a.copy_ms = 0.
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            row = replay_gpu(arenas, trace(workload, 784000+round_id,args.pause_every), args.mode,
                               torch.cuda.memory_allocated(),args.pause_policy)
            row.update({"tier": args.tier, "workload": workload, "round": round_id,
                        "budget_mib": args.budget_mib, "slo_seconds": SLO, "shared_resident_bytes": sum(params.values()),
                        "pause_every":args.pause_every,"allocator_limit_mib":args.allocator_limit_mib,
                        "per_request_cache_bytes": costs, "scope": "fixed output-token CUDA replay, one-row prefill"})
            emit(args.output, f"{args.tier}-{args.mode}-{args.budget_mib}-{workload}-{round_id}", row)
            del arenas
            torch.cuda.empty_cache()
            print(args.tier, args.mode, workload, round_id, flush=True)


if __name__ == "__main__":
    main()
