"""Optional instrumentation. CUDA event clocks are read after the train-loop sync."""
from collections import defaultdict
from time import perf_counter

import torch


class ExperimentStats:
    def __init__(self, device):
        self.device = device
        self.spans = defaultdict(list)
        self.counts = {"imagination_steps": 0, "wm_optimizer_steps": 0,
                       "actor_optimizer_steps": 0, "critic_optimizer_steps": 0}
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)

    def mark(self):
        if self.device.type != "cuda":
            return perf_counter()
        event = torch.cuda.Event(enable_timing=True)
        event.record(torch.cuda.current_stream(self.device))
        return event

    def end(self, name, start):
        self.spans[name].append((start, self.mark()))

    def summary(self):
        gpu = self.device.type == "cuda"
        data = {f"Data/{key}": value for key, value in self.counts.items()}
        data.update({f"Perf/{name}_ms": sum(begin.elapsed_time(end) if gpu else (end-begin)*1000
                                            for begin, end in spans)
                     for name, spans in self.spans.items()})
        self.spans.clear()
        if gpu:
            data["Perf/peak_gpu_memory_mb"] = torch.cuda.max_memory_allocated(self.device) / 2**20
        return data
