"""CUDA graph capture and fused optimizer helpers for world-model updates."""

import torch


def prepare_optimizer(optimizer, device):
    """Restore capture-safe groups after either a new run or checkpoint load."""
    device=optimizer.param_groups[0]['params'][0].device
    for group in optimizer.param_groups:
        if not group.get('fused'):
            raise ValueError('Full CUDA updates require fused Adam')
        group['capturable'] = True
        if not torch.is_tensor(group['lr']) or group['lr'].device != device:
            group['lr'] = torch.tensor(group['lr'], device=device)


def optimizer_step(loss, optimizer, parameters, failure, clip_value=None):
    """Device-side finite checks prevent poisoned Adam state without host sync.

Fused Adam's found_inf contract skips parameters, moments AND step counters.
The caller checks the latched failure once after the whole graph completes.
"""
    parameters = list(parameters)
    optimizer.zero_grad(set_to_none=False)
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(parameters, 1.0)
    bad = (~(torch.isfinite(loss) & torch.isfinite(norm))).float()
    failure.add_(bad)
    if clip_value is not None:
        torch.nn.utils.clip_grad_value_(parameters, clip_value)
    optimizer.found_inf = (failure > 0).float()
    optimizer.step()
    return norm


class CapturedUpdate:
    """Warm up with real updates, then capture/replay exactly one update/call."""
    def __init__(self, function, modules, optimizers, device, label, warmup=3):
        self.function = function
        self.modules = modules
        self.optimizers = optimizers
        self.device = device
        self.label = label
        self.warmup = warmup
        self.stream = torch.cuda.Stream(device=device)
        self.graph = self.inputs = self.outputs = self.identity = None
        self.replays = 0

    def _identity(self):
        tensors = []
        for module in self.modules:
            tensors.extend(module.parameters())
            tensors.extend(module.buffers())
            tensors.extend(p.grad for p in module.parameters() if p.grad is not None)
        for optimizer in self.optimizers:
            tensors.extend(g['lr'] for g in optimizer.param_groups)
            tensors.extend(v for s in optimizer.state.values() for v in s.values() if torch.is_tensor(v))
        return tuple(t.data_ptr() for t in tensors)

    def __call__(self, inputs):
        for optimizer in self.optimizers:
            prepare_optimizer(optimizer, self.device)
        if self.graph is not None and self.identity != self._identity():
            raise RuntimeError(f'{self.label} captured state moved; invalidate graphs before load/rollback')
        if self.inputs is None:
            self.inputs = {k: v.detach().clone() for k,v in inputs.items()}
            print(f'[velocity-wm]: warming full {self.label} update; compiling kernels if enabled', flush=True)
        else:
            if inputs.keys() != self.inputs.keys():
                raise ValueError(f'{self.label} input keys changed')
            for k,v in inputs.items():
                if (v.shape,v.dtype,v.device) != (self.inputs[k].shape,self.inputs[k].dtype,self.inputs[k].device):
                    raise ValueError(f'{self.label}/{k} captured input shape/dtype/device changed')
                self.inputs[k].copy_(v)
        current = torch.cuda.current_stream(self.device)
        self.stream.wait_stream(current)
        if self.warmup:
            with torch.cuda.stream(self.stream):
                outputs = self.function(self.inputs)
            self.warmup -= 1
        else:
            if self.graph is None:
                # Release transient eager warmup activations before allocating
                # the graph's persistent pool (important for H32/B4096).
                torch.cuda.synchronize(self.device)
                torch.cuda.empty_cache()
                self.graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(self.graph, stream=self.stream):
                    self.outputs = self.function(self.inputs)
                self.identity = self._identity()
                print(f'[velocity-wm]: captured full {self.label} update', flush=True)
            with torch.cuda.stream(self.stream):
                self.graph.replay()
            self.replays += 1
            outputs = self.outputs
        current.wait_stream(self.stream)
        if outputs['failure'].item():
            raise FloatingPointError(f'{self.label}: non-finite loss/gradient; Adam updates skipped')
        return outputs
