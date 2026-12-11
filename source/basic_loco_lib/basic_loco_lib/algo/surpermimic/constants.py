"""Small immutable geometry constants reused by eager CUDA graph capture."""
import torch

_constants = {}


def constant_like(reference, values, *, dtype=None):
    if torch.compiler.is_compiling():
        # Inductor lowers literal creation to device kernels/constants itself.
        return reference.new_tensor(values, dtype=dtype)
    def freeze(value):
        if isinstance(value, (list,tuple)):
            return tuple(freeze(v) for v in value)
        if hasattr(value, 'tolist'):
            return freeze(value.tolist())
        return value
    key=(reference.device,dtype or reference.dtype,freeze(values))
    if key not in _constants:
        if reference.is_cuda and torch.cuda.is_current_stream_capturing():
            raise RuntimeError('Geometry constant was not initialized during CUDA graph warmup')
        _constants[key]=torch.tensor(values,device=reference.device,dtype=dtype or reference.dtype)
    return _constants[key]
