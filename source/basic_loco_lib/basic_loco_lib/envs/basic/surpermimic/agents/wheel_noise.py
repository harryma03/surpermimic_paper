"""D5W wheel-specific exploration noise."""
import math
import torch


def coherent_wheel_noise(noise):
    """Forward + differential yaw modes, preserving each wheel's variance.

    FL/FR/RL/RR independent noise wastes two modes on front/rear opposition.
    The sqrt(2) projection preserves marginal variance for iid OU innovations.
    This wheel-specific addition is a D5W adaptation, not Go2 position control.
    """
    wheel=noise[...,12:]
    yaw=wheel.new_tensor([-1.,1.,-1.,1.])
    forward=wheel.mean(-1,keepdim=True)
    turn=(wheel*yaw).mean(-1,keepdim=True)
    return torch.cat((noise[...,:12],math.sqrt(2)*(forward+turn*yaw)),-1)
