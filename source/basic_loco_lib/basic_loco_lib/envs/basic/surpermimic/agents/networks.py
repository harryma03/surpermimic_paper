"""PPO-matched decoder; retain the historical decoder for old checkpoints."""
import math
import torch
from torch import nn
from basic_loco_lib.algo.surpermimic.networks import Policy, RunningNorm, run_mlp, mlp


class VelocityActor(Policy):
    def __init__(self,obs_dim=366,num_joints=16,hidden=(512,256,128),*,normalize=False,style='ppo',
                 learn_action_std=False,initial_std=.5):
        if style not in ('ppo', 'legacy'):
            raise ValueError(f'Unknown velocity network style: {style}')
        nn.Module.__init__(self)
        self.net=mlp(obs_dim,hidden,num_joints,act=nn.ELU if style == 'ppo' else nn.GELU,
                     layer_norm=style == 'legacy')
        if style == 'legacy':
            with torch.no_grad():
                self.net[-1].weight.mul_(.01);self.net[-1].bias.zero_()
        self.obs_norm=RunningNorm(obs_dim) if normalize else nn.Identity()
        if learn_action_std and (not math.isfinite(initial_std) or initial_std <= 0):
            raise ValueError('Learned Gaussian initial std must be finite and positive')
        self.register_parameter('log_std', nn.Parameter(torch.full((num_joints,),math.log(initial_std)))
                                if learn_action_std else None)

    def forward(self,obs,*,force_fp32=False):
        return run_mlp(self.net,self.obs_norm(obs),force_fp32=force_fp32)

    def action_std(self):
        """Independent learned scales; forward/export always returns the mean."""
        return self.log_std.exp().clamp(1e-6,1e6)

    def sample(self,obs,noise,*,force_fp32=False):
        """Reparameterized Gaussian, so BPTT updates mean AND std."""
        return self(obs,force_fp32=force_fp32)+self.action_std()*noise
