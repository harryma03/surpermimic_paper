"""Small real-controller probes, added within the existing OU exploration subset.

This is a data-collection switch, not a policy, expert target or dynamics model.
A private RNG keeps the ordinary OU/white-noise stream unchanged by the switch.
"""
import math
import torch


class ControlledWheelProbes:
    def __init__(self,n,device,*,fraction,amplitude,min_steps,max_steps,seed,min_upright):
        if not 0<fraction<=1 or amplitude<=0 or not 1<=min_steps<=max_steps<=8:
            raise ValueError('Invalid controlled wheel probe settings')
        self.device=device;self.amplitude=amplitude;self.min_steps=min_steps;self.max_steps=max_steps;self.min_upright=min_upright
        self.mask=torch.arange(n,device=device)<int(n*fraction)
        self.age=torch.zeros(n,device=device,dtype=torch.long);self.duration=torch.zeros_like(self.age)
        self.mode=torch.zeros_like(self.age);self.gain=torch.zeros(n,device=device)
        self.rng=torch.Generator(device=device).manual_seed(seed+17011)
        self.directions=torch.cat((torch.eye(4,device=device),torch.tensor([[-1.,1.,-1.,1.]],device=device)))
        self.last_offset=torch.zeros(n,4,device=device)

    @torch.no_grad()
    def reset(self,done):
        self.duration.masked_fill_(done,0)

    @torch.no_grad()
    def apply(self,base_action,noisy_action,upright):
        expired=self.mask & (self.age>=self.duration)
        # Fixed n draws prevent reset counts from perturbing other random streams.
        n=len(self.age)
        duration=torch.randint(self.min_steps,self.max_steps+1,(n,),device=self.device,generator=self.rng)
        mode=torch.randint(0,5,(n,),device=self.device,generator=self.rng)
        sign=2*torch.randint(0,2,(n,),device=self.device,generator=self.rng)-1
        gain=self.amplitude*(.5+.5*torch.rand(n,device=self.device,generator=self.rng))*sign
        self.duration=torch.where(expired,duration,self.duration);self.mode=torch.where(expired,mode,self.mode)
        self.gain=torch.where(expired,gain,self.gain);self.age.masked_fill_(expired,0)
        envelope=torch.sin(math.pi*(self.age.float()+.5)/self.duration.clamp(min=1)).square()
        enabled=self.mask & (upright>=self.min_upright) & torch.isfinite(base_action).all(-1)
        offset=self.directions[self.mode]*(self.gain*envelope*enabled)[:,None]
        self.last_offset=offset
        result=noisy_action.clone()
        # Keep the original OU/white stream; add only the reserved bounded probe.
        result[:,12:]=noisy_action[:,12:]+offset
        self.age+=1
        return result
