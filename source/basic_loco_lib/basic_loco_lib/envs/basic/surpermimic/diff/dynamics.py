"""D5W physical inputs with explicit policy-step actuator delay."""
from basic_loco_lib.algo.surpermimic.constants import constant_like
import copy
import torch
from basic_loco_lib.algo.surpermimic.networks import WorldModel, RunningNorm, mlp, run_mlp
from basic_loco_lib.algo.surpermimic.geometry import matvec, matmul, so3_exp, invariant_features
from .action_context import applied_action, queued_action, without_filter_history
from .kinematics import D5wKinematics, wheel_geometry_features
from .terrain import TERRAIN_CONTEXT_DIM, wm_grid_shape, model_patch, sample_heights


class WheelGeometryInputNorm(RunningNorm):
    """Keep all 149 old statistics/count; new block has its own fresh count."""
    def __init__(self, base_dim):
        super().__init__(base_dim)
        self.base_dim=base_dim
        self.geometry=RunningNorm(16)

    @torch.no_grad()
    def update(self,x):
        super().update(x[...,:self.base_dim])
        self.geometry.update(x[...,self.base_dim:])

    def forward(self,x):
        return torch.cat((super().forward(x[...,:self.base_dim]),self.geometry(x[...,self.base_dim:])), -1)


def expand_wm_optimizer_state(state_dict, model):
    """Migrate Adam moments for net.0.weight, retaining all old cells and steps.

    The new columns have zero first/second moments. Adam's scalar step belongs
    to the entire weight Parameter and is retained, not reset per column.
    """
    result=copy.deepcopy(state_dict)
    ids=[i for group in result['param_groups'] for i in group['params']]
    parameters=list(model.named_parameters())
    if len(ids)!=len(parameters):raise ValueError('WM optimizer parameter layout differs')
    for ident,(name,p) in zip(ids,parameters):
        for key,value in result['state'].get(ident,{}).items():
            if not isinstance(value,torch.Tensor) or value.ndim==0:continue
            if value.shape==p.shape:continue
            if model.geometry_mode=='wheel_geometry' and name=='net.0.weight' and value.shape==(p.shape[0],p.shape[1]-16):
                expanded=value.new_zeros(p.shape);expanded[:,:-16]=value;result['state'][ident][key]=expanded
            else:raise ValueError(f'Cannot migrate WM optimizer {name}/{key}: {value.shape} -> {p.shape}')
    return result


def validate_transition_checkpoint(saved_args, mode):
    saved_mode = saved_args.get('wm_transition_mode', 'velocity_increment')
    if saved_mode != mode:
        raise ValueError(f'WM transition mode differs ({saved_mode} checkpoint, {mode} requested)')


class D5wWorldModel(WorldModel):
    transition_mode = 'velocity_increment'

    def __init__(self,hidden=(2048,2048,2048),num_joints=16,context_dim=88,*,input_mode='legacy',geometry_mode='none',dt=.02,substeps=4,nominal_errors=None,ppo_alignment=None,terrain_field=None,terrain_spacing=0.1,predict_contact_forces=False,kinematics=None):
        if input_mode not in ('legacy','physical'):
            raise ValueError(f'Unknown D5W WM input mode: {input_mode}')
        self.action_filter_offset = (ppo_alignment or {}).get("action_filter_offset")
        self.action_filter_previous_weight = (ppo_alignment or {}).get("action_filter_previous_weight", 0.0)
        model_context_dim = context_dim - (num_joints if self.action_filter_offset is not None else 0)
        super().__init__(hidden,num_joints,model_context_dim)
        self.context_dim = context_dim
        self.ppo_alignment = ppo_alignment
        self.terrain_field = terrain_field
        self.terrain_offset = ppo_alignment.get('terrain_offset',context_dim) if ppo_alignment else 88
        self.has_terrain = context_dim > self.terrain_offset
        self.terrain_spacing = terrain_spacing
        nx, ny = wm_grid_shape(terrain_spacing)
        self.terrain_model_dim = 4 + nx * ny
        if terrain_spacing != 0.1:
            if not self.has_terrain or terrain_field is None:
                raise ValueError('Dense WM sampling requires a rough global height field')
            # Keep Replay/MDP/Critic at 187 points. Resample only the dynamics input.
            self.in_dim += self.terrain_model_dim - TERRAIN_CONTEXT_DIM
            self.in_norm = RunningNorm(self.in_dim)
        if ppo_alignment:
            self.termination_net = mlp(13+2*num_joints+model_context_dim, (128,64), 1, act=torch.nn.GELU)
        self.input_mode=input_mode
        self.dt=dt
        self.integration_c=(substeps+1)/(2*substeps)
        self.out_dim=6+num_joints
        base_in_dim = 13 + 3 * num_joints + model_context_dim
        self.net=mlp(base_in_dim,hidden,self.out_dim,act=torch.nn.GELU,layer_norm=True)
        if self.in_dim != base_in_dim:
            # Density changes must not shift the Actor/Critic initialization RNG.
            with torch.random.fork_rng(devices=[]):
                self.net[0] = torch.nn.Linear(self.in_dim, self.net[0].out_features)
        torch.nn.init.zeros_(self.net[-1].weight);torch.nn.init.zeros_(self.net[-1].bias)
        self.out_norm=RunningNorm(self.out_dim,eps=1e-4)
        self.nominal_errors=dict(nominal_errors or {'root_pos':.01,'root_ori':.02,'root_lin_vel':.1,'root_ang_vel':.3,'joint_pos':.1,'joint_vel':3.14})
        if geometry_mode not in ('none','wheel_geometry'):raise ValueError('Unknown WM geometry mode')
        kinematics = D5wKinematics() if kinematics is None else kinematics
        self.base_com=kinematics.base_com
        self.geometry_mode=geometry_mode
        if geometry_mode=='wheel_geometry':
            if num_joints!=16:raise ValueError('Wheel geometry requires 16 D5W joints')
            self.geometry_kinematics=kinematics
            old=self.net[0]
            # Do not perturb the ordinary initialization/sampling RNG stream.
            with torch.random.fork_rng(devices=[]):
                expanded=torch.nn.Linear(self.in_dim+16,old.out_features)
            with torch.no_grad():
                expanded.weight.zero_();expanded.weight[:,:self.in_dim].copy_(old.weight);expanded.bias.copy_(old.bias)
            self.net[0]=expanded
            self.in_norm=WheelGeometryInputNorm(self.in_dim)
            self.in_dim+=16

        self.predict_contact_forces = predict_contact_forces
        if predict_contact_forces:
            # Separate12D head: signed BASE-frame force, FL/FR/RL/RR x/y/z.
            # Dynamics inputs are yaw-invariant: world forces must rotate on decode.
            # Preserve the dynamics/Actor initialization RNG of old experiments.
            with torch.random.fork_rng(devices=[]):
                self.contact_force_net=mlp(self.in_dim,(128,128),12,act=torch.nn.GELU)
            torch.nn.init.zeros_(self.contact_force_net[-1].bias)
        self.contact_force_scale=50.0

    def contact_force_encoded(self,state,action,normalized_context,*,force_fp32=False):
        if not self.predict_contact_forces:
            raise ValueError('Checkpoint has no contact-force head; train a new WM')
        features=self.in_norm(self.inputs(state,action,normalized_context))
        return run_mlp(self.contact_force_net,features,force_fp32=force_fp32)

    def contact_forces(self,state,action,normalized_context,*,force_fp32=False):
        encoded=self.contact_force_encoded(state,action,normalized_context,force_fp32=force_fp32)
        # A safety bound of about75kN per component, not a contact gate.
        body=(encoded.clamp(-8,8).sinh()*self.contact_force_scale).reshape(*encoded.shape[:-1],4,3)
        return matvec(state[1].unsqueeze(-3),body)

    def load_state_dict(self,state_dict,strict=True,assign=False):
        if state_dict['net.'+str(len(self.net)-1)+'.weight'].shape[0]!=self.out_dim:
            raise ValueError(f'WM checkpoint output dimension differs for {self.transition_mode} '
                             f'(expected {self.out_dim}); preserve the saved transition mode')
        weights=state_dict['net.0.weight']
        if weights.shape[1]!=self.in_dim:
            if self.geometry_mode!='wheel_geometry' or weights.shape[1]!=self.in_dim-16:
                raise ValueError('WM checkpoint geometry mode/input dimension differs; preserve its saved mode')
            state_dict=dict(state_dict)
            expanded=weights.new_zeros(self.net[0].weight.shape);expanded[:,:-16]=weights
            state_dict['net.0.weight']=expanded
            for name,value in self.in_norm.geometry.state_dict().items():
                state_dict['in_norm.geometry.'+name]=value.clone()
        return super().load_state_dict(state_dict,strict=strict,assign=assign)

    @staticmethod
    def targets(state,next_state):
        R=state[1].transpose(-1,-2)
        return torch.cat((matvec(R,next_state[2]-state[2]),matvec(R,next_state[3]-state[3]),next_state[5]-state[5]),-1)

    def step(self,state,action,normalized_context,*,force_fp32=False):
        p,R,v,w,q,qd=state
        delta=run_mlp(self.net,self.in_norm(self.inputs(state,action,normalized_context)),force_fp32=force_fp32)
        delta=delta*self.out_norm.std()+self.out_norm.mean
        dv,dw,dqd=delta.split((3,3,self.num_joints),-1)
        dv,dw=matvec(R,dv),matvec(R,dw)
        # State linear velocity is COM velocity in Isaac Lab. Positions are
        # LINK origins: subtract omega x COM offset before integrating p.
        offset=constant_like(p, self.base_com)
        if self.ppo_alignment:
            from .ppo_context import base_com
            offset=base_com(normalized_context,self.ppo_alignment['num_bodies'],self.ppo_alignment['base_index'])
        com=matvec(R,offset)
        linear=v+self.integration_c*dv-torch.linalg.cross(w+self.integration_c*dw,com,dim=-1)
        return (p+linear*self.dt,matmul(so3_exp((w+self.integration_c*dw)*self.dt),R),
                v+dv,w+dw,q+(qd+self.integration_c*dqd)*self.dt,qd+dqd)

    @staticmethod
    def joint_position_error(predicted,actual):
        delta = predicted-actual
        # The four wheels are continuous joints. PhysX wraps their recorded
        # positions at +/-2*pi, whereas Newton can accumulate revolutions.
        # Compare physical angles, not backend-specific revolution counters.
        wheels = delta[...,12:]
        return torch.cat((delta[...,:12],torch.atan2(wheels.sin(),wheels.cos())), -1)

    @staticmethod
    def state_error(predicted_state,state):
        error = WorldModel.state_error(predicted_state,state)
        # Keep reported MSE consistent with the training/readiness loss.
        return torch.cat((error[...,:12],
            D5wWorldModel.joint_position_error(predicted_state[4],state[4]),
            error[...,28:]), -1)

    def weighted_sq_error(self,predicted,state):
        n=self.nominal_errors
        return torch.cat((((predicted[0]-state[0])/n['root_pos']).square(),
            (((predicted[1]-state[1]).flatten(-2)*(.5**.5))/n['root_ori']).square(),
            ((predicted[2]-state[2])/n['root_lin_vel']).square(),
            ((predicted[3]-state[3])/n['root_ang_vel']).square(),
            (self.joint_position_error(predicted[4],state[4])/n['joint_pos']).square(),
            ((predicted[5]-state[5])/n['joint_vel']).square()),-1)

    def inputs(self, state, action, normalized_context):
        raw_patch = normalized_context[...,self.terrain_offset:]
        q = state[4]
        periodic_state = (*state[:4],torch.cat((q[...,:12],torch.zeros_like(q[...,12:])), -1),state[5])
        if self.input_mode=='physical':
            c=normalized_context
            # Context is captured BEFORE the controller pushes a[t]. Resolve
            # the exact same queue as VelocityMdp.applied_action / D5wEnvMixin.
            # This gather preserves action gradients only when actually applied.
            action = applied_action(c, action, self.action_filter_offset, self.action_filter_previous_weight)
            # Pending commands/queue/gait are not current physics inputs. Keep
            # assembly offsets and PD gains; retain input width for the MLP.
            task_end = 92 if self.ppo_alignment else 88
            normalized_context=torch.cat((torch.zeros_like(c[...,:36]),c[...,36:80],torch.zeros_like(c[...,80:task_end]),c[...,task_end:]), -1)
        elif self.action_filter_offset is not None:
            action = queued_action(normalized_context, action, self.action_filter_offset, self.action_filter_previous_weight)
        if self.has_terrain:
            patch = normalized_context[...,self.terrain_offset:]
            patch = (self.terrain_field.model_patch(state,patch,spacing=self.terrain_spacing) if self.terrain_field is not None
                     else model_patch(state,patch))
            normalized_context = torch.cat((normalized_context[..., :self.terrain_offset], patch), -1)
        # Raw history is deterministic controller state, not an extra MLP feature.
        normalized_context = without_filter_history(normalized_context, self.action_filter_offset, self.num_joints)
        original=super().inputs(periodic_state,action,normalized_context)
        if self.geometry_mode=='none':return original
        height = 0.
        if self.has_terrain:
            centers = self.geometry_kinematics.forward(state)['wheel_center']
            height = (self.terrain_field.sample(centers,raw_patch[...,:3]) if self.terrain_field is not None
                      else sample_heights(centers, raw_patch))
        return torch.cat((original,wheel_geometry_features(state,kinematics=self.geometry_kinematics,plane_height=height)), -1)

    def termination_logits(self, state, normalized_context):
        if self.has_terrain:
            patch = normalized_context[...,self.terrain_offset:]
            patch = (self.terrain_field.model_patch(state,patch) if self.terrain_field is not None
                     else model_patch(state,patch))
            normalized_context = torch.cat((normalized_context[...,:self.terrain_offset],
                patch), -1)
        normalized_context = without_filter_history(normalized_context, self.action_filter_offset, self.num_joints)
        inputs=torch.cat((invariant_features(state),normalized_context),-1)
        return run_mlp(self.termination_net,inputs).squeeze(-1)


class FullStateIncrementWorldModel(D5wWorldModel):
    """Full-state increments with the shared wheel-legged WM inputs."""

    transition_mode = 'full_state_increment'
    targets = staticmethod(WorldModel.targets)
    step = WorldModel.step

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.out_dim = 12 + 2 * self.num_joints
        # Preserve the velocity model's RNG stream and downstream initialization.
        with torch.random.fork_rng(devices=[]):
            output = torch.nn.Linear(self.net[-1].in_features, self.out_dim)
        torch.nn.init.zeros_(output.weight)
        torch.nn.init.zeros_(output.bias)
        self.net[-1] = output
        self.out_norm = RunningNorm(self.out_dim, eps=1e-4)
