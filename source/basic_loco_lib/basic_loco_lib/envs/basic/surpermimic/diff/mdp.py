"""Pure Torch analytic heads. All quaternions at the bridge use Isaac Lab 3 xyzw.

Context: command(3), two previous queued commands(32), delay(1), assembly(12),
actual kp(16), kd(16), phase/frequency/offset/zero-command timer(4), current observed gait(4): 88.
Contact forces are intentionally never read by these differentiable heads.
"""
from basic_loco_lib.algo.surpermimic.constants import constant_like
from basic_loco_lib.envs.basic.simulation.posture import stand_still_penalty, foot_below_penalty, wheel_brake_penalty, predicted_contact_penalties
import copy
import math
import torch
from basic_loco_lib.algo.surpermimic.geometry import matvec, yaw_mat
from .action_context import applied_action, queued_action
from .kinematics import D5wKinematics
from .terrain import TERRAIN_CONTEXT_DIM, sample_heights, scanned_heights, local_xy


def validate_observation_config(cfg):
    """Fail explicitly if an edited observation no longer matches analytic heads."""
    names = ("velocity_commands","base_ang_vel","projected_gravity","joint_pos_rel",
             "joint_vel_rel","last_action","gait_phase")
    scales = {"velocity_commands":(2.,2.,.25),"base_ang_vel":(.25,),"joint_vel_rel":(.05,),
              "base_lin_vel":(2.,)}
    noises = {"base_ang_vel":(-.2,.2),"joint_vel_rel":(-1.5,1.5)}
    for label,group in (("policy",cfg.observations.policy),("critic",cfg.observations.critic)):
        expected = names if label == "policy" else names+("base_lin_vel","height_measurements")
        terms = {name:term for name,term in vars(group).items() if hasattr(term,"func")}
        if tuple(terms) != expected:
            raise ValueError(f"{label} observation terms/order changed; update VelocityMdp heads first")
        for name,term in terms.items():
            value = term.scale
            value = (1.,) if value is None else ((float(value),) if isinstance(value,(int,float)) else tuple(value))
            expected_scale = scales.get(name,(1.,))
            repeats = len(value)//len(expected_scale)
            if repeats < 1 or value != expected_scale*repeats:
                raise ValueError(f"{label}.{name} scale changed; update VelocityMdp heads first")
            expected_clip = (-100.,100.) if label == "policy" else None
            if getattr(cfg, 'wm_ppo_aligned', False) and label == 'policy':
                expected_clip = {'base_ang_vel':(-400.,400.), 'joint_vel_rel':(-2000.,2000.)}.get(name, expected_clip)
            if term.clip != expected_clip:
                raise ValueError(f"{label}.{name} clipping changed; update VelocityMdp heads first")
            noise = getattr(term.func,"wm_source_noise",None)
            if term.noise is not None:
                noise = (term.noise.n_min,term.noise.n_max)
            elif getattr(cfg, 'wm_ppo_aligned', False) and hasattr(term.func, 'source_func'):
                import inspect
                closed = inspect.getclosurevars(inspect.unwrap(term.func)).nonlocals
                noise = (closed['noise_lo'], closed['noise_hi'])
                if noise == (0., 0.):
                    noise = None
            expected_noise = noises.get(name) if label == "policy" else None
            if noise != expected_noise:
                raise ValueError(f"{label}.{name} noise changed; update VelocityMdp heads first")


class VelocityMdp:
    num_joints = 16
    action_dim = 16
    context_dim = 88
    actor_dims = (3, 3, 3, 16, 16, 16, 4)
    critic_dims = actor_dims + (3, 1)
    obs_dim = 61
    critic_dim = 65
    critic_history_length = 1
    zero_history = False
    max_episode_steps = 1000

    DEFAULT_REWARD_WEIGHTS = {
        "tracking_lin_vel": 1.5, "tracking_ang_vel": .75,
        "lin_vel_z": -1., "ang_vel_xy": -.05, "orientation": -2.,
        "roll": -.2, "base_height": -5., "gait_contact_slip": -.2,
        "dof_leg_vel": -1e-4, "dof_wheel_vel": -1e-4,
        "dof_leg_acc": -2.5e-7, "dof_wheel_acc": -2.5e-7,
        "leg_torques": -2e-5, "wheel_torques": -1e-3,
        "leg_power": -2e-4, "wheel_power": -1e-3,
        "leg_action_rate": -.04, "wheel_action_rate": -.2,
        "cbf_lower_limits": -.05, "cbf_upper_limits": -.05,
        "heading_hip_pos": -.3,
        "stand_still": 0., "foot_right_below_thigh": 0., "stumble": 0., "tiptoe_L2": 0., "wheel_brake": 0.,
        "collision": -1., "gait_swing_force": -.2, "terminated": 0.,
    }
    OMITTED_REWARDS = set()

    def __init__(self, q0, limits, dt=0.02, noise=True, *, reward_weights=None,
                 base_height_target=.482, leg_action_scale=.5, wheel_action_scale=15.,
                 gait_frequency=1.4, gait_offset=.5, phi_contact=.5,
                 minimum_clearance=.005, limit_angle=math.radians(70),contact_softness=.01,cdf_sigma=.05,
                 base_com_offset=None, rough_terrain=False, ppo_alignment=None, terrain_field=None,
                 kinematics=None, substeps=4, wheel_action_mode="velocity", command_effort_limits=(150.,18.),
                 base_clearance_mode="center", leg_action_rate_linear_tail=False,
                 wheel_dc_envelope=None, nominal_pd_gains=None):
        self.ppo_alignment = ppo_alignment
        self.action_filter_offset = (ppo_alignment or {}).get("action_filter_offset")
        self.action_filter_previous_weight = (ppo_alignment or {}).get("action_filter_previous_weight", 0.0)
        if ppo_alignment:
            self.context_dim = ppo_alignment['context_dim']
        self.rough_terrain = rough_terrain
        self.terrain_field = terrain_field
        if terrain_field is not None and not rough_terrain:
            raise ValueError('A global height field requires rough terrain')
        self.terrain_offset = ppo_alignment.get('terrain_offset', self.context_dim) if ppo_alignment else 88
        if rough_terrain:
            if ppo_alignment and self.context_dim != self.terrain_offset + TERRAIN_CONTEXT_DIM:
                raise ValueError('Rough context must append one terrain patch after domain parameters')
            self.context_dim = self.terrain_offset + TERRAIN_CONTEXT_DIM
            self.critic_dims = self.actor_dims + (3, 187)
            self.critic_dim = 61 + 3 + 187
        self.kin = D5wKinematics() if kinematics is None else kinematics
        self.substeps = substeps
        if base_clearance_mode not in ("center", "footprint_v1"):
            raise ValueError(f"Unknown WM base clearance mode: {base_clearance_mode}")
        if base_clearance_mode == "footprint_v1" and terrain_field is None:
            raise ValueError("Base footprint clearance requires the global rough terrain heightfield")
        self.base_clearance_mode = base_clearance_mode
        self.leg_action_rate_linear_tail = leg_action_rate_linear_tail
        self.wheel_action_mode = wheel_action_mode
        self.wheel_dc_envelope = wheel_dc_envelope
        self.nominal_pd_gains = nominal_pd_gains
        self.command_effort_limits = command_effort_limits
        self.base_com_offset = tuple(self.kin.base_com if base_com_offset is None else base_com_offset)
        self.minimum_clearance,self.limit_angle,self.contact_softness = minimum_clearance,limit_angle,contact_softness
        self.cdf_sigma = cdf_sigma
        if not 0 < limit_angle < math.pi or minimum_clearance < 0:
            raise ValueError('Invalid body-ground termination boundary')
        if contact_softness <= 0 or cdf_sigma <= 0:
            raise ValueError('contact_softness and cdf_sigma must be positive')
        self.q0, self.limits = q0, limits
        self.dt, self.noise = dt, noise
        self.only_positive_rewards = True
        self.reward_weights = dict(self.DEFAULT_REWARD_WEIGHTS if reward_weights is None else reward_weights)
        unknown = set(self.reward_weights) - set(self.DEFAULT_REWARD_WEIGHTS) - self.OMITTED_REWARDS
        if unknown:
            raise ValueError(f"No imagined reward implementation for: {sorted(unknown)}")
        for name, weight in self.reward_weights.items():
            if name not in ("tracking_lin_vel", "tracking_ang_vel") and weight > 0:
                raise ValueError(f"{name} needs a bounded positive reward before enabling its positive weight")
        self.base_height_target = base_height_target
        self.leg_action_scale, self.wheel_action_scale = leg_action_scale, wheel_action_scale
        self.gait_frequency, self.gait_offset, self.phi_contact = gait_frequency, gait_offset, phi_contact
        if not 0 < phi_contact < 1:
            raise ValueError("phi_contact must lie strictly between zero and one")
        self.max_step_reward = dt * sum(max(0., self.reward_weights.get(name,0.))
                                       for name in ("tracking_lin_vel", "tracking_ang_vel"))
        if self.max_step_reward <= 0:
            raise ValueError("At least one positive velocity-tracking reward is required")

    def head_config(self):
        result = dict(objective_version=3,asset_hash=self.kin.asset_hash,base_com_offset=list(self.base_com_offset),
                    minimum_clearance=self.minimum_clearance,limit_angle=self.limit_angle,
                    contact_softness=self.contact_softness,cdf_sigma=self.cdf_sigma,dt=self.dt, reward_weights=self.reward_weights,
                    default_joint_pos=self.q0.detach().cpu().tolist(),
                    joint_limits=self.limits.detach().cpu().tolist(),
                    base_height_target=self.base_height_target,
                    leg_action_scale=self.leg_action_scale, wheel_action_scale=self.wheel_action_scale,
                    gait_frequency=self.gait_frequency, gait_offset=self.gait_offset,
                    phi_contact=self.phi_contact)
        if self.wheel_action_mode != "velocity":
            result.update(wheel_action_mode=self.wheel_action_mode,
                          command_effort_limits=list(self.command_effort_limits),
                          substeps=self.substeps)
        if self.wheel_dc_envelope is not None:
            result["wheel_dc_envelope"] = list(self.wheel_dc_envelope)
        if self.nominal_pd_gains is not None:
            result["nominal_pd_gains"] = dict(self.nominal_pd_gains)
        if any(self.reward_weights.get(name,0.) for name in ("stand_still","foot_right_below_thigh","stumble","tiptoe_L2","wheel_brake")):
            result["posture_reward_version"] = "five_rewards_force_head_v1"
        if self.rough_terrain:
            result.update(rough_terrain=True, terrain_patch_version=4 if self.ppo_alignment else 3)
            if self.terrain_field is not None:
                result.update(terrain_patch_version=5, terrain_query='global_heightfield_v1',
                              terrain_field=self.terrain_field.metadata())
        if self.leg_action_rate_linear_tail:
            result["leg_action_rate_linear_tail"] = True
        if self.base_clearance_mode != "center":
            result["base_clearance_mode"] = self.base_clearance_mode
        if self.ppo_alignment:
            result.update(objective_version=4, ppo_alignment=self.ppo_alignment)
        # Omit the default to preserve existing positive-reward checkpoints.
        if not self.only_positive_rewards:
            result['only_positive_rewards'] = False
        return result

    def to(self, device):
        result = copy.copy(self)
        result.q0, result.limits = self.q0.to(device), self.limits.to(device)
        if self.terrain_field is not None:
            result.terrain_field = self.terrain_field.to(device)
        return result

    @staticmethod
    def pack_history(history, dims):
        if len(dims) == 9:
            return history[..., -1, :]
        return torch.cat([part.flatten(-2) for part in history.split(dims, -1)], -1)

    def normalize_context(self, context):
        scale = context.new_ones(self.context_dim)
        scale[48:64], scale[64:80] = 60., 3.
        return context / scale

    def next_context(self, c, action, next_state=None, randomness=None):
        # The action queue is explicit and differentiable throughout imagination.
        if self.ppo_alignment:
            if next_state is None:
                raise ValueError('PPO heading context requires the predicted successor state')
            from .ppo_context import advance_commands
            c = advance_commands(c, next_state, self.dt, self.ppo_alignment,
                                 None if randomness is None else randomness[...,:6])
        phase, freq, offset, timer = c[..., 80:84].unbind(-1)
        zero = (c[..., 1:3].abs() < .1).all(-1)
        timer = (timer + self.dt) * zero
        stop = (freq > .1) & (timer > .5)
        move = (freq < .1) & (timer < .1)
        # PPO-aligned gait samples restart {0,.5} and settle [.2,.3];
        # legacy domains retain their deterministic representative.
        if self.ppo_alignment:
            random = torch.rand((*phase.shape,2),device=phase.device,dtype=phase.dtype) if randomness is None else randomness[...,6:8]
            restart = self.phi_contact * (random[...,0]*2).floor()
            settle = self.phi_contact * (.4 + .2 * random[...,1])
        else:
            restart,settle = torch.zeros_like(phase),.25
        phase = torch.where(move, restart, torch.where(stop, settle, phase))
        freq = torch.where(move, self.gait_frequency, torch.where(stop, 0., freq))
        offset = torch.where(move, self.gait_offset, torch.where(stop, 0., offset))
        gait = torch.stack(((phase + self.dt * freq) % 1., freq, offset, timer), -1)
        phase_pair = torch.stack((gait[...,0],(gait[...,0]+offset)%1),-1)
        phi = self.phi_contact
        phase_pair = torch.where(phase_pair <= phi, .5*phase_pair/phi,
                                 .5+.5*(phase_pair-phi)/(1-phi))
        gait_obs = torch.cat(((2*math.pi*phase_pair).sin(),(2*math.pi*phase_pair).cos()),-1)
        queued = queued_action(c, action, self.action_filter_offset, self.action_filter_previous_weight)
        suffix = c[..., 88:]
        if self.action_filter_offset is not None:
            start = self.action_filter_offset
            suffix = torch.cat((c[..., 88:start], action.clamp(-10, 10), c[..., start + self.num_joints:]), -1)
        return torch.cat((c[..., :3], queued, c[..., 3:19], c[..., 35:80], gait, gait_obs, suffix), -1)

    def obs(self, state, previous_action, context, frames, critic=False):
        p, R, v, w, q, qd = state
        inv = R.transpose(-1, -2)
        g = -R[..., 2, :]
        pos = q - self.q0
        pos = torch.cat((pos[..., :12] + (0 if critic else context[..., 36:48]), torch.zeros_like(pos[..., 12:])), -1)
        # PPO command reset can leave gait_obs stale until its next update.
        # Preserve the ACTUAL observed gait, separate from the internal phase.
        gait = context[...,84:88]
        cmd_scale = constant_like(context, [2.0, 2.0, 0.25])
        obs = torch.cat((context[..., :3]*cmd_scale, matvec(inv,w)*.25, g, pos, qd*.05, previous_action, gait), -1)
        if critic:
            obs = torch.cat((obs, matvec(inv,v)*2., (p[..., 2:3]-self.terrain_scan(state,context)-.5).clamp(-1,1)*5.), -1)
        return obs

    def clip_policy(self, obs):
        # Real terms clip BEFORE scaling: angular speed +/-25, joint speed +/-5.
        bound = constant_like(obs, [200.0, 200.0, 25.0] + ([100.0] if self.ppo_alignment else [25.0]) * 3 + [100.0] * 19 + ([100.0] if self.ppo_alignment else [5.0]) * 16 + [100.0] * 20)
        return torch.maximum(torch.minimum(obs,bound),-bound)

    def add_noise(self, obs, randomness=None):
        if not self.noise:
            return self.clip_policy(obs)
        cmd, w, g, q, qd, a, gait = obs.split(self.actor_dims,-1)
        random = torch.rand((*obs.shape[:-1],34),device=obs.device,dtype=obs.dtype) if randomness is None else randomness
        ng,nq,nw,nqd=random.split((3,12,3,16),-1)
        g = torch.nn.functional.normalize(g+(2*ng-1)*.05, dim=-1)
        q = torch.cat((q[..., :12]+(2*nq-1)*.01, q[..., 12:]),-1)
        return self.clip_policy(torch.cat((cmd,w+(2*nw-1)*.05,g,q,qd+(2*nqd-1)*.075,a,gait),-1))

    def critic_features(self, state, frames, context, previous_action):
        return self.obs(state, previous_action, context, frames, critic=True)

    def applied_action(self, context, action):
        return applied_action(context, action, self.action_filter_offset, self.action_filter_previous_weight)

    def terrain_scan(self, state, context):
        if not self.rough_terrain:
            return torch.zeros_like(state[0][..., 2:3])
        if self.terrain_field is not None:
            # Match the real PPO critic's retained-array lookup exactly. WM
            # dynamics and geometric contacts use differentiable bilinear queries.
            heights = self.terrain_field.scan(state, context[...,self.terrain_offset:self.terrain_offset+3],
                                             interpolate=False)
        else:
            heights = scanned_heights(state, context[..., self.terrain_offset:])
        if self.ppo_alignment:
            # Patch interpolation is y-major; the PPO Gym observation is x-major.
            heights = heights.reshape(*heights.shape[:-1], 11, 17).transpose(-1,-2).flatten(-2)
        return heights

    def terrain_heights_at(self, points, context):
        if self.terrain_field is not None:
            return self.terrain_field.sample(points, context[...,self.terrain_offset:self.terrain_offset+3])
        return sample_heights(points, context[...,self.terrain_offset:])

    def base_footprint_clearance(self, state, context):
        p, R = state[:2]
        points = constant_like(p, self.kin.base_bottom_points)
        points = p.unsqueeze(-2) + matvec(R.unsqueeze(-3), points)
        return (points[..., 2] - self.terrain_heights_at(points, context)).amin(-1)

    def terrain_geometry(self, state, context, *, base_clearance=None):
        offset = self.base_com_offset
        if self.ppo_alignment:
            from .ppo_context import base_com
            offset = base_com(context, self.ppo_alignment['num_bodies'], self.ppo_alignment['base_index'])
        geometry = self.kin.forward(state, offset)
        if self.rough_terrain:
            geometry['wheel_clearance'] = geometry['wheel_clearance'] - self.terrain_heights_at(geometry['wheel_center'], context)
            if self.base_clearance_mode == "footprint_v1":
                if base_clearance is None:
                    base_clearance = self.base_footprint_clearance(state, context)
                limb_heights = self.terrain_heights_at(geometry['collision_center'][..., 1:, :], context)
                limb_clearance = geometry['collision_clearance'][..., 1:] - limb_heights
                geometry['collision_clearance'] = torch.cat((base_clearance.unsqueeze(-1), limb_clearance), -1)
            else:
                geometry['collision_clearance'] = geometry['collision_clearance'] - self.terrain_heights_at(geometry['collision_center'], context)
        return geometry

    def reward_terms(self, state, previous_state, action, previous_action, c, *, contact_forces=None, smooth_contact=False, base_clearance=None):
        p,R,v,w,q,qd = state
        inv = R.transpose(-1,-2)
        vb, wb = matvec(inv,v), matvec(inv,w)
        g = -R[...,2,:]
        a = self.applied_action(c,action)
        leg_scale = self.leg_action_scale
        if isinstance(leg_scale, (list, tuple)):
            leg_scale = constant_like(a, leg_scale)
        target_q = self.q0[..., :12] + leg_scale*a[..., :12] - c[...,36:48]
        tau_leg = c[...,48:60]*(target_q-q[..., :12]) - c[...,64:76]*qd[..., :12]
        wheel_command = self.wheel_action_scale*a[...,12:]
        if self.wheel_action_mode == "pd_offset":
            tau_wheel = c[...,60:64]*wheel_command - c[...,76:80]*qd[...,12:]
        else:
            tau_wheel = c[...,76:80]*(wheel_command-qd[...,12:])
        # The real torque/power costs use computed torque after the rated
        # clamp. The speed-dependent DC envelope only changes applied torque.
        leg_limit,wheel_limit = self.command_effort_limits
        tau = torch.cat((tau_leg.clamp(-leg_limit,leg_limit),tau_wheel.clamp(-wheel_limit,wheel_limit)),-1)
        change = (action.clamp(-10,10)-previous_action).abs()
        delta = change.square().clamp(max=4)
        leg_delta = delta[..., :12]
        if self.leg_action_rate_linear_tail:
            leg_change = change[..., :12]
            leg_delta = torch.where(leg_change <= 2.0, leg_delta, 4.0 * leg_change - 4.0)
        leg_action_rate = leg_delta.sum(-1)
        acc = ((qd-previous_state[5])/self.dt).square()
        power = (tau*qd).clamp(min=0)
        lo = (-qd[...,:12]-30*(q[...,:12]-self.limits[:12,0])).clamp(min=0)
        hi = (qd[...,:12]-30*(self.limits[:12,1]-q[...,:12])).clamp(min=0)
        hip = (q[...,:12:3]-self.q0[:12:3]).abs().sum(-1)
        geometry = self.terrain_geometry(state, c, base_clearance=base_clearance)
        if self.base_clearance_mode == "footprint_v1":
            base_clearance = geometry['collision_clearance'][..., 0]
        # Geometric contact substitutes are shared by real-state reward and imagination.
        # A moving body can have stationary stance wheels: include leg kinematics,
        # rather than treating commanded body vy as wheel slip.
        side = matvec(yaw_mat(R).transpose(-1,-2).unsqueeze(-3),geometry['wheel_velocity'])[...,1]
        contact = torch.sigmoid((self.minimum_clearance-geometry['wheel_clearance'])/self.contact_softness)
        phase = torch.stack((c[...,80],(c[...,80]+c[...,82])%1),-1)
        phase = torch.where(phase<=self.phi_contact,.5*phase/self.phi_contact,
                            .5+.5*(phase-self.phi_contact)/(1-self.phi_contact))
        feet = phase.index_select(-1,constant_like(phase,[0,1,1,0],dtype=torch.long))
        cdf = lambda x: .5*(1+torch.erf(x/(self.cdf_sigma*math.sqrt(2))))
        stance = cdf(feet)*(1-cdf(feet-.5))+cdf(feet-1)*(1-cdf(feet-1.5))
        contact_active = any(self.reward_weights.get(name,0.) != 0 for name in ('stumble','tiptoe_L2'))
        if contact_active and contact_forces is None:
            raise ValueError('Contact rewards require measured/predicted forces; no geometric fallback is used')
        stumble,tiptoe = (predicted_contact_penalties(contact_forces,
            self.terrain_geometry(previous_state,c)['wheel_velocity'][...,2],smooth=smooth_contact)
            if contact_active else (torch.zeros_like(hip),torch.zeros_like(hip)))
        terrain = self.terrain_scan(state,c)
        terms = {
            "tracking_lin_vel": torch.exp(-(vb[...,:2]-c[...,:2]).square().sum(-1)/.25),
            "tracking_ang_vel": torch.exp(-(wb[...,2]-c[...,2]).square()/.25),
            "lin_vel_z": vb[...,2].square(), "ang_vel_xy": wb[...,:2].square().sum(-1),
            "orientation": g[...,:2].square().sum(-1), "roll": g[...,1].abs(),
            "stand_still": stand_still_penalty(q[...,:12],self.q0[...,:12],c[...,:3],terrain),
            "foot_right_below_thigh": foot_below_penalty(geometry['wheel_origin'],geometry['thigh_origin'],c[...,:3],terrain),
            "wheel_brake": wheel_brake_penalty(qd[...,12:],c[...,:3]),
            "stumble": stumble, "tiptoe_L2": tiptoe,
            "base_height": (p[...,2]-self.terrain_scan(state,c).mean(-1)-self.base_height_target).abs(),
            "leg_action_rate": leg_action_rate, "wheel_action_rate": delta[...,12:].sum(-1),
            "dof_leg_vel": qd[...,:12].square().sum(-1), "dof_wheel_vel": qd[...,12:].square().sum(-1),
            "dof_leg_acc": acc[...,:12].sum(-1), "dof_wheel_acc": acc[...,12:].sum(-1),
            "leg_torques": tau[...,:12].square().sum(-1), "wheel_torques": tau[...,12:].square().sum(-1),
            "leg_power": power[...,:12].sum(-1), "wheel_power": power[...,12:].sum(-1),
            "cbf_lower_limits": lo.sum(-1), "cbf_upper_limits": hi.sum(-1),
            "heading_hip_pos": hip*(1-2.5*c[...,1].abs()).clamp(0,1)*(1-1.5*c[...,2].abs()).clamp(0,1),
            "gait_contact_slip": (stance*(1-torch.exp(-side.square()/.8**2))).sum(-1),
            "collision": torch.sigmoid((self.minimum_clearance-geometry['collision_clearance'])/self.contact_softness).sum(-1),
            "gait_swing_force": ((1-stance)*contact).sum(-1),
            "terminated": self.soft_termination(state, None, context=c, base_clearance=base_clearance),
        }
        return terms

    def reward(self, state, previous_state, action, previous_action, c, *, contact_forces=None, smooth_contact=False, base_clearance=None):
        terms = self.reward_terms(state, previous_state, action, previous_action, c,
                                  contact_forces=contact_forces, smooth_contact=smooth_contact,
                                  base_clearance=base_clearance)
        reward = sum(self.reward_weights.get(name,0.)*value for name,value in terms.items())
        return (reward.clamp(min=0) if self.only_positive_rewards else reward)*self.dt

    def soft_termination(self, state, frames, previous_state=None, context=None, *, base_clearance=None):
        p,R,*_ = state
        # Smooth the geometric body-ground boundary. In PPO-aligned tasks the
        # real base-contact rule uses measured force, so this is a differentiable
        # clearance/tilt surrogate rather than an exact contact-force predicate.
        if self.rough_terrain and context is None:
            raise ValueError("Rough termination requires replay terrain context")
        clearance = base_clearance
        if clearance is None:
            if self.base_clearance_mode == "footprint_v1":
                clearance = self.base_footprint_clearance(state, context)
            else:
                clearance = self.kin.base_clearance(state)
                if self.rough_terrain:
                    clearance = clearance - self.terrain_heights_at(p.unsqueeze(-2), context).squeeze(-1)
        fall = torch.sigmoid((self.minimum_clearance-clearance)/self.contact_softness)
        tilt = torch.sigmoid((math.cos(self.limit_angle)-R[...,2,2])/.03)
        survival = (1-fall)*(1-tilt)
        if self.rough_terrain and self.terrain_field is None:
            xy = local_xy(p.unsqueeze(-2), context[...,self.terrain_offset:]).squeeze(-2)
            margin = (constant_like(xy, [0.8, 0.5]) - xy.abs()).amin(-1)
            survival = survival * torch.sigmoid(margin / .02)
        return 1-survival

    def patch_survival(self, state, context):
        """Imagination-only coverage mask; never a real episode termination."""
        if self.terrain_field is not None:
            return self.terrain_field.coverage(state, context[...,self.terrain_offset:self.terrain_offset+3])
        xy = local_xy(state[0].unsqueeze(-2), context[...,self.terrain_offset:]).squeeze(-2)
        margin = (constant_like(xy, [0.8, 0.5])-xy.abs()).amin(-1)
        return torch.sigmoid(margin/.02)

    def valid_imagination_start(self, frames, horizon):
        return frames + horizon < self.max_episode_steps
