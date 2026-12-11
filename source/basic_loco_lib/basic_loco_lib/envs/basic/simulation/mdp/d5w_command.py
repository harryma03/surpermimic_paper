"""D5W command sampling and diagonal gait state, shared by all frontends."""
import math
import torch
from isaaclab.envs.mdp.commands import UniformVelocityCommand, UniformVelocityCommandCfg
from isaaclab.utils import configclass
from .d5w import tensor


class D5wVelocityCommand(UniformVelocityCommand):
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.phase = torch.rand(self.num_envs, device=self.device)
        self.frequency = torch.full_like(self.phase, cfg.gait_frequency)
        self.offset = torch.full_like(self.phase, cfg.gait_offset)
        self.zero_command_time = torch.zeros_like(self.phase)
        self.contact_probability = torch.zeros(self.num_envs, 4, device=self.device)
        self.gait_obs = torch.zeros(self.num_envs, 4, device=self.device)
        self.previous_joint_velocity = tensor(self.robot.data.joint_vel).clone()
        self.no_yaw = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self.no_lateral = torch.zeros_like(self.no_yaw)
        self.gym_reset_gait = torch.zeros_like(self.gait_obs)
        self._refresh_gait()

    def compute(self, dt):
        if not self.cfg.gym_compatibility:
            return super().compute(dt)
        self._update_metrics()
        interval = round(self.cfg.resampling_time_range[0] / dt)
        steps = tensor(self._env.episode_length_buf)
        ids = ((steps > 0) & (steps % interval == 0)).nonzero(as_tuple=True)[0]
        if ids.numel():
            self._resample(ids)
        self._update_command()

    def _resample_command(self, env_ids):
        if self.cfg.gym_compatibility:
            n = self.vel_command_b[env_ids].shape[0]
            r = torch.empty(n, device=self.device)
            self.vel_command_b[env_ids, 0] = r.uniform_(*self.cfg.ranges.lin_vel_x)
            self.vel_command_b[env_ids, 1] = r.uniform_(*self.cfg.ranges.lin_vel_y)
            if self.cfg.heading_command:
                self.heading_target[env_ids] = r.uniform_(*self.cfg.ranges.heading)
                self.is_heading_env[env_ids] = True
            else:
                self.vel_command_b[env_ids, 2] = r.uniform_(*self.cfg.ranges.ang_vel_z)
            self.vel_command_b[env_ids] *= self.vel_command_b[env_ids].abs() > 0.1
            moving = torch.rand(n, device=self.device) >= self.cfg.rel_standing_envs
            lateral = torch.rand(n, device=self.device) >= self.cfg.zero_vy_cmd_ratio
            yaw = torch.rand(n, device=self.device) >= self.cfg.zero_wz_cmd_ratio
            self.vel_command_b[env_ids] *= moving[:, None]
            self.vel_command_b[env_ids, 1] *= lateral
            self.vel_command_b[env_ids, 2] *= yaw
            if self.cfg.heading_command:
                # Gym's zero-yaw sample holds the CURRENT heading, allowing correction
                # after disturbances instead of permanently masking yaw control.
                target = self.heading_target[env_ids]
                self.heading_target[env_ids] = torch.where(moving & yaw, target,
                    tensor(self.robot.data.heading_w)[env_ids])
            self.is_standing_env[env_ids] = False
            return
        super()._resample_command(env_ids)
        n = self.vel_command_b[env_ids].shape[0]
        self.no_lateral[env_ids] = torch.rand(n, device=self.device) < self.cfg.zero_vy_cmd_ratio
        self.no_yaw[env_ids] = torch.rand(n, device=self.device) < self.cfg.zero_wz_cmd_ratio
        self.vel_command_b[env_ids] *= self.vel_command_b[env_ids].abs() > 0.1

    def reset(self, env_ids=None):
        ids = slice(None) if env_ids is None else env_ids
        n = self.phase[ids].numel()
        self.phase[ids] = torch.rand(n, device=self.device)
        self.frequency[ids] = self.cfg.gait_frequency
        self.offset[ids] = self.cfg.gait_offset
        self.zero_command_time[ids] = 0.0
        self.previous_joint_velocity[ids] = 0.0
        result = super().reset(env_ids)
        if self.cfg.gym_compatibility:
            self._refresh_gait()
            self.gym_reset_gait[ids] = self.gait_obs[ids]
        return result

    def _update_command(self):
        super()._update_command()
        if not self.cfg.gym_compatibility:
            self.vel_command_b[:, 1] *= ~self.no_lateral
            self.vel_command_b[:, 2] *= ~self.no_yaw
        self.vel_command_b *= self.vel_command_b.abs() > 0.1
        dt = self._env.step_dt
        zero = (self.vel_command_b[:, 1:3].abs() < 0.1).all(-1)
        self.zero_command_time[:] = (self.zero_command_time + dt) * zero
        move = (self.frequency < 0.1) & (self.zero_command_time < 0.1)
        stop = (self.frequency > 0.1) & (self.zero_command_time > 0.5)
        if self.cfg.gym_compatibility:
            # Command computation runs outside captured manager stages. Match
            # Gym's RNG consumption: sample only for environments changing gait.
            moving_ids = move.nonzero(as_tuple=True)[0]
            stopping_ids = stop.nonzero(as_tuple=True)[0]
            self.phase[moving_ids] = self.cfg.phi_contact * torch.randint(
                0, 2, (moving_ids.numel(),), device=self.device)
            self.phase[stopping_ids] = self.cfg.phi_contact * (
                0.4 + 0.2 * torch.rand(stopping_ids.numel(), device=self.device))
        else:
            restart = 0.5 * torch.randint(0, 2, (self.num_envs,), device=self.device)
            settle = 0.5 * (0.4 + 0.2 * torch.rand(self.num_envs, device=self.device))
            self.phase[:] = torch.where(move, restart, torch.where(stop, settle, self.phase))
        self.frequency[:] = torch.where(move, self.cfg.gait_frequency, torch.where(stop, 0.0, self.frequency))
        self.offset[:] = torch.where(move, self.cfg.gait_offset, torch.where(stop, 0.0, self.offset))
        self.phase[:] = (self.phase + dt * self.frequency) % 1.0
        self._refresh_gait()
        self.previous_joint_velocity.copy_(tensor(self.robot.data.joint_vel))

    def _refresh_gait(self):
        phase = torch.stack((self.phase, (self.phase + self.offset) % 1.0), -1)
        phi = self.cfg.phi_contact
        phase = torch.where(phase <= phi, 0.5 * phase / phi, 0.5 + 0.5 * (phase-phi)/(1.0-phi))
        self.gait_obs[:] = torch.cat((torch.sin(2*math.pi*phase), torch.cos(2*math.pi*phase)), -1)
        feet = phase[:, [0, 1, 1, 0]]
        cdf = lambda x: 0.5 * (1.0 + torch.erf(x / (self.cfg.cdf_sigma * math.sqrt(2))))
        self.contact_probability[:] = cdf(feet)*(1-cdf(feet-0.5)) + cdf(feet-1)*(1-cdf(feet-1.5))


@configclass
class D5wVelocityCommandCfg(UniformVelocityCommandCfg):
    class_type: type = D5wVelocityCommand
    gym_compatibility: bool = False
    zero_vy_cmd_ratio: float = 0.6
    zero_wz_cmd_ratio: float = 0.6
    gait_frequency: float = 1.4
    phi_contact: float = 0.5
    gait_offset: float = 0.5
    cdf_sigma: float = 0.05
