"""Hard diagnostics and complete D5W score accumulation for blind deployment."""
import mujoco
import numpy as np


class EvaluationMetrics:
    def __init__(self, model, base, warmup=2.0):
        self.warmup = warmup
        self.base = base
        self.names = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, i) or ''
                      for i in range(model.nbody)]
        self.penalized = np.array([n == 'base_link' or n.endswith(('_thigh_link', '_calf_link'))
                                   for n in self.names])
        self.seconds = 0.
        self.contact_seconds = self.base_seconds = 0.
        self.events = 0
        self.active = False
        self.peak_force = 0.
        self.body_count_integral = 0.
        self.reward_sum = {}
        self.control_seconds = 0.
        self.raw_return = self.full_return = self.non_task_return = 0.
        self.errors = []
        self.power_integral = 0.
        self.action_rate = []

    def physics(self, model, data, elapsed, torque, velocity):
        if elapsed < self.warmup:
            return
        dt = model.opt.timestep
        from d5w_rewards import contact_forces
        forces = contact_forces(model, data)
        norms = np.linalg.norm(forces, axis=1)
        hit = bool(np.any(norms[self.penalized] > .1))
        self.events += int(hit and not self.active)
        self.active = hit
        self.contact_seconds += hit * dt
        self.base_seconds += (norms[self.base] > 1.) * dt
        self.body_count_integral += np.count_nonzero(norms[self.penalized] > .1) * dt
        self.peak_force = max(self.peak_force, float(norms[self.penalized].max(initial=0)))
        self.power_integral += float(np.abs(torque * velocity).sum()) * dt
        self.seconds += dt

    def control(self, elapsed, terms, error, action_delta, dt, only_positive):
        # Called at the END of a complete policy step. Warmup skips whole steps.
        if elapsed - dt < self.warmup - 1e-8:
            return
        from d5w_rewards import TASK_TERMS
        self.control_seconds += dt
        self.errors.append(error)
        self.action_rate.append(float(np.square(action_delta).sum()))
        for key, value in terms.items():
            self.reward_sum[key] = self.reward_sum.get(key, 0.) + float(value)*dt
        raw = sum(terms.values())
        self.raw_return += raw*dt
        self.full_return += (max(raw, 0.) if only_positive else raw)*dt
        self.non_task_return += sum(v for k,v in terms.items() if k not in TASK_TERMS)*dt

    def report(self):
        seconds = self.seconds
        n = len(self.errors)
        # Mean rates use the actual number of fully scored control steps.
        return dict(warmup_seconds=self.warmup, measured_seconds=seconds,
                    tracking_mae=np.abs(self.errors).mean(axis=0).tolist() if n else None,
                    tracking_rmse=np.sqrt(np.square(self.errors).mean(axis=0)).tolist() if n else None,
                    tracking_order=['vx', 'vy', 'wz'],
                    undesirable_contact_seconds=self.contact_seconds,
                    undesirable_contact_fraction=self.contact_seconds/seconds if seconds else None,
                    undesirable_contact_events=self.events,
                    base_contact_seconds_above_1N=self.base_seconds,
                    peak_undesirable_body_net_force_N=self.peak_force,
                    mean_absolute_mechanical_power_W=self.power_integral/seconds if seconds else None,
                    mean_squared_action_change=np.mean(self.action_rate).item() if n else None,
                    reward_component_integrals=self.reward_sum,
                    reward_component_mean_rates={k: v/self.control_seconds for k, v in self.reward_sum.items()} if self.control_seconds else {},
                    collision_reward_integral=-self.body_count_integral,
                    full_reward_return=self.full_return,
                    full_reward_mean_rate=self.full_return/self.control_seconds if self.control_seconds else None,
                    full_reward_unclipped_return=self.raw_return,
                    non_task_return=self.non_task_return,
                    non_task_mean_rate=self.non_task_return/self.control_seconds if self.control_seconds else None,
                    excluded_task_terms=['tracking_lin_vel', 'tracking_ang_vel'],
                    scored_seconds=self.control_seconds,
                    reward_scope='All configured D5W terms, post-control state; full sum uses training positive clipping, non-task sum is unclipped and contains collision exactly once. Score equality across simulators is not guaranteed.',
                    contact_rule='Net world force per body; base/thigh/calf >0.1N for collision, base >1N for failure exposure. Wheel-ground contact excluded; self-contact included. Events are aggregate rising edges; no automatic termination.',
                    protocol='Deterministic policy, nominal MuJoCo model; fixed seed/terrain/commands required for comparison. Warmup applies to this evaluation section only.')
