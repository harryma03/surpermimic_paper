"""Snapshot real transitions before automatic resets; reuse the D5W controller."""
import torch
from functools import wraps
from basic_loco_lib.envs.basic.simulation.standard import D5wEnv
from basic_loco_lib.robots.d5w.config import JOINT_NAMES
from basic_loco_lib.algo.surpermimic.geometry import flatten_state, quat_to_mat
from ..diff.events import transition_successors
from ..diff.kinematics import D5wKinematics
from ..diff.mdp import VelocityMdp, validate_observation_config
from ..diff.terrain import patch_from_hits, patch_from_gym_heights, TERRAIN_CONTEXT_DIM, GlobalHeightField


class VelocityWmBridge:
    """WM snapshots shared by Torch and Warp manager frontends."""
    def __init__(self, *args, **kwargs):
        self._capturing = False
        cfg = kwargs.get("cfg") if "cfg" in kwargs else args[0]
        # Real rewards come from the manager; analytic parity is diagnostic only.
        interval = getattr(cfg, 'wm_reward_diagnostics_interval', 10)
        if isinstance(interval, bool) or not isinstance(interval, int) or interval < 0:
            raise ValueError('wm_reward_diagnostics_interval must be a nonnegative integer')
        self._wm_reward_diagnostics_interval = interval
        self._wm_reward_diagnostics_step = 0
        self.wm_event_mode = getattr(cfg, "wm_event_mode", "factorized")
        self.wm_push_enabled = getattr(cfg, "wm_push_enabled", True)
        self._wm_experiment_metrics = getattr(cfg, "wm_experiment_metrics", False)
        self._ppo_aligned = getattr(cfg, 'wm_ppo_aligned', False)
        if self._ppo_aligned:
            original_push = cfg.events.push_robot.func
            @wraps(original_push)
            def logged_push(env, indices, **params):
                if not self.wm_push_enabled:
                    return None
                if indices is not None and not isinstance(indices, (torch.Tensor, slice)):
                    indices = env._d5w_tensor(indices)
                env.wm_capture_push(indices)
                return original_push(env, indices, **params)
            # Snapshot getters cannot run while capturing a CUDA graph.
            # Only this WM diagnostic wrapper skips event-stage capture.
            logged_push._warp_capturable = False
            cfg.events.push_robot.func = logged_push
        for name in ('physics_material','base_mass','link_mass','base_com','push_robot'):
            if not self._ppo_aligned and getattr(cfg.events,name,None) is not None:
                raise ValueError(f'{name} needs additional WM conditioning; disabled for the current fixed-domain task')
        validate_observation_config(cfg)
        self._rough_terrain = cfg.scene.terrain.terrain_type == "generator"
        scanner = cfg.scene.height_scanner
        if self._rough_terrain and not self._ppo_aligned:
            if scanner is None or scanner.pattern_cfg.size != (1.6, 1.0) or scanner.pattern_cfg.resolution != .1 or scanner.pattern_cfg.ordering != "xy" or scanner.ray_alignment != "yaw":
                raise ValueError("Rough WM requires the yaw-aligned 17 x 11 height scanner")
        elif not self._rough_terrain and (cfg.scene.terrain.terrain_type != "plane" or scanner is not None):
            raise ValueError("Velocity-WM supports plane or generated rough terrain")
        if cfg.commands.base_velocity.heading_command and not self._ppo_aligned:
            raise ValueError("Heading commands require an additional imagined command-state model")
        if not cfg.actions.leg_position.use_default_offset or cfg.actions.wheel_velocity.use_default_offset:
            raise ValueError("Action offset semantics changed; update the differentiable controller head")
        super().__init__(*args, **kwargs)
        self._ensure_d5w_state()
        self._wm_posture_foot_ids,_ = self.scene["robot"].find_bodies([f"{l}_foot_link" for l in ("FL","FR","RL","RR")],preserve_order=True)
        self._wm_previous_foot_vz = torch.zeros((self.num_envs,4),device=self.device)
        self._wm_force_foot_ids,_ = self.scene.sensors['contact_forces'].find_bodies([f'{l}_foot_link' for l in ('FL','FR','RL','RR')],preserve_order=True)
        robot = self.scene["robot"]
        ids, _ = robot.find_joints(JOINT_NAMES, preserve_order=True)
        self._wm_ids = [int(index) for index in ids]
        self._gain_routes = []
        for actuator in robot.actuators.values():
            indices = actuator.joint_indices
            ids = list(range(robot.num_joints))[indices] if isinstance(indices,slice) else [int(i) for i in indices]
            pairs = [(self._wm_ids.index(joint),local) for local,joint in enumerate(ids) if joint in self._wm_ids]
            slots = torch.tensor([slot for slot,_ in pairs],dtype=torch.long,device=self.device)
            local = torch.tensor([index for _,index in pairs],dtype=torch.long,device=self.device)
            self._gain_routes.append((actuator,slots,local))
        data = robot.data
        command_cfg = self.cfg.commands.base_velocity
        base_ids,_ = robot.find_bodies('base_link',preserve_order=True)
        base_com = self._d5w_tensor(data.body_com_pos_b)[0,base_ids[0]].detach().cpu().tolist()
        self._wm_domain = None
        alignment = None
        if self._ppo_aligned:
            # Startup domain parameters are logged once, not guessed from state.
            material = self.event_manager.get_term_cfg('physics_material').func
            material = getattr(material, '_stable', material)
            self._wm_domain = torch.cat((material.friction.to(self.device), material.restitution.to(self.device),
                self._d5w_tensor(data.body_mass).flatten(1), self._d5w_tensor(data.body_com_pos_b).flatten(1),
                self._d5w_tensor(data.body_inertia).flatten(1)), -1).clone()
            self._wm_push_index = self.event_manager._mode_term_names['interval'].index('push_robot')
            alignment = dict(context_dim=92+self._wm_domain.shape[-1], num_bodies=robot.num_bodies,
                base_index=int(base_ids[0]), heading_gain=command_cfg.heading_control_stiffness,
                resampling_time=command_cfg.resampling_time_range[0],
                vx=tuple(command_cfg.ranges.lin_vel_x), vy=tuple(command_cfg.ranges.lin_vel_y),
                wz=tuple(command_cfg.ranges.ang_vel_z), heading=tuple(command_cfg.ranges.heading or (-3.14,3.14)),
                standing_fraction=command_cfg.rel_standing_envs, zero_vy_fraction=command_cfg.zero_vy_cmd_ratio,
                zero_wz_fraction=command_cfg.zero_wz_cmd_ratio,
                push_interval=cfg.events.push_robot.interval_range_s[0],
                push_x=tuple(cfg.events.push_robot.params['velocity_range']['x']),
                push_y=tuple(cfg.events.push_robot.params['velocity_range']['y']))
        previous_weight = getattr(cfg, "action_filter_previous_weight", 0.0)
        if previous_weight:
            if alignment is None or not 0 < previous_weight < 1:
                raise ValueError("Action filtering requires PPO-aligned context and a weight between zero and one")
            alignment["action_filter_offset"] = alignment["context_dim"]
            alignment["action_filter_previous_weight"] = previous_weight
            alignment["context_dim"] += self.d5w_raw_actions.shape[-1]
        if self._rough_terrain and self._ppo_aligned:
            if not hasattr(self.scene.terrain, 'gym_height_samples'):
                raise ValueError('PPO-aligned rough WM requires the retained Gym height array')
            alignment['terrain_offset'] = alignment['context_dim']
            alignment['context_dim'] += TERRAIN_CONTEXT_DIM
        terrain_field = None
        if self._rough_terrain and getattr(cfg,'wm_terrain_query','local_patch') == 'global_heightfield_v1':
            generator = cfg.scene.terrain.terrain_generator
            terrain_field = GlobalHeightField(self.scene.terrain.gym_height_samples * generator.vertical_scale,
                self.scene.terrain.gym_grid_min, generator.horizontal_scale)
        weights = {name: term.weight for name,term in vars(self.cfg.rewards).items()
                   if hasattr(term,"weight") and term.weight != 0}
        leg_scale = cfg.actions.leg_position.scale
        if isinstance(leg_scale, dict):
            leg_scale = [leg_scale[name] for name in cfg.actions.leg_position.joint_names]
        wheel_dc_envelope = getattr(cfg, "wheel_dc_envelope", None)
        nominal_pd_gains = None
        if getattr(cfg, "record_nominal_pd_gains", False):
            legs, wheels = (cfg.scene.robot.actuators[name] for name in ("legs", "wheels"))
            nominal_pd_gains = dict(leg_kp=legs.stiffness, leg_kd=legs.damping, wheel_kd=wheels.damping)
            if getattr(cfg, "wheel_action_mode", "velocity") == "pd_offset":
                nominal_pd_gains["wheel_kp"] = wheels.stiffness
        self.mimic_wm_mdp = VelocityMdp(
            self._d5w_tensor(data.default_joint_pos)[0,self._wm_ids].clone(),
            self._d5w_tensor(data.soft_joint_pos_limits)[0,self._wm_ids].clone(), self.step_dt,
            self.cfg.observations.policy.enable_corruption,
            reward_weights=weights,
            base_height_target=self.cfg.rewards.base_height.params["target_height"],
            leg_action_scale=leg_scale,
            wheel_action_scale=self.cfg.actions.wheel_velocity.scale,
            gait_frequency=command_cfg.gait_frequency, gait_offset=command_cfg.gait_offset,
            phi_contact=command_cfg.phi_contact,
            minimum_clearance=self.cfg.terminations.base_contact.params.get('minimum_clearance', .005),
            limit_angle=self.cfg.terminations.base_contact.params.get('limit_angle', 1.2217304763960306),
            contact_softness=self.cfg.wm_contact_softness,
            cdf_sigma=command_cfg.cdf_sigma,base_com_offset=base_com,rough_terrain=self._rough_terrain,
            ppo_alignment=alignment,terrain_field=terrain_field,
            kinematics=D5wKinematics(cfg.scene.robot.spawn.asset_path),
            substeps=cfg.decimation,
            base_clearance_mode=getattr(cfg, "wm_base_clearance", "center"),
            leg_action_rate_linear_tail=cfg.rewards.leg_action_rate.params.get("linear_tail", False),
            wheel_action_mode=getattr(cfg, "wheel_action_mode", "velocity"),
            command_effort_limits=getattr(cfg, "command_effort_limits", (150., 18.)),
            wheel_dc_envelope=wheel_dc_envelope, nominal_pd_gains=nominal_pd_gains)
        self.mimic_wm_mdp.only_positive_rewards = self.cfg.only_positive_rewards
        self.wm_task_id = getattr(getattr(self, "spec", None), "id", None)
        self.mimic_wm_mdp.max_episode_steps = self.max_episode_length
        self._returns = torch.zeros(self.num_envs,device=self.device)
        self._pushed = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self._before_push = torch.zeros_like(self.snapshot())

    def reset(self, *args, **kwargs):
        result = super().reset(*args, **kwargs)
        if hasattr(self,"_returns"):
            self._returns.zero_()
        return result

    def snapshot(self):
        d = self.scene["robot"].data
        tensor = self._d5w_tensor
        return flatten_state((tensor(d.root_pos_w)-tensor(self.scene.env_origins),
            quat_to_mat(tensor(d.root_quat_w)),tensor(d.root_lin_vel_w),tensor(d.root_ang_vel_w),
            tensor(d.joint_pos)[:,self._wm_ids],tensor(d.joint_vel)[:,self._wm_ids])).clone()

    def context(self):
        robot = self.scene["robot"]
        kp = torch.zeros(self.num_envs,16,device=self.device)
        kd = torch.zeros_like(kp)
        # Cache routing once; avoid per-joint Python indexing/device synchronizations.
        for actuator,slots,local in self._gain_routes:
            kp[:,slots] = self._d5w_tensor(actuator.stiffness)[:,local]
            kd[:,slots] = self._d5w_tensor(actuator.damping)[:,local]
        cmd = self.command_manager.get_term("base_velocity")
        context = torch.cat((cmd.command.clone(),self.d5w_action_queue[:,:2].flatten(1),
            self.d5w_delay[:,None],self.d5w_assembly,kp,kd,
            torch.stack((cmd.phase,cmd.frequency,cmd.offset,cmd.zero_command_time),-1),cmd.gait_obs),-1).clone()
        if self._ppo_aligned:
            event = self.event_manager
            timers = getattr(event, '_interval_term_time_left_wp', None)
            if timers is None:
                timers = event._interval_term_time_left
            remaining = self._d5w_tensor(timers[self._wm_push_index]).to(self.device).reshape(-1)
            remaining = remaining.expand(self.num_envs)
            heading_target = cmd.heading_target if cmd.heading_target is not None else torch.zeros_like(self.episode_length_buf,dtype=torch.float32)
            context = torch.cat((context, heading_target[:,None], cmd.is_heading_env[:,None].float(),
                self.episode_length_buf[:,None].float(), remaining[:,None], self._wm_domain), -1)
        if self.mimic_wm_mdp.action_filter_offset is not None:
            context = torch.cat((context, self.d5w_raw_actions), -1)
        if self._rough_terrain:
            tensor = self._d5w_tensor
            rotation = quat_to_mat(tensor(robot.data.root_quat_w))
            if self._ppo_aligned:
                from basic_loco_lib.envs.basic.simulation.mdp.d5w import terrain_heights
                heights = terrain_heights(self)
                patch, valid = patch_from_gym_heights(heights, tensor(robot.data.root_pos_w),
                                                      rotation, tensor(self.scene.env_origins))
                if self.mimic_wm_mdp.terrain_field is not None:
                    # v5: retain this transition's origin across curriculum resets.
                    patch[:,:3] = tensor(self.scene.env_origins)
                    patch[:,3] = 0.
            else:
                hits = tensor(self.scene["height_scanner"].data.ray_hits_w)
                patch, valid = patch_from_hits(hits, tensor(robot.data.root_pos_w),
                                               rotation, tensor(self.scene.env_origins))
            self._wm_scan_valid = valid
            context = torch.cat((context,patch),-1)
        return context

    def wm_capture_push(self, env_ids):
        """Read-only callback shared by standard/Warp push implementations."""
        if self._capturing:
            self._before_push.copy_(self.snapshot())
            self._pushed[env_ids if env_ids is not None else slice(None)] = True

    def _reset_idx(self, env_ids, *args, **kwargs):
        if self._capturing:
            ids = env_ids if env_ids is not None else kwargs.get("env_mask")
            if ids is None:
                ids = slice(None)
            if isinstance(ids, slice):
                ids = torch.arange(self.num_envs,device=self.device)[ids]
            else:
                ids = self._d5w_tensor(ids)
                ids = ids.nonzero(as_tuple=True)[0] if ids.dtype == torch.bool else ids.long()
            self._terminal[ids] = self.snapshot()[ids]
            self._terminal_contact_forces[ids] = self._measured_contact_forces()[ids]
        result = super()._reset_idx(env_ids,*args,**kwargs)
        data = self.scene["robot"].data
        if hasattr(data, "_update_body_state"):
            data._update_body_state()
        return result

    def _measured_contact_forces(self):
        return self._d5w_tensor(self.scene.sensors['contact_forces'].data.net_forces_w)[:,self._wm_force_foot_ids].clone()

    def step(self, action):
        if not torch.isfinite(action).all():
            raise FloatingPointError("Non-finite action before simulator step")
        self._wm_previous_foot_vz.copy_(self._d5w_tensor(self.scene["robot"].data.body_link_lin_vel_w)[:,self._wm_posture_foot_ids,2])
        s, c = self.snapshot(), self.context()
        prev = self.d5w_raw_actions.clone()
        ep_step = self.episode_length_buf.clone()
        reset_gait = self.command_manager.get_term('base_velocity').gym_reset_gait.clone()
        self._terminal = torch.zeros_like(s)
        self._terminal_contact_forces = torch.zeros((self.num_envs,4,3),device=self.device)
        self._pushed.zero_()
        self._capturing = True
        try:
            result = super().step(action)
        finally:
            self._capturing = False
        obs,reward,terminated,timeout,extras = result
        done = terminated | timeout
        s1_physical, s1_observed, s1, push_mask, model_valid = transition_successors(
            self.snapshot(), self._terminal, self._before_push, done, self._pushed, self.wm_event_mode)
        contact_forces = self._measured_contact_forces()
        contact_forces[done] = self._terminal_contact_forces[done]
        # Preserve the PPO manager reward exactly; analytic terms below are
        # measured approximations used only in imagination and parity metrics.
        manager_reward = reward.clone()
        from basic_loco_lib.algo.surpermimic.geometry import unflatten_state
        self._wm_reward_diagnostics_step += 1
        interval = self._wm_reward_diagnostics_interval
        reward_diagnostics_due = interval > 0 and self._wm_reward_diagnostics_step % interval == 0
        terms = {}
        if reward_diagnostics_due:
            terms = self.mimic_wm_mdp.reward_terms(unflatten_state(s1_physical),unflatten_state(s),
                action.clamp(-10,10),prev,c,contact_forces=contact_forces)
        # Real reward is exclusively the unchanged PPO manager result.
        reward = manager_reward
        values = torch.cat((s.flatten(),s1.flatten(),c.flatten(),reward.flatten(),contact_forces.flatten()))
        if not torch.isfinite(values).all():
            raise FloatingPointError("Non-finite real transition; replay/normalizers were not updated")
        self._returns += reward
        transition = dict(s=s,s1=s1,a=action.clamp(-10,10).clone(),a_prev=prev,xi=c,
            r=reward.clone(),f=ep_step.long(),ep_step=ep_step.int(),done=done.clone())
        transition.update(failure=terminated.clone(), model_valid=model_valid)
        if self._wm_experiment_metrics:
            # Full snapshots are available to fresh evaluation. Replay stores
            # only the model target and the boolean event flag in either arm.
            transition.update(s1_physical=s1_physical, s1_observed=s1_observed, push_mask=push_mask)
        transition['reset_gait'] = reset_gait
        transition['contact_forces'] = contact_forces.flatten(1)
        if done.any():
            transition.update(ep_ret=self._returns[done].clone(),ep_len=(ep_step[done]+1).float(),
                ep_ret_norm=self._returns[done]/((ep_step[done]+1)*self.mimic_wm_mdp.max_step_reward),term=terminated.clone())
        self._returns[done] = 0
        # Independent metrics use the PRE-reset successor and the applied command.
        from basic_loco_lib.algo.surpermimic.geometry import unflatten_state,matvec
        state = unflatten_state(s1_physical)
        v,w = (matvec(state[1].transpose(-1,-2),x) for x in (state[2],state[3]))
        metrics = {"Eval/linear_velocity_mse":(v[:,:2]-c[:,:2]).square().mean(),
            "Eval/angular_velocity_mse":(w[:,2]-c[:,2]).square().mean(),
            "Eval/upright":state[1][:,2,2].mean(),"Eval/failure_rate":terminated.float().mean()}
        metrics['Eval/real_objective_norm'] = reward.mean()/self.mimic_wm_mdp.max_step_reward
        if self._rough_terrain:
            metrics['Terrain/missed_ray_fraction'] = (~self._wm_scan_valid).float().mean()
            metrics['Terrain/missed_center_fraction'] = (~self._wm_scan_valid[:,93]).float().mean()
        next_command = self.command_manager.get_command('base_velocity')
        # Commands update after physics/reward inside the manager environment.
        # Log this boundary separately; metrics above correctly use c[t].
        changed = (self._d5w_tensor(next_command)-c[:,:3]).abs().amax(-1)>1e-5
        metrics['Eval/next_command_changed_fraction'] = (changed & ~done).float().mean()
        exploration=getattr(self,'wm_exploration_mask',None)
        if exploration is not None:
            control=~exploration
            metrics['Eval/control_failure_rate']=terminated[control].float().mean()
            metrics['Eval/control_linear_velocity_mse']=(v[control,:2]-c[control,:2]).square().mean()
            metrics['Eval/control_angular_velocity_mse']=(w[control,2]-c[control,2]).square().mean()
            metrics['Eval/control_real_objective_norm']=reward[control].mean()/self.mimic_wm_mdp.max_step_reward
            metrics['Collection/explore_fraction']=exploration.float().mean()
        # Signed means cancel for mixed forward/backward commands. Log command
        # and actual speed magnitudes together with per-axis tracking error.
        for axis,index in (('vx',0),('vy',1),('wz',2)):
            measured=w[:,2] if axis=='wz' else v[:,index]
            metrics['Eval/command_abs_'+axis]=c[:,index].abs().mean()
            metrics['Eval/actual_abs_'+axis]=measured.abs().mean()
            metrics['Eval/'+axis+'_mae']=(measured-c[:,index]).abs().mean()
            if exploration is not None:
                metrics['Eval/control_'+axis+'_mae']=(measured[control]-c[control,index]).abs().mean()
            moving = c[:,index].abs()>.1
            metrics['Eval/'+axis+'_opposite_fraction'] = ((measured*c[:,index]<0)&moving).float().sum()/moving.sum().clamp(min=1)
        original = manager_reward
        metrics['Eval/physical_reward_norm'] = original.clamp(min=0).mean()/self.mimic_wm_mdp.max_step_reward
        if exploration is not None:
            metrics['Eval/control_physical_reward_norm']=original[control].clamp(min=0).mean()/self.mimic_wm_mdp.max_step_reward
        healthy=(state[1][:,2,2]>.9)&~terminated
        metrics['Coverage/actual_turn_fraction']=((w[:,2].abs()>.3)&healthy).float().mean()
        metrics['Coverage/actual_lateral_fraction']=((v[:,1].abs()>.15)&healthy).float().mean()
        metrics.update({'WM_Reward/'+name:value.mean()*self.mimic_wm_mdp.reward_weights.get(name,0.)*self.step_dt
                        for name,value in terms.items()})
        for name,value in terms.items():
            if self.mimic_wm_mdp.reward_weights.get(name,0.)==0:continue
            # Unweighted manager terms are retained for item-by-item error reports.
            try:
                index=self.reward_manager.active_terms.index(name)
                physical=self._d5w_tensor(getattr(self.reward_manager,"_step_reward_tensor_view",getattr(self.reward_manager,"_step_reward",None)))[:,index]
                weight=self.mimic_wm_mdp.reward_weights[name]
                predicted=value*weight*self.step_dt
                metrics['RewardParity/'+name+'_weighted_mae']=(predicted-physical*self.step_dt).abs().mean()
            except (AttributeError,ValueError):
                pass  # Some frontends do not expose manager term buffers.
        extras["mimic_wm"] = transition
        extras["mimic_wm_state"] = {"s":self.snapshot()}
        # Per-step metrics are consumed directly by the velocity learner.
        extras["velocity_metrics"] = metrics
        log = extras.setdefault('log',{})
        for name in list(log):
            # The manager can retain its log between resets. Never report an
            # old parity sample as a fresh diagnostic on an unsampled step.
            if not reward_diagnostics_due and name.startswith(('WM_Reward/', 'RewardParity/')):
                log.pop(name)
                continue
            if not self._ppo_aligned and name.startswith('Episode_Reward/'):
                log['Physical_'+name] = log.pop(name)
        log.update(metrics)
        return obs,reward,terminated,timeout,extras


class VelocityWmEnv(VelocityWmBridge, D5wEnv):
    """Standard manager frontend for either PhysX or Newton."""
