"""Velocity specialization of the repository SuperMimic learner.

The BPTT/critic update below is kept explicit for readers. Normalization,
sequence replay, WM fitting, optimizer schedule, logging and checkpoints are
inherited from the shared algorithm, not from another task configuration.
"""
import hashlib
import math
import json
import torch
from torch import nn
from basic_loco_lib.algo.surpermimic.learner import MimicWmLearner, _set_requires_grad
from basic_loco_lib.algo.surpermimic.contracts import State
from basic_loco_lib.algo.surpermimic.geometry import unflatten_state, matvec
from basic_loco_lib.algo.surpermimic.networks import RunningNorm, mlp
from basic_loco_lib.algo.surpermimic.replay import WindowArchive

from .wheel_noise import coherent_wheel_noise
from .networks import VelocityActor


def checked_optimizer_step(loss, optimizer, parameters, label, clip_value=None, diagnostics=None):
    """Refuse a bad update before it contaminates weights or Adam moments."""
    parameters = list(parameters)
    optimizer.zero_grad(set_to_none=True)
    if not torch.isfinite(loss):
        raise FloatingPointError(f"{label}: non-finite loss")
    loss.backward()
    norm = nn.utils.clip_grad_norm_(parameters,1.0)
    if not torch.isfinite(norm):
        optimizer.zero_grad(set_to_none=True)
        raise FloatingPointError(f"{label}: non-finite gradients")
    if clip_value is not None:
        nn.utils.clip_grad_value_(parameters,clip_value)
    if diagnostics is not None:
        before = torch.nn.utils.parameters_to_vector(parameters).detach().clone()
        gradients = [p.grad.detach().flatten() for p in parameters if p.grad is not None]
        clipped = torch.cat(gradients)
        diagnostics['grad_norm_before_clip'] = norm.detach()
        diagnostics['grad_norm_after_clip'] = clipped.norm()
        diagnostics['grad_abs_max_after_clip'] = clipped.abs().max()
    optimizer.step()
    if diagnostics is not None:
        after = torch.nn.utils.parameters_to_vector(parameters).detach()
        delta = after-before
        diagnostics['parameter_delta_norm'] = delta.norm()
        diagnostics['parameter_delta_relative'] = delta.norm()/before.norm().clamp(min=1e-12)
        diagnostics['parameter_delta_abs_max'] = delta.abs().max()
    return norm


def parameter_hash(module):
    digest = hashlib.sha256()
    for name, parameter in module.named_parameters():
        digest.update(name.encode())
        digest.update(parameter.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


class VelocityWmLearner(MimicWmLearner):
    def _compile(self,function):
        if function.__name__ == '_imag_step':
            if not self.cfg.compile or not self.cfg.compile_imagination:
                return function
            if self.device.type == 'mps':
                return super()._compile(function)
            # Explicit noise inputs keep the graph deterministic conditional on
            # exogenous draws. Fullgraph prevents silent eager graph breaks.
            return torch.compile(function, fullgraph=True, dynamic=False,
                                 options={'emulate_precision_casts':True,'triton.cudagraphs':False})
        return super()._compile(function)

    def __init__(self,env,cfg,log_dir,device=None):
        if cfg.lr_schedule not in ('constant','cosine'):
            raise ValueError('lr_schedule must be constant or cosine')
        if cfg.learn_action_std and (cfg.explore_fraction != 0 or cfg.controlled_wheel_probes):
            raise ValueError('Learned Gaussian exploration requires OU and controlled probes disabled')
        if cfg.network_style not in ('ppo', 'legacy') or cfg.history_reset_mode not in ('gym_clean', 'noisy'):
            raise ValueError('Invalid network/history comparison settings')
        if cfg.wm_batches < 1:
            raise ValueError('wm_batches must be positive')
        if isinstance(cfg.actor_updates_per_iteration, bool) or not isinstance(cfg.actor_updates_per_iteration, int) or cfg.actor_updates_per_iteration < 1:
            raise ValueError('actor_updates_per_iteration must be a positive integer')
        if cfg.gradient_diagnostics_interval < 0 or cfg.gradient_diagnostics_batch < 1:
            raise ValueError('Invalid gradient diagnostics interval/batch')
        if cfg.diagnostics_interval < 1:
            raise ValueError('diagnostics_interval must be positive')
        if cfg.imagination_precision not in ('fp32','inherit'):
            raise ValueError('imagination_precision must be fp32 or inherit')
        if cfg.critic_warmup_iters < 0 or cfg.actor_ramp_iters < 0:
            raise ValueError('critic_warmup_iters and actor_ramp_iters must be nonnegative')
        if not math.isfinite(cfg.actor_lr_scale) or cfg.actor_lr_scale < 0:
            raise ValueError('actor_lr_scale must be finite and nonnegative')
        # Legacy checkpoint arguments are accepted, but failure-rate rollback is retired.
        cfg.collapse_guard = False
        if cfg.guard_window_steps < 1:
            raise ValueError('Failure-rate diagnostic window must be positive')
        if cfg.upgrade_critic_warmup_iters<0:
            raise ValueError('upgrade_critic_warmup_iters must be nonnegative')
        if not 0 <= cfg.explore_fraction < 1 or cfg.explore_theta <= 0:
            raise ValueError('explore_fraction must be in [0,1), explore_theta must be positive')
        if min(cfg.explore_leg_std,cfg.explore_wheel_std,cfg.exploration_rewarmup_iters) < 0:
            raise ValueError('Exploration noise and rewarmup must be nonnegative')
        if min(cfg.wm_prioritized_fraction,cfg.wm_archive_fraction)<0 or cfg.wm_prioritized_fraction+cfg.wm_archive_fraction>=1:
            raise ValueError('Event replay fractions must leave a positive uniform fraction')
        if cfg.archive_capacity<1 or not 0<=cfg.archive_keep_probability<=1:
            raise ValueError('Invalid event archive capacity/keep probability')
        if not math.isfinite(cfg.contact_force_loss_weight) or cfg.contact_force_loss_weight<=0:
            raise ValueError('contact_force_loss_weight must be finite and positive')
        raw = env.unwrapped
        if cfg.wm_event_mode not in ("factorized", "monolithic"):
            raise ValueError(f"Unknown WM event mode: {cfg.wm_event_mode}")
        if cfg.wm_norm_samples not in ("valid", "historical"):
            raise ValueError(f"Unknown WM normalizer sample selection: {cfg.wm_norm_samples}")
        if (cfg.wm_event_mode != getattr(raw, "wm_event_mode", "factorized")
                or cfg.wm_push_enabled != getattr(raw, "wm_push_enabled", True)):
            raise ValueError("Environment and learner WM event configuration differ")
        super().__init__(env,cfg,log_dir,device=device)
        self._experiment_stats = None
        if cfg.wm_experiment_metrics:
            from .experiment_stats import ExperimentStats
            self._experiment_stats = ExperimentStats(self.device)
        if cfg.contact_force_head:
            self.buffer.fields['contact_forces']=((12,),torch.float32)
            self.buffer.data['contact_forces']=torch.zeros(self.buffer.T,self.buffer.N,12,device=self.device)
        self._train_env_mask = self._normalization_mask()
        self.buffer.uniform_env_ids = self._train_env_mask.nonzero(as_tuple=True)[0]
        event_fields = ("push_mask",) if cfg.wm_experiment_metrics else ()
        for key in ('failure', 'model_valid') + event_fields:
            self.buffer.fields[key] = ((), torch.bool)
            self.buffer.data[key] = torch.zeros(self.buffer.T, self.buffer.N, dtype=torch.bool, device=self.device)
        if cfg.history_reset_mode == 'gym_clean':
            # Preserve exact pre-update reset gait without storing full policy histories.
            self.buffer.fields['reset_gait'] = ((4,), torch.float32)
            self.buffer.data['reset_gait'] = torch.zeros(self.buffer.T,self.buffer.N,4,device=self.device)
        self.critic.net=mlp(self._critic_input_dim(),cfg.critic_hidden,1,
            act=nn.ELU if cfg.network_style == 'ppo' else nn.GELU,
            layer_norm=cfg.network_style == 'legacy').to(self.device)
        self.opt_v=torch.optim.Adam(self.critic.parameters(),lr=cfg.lr,fused=self.device.type=='cuda')
        if cfg.critic_normalization:
            self.critic.norm=RunningNorm(self._critic_input_dim()).to(self.device)
        self.archive=WindowArchive(cfg.archive_capacity)
        self._event_score_fn=self._compile(self._window_scores)
        if cfg.explore_theta*self.mdp.dt >= 2:
            raise ValueError('OU timestep is unstable: explore_theta * dt must be < 2')
        self._explore_mask=torch.arange(env.num_envs,device=self.device)<int(env.num_envs*cfg.explore_fraction)
        self._controlled_probes=None
        if cfg.controlled_wheel_probes:
            if not 0 < cfg.controlled_probe_fraction <= cfg.explore_fraction:
                raise ValueError('Controlled probes must be a subset of existing exploration environments')
            from .controlled_exploration import ControlledWheelProbes
            self._controlled_probes=ControlledWheelProbes(env.num_envs,self.device,
                fraction=cfg.controlled_probe_fraction,amplitude=cfg.controlled_probe_amplitude,
                min_steps=cfg.controlled_probe_min_steps,max_steps=cfg.controlled_probe_max_steps,
                min_upright=cfg.controlled_probe_min_upright,seed=cfg.seed)
        self._ou_noise=torch.zeros(env.num_envs,16,device=self.device)
        self._ou_std=self._ou_noise.new_tensor([cfg.explore_leg_std]*12+[cfg.explore_wheel_std]*4)
        self._guard_failures=torch.zeros((),device=self.device)
        self._guard_steps=0
        self._guard_scale=1.
        self._guard_frozen_until=0
        self._guard_ramp_start=0
        self._guard_rollbacks=0
        self._cuda_updates = None
        if cfg.cuda_graph_updates and self.device.type == 'cuda':
            from .cuda_updates import VelocityCudaUpdates
            self._cuda_updates = VelocityCudaUpdates(self)
        comparison = dict(version=cfg.comparison_version, seed=cfg.seed, num_envs=env.num_envs,
            actor_input=self.mdp.obs_dim*cfg.hist, critic_input=self._critic_input_dim(),
            actor_hidden=list(cfg.test_hidden_dims or cfg.policy_hidden),critic_hidden=list(cfg.critic_hidden),
            network_style=cfg.network_style,actor_normalization=cfg.actor_normalization,
            critic_normalization=cfg.critic_normalization,critic_context=cfg.critic_context,
            history_reset_mode=cfg.history_reset_mode,gamma=cfg.gamma,lam=cfg.lam,
            algorithm_parameters=dict(lr=cfg.lr,horizon=cfg.horizon,wm_batches=cfg.wm_batches,
                wm_batch=cfg.wm_batch,pi_batch=cfg.pi_batch,utd=cfg.utd,
                collection_noise_std=cfg.collection_noise_std,
                actor_updates_per_iteration=cfg.actor_updates_per_iteration,
                gradient_diagnostics_interval=cfg.gradient_diagnostics_interval))
        comparison['algorithm_parameters'].update(imagination_precision=cfg.imagination_precision,
            imagination_tf32=cfg.imagination_tf32,matmul_allow_tf32=torch.backends.cuda.matmul.allow_tf32,
            cuda_graph_updates=bool(self._cuda_updates))
        comparison['algorithm_parameters'].update(wm_readiness_gate=cfg.wm_readiness_gate,
            horizon_validation=cfg.horizon_validation,learned_termination=cfg.learned_termination,
            lr_schedule=cfg.lr_schedule)
        comparison['algorithm_parameters']['learn_action_std']=cfg.learn_action_std
        comparison['algorithm_parameters']['contact_force_head']=cfg.contact_force_head
        comparison['algorithm_parameters']['contact_force_loss_weight']=cfg.contact_force_loss_weight
        comparison['algorithm_parameters']['contact_force_schema']='4feet x3 base-frame components, decoded world-frame Newtons'
        backend = cfg.task_id.rsplit('-', 1)[-1].lower()
        metadata = dict(
            task_id=cfg.task_id, seed=cfg.seed, num_envs=env.num_envs,
            simulator_backend='newton' if backend == 'wm' else backend,
            gpu_name=torch.cuda.get_device_name(self.device) if self.device.type == 'cuda' else None,
            wm_transition_mode=cfg.wm_transition_mode, wm_input_mode=cfg.wm_input_mode,
            wm_event_mode=cfg.wm_event_mode, wm_norm_samples=cfg.wm_norm_samples,
            wm_push_enabled=cfg.wm_push_enabled, wm_experiment_metrics=cfg.wm_experiment_metrics,
            event_reward_timing=("post_push_approximation" if cfg.wm_event_mode == "monolithic"
                                 else "pre_push"),
            wm_geometry_mode=cfg.wm_geometry_mode, wm_hidden=list(cfg.test_hidden_dims or cfg.wm_hidden),
            wm_parameter_count=sum(p.numel() for p in self.wm.parameters()),
            wm_input_dim=self.wm.in_dim, wm_transition_output_dim=self.wm.out_dim,
            actor_parameter_count=sum(p.numel() for p in self.pi.parameters()),
            critic_parameter_count=sum(p.numel() for p in self.critic.parameters()),
            actor_initial_sha256=parameter_hash(self.pi),
            critic_initial_sha256=parameter_hash(self.critic),
            contact_force_head=cfg.contact_force_head, horizon=cfg.horizon, wm_window=cfg.wm_window,
            wm_batch=cfg.wm_batch, wm_batches=cfg.wm_batches, utd=cfg.utd,
        )
        self._wm_model_metrics = {
            'WM/parameter_count': metadata['wm_parameter_count'],
            'WM/transition_output_dim': metadata['wm_transition_output_dim'],
        }
        comparison.update(metadata)
        args_path = self.log_dir/'args.json'
        args_data = json.loads(args_path.read_text())
        args_data.update(metadata)
        args_path.write_text(json.dumps(args_data, indent=2)+'\n')
        (self.log_dir/'comparison.json').write_text(json.dumps(comparison,indent=2)+'\n')

    def lr_at(self, iteration):
        return self.cfg.lr if self.cfg.lr_schedule == 'constant' else super().lr_at(iteration)

    def _actor_is_ready(self, start):
        return self.iteration >= start and (not self.cfg.wm_readiness_gate or
            getattr(self,'_wm_validation_error',float('inf')) <= self.cfg.wm_ready_threshold)

    @torch.no_grad()
    def _observe_failure_rate(self,rate):
        # Diagnostics only: real failures never restore weights or alter the LR.
        self._guard_failures+=rate.to(self.device)
        self._guard_steps+=1
        if self._guard_steps < self.cfg.guard_window_steps:
            return
        mean=float(self._guard_failures/self._guard_steps)
        self._guard_failures.zero_();self._guard_steps=0
        for name,value in (('Safety/real_failure_rate',mean),
                           ('Safety/rollbacks',0.),('Safety/actor_lr_scale',1.)):
            self._episode_metrics.setdefault(name,[]).append(torch.tensor([value],device=self.device))

    def train(self,*args,**kwargs):
        if self.cfg.inference_only:
            raise RuntimeError('Inference-only learner cannot train; use train mode with validation environments')
        return super().train(*args,**kwargs)

    def _make_world_model(self):
        from ..diff.dynamics import D5wWorldModel, FullStateIncrementWorldModel

        model = {'velocity_increment': D5wWorldModel,
                 'full_state_increment': FullStateIncrementWorldModel}.get(self.cfg.wm_transition_mode)
        if model is None:
            raise ValueError(f'Unknown WM transition mode: {self.cfg.wm_transition_mode}')
        return model(hidden=self.cfg.test_hidden_dims or self.cfg.wm_hidden,
            num_joints=self.mdp.num_joints,context_dim=self.mdp.context_dim,input_mode=self.cfg.wm_input_mode,
            geometry_mode=self.cfg.wm_geometry_mode,dt=self.mdp.dt,substeps=self.mdp.substeps,nominal_errors=self.cfg.nominal_errors,
            kinematics=self.mdp.kin,
            ppo_alignment=self.mdp.ppo_alignment,terrain_field=self.mdp.terrain_field,
            terrain_spacing=self.cfg.wm_height_spacing,predict_contact_forces=self.cfg.contact_force_head)

    def _make_policy(self):
        return VelocityActor(self.mdp.obs_dim*self.cfg.hist,self.mdp.num_joints,
            self.cfg.test_hidden_dims or self.cfg.policy_hidden,normalize=self.cfg.actor_normalization,
            style=self.cfg.network_style,learn_action_std=self.cfg.learn_action_std,
            initial_std=self.cfg.collection_noise_std)

    def initialize_from_flat(self, path):
        if self._cuda_updates is not None:
            self._cuda_updates.invalidate()
        """Start a new rough run with flat Actor/WM and fresh Critic/optimizers."""
        from ..diff.transfer import flat_to_rough_weights
        checkpoint = torch.load(path,map_location="cpu",weights_only=True)
        for name, default in (("wm_event_mode", "factorized"), ("wm_norm_samples", "historical"),
                              ("wm_push_enabled", True)):
            if checkpoint.get("args", {}).get(name, default) != getattr(self.cfg, name):
                raise ValueError(f"Flat transfer must preserve source {name}")
        pi, wm = flat_to_rough_weights(checkpoint,self.mdp,self.wm,self.pi,
            self.cfg.task_id,self.cfg.wm_input_mode,self.cfg.wm_geometry_mode)
        self.pi.load_state_dict(pi)
        self.wm.load_state_dict(wm)
        self._guard_frozen_until = self.cfg.wm_only_iters + self.cfg.critic_warmup_iters
        self._guard_ramp_start = self._guard_frozen_until
        self._transfer_source = str(path)
        print(f'[velocity-wm]: initialized flat Actor/WM from {path}; '
              f'new terrain inputs, Critic, optimizers and replay; Actor warmup until '
              f'{self._guard_frozen_until}',flush=True)

    def load(self, path, load_optimizers=True):
        from ..diff.dynamics import validate_transition_checkpoint

        checkpoint = torch.load(path,map_location="cpu",weights_only=True)
        saved=checkpoint.get('args',{})
        validate_transition_checkpoint(saved, self.cfg.wm_transition_mode)
        for name, default in (("wm_event_mode", "factorized"), ("wm_norm_samples", "historical"),
                              ("wm_push_enabled", True)):
            if saved.get(name, default) != getattr(self.cfg, name):
                raise ValueError(f"Checkpoint {name} differs from the learner")
        if self._cuda_updates is not None:
            self._cuda_updates.invalidate()
        self._transfer_source = checkpoint.get("transfer_source")
        if self._experiment_stats is not None:
            self._experiment_stats.counts.update(checkpoint.get("experiment_counts", {}))
            self._experiment_elapsed = checkpoint.get("experiment_elapsed", checkpoint["wall_time"])
        if saved.get('contact_force_head',False)!=self.cfg.contact_force_head:
            raise ValueError('Contact-force head mode differs; use a fresh WM run, not an old optimizer checkpoint')
        if saved.get('learn_action_std',False) != self.cfg.learn_action_std:
            raise ValueError('Checkpoint Gaussian policy mode differs; preserve its saved mode or start fresh')
        for name, fallback in (('network_style','legacy'), ('history_reset_mode','noisy')):
            if saved.get(name,fallback) != getattr(self.cfg,name):
                raise ValueError(f'Checkpoint {name} differs; preserve saved settings or start a fresh comparison')
        if saved.get('actor_normalization',False)!=self.cfg.actor_normalization:
            raise ValueError('Checkpoint actor_normalization differs; preserve the saved Actor normalization for warm-start')
        reset_critic=any(saved.get(name,False)!=getattr(self.cfg,name) for name in ('critic_normalization','critic_context'))
        if reset_critic and not self.cfg.upgrade_from_checkpoint:
            raise ValueError('Checkpoint critic_context differs or critic normalization differs; use --upgrade_from_checkpoint explicitly')
        if saved.get('wm_height_spacing',0.1) != self.cfg.wm_height_spacing:
            raise ValueError('Checkpoint WM height spacing differs; preserve its saved spacing or start fresh')
        saved_mode=checkpoint.get('args',{}).get('wm_input_mode','legacy')
        if saved_mode!=self.cfg.wm_input_mode:
            raise ValueError(f'WM input mode differs ({saved_mode} checkpoint, {self.cfg.wm_input_mode} learner). '
                             'Changed dynamics inputs require WM refitting; use a fresh physical-mode run.')
        if checkpoint.get('mdp_config',{}).get('objective_version') != self.mdp.head_config()['objective_version']:
            raise ValueError('WM environment/objective version changed (PPO alignment); start a fresh flat run')
        # Legacy WM and the explicit Newton ID refer to the same backend.
        canonical = lambda task: task + "-Newton" if task.endswith("-WM") else task
        saved_task = checkpoint.get("task", "D5W-EVT3-Velocity-Flat-WM")
        if canonical(saved_task) != canonical(self.cfg.task_id):
            raise ValueError(f"Checkpoint task {saved_task} differs from {self.cfg.task_id}; use the original backend for resume/play")
        current_head = self.mdp.head_config()
        if current_head != checkpoint.get('mdp_config',{}):
            raise ValueError("Checkpoint reward/action/gait configuration differs from this environment")
        result=super().load(path,load_optimizers=load_optimizers,load_critic=not reset_critic)
        if load_optimizers and self.cfg.wm_geometry_mode=='wheel_geometry':
            from ..diff.dynamics import expand_wm_optimizer_state
            self.opt_wm.load_state_dict(expand_wm_optimizer_state(self.opt_wm.state_dict(),self.wm))
        if reset_critic:
            self._v_mean.zero_();self._v_std.fill_(1.);self._v_init=False
        # Ignore old rollback multipliers, frozen intervals and safe-policy copies.
        # Only explicit transfer/upgrade scheduling from new checkpoints is resumed.
        schedule=checkpoint.get('actor_resume_schedule',{})
        self._guard_scale=1.;self._guard_rollbacks=0
        self._guard_frozen_until=schedule.get('frozen_until',0)
        self._guard_ramp_start=schedule.get('ramp_start',0)
        if checkpoint.get('velocity_guard'):
            print('[velocity-wm]: legacy rollback state ignored; Actor LR protection scale reset to 1',flush=True)
        if reset_critic and load_optimizers:
            self._guard_frozen_until=self.iteration+self.cfg.upgrade_critic_warmup_iters
            self._guard_ramp_start=self._guard_frozen_until
            print(f'[velocity-wm]: retained Actor/WM and their optimizers; new {self._critic_input_dim()}D Critic; '
                  f'Actor frozen until {self._guard_frozen_until}',flush=True)
        self._guard_failures.zero_();self._guard_steps=0
        self._ou_noise.zero_()
        changed_collection=checkpoint.get('collection_version',0)<1 or (
            self.cfg.coherent_wheel_exploration and checkpoint.get('collection_version',0)<2)
        if load_optimizers and changed_collection and self.cfg.explore_fraction>0:
            self._guard_frozen_until=max(self._guard_frozen_until,self.iteration+self.cfg.exploration_rewarmup_iters)
            self._guard_ramp_start=self._guard_frozen_until
            print(f'[velocity-wm]: continuous exploration enabled; Actor frozen until {self._guard_frozen_until} '
                  'while WM/Critic adapt; existing model weights retained',flush=True)
        return result

    def _checkpoint(self, include_optimizers):
        checkpoint = super()._checkpoint(include_optimizers)
        # Shared learner scales clipping bounds in-place at construction. Save
        # normalized config values so constructing a resumed learner scales once.
        if self.cfg.clip_value_target:
            scale = self.mdp.max_step_reward / (1-self.cfg.gamma)
            checkpoint["args"]["value_clip_min"] /= scale
            checkpoint["args"]["value_clip_max"] /= scale
        if self._experiment_stats is not None:
            checkpoint["experiment_counts"] = dict(self._experiment_stats.counts)
            checkpoint["experiment_elapsed"] = getattr(self, "_experiment_elapsed", self.wall_time)
        checkpoint["transfer_source"] = getattr(self,"_transfer_source",None)
        checkpoint["task"] = self.cfg.task_id
        checkpoint["context_dim"] = self.mdp.context_dim
        checkpoint['collection_version']=2 if self.cfg.coherent_wheel_exploration else 1
        checkpoint['event_archive_windows']=self.archive.size  # Replay/archive contents refill on resume.
        # Numbered snapshots retain the Critic for policy recovery too; full
        # resume still requires optimizer states from last.pt.
        checkpoint['critic']=self.critic.state_dict()
        checkpoint["mdp_config"] = self.mdp.head_config()
        checkpoint['actor_resume_schedule']=dict(frozen_until=self._guard_frozen_until,
            ramp_start=self._guard_ramp_start)
        return checkpoint

    def _collection_action(self, obs):
        action = self.pi(obs)
        if self.cfg.actor_normalization:
            self.pi.obs_norm.update(obs[self._normalization_mask()])
        # Keep temporally persistent random targets long enough to excite wheel
        # turning and leg motion. The executed noisy raw action enters replay.
        dt=self.mdp.dt
        self._ou_noise.mul_(1-self.cfg.explore_theta*dt).add_(
            torch.randn_like(action)*self._ou_std*math.sqrt(2*self.cfg.explore_theta*dt))
        std=self.pi.action_std() if self.cfg.learn_action_std else self.cfg.collection_noise_std
        white=std*torch.randn_like(action)
        if self.cfg.learn_action_std:
            for name,value in (('mean',std.mean()),('min',std.min()),('max',std.max())):
                self._episode_metrics.setdefault('Actor/action_std_'+name,[]).append(value.detach().clone().reshape(1))
        explore=coherent_wheel_noise(self._ou_noise) if self.cfg.coherent_wheel_exploration else self._ou_noise
        noise=torch.where(self._explore_mask[:,None],explore,white)
        self.env.unwrapped.wm_exploration_mask=self._explore_mask.to(self.env_device)
        collected=action+noise
        if self._controlled_probes is not None:
            upright=-self.env.unwrapped._d5w_tensor(self.env.unwrapped.scene['robot'].data.projected_gravity_b)[:,2].to(self.device)
            collected=self._controlled_probes.apply(action,collected,upright)
        return collected.clamp(-10,10)

    def _critic_input_dim(self):
        return self.mdp.critic_dim+(77 if self.cfg.critic_context else 0)

    def _console_episode_metrics(self,metrics):
        if self.cfg.verbose_console:
            return super()._console_episode_metrics(metrics)
        keys=['Actor/learning_rate','Actor/update_enabled','Actor/grad_norm_after_clip',
              'WM/multi_step_wheel_velocity_mse']
        if self.mdp.rough_terrain:
            keys += ['WM/validation_loss','WM/audit_validation_loss','WM/actor_readiness_loss',
                     'Curriculum/terrain_levels']
        for axis in ('vx','vy','wz'):
            key='Eval/control_'+axis+'_mae'
            keys.append(key if key in metrics else 'Eval/'+axis+'_mae')
        keys.append('Eval/control_failure_rate' if 'Eval/control_failure_rate' in metrics else 'Eval/failure_rate')
        # Show the real manager's episode rewards by default. WM_Reward and
        # RewardParity are analytic diagnostics, available via --verbose_logs.
        keys.extend(sorted(key for key in metrics
                           if key.startswith(('Episode_Reward/','Episode_Termination/'))))
        return [(key,metrics[key]) for key in keys if key in metrics]

    def _training_phase(self,has_policy_update):
        if not has_policy_update:
            return 'world model warmup'
        if not getattr(self,'_last_actor_update_enabled',False):
            return 'world model + critic warmup (actor frozen)'
        return 'world model + policy'

    def _critic_features(self,state,frames,context,previous_action):
        features=self.mdp.critic_features(state,frames,context,previous_action)
        if self.cfg.network_style == 'ppo':
            features=features.clamp(-100.,100.)
        if self.cfg.critic_context:
            features=torch.cat((features,self.mdp.normalize_context(context)[...,3:80]),-1)
        return features

    def _critic_feat(self,state,frames,context,previous_actions):
        return self._critic_features(state,frames,context,previous_actions)

    def _reward_term(self,state,prev_state,frames,actions,previous_actions,contexts):
        """Compile the D5W reward and survival heads with their actuator context."""
        base_clearance = None
        if self.mdp.base_clearance_mode == "footprint_v1":
            base_clearance = self.mdp.base_footprint_clearance(state, contexts)
        done = (self.wm.termination_logits(state,self.mdp.normalize_context(contexts)).sigmoid()
                if self.mdp.ppo_alignment and self.cfg.learned_termination
                else self.mdp.soft_termination(state, frames, prev_state, context=contexts,
                                               base_clearance=base_clearance))
        # Local-patch analytic termination already includes its coverage mask.
        if self.mdp.ppo_alignment and self.mdp.rough_terrain and (
                self.cfg.learned_termination or self.mdp.terrain_field is not None):
            done = 1 - (1-done)*self.mdp.patch_survival(state,contexts)
        forces=self._imagined_contact_forces(state,actions,contexts)
        return self.mdp.reward(state,prev_state,actions,previous_actions,contexts,
                               contact_forces=forces, smooth_contact=True, base_clearance=base_clearance), done

    def _imagined_contact_forces(self,state,actions,contexts):
        if not self.cfg.contact_force_head:
            return None
        return self.wm.contact_forces(state,actions,self.mdp.normalize_context(contexts),
                                     force_fp32=self.cfg.imagination_precision=='fp32')

    def _contact_force_loss(self,window):
        if not self.cfg.contact_force_head:
            zero=window['s1'].new_zeros(())
            return zero,zero
        # Labels and inputs are the SAME successor boundary, before auto-reset.
        encoded=self.wm.contact_force_encoded(unflatten_state(window['s1']),window['a'],
                                               self.mdp.normalize_context(window['xi']))
        target=window['contact_forces']
        rotation=unflatten_state(window['s1'])[1]
        body_target=matvec(rotation.transpose(-1,-2).unsqueeze(-3),target.reshape(*target.shape[:-1],4,3)).flatten(-2)
        element=(encoded-torch.asinh(body_target/self.wm.contact_force_scale)).square().mean(-1)
        mask=window['mask']
        loss=(element*mask).sum()/mask.sum().clamp(min=1)
        decoded_body=(encoded.clamp(-8,8).sinh()*self.wm.contact_force_scale).reshape(*target.shape[:-1],4,3)
        decoded=matvec(rotation.unsqueeze(-3),decoded_body).flatten(-2)
        mae=((decoded-target).abs().mean(-1)*mask).sum()/mask.sum().clamp(min=1)
        return loss,mae

    def _state_info(self):
        return {}  # Collection snapshots belong to the env, not MotionLib.

    def _imagination_randomness(self, state):
        # Exogenous randomness: push2, command6, gait2, observation34.
        random=torch.rand((*state[0].shape[:-1],44),device=state[0].device,dtype=state[0].dtype)
        if self.cfg.learn_action_std:
            noise=torch.randn((*state[0].shape[:-1],self.mdp.num_joints),device=state[0].device,dtype=state[0].dtype)
            random=torch.cat((random,noise),-1)
        return random

    def _imag_step(self, state, obs_hist, frames, context, randomness):
        fp32 = self.cfg.imagination_precision == 'fp32'
        policy_input=self.mdp.pack_history(obs_hist,self.mdp.actor_dims)
        action = (self.pi.sample(policy_input,randomness[...,44:],force_fp32=fp32)
                  if self.cfg.learn_action_std else self.pi(policy_input,force_fp32=fp32)).clamp(-10,10)
        physical_state = self.wm.step(state,action,self.mdp.normalize_context(context),force_fp32=fp32)
        next_state = physical_state
        if self.mdp.ppo_alignment and self.cfg.wm_event_mode == "factorized" and self.cfg.wm_push_enabled:
            from ..diff.ppo_context import apply_push
            next_state = apply_push(physical_state,context,self.mdp.dt,self.mdp.ppo_alignment,randomness[...,:2])
        next_frames = frames+1
        next_context = self.mdp.next_context(context,action,next_state,randomness[...,2:10])
        obs = self.mdp.add_noise(self.mdp.obs(next_state,action,next_context,next_frames),randomness[...,10:44])
        return next_state,action,torch.cat((obs_hist[:,1:],obs.unsqueeze(1)),1),next_frames,next_context,physical_state

    @torch.no_grad()
    def collect(self,n_steps):
        # Shared collector retains episode logs, transition replay and norm updates.
        for _ in range(n_steps):
            counts = {key:len(values) for key,values in self._episode_metrics.items()}
            super().collect(1)
            metrics=self.env.unwrapped.extras.get('velocity_metrics',{})
            transition=self.env.unwrapped.extras.get('mimic_wm',{})
            if self.cfg.wm_experiment_metrics:
                for name, value in (
                    ("WM/push_fraction", transition["push_mask"].float().mean()),
                    ("WM/model_valid_fraction", transition["model_valid"].float().mean()),
                    ("Eval/action_rate", (transition["a"] - transition["a_prev"]).abs().mean()),
                ):
                    self._episode_metrics.setdefault(name, []).append(value.reshape(1).to(self.device))
            if 'done' in transition:
                self._ou_noise.masked_fill_(transition['done'].to(self.device)[:,None],0.)
                if self._controlled_probes is not None:
                    self._controlled_probes.reset(transition['done'].to(self.device))
            failure=metrics.get('Eval/control_failure_rate',metrics.get('Eval/failure_rate'))
            if failure is not None:
                self._observe_failure_rate(failure)
            for key,value in self.env.unwrapped.extras.get("velocity_metrics",{}).items():
                values = self._episode_metrics.setdefault(key,[])
                # The base collector already reads these log fields on reset steps.
                if len(values) == counts.get(key,0):
                    values.append(value.reshape(1).detach())

    def _window_scores(self,window):
        states=unflatten_state(torch.cat((window['s'][:,:1],window['s1']),1))
        valid=window['mask']>0
        clearance=self.mdp.kin.forward(states,self.mdp.base_com_offset)['wheel_clearance']
        contact=clearance<self.mdp.minimum_clearance+self.mdp.contact_softness
        changes=((contact[:,1:]!=contact[:,:-1]).float().sum(-1)*valid).sum(-1)
        flight=(~contact[:,1:].any(-1)) & valid
        fall=((self.mdp.kin.base_clearance(states)[:,1:]<self.mdp.minimum_clearance) |
              (states[1][:,1:,2,2]<math.cos(self.mdp.limit_angle))) & valid
        impact=(states[2][:,1:,2].abs()>.6) & valid
        # Preserve achieved lateral/turning motion too: commands alone do not
        # establish that a robot actually moved. These are sampling bins only.
        vb=matvec(states[1].transpose(-1,-2),states[2])[:,1:]
        wb=matvec(states[1].transpose(-1,-2),states[3])[:,1:]
        motion=((vb[...,1].abs()>.15)|(wb[...,2].abs()>.3)) & valid & ~fall & contact[:,1:].any(-1)
        score=changes+flight.float().sum(-1)+4*fall.any(-1).float()+2*motion.float().mean(-1)
        worthy=(flight.sum(-1)>=2)|impact.any(-1)|fall.any(-1)|motion.any(-1)
        return score,worthy

    @torch.no_grad()
    def _wm_batch(self):
        sample=lambda n:self.buffer.sample_windows(n,self.cfg.wm_window,
            weights=self._replay_weights(self.cfg.wm_uniform_mix))
        if not self.cfg.event_replay: return sample(self.cfg.wm_batch)
        n=self.cfg.wm_batch;priority=int(n*self.cfg.wm_prioritized_fraction)
        archived=int(n*self.cfg.wm_archive_fraction) if self.archive.size else 0
        parts=[sample(n-priority-archived)]
        candidate=sample(4*max(priority,1))
        score,worthy=self._event_score_fn(candidate)
        keep=worthy & (torch.rand_like(score)<self.cfg.archive_keep_probability)
        self.archive.add({k:v[keep] for k,v in candidate.items()})
        if priority:
            ids=(score+1e-3*torch.rand_like(score)).topk(priority).indices
            parts.append({k:v[ids] for k,v in candidate.items()})
        if archived: parts.append(self.archive.sample(archived))
        for name,value in (('archive_windows',float(self.archive.size)),('prioritized_fraction',priority/n),('archive_fraction',archived/n)):
            self._episode_metrics.setdefault('Replay/'+name,[]).append(score.new_tensor([value]))
        return {k:torch.cat([p[k] for p in parts]) for k in parts[0]}

    def _normalization_mask(self):
        if hasattr(self, '_train_env_mask'):
            return self._train_env_mask
        if self.cfg.inference_only:
            return torch.ones(self.env.num_envs,dtype=torch.bool,device=self.device)
        if self.env.num_envs<self.cfg.validation_stride:
            raise ValueError('Use at least validation_stride environments for independent WM validation')
        return torch.arange(self.env.num_envs,device=self.device)%self.cfg.validation_stride != self.cfg.validation_stride-1

    def _replay_weights(self,uniform_mix):
        weights=super()._replay_weights(uniform_mix)
        if weights is None:
            return None  # Replay's uniform env subset enforces validation isolation.
        return weights*self._normalization_mask()[None,:]

    def _diagnostics_due(self):
        return (self.iteration + 1) % self.cfg.diagnostics_interval == 0

    @torch.no_grad()
    def _validate_world_model(self):
        # Held-out K-step diagnostics do not gate Actor updates by default.
        # The legacy full-horizon rough audit is available only when explicitly enabled.
        k=self.cfg.wm_window
        rows=self.buffer._row(torch.arange(self.buffer.size-k,self.buffer.size,device=self.device))
        env=(~self._normalization_mask()).nonzero(as_tuple=True)[0]
        d={key:self.buffer.data[key][rows[:,None],env[None,:]].transpose(0,1)
           for key in ('s','s1','a','xi','done','model_valid') + (('contact_forces',) if self.cfg.contact_force_head else ())}
        mask=torch.cumprod(torch.cat((torch.ones(len(env),1,device=self.device),1-d['done'][:,:-1].float()),-1),-1)
        mask=mask*torch.cumprod(d['model_valid'].float(),-1)
        pred=self._wm_rollout_fn(d['s'],d['a'],d['xi'])
        loss,_=self._wm_err_fn(pred,d['s1'],mask)
        self._wm_validation_error=float(loss) if mask.sum() > 0 else float('inf')
        self._episode_metrics.setdefault('WM/validation_loss',[]).append(loss.reshape(1))
        if self.cfg.contact_force_head:
            force_loss,force_mae=self._contact_force_loss({**d,'mask':mask})
            self._episode_metrics.setdefault('WM/validation_contact_force_loss',[]).append(force_loss.reshape(1))
            self._episode_metrics.setdefault('WM/validation_contact_force_mae_N',[]).append(force_mae.reshape(1))
        if not self.mdp.rough_terrain or not self.cfg.horizon_validation:
            return
        # Fail closed until a complete horizon is available. This is a training
        # safety check, so diagnostics_interval must not disable or overwrite it.
        short_error = self._wm_validation_error
        self._wm_validation_error = float('inf')
        from ..diff.rollout_audit import audit_rollout
        k=max(self.cfg.wm_window,self.cfg.horizon)
        if self.buffer.size < k:
            return
        keys = ('s', 's1', 'a', 'a_prev', 'xi', 'done', 'r', 'model_valid')
        if self.cfg.contact_force_head:
            keys += ('contact_forces',)
        audit_loss, metrics = audit_rollout(self.wm, self.mdp, self._heldout_windows(k, keys))
        horizon_error = float(audit_loss)
        self._wm_validation_error = (max(short_error, horizon_error)
                                     if math.isfinite(horizon_error) else float('inf'))
        metrics['WM/audit_validation_loss']=audit_loss
        metrics['WM/actor_readiness_loss']=audit_loss.new_tensor(self._wm_validation_error)
        for key,value in metrics.items():
            self._episode_metrics.setdefault(key,[]).append(value.reshape(1))

    def _heldout_windows(self, k, keys):
        env = (~self._normalization_mask()).nonzero(as_tuple=True)[0]
        # Stagger held-out windows over recent replay. A synchronized push can
        # invalidate every environment at one timestamp. Keep all masks and
        # choose offsets independently of outcomes to avoid survivor bias.
        span = min(self.buffer.size - k, 2 * k)
        offsets = torch.arange(len(env), device=self.device) * (span + 1) // len(env)
        ages = self.buffer.size - k - offsets[:, None] + torch.arange(k, device=self.device)
        rows = self.buffer._row(ages)
        return {key:self.buffer.data[key][rows,env[:,None]] for key in keys}

    @torch.no_grad()
    def _record_heldout_rollout_errors(self):
        from ..diff.rollout_audit import audit_event_steps, audit_rollout

        length = min(self.buffer.size, 32)
        keys = ('s', 's1', 'a', 'xi', 'done', 'model_valid')
        if self.cfg.wm_experiment_metrics:
            keys += ('push_mask', 'a_prev', 'r')
        window = self._heldout_windows(length, keys)
        _, metrics = audit_rollout(self.wm, self.mdp, window, compare_rewards=False)
        for horizon in (1, 8, 16, 32):
            if horizon > length:
                continue
            prefix = f'WM/audit_h{horizon}'
            nominal, count = metrics[prefix+'_nominal_loss'], metrics[prefix+'_valid_samples']
            if horizon != 1:
                self._episode_metrics.setdefault(f'WM/rollout_{horizon}step_error', []).append(nominal.reshape(1))
                self._episode_metrics.setdefault(f'WM/rollout_{horizon}step_valid_samples', []).append(count.reshape(1))
            if self.cfg.wm_experiment_metrics:
                self._episode_metrics.setdefault(f'WM/heldout_error_{horizon}step', []).append(nominal.reshape(1))
        if self.cfg.wm_experiment_metrics:
            for key, value in audit_event_steps(self.wm, self.mdp, window).items():
                self._episode_metrics.setdefault(key, []).append(value.reshape(1))

    def _wm_err(self,predicted,next_states,mask):
        error=self.wm.weighted_sq_error(predicted,unflatten_state(next_states)).mean(-1)
        return (error*mask).sum()/mask.sum().clamp(min=1),error[:,-1]

    def world_model_updates(self):
        profile = self._experiment_stats
        start = profile.mark() if profile else None
        if self._cuda_updates is not None:
            result = self._cuda_updates.world_model_updates()
        else:
            result = super().world_model_updates()
        if profile:
            profile.end("wm_update", start)
            profile.counts["wm_optimizer_steps"] += self.cfg.wm_batches
        for name, value in self._wm_model_metrics.items():
            self._episode_metrics.setdefault(name, []).append(torch.tensor([value], device=self.device, dtype=torch.float32))
        if self._diagnostics_due():
            self._record_heldout_rollout_errors()
        return result

    def policy_update(self):
        """One Critic fit plus independently resampled Actor refinements."""
        results = []
        enabled = False
        self._actor_only_update = False
        try:
            for index in range(self.cfg.actor_updates_per_iteration):
                self._actor_only_update = index > 0
                result = (self._cuda_updates.policy_update() if self._cuda_updates is not None
                          else super().policy_update())
                # Captured outputs are overwritten on the next graph replay.
                results.append(tuple(value.detach().clone() for value in result))
                enabled = self._last_actor_update_enabled
                if not enabled:  # Preserve one Critic-only warmup call per iteration.
                    break
        finally:
            self._actor_only_update = False
        if self._experiment_stats:
            counts = self._experiment_stats.counts
            counts["imagination_steps"] += len(results) * self.cfg.horizon * self.cfg.pi_batch
            counts["actor_optimizer_steps"] += len(results) if enabled else 0
            if not self.cfg.no_critic:
                counts["critic_optimizer_steps"] += self.cfg.critic_epochs * self.cfg.critic_minibatches
        self._episode_metrics.setdefault('Actor/updates_per_iteration', []).append(
            result[0].new_tensor([len(results) if enabled else 0.]))
        interval = self.cfg.gradient_diagnostics_interval
        if enabled and interval and self.iteration % interval == 0:
            # Eager autograd probes allocate independent gradients. Captured
            # optimizer gradient buffers and random streams remain untouched.
            from .gradient_diagnostics import actor_gradient_diagnostics
            metrics = actor_gradient_diagnostics(self)
            for name, value in metrics.items():
                self._episode_metrics.setdefault('ActorGradient/' + name, []).append(value.reshape(1))
        averaged = [torch.stack([r[i] for r in results]).mean() for i in range(5)]
        averaged[1] = results[0][1]  # Extra steps do not fit the Critic.
        return tuple(averaged)

    def _record_wm_diagnostics(self, predicted, window):
        with torch.no_grad():
            if self._experiment_stats:
                mask = window["mask"]
                for key, value in (("valid_window_fraction", mask[:, -1].mean()),
                                   ("valid_steps_per_window", mask.sum(-1).mean())):
                    self._episode_metrics.setdefault("WM/"+key, []).append(value.reshape(1))
            channel_error = self.wm.state_error(predicted,unflatten_state(window["s1"])).square()
            raw_error = channel_error.mean(-1)
            weighted=self.wm.weighted_sq_error(predicted,unflatten_state(window['s1'])).mean(-1)
            for index,label in ((0,"one_step"),(-1,"multi_step")):
                valid = window["mask"][:,index]
                weighted_loss=(weighted[:,index]*valid).sum()/valid.sum().clamp(min=1)
                self._episode_metrics.setdefault('WM/'+label+'_nominal_loss',[]).append(weighted_loss.reshape(1))
                self._episode_metrics.setdefault('WM/'+label+'_state_error',[]).append(weighted_loss.reshape(1))
                value = (raw_error[:,index]*valid).sum()/valid.sum().clamp(min=1)
                self._episode_metrics.setdefault("WM/"+label+"_mse",[]).append(value.reshape(1))
                for name,sl in (('root_position',slice(0,3)),('root_orientation_rotvec',slice(3,6)),('linear_velocity',slice(6,9)),('angular_velocity',slice(9,12)),
                                ('leg_position',slice(12,24)),('leg_velocity',slice(28,40)),
                                ('wheel_velocity',slice(40,44))):
                    value = (channel_error[:,index,sl].mean(-1)*valid).sum()/valid.sum().clamp(min=1)
                    self._episode_metrics.setdefault(f'WM/{label}_{name}_mse',[]).append(value.reshape(1))

    def _wm_update(self):
        window = self._wm_batch()
        predicted = self._wm_rollout_fn(window["s"],window["a"],window["xi"])
        loss,last_error = self._wm_err_fn(predicted,window["s1"],window["mask"])
        if self.mdp.ppo_alignment and self.cfg.learned_termination:
            logits=self.wm.termination_logits(predicted,self.mdp.normalize_context(window['xi']))
            bce=torch.nn.functional.binary_cross_entropy_with_logits(logits,window['failure'].float(),reduction='none')
            term_loss=(bce*window['mask']).sum()/window['mask'].sum().clamp(min=1)
            loss=loss+term_loss
            self._episode_metrics.setdefault('WM/termination_bce',[]).append(term_loss.detach().reshape(1))
        contact_loss,contact_mae=self._contact_force_loss(window)
        loss=loss+self.cfg.contact_force_loss_weight*contact_loss
        if self.cfg.contact_force_head:
            self._episode_metrics.setdefault('WM/contact_force_loss',[]).append(contact_loss.detach().reshape(1))
            self._episode_metrics.setdefault('WM/contact_force_mae_N',[]).append(contact_mae.detach().reshape(1))
        grad_norm = checked_optimizer_step(loss,self.opt_wm,self.wm.parameters(),"world model")
        self._episode_metrics.setdefault('WM/grad_norm_before_clip',[]).append(grad_norm.detach().reshape(1))
        self._episode_metrics.setdefault('WM/gradient_clipped',[]).append((grad_norm.detach()>1).float().reshape(1))
        # Pure diagnostics: one existing batch at the logging interval. Full
        # WM optimization/validation still runs on every scheduled update.
        update_index = getattr(self, '_wm_updates_seen', 0) + 1
        if self._diagnostics_due() and (self.cfg.diagnostics_interval == 1 or update_index % self.cfg.wm_batches == 0):
            self._record_wm_diagnostics(predicted,window)
        mask = window["mask"][:,-1]
        error = (last_error.detach()*mask).sum()/mask.sum().clamp(min=1)
        self._wm_prediction_error=error.detach()
        self._wm_updates_seen=getattr(self,'_wm_updates_seen',0)+1
        if self._wm_updates_seen % self.cfg.validation_every_updates==0 or not hasattr(self,'_wm_validation_error'):
            self._validate_world_model()
        log_divisor = 1
        return loss.detach()/log_divisor,error

    def dynamics_gradient_probe(self, horizon=None):
        """Future-only velocity loss through the ACTUAL fitted WM; no action costs."""
        start,history = self._sample_valid_starts(min(self.cfg.pi_batch,32))
        state = unflatten_state(start["s"])
        context,frames = start["xi"],start["f"]
        with torch.no_grad():
            obs_hist = self._actor_replay_history(history)
        flags = [p.requires_grad for p in self.wm.parameters()]
        _set_requires_grad(self.wm,False)
        try:
            with torch.enable_grad():
                for index in range(min(4,self.cfg.horizon) if horizon is None else min(horizon,self.cfg.horizon)):
                    state,action,obs_hist,frames,context,_ = self._imag_step(state,obs_hist,frames,context,self._imagination_randomness(state))
                    if index == 0:
                        first_action = action
                vb = matvec(state[1].transpose(-1,-2),state[2])
                wb = matvec(state[1].transpose(-1,-2),state[3])
                loss = (vb[:,:2]-context[:,:2]).square().mean()+(wb[:,2]-context[:,2]).square().mean()
                grads = torch.autograd.grad(loss,(first_action,*self.pi.parameters()),allow_unused=True)
                first_norm = grads[0].norm()
                norm = torch.stack([g.square().sum() for g in grads[1:] if g is not None]).sum().sqrt()
            if not torch.isfinite(norm+first_norm) or norm <= 0 or first_norm <= 0:
                raise AssertionError("Future-only fitted-WM gradient probe failed")
            return dict(actor_grad_norm=float(norm),first_action_grad_norm=float(first_norm))
        finally:
            for parameter,flag in zip(self.wm.parameters(),flags):
                parameter.requires_grad_(flag)

    def _actor_replay_history(self, history):
        clean = self.mdp.obs(unflatten_state(history['s']),history['a_prev'],history['xi'],history['f'])
        observed = self.mdp.add_noise(clean)
        if self.mdp.zero_history:
            return observed * history['valid'][...,None]
        first = history['valid'].long().argmax(-1)
        rows = torch.arange(len(first),device=self.device)
        if self.cfg.history_reset_mode == 'gym_clean':
            initial = clean[rows,first].clone()
            initial[:,9:21] -= history['xi'][rows,first,36:48]
            initial[:,-4:] = history['reset_gait'][rows,first]
        else:
            initial = observed[rows,first]
        return torch.where(history['valid'][...,None],observed,initial[:,None])

    def _critic_replay_history(self, history):
        # The D5W critic is Markov (one frame), independently of Actor hist=6.
        # Keep a time dimension for the common rollout assembly below.
        current_only = self.mdp.critic_history_length == 1
        selected = {key: value[:, -1:] if current_only else value
                    for key, value in history.items() if key in ('s','f','xi','a_prev','valid')}
        features = self._critic_features(unflatten_state(selected['s']), selected['f'],
                                         selected['xi'], selected['a_prev'])
        if self.mdp.zero_history:
            features = features * selected['valid'][..., None]
        return features

    def _pack_critic_rollout(self, critic_hist, feats):
        if self.mdp.critic_history_length == 1:
            return torch.cat((critic_hist[:, -1:].transpose(0, 1), feats), 0)
        # Fallback for a future history-dependent critic.
        rows = (torch.arange(feats.shape[0] + 1, device=self.device).unsqueeze(1)
                + torch.arange(self.cfg.hist, device=self.device).unsqueeze(0))
        windows = torch.cat((critic_hist.transpose(0, 1), feats), 0)[rows]
        return self.mdp.pack_history(windows.permute(0, 2, 1, 3), self.mdp.critic_dims)

    def _policy_update(self):
        wm_versions=[p._version for p in self.wm.parameters()]
        start, history = self._sample_valid_starts(self.cfg.pi_batch)
        state = unflatten_state(start["s"])
        context, frames, previous_action = start["xi"], start["f"], start["a_prev"]
        with torch.no_grad():
            obs_hist = self._actor_replay_history(history)
            critic_hist = self._critic_replay_history(history)

        start = max(self.cfg.wm_only_iters+self.cfg.critic_warmup_iters,
                    self._guard_frozen_until,self._guard_ramp_start)
        active = self._actor_is_ready(start)
        _set_requires_grad(self.wm, False)
        _set_requires_grad(self.critic, False)
        horizon, batch_size = self.cfg.horizon, self.cfg.pi_batch
        states, actions, previous_actions, all_frames, contexts, next_contexts = [], [], [], [], [], []
        carry_states, previous_states = [], []
        profile = self._experiment_stats
        forward_start = profile.mark() if profile else None
        try:
            # A frozen Actor still supplies Critic data, but needs no BPTT graph.
            with torch.set_grad_enabled(active):
                # Roll out first; rewards, terminations and critic features are
                # evaluated afterwards on horizon-flattened batches (the per-step
                # eager loop they used to live in was the dominant cost).
                for _ in range(horizon):
                    previous_actions.append(previous_action)
                    contexts.append(context)
                    previous_states.append(state)
                    state, action, obs_hist, frames, context, physical_state = self._imag_step_fn(state, obs_hist, frames, context,self._imagination_randomness(state))
                    next_contexts.append(context)
                    states.append(physical_state)
                    carry_states.append(state)
                    actions.append(action)
                    all_frames.append(frames)
                    previous_action = action

                def flatten(parts: list[torch.Tensor]) -> torch.Tensor:
                    return torch.stack(parts).flatten(0, 1)

                all_states: State = tuple(
                    flatten([item[index] for item in states]) for index in range(6)
                )
                prev_states: State = tuple(
                    flatten([item[index] for item in previous_states])
                    for index in range(6)
                )
                flat_frames = flatten(all_frames)
                flat_actions, flat_prev_actions = flatten(actions), flatten(previous_actions)

                flat_contexts = flatten(contexts)
                rewards, dones = self._reward_term_fn(
                    all_states, prev_states, flat_frames, flat_actions, flat_prev_actions, flat_contexts)
                self._episode_metrics.setdefault("Imagined/zero_reward_fraction",[]).append(
                    (rewards.detach() == 0).float().mean().reshape(1))
                self._episode_metrics.setdefault('Imagined/negative_reward_fraction',[]).append(
                    (rewards.detach() < 0).float().mean().reshape(1))
                rewards = rewards.view(horizon, batch_size)
                dones = dones.view(horizon, batch_size)
                alive = torch.cumprod(1 - dones, 0)
                continuation = torch.cat((torch.ones(1, batch_size, device=self.device), alive[:-1]), 0)
                discount = self.cfg.gamma ** torch.arange(
                    horizon, device=self.device, dtype=torch.float32
                ).unsqueeze(-1)
                objective = (discount * continuation * rewards).sum(0)
                survival = alive[-1]
                reward_sum = (continuation * rewards).detach().sum(0)
                detached_rewards, detached_dones = rewards.detach(), dones.detach()

                # Markov critic: one feature vector per state, without the
                # Actor's six-frame window materialization.
                flat_context = flatten(next_contexts)
                # Features of s[t+1] carry a[t], the action that produced that state.
                feats = self._critic_feat_fn(
                    tuple(flatten([item[index] for item in carry_states]) for index in range(6)), flat_frames, flat_context, flat_actions
                ).view(horizon, batch_size, -1)
                critic_input = self._pack_critic_rollout(critic_hist, feats)
                final_input = critic_input[-1]
                if not self.cfg.no_critic:
                    bootstrap = self.critic(final_input)
                    objective = objective + (self.cfg.gamma**horizon) * survival * bootstrap.clamp(max=self.mdp.max_step_reward/(1-self.cfg.gamma))
                loss = -objective.mean()
                if profile:
                    profile.end("imagination_forward", forward_start)
                self._last_actor_update_enabled=active
                ramp = min(1.,max(0.,self.iteration-start+1)/max(1,self.cfg.actor_ramp_iters))
                actor_lr = self.lr_at(self.iteration)*self.cfg.actor_lr_scale*self._guard_scale*ramp if active else 0.
                for group in self.opt_pi.param_groups:
                    if torch.is_tensor(group['lr']):group['lr'].fill_(actor_lr)
                    else:group['lr'] = actor_lr
                self._episode_metrics.setdefault('Actor/learning_rate',[]).append(torch.tensor([actor_lr],device=self.device))
                self._episode_metrics.setdefault('Actor/update_enabled',[]).append(torch.tensor([float(active)],device=self.device))
                self._episode_metrics.setdefault('Actor/lr_ramp_fraction',[]).append(torch.tensor([ramp if active else 0.],device=self.device))
                if active:
                    diagnostics = {} if self._diagnostics_due() else None
                    # Identical saved inputs before/after the single Adam update:
                    # this separates a policy jump from a changing velocity goal.
                    if diagnostics is not None:
                        probe_input = self.mdp.pack_history(obs_hist.detach(),self.mdp.actor_dims)
                        with torch.no_grad():
                            action_before = self.pi(probe_input).clamp(-10,10)
                            real_input = self.env.get_observations()['policy'].to(self.device).detach()
                            real_action_before = self.pi(real_input).clamp(-10,10)
                    backward_start = profile.mark() if profile else None
                    grad_norm = checked_optimizer_step(loss,self.opt_pi,self.pi.parameters(),"actor",clip_value=.1,
                                                      diagnostics=diagnostics)
                    if profile:
                        profile.end("actor_backward", backward_start)
                    if diagnostics is not None:
                        with torch.no_grad():
                            diagnostics['action_delta_rms'] = (self.pi(probe_input).clamp(-10,10)-action_before).square().mean().sqrt()
                            diagnostics['action_delta_real_obs_rms'] = (self.pi(real_input).clamp(-10,10)-real_action_before).square().mean().sqrt()
                        for key,value in diagnostics.items():
                            self._episode_metrics.setdefault('Actor/'+key,[]).append(value.reshape(1))
                else:
                    grad_norm = loss.new_zeros(())
        finally:
            _set_requires_grad(self.wm, True)
            _set_requires_grad(self.critic, True)

        value_loss = torch.zeros((), device=self.device)
        if not self.cfg.no_critic and not getattr(self, '_actor_only_update', False):
            critic_start = profile.mark() if profile else None
            # One batched critic forward over all horizon+1 windows; the
            # recursion below then only chains small per-step scalars.
            with torch.no_grad():
                values = (
                    self.critic(critic_input.detach().flatten(0, 1)).view(horizon + 1, batch_size)
                )
                values=values.clamp(max=self.mdp.max_step_reward/(1-self.cfg.gamma))
                target = values[-1]
                targets = []
                for index in range(horizon - 1, -1, -1):
                    target = detached_rewards[index] + self.cfg.gamma * (1 - detached_dones[index]) * (
                        (1 - self.cfg.lam) * values[index + 1] + self.cfg.lam * target
                    )
                    targets.append(target)
                targets = torch.stack(targets[::-1]).clamp(max=self.mdp.max_step_reward/(1-self.cfg.gamma)).flatten()

            flat_input = critic_input[:-1].detach().reshape(-1, critic_input.shape[-1])
            if self.cfg.critic_normalization:
                self.critic.norm.update(flat_input)
            if self.cfg.critic_minibatches > len(flat_input):
                raise ValueError("critic_minibatches exceeds imagined transitions")
            for _ in range(self.cfg.critic_epochs):
                permutation = torch.randperm(len(flat_input), device=self.device)
                for indices in permutation.tensor_split(self.cfg.critic_minibatches):
                    value_loss = ((self.critic(flat_input[indices]) - targets[indices]) ** 2).mean()
                    checked_optimizer_step(value_loss,self.opt_v,self.critic.parameters(),"critic")
            if profile:
                profile.end("critic_update", critic_start)

        imagined_reward = (reward_sum / self.cfg.horizon / self.mdp.max_step_reward).mean()
        assert wm_versions==[p._version for p in self.wm.parameters()], 'WM parameters changed during Actor/Critic update'
        self._episode_metrics.setdefault('Actor/wm_parameters_unchanged',[]).append(torch.ones(1,device=self.device))
        return loss.detach(), value_loss.detach(), imagined_reward, grad_norm.detach(), survival.mean().detach()

