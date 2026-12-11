"""D5W-specific behavior used by the shared velocity WM launcher."""

import json
from pathlib import Path

import torch

from basic_loco_lib.algo.surpermimic.task_lifecycle import WmTaskLifecycle


class D5wWmTaskLifecycle(WmTaskLifecycle):
    def validate_args(self, args, parser):
        if args.init_from_flat and (args.task not in (
            f"{robot}-Velocity-Rough-WM{suffix}"
            for robot in ("D5W-EVT3", "Titatit", "Titatit-OfficialPD", "Titatit-OfficialPD-Filter", "Titatit-WheelDC")
            for suffix in ("", "-PhysX", "-Newton", "-Warp")
        )):
            parser.error("--init_from_flat requires an explicit built-in Rough WM --task")

    def checkpoint_options(self, args, checkpoint, options):
        saved = dict(options)
        options.setdefault("iterations", 10000)
        if checkpoint:
            from .diff.dynamics import validate_transition_checkpoint

            mode = saved.get('wm_transition_mode', 'velocity_increment')
            validate_transition_checkpoint(saved, getattr(args, 'wm_transition_mode', None) or mode)
            options['wm_transition_mode'] = mode
            for name, default in (('wm_event_mode', 'factorized'), ('wm_norm_samples', 'historical'),
                                  ('wm_push_enabled', True)):
                value = saved.get(name, default)
                override = getattr(args, name, None)
                if override is not None and override != value:
                    raise ValueError(f'Checkpoint {name} differs ({value} saved, {override} requested)')
                options[name] = value
            saved_input = saved.get('wm_input_mode', 'legacy')
            override = getattr(args, 'wm_input_mode', None)
            if override is not None and override != saved_input:
                raise ValueError(f'Checkpoint wm_input_mode differs ({saved_input} saved, {override} requested)')
            # Old checkpoints retain their original update budget unless overridden.
            options.setdefault('actor_updates_per_iteration', 1)
            options.setdefault('gradient_diagnostics_interval', 0)
            options['network_style']=saved.get('network_style','legacy')
            options['history_reset_mode']=saved.get('history_reset_mode','noisy')
            options['comparison_version']=saved.get('comparison_version','legacy')
            options['compile_imagination']=saved.get('compile_imagination',False)
            options['imagination_precision']=saved.get('imagination_precision','inherit')
            options['imagination_tf32']=saved.get('imagination_tf32',False)
            options['cuda_graph_updates']=saved.get('cuda_graph_updates',False)
            options['learn_action_std']=saved.get('learn_action_std',False)
            options['contact_force_head']=saved.get('contact_force_head',False)
            options['wm_input_mode']=saved.get('wm_input_mode','legacy')
            for name in ('actor_normalization','critic_normalization','critic_context','event_replay','coherent_wheel_exploration'):
                options[name]=saved.get(name,False)
            if getattr(args,'upgrade_from_checkpoint',False):
                if options['wm_input_mode']!='physical':
                    raise ValueError('Upgrade requires an existing physical-input checkpoint; legacy dynamics need refitting first')
                options.update(critic_context=True,critic_normalization=True,event_replay=True,
                               coherent_wheel_exploration=True,upgrade_from_checkpoint=True)

    def smoke_options(self, args, checkpoint, options):
        if args.smoke:
            options.update(iterations=(int(checkpoint["iteration"])+3 if checkpoint else 3),
                buffer_steps=64,warmup_steps=12,wm_only_iters=0,wm_batches=1,
                wm_batch=32,pi_batch=32,horizon=4,wm_window=8,wm_ready_threshold=float("inf"),amp="none",
                compile=False,ckpt_every=1,critic_warmup_iters=0,actor_ramp_iters=0,
                exploration_rewarmup_iters=2)
            options['upgrade_critic_warmup_iters']=2
            # Restoring a trained model requires its original architecture.
            if not checkpoint:
                options.update(wm_hidden=(64,64),policy_hidden=(64,64),critic_hidden=(64,64))

    def configure_env(self, args, cfg, saved_checkpoint):
        if saved_checkpoint:
            cfg.only_positive_rewards = saved_checkpoint.get('mdp_config', {}).get('only_positive_rewards', True)
            # Play/resume uses its saved objective; a new force head + rewards
            # must start fresh, rather than silently changing an old run.
            saved_weights=saved_checkpoint.get('mdp_config',{}).get('reward_weights',{})
            for name,term in vars(cfg.rewards).items():
                if hasattr(term,'weight'):
                    term.weight=saved_weights.get(name,0.)
        if args.only_positive_rewards is not None:
            cfg.only_positive_rewards = args.only_positive_rewards
        if saved_checkpoint and '-Rough-WM' in args.task:
            # Old checkpoints retain local-patch semantics for play/resume.
            saved_head = saved_checkpoint.get('mdp_config', {})
            cfg.wm_terrain_query = saved_head.get('terrain_query', 'local_patch')
            cfg.wm_base_clearance = saved_head.get('base_clearance_mode', 'center')
            params = cfg.rewards.leg_action_rate.params
            if saved_head.get('leg_action_rate_linear_tail', False):
                params['linear_tail'] = True
            else:
                params.pop('linear_tail', None)
        # The legacy task keeps its original selectable preset container.
        if hasattr(cfg.sim.physics,"newton"):
            cfg.select_physics_backend("newton")
        if args.smoke and getattr(args, "wm_experiment_metrics", False):
            push = getattr(cfg.events, "push_robot", None)
            if push is not None:
                push.interval_range_s = (.08, .08)
        if args.smoke:
            cfg.episode_length_s = .24  # Force real auto-reset during the warmup.

    def configure_model_env(self, cfg, agent):
        cfg.wm_event_mode = agent.wm_event_mode
        cfg.wm_push_enabled = agent.wm_push_enabled
        cfg.wm_experiment_metrics = agent.wm_experiment_metrics

    def prepare_wrapper_options(self, args, options):
        if args.init_from_flat:
            source = torch.load(args.init_from_flat,map_location='cpu',weights_only=True)['args']
            options['network_style'] = source.get('network_style','legacy')
            options['history_reset_mode'] = source.get('history_reset_mode','noisy')
            options['comparison_version'] = source.get('comparison_version','legacy')

    def use_wrapper(self, options):
        return options.get("history_reset_mode", "gym_clean") == "gym_clean"

    def validate_env(self, args, env):
        if args.smoke:
            from basic_loco_lib.algo.surpermimic.geometry import unflatten_state
            raw=env.unwrapped
            features=raw.mimic_wm_mdp.critic_features(unflatten_state(raw.snapshot()),
                raw.episode_length_buf,raw.context(),raw.d5w_raw_actions)
            torch.testing.assert_close(features,env.get_observations()["critic"],atol=2e-5,rtol=2e-5)

    def prepare_learner_options(self, args, options):
        if args.init_from_flat:
            source = torch.load(args.init_from_flat,map_location="cpu",weights_only=True)["args"]
            # Keep new-run schedules; copy only architecture and input semantics.
            for name in ('wm_hidden','policy_hidden','test_hidden_dims','hist',
                         'actor_normalization','wm_input_mode','wm_geometry_mode','learn_action_std','collection_noise_std'):
                if name in source:
                    options[name] = source[name]
            options['learn_action_std'] = source.get('learn_action_std',False)
            options['wm_transition_mode'] = source.get('wm_transition_mode', 'velocity_increment')
            for name, default in (('wm_event_mode', 'factorized'), ('wm_norm_samples', 'historical'),
                                  ('wm_push_enabled', True)):
                value = source.get(name, default)
                override = getattr(args, name, None)
                if override is not None and override != value:
                    raise ValueError(f'Flat transfer must preserve source {name}')
                options[name] = value
            for name in ('actor_normalization','wm_input_mode','wm_geometry_mode','learn_action_std','wm_transition_mode'):
                override = getattr(args,name,None)
                if override is not None and override != options.get(name):
                    raise ValueError(f'Flat transfer must preserve source {name}')

    def initialize_learner(self, args, learner):
        if args.init_from_flat:
            learner.initialize_from_flat(args.init_from_flat)

    def after_train(self, args, cfg, env, learner):
        if args.validate_steps:
            from .diff.validation import validate_predictions
            if args.smoke:
                cfg.episode_length_s=20.
                env.env.reset(seed=args.seed)
            print(f'Post-training validation: prediction rollout ({args.validate_steps} steps)', flush=True)
            report=validate_predictions(env,learner,args.validate_steps)
            from .diff.validation import validate_action_response
            print('Post-training validation: action-response checks (not training)', flush=True)
            report["action_response"]=validate_action_response(env,learner)
            (Path(args.log_dir)/'wm_validation.json').write_text(json.dumps(report,indent=2))
            summary={k:v for k,v in report.items() if k!="action_response"}
            summary["action_response"]={k:v for k,v in report["action_response"].items() if k!="rows"}
            print('Held-out WM validation:',summary,flush=True)
        if args.smoke:
            learner.load(learner.save())
            assert torch.isfinite(learner.buffer.data["s1"][:learner.buffer.size]).all()
            assert (learner.buffer.data["s1"][:learner.buffer.size,...,3:7].norm(dim=-1)>.99).all()
            done = learner.buffer.data["done"][:learner.buffer.size-1]
            terminal_delta = learner.buffer.data["s1"][:learner.buffer.size-1] - learner.buffer.data["s"][1:learner.buffer.size]
            assert done.any() and (terminal_delta.norm(dim=-1)[done]>1e-4).all(), "terminal state was replaced by reset state"
            assert learner._episode_returns, "smoke did not exercise real episode reset"
            assert all(torch.isfinite(p).all() for model in (learner.wm,learner.pi,learner.critic) for p in model.parameters())
            probe = learner.dynamics_gradient_probe()
            (Path(args.log_dir)/"gradient_probe.json").write_text(json.dumps(probe,indent=2))
            print("Fitted-WM future-only gradient:",probe,flush=True)
            print("SMOKE: real collection, WM, BPTT, critic, save/load completed")

    def play_command(self, args, env, step):
        schedule=[(.8,0.,0.),(-.8,0.,0.),(0.,.4,0.),(0.,-.4,0.),(0.,0.,.8),(0.,0.,-.8),(.6,.2,.5)]
        label="sampled"
        if args.eval_commands or args.velocity is not None:
            command=env.unwrapped.command_manager.get_term("base_velocity")
            target=args.velocity if args.velocity is not None else schedule[(step//100)%len(schedule)]
            label=str(target)
            command.vel_command_b[:]=torch.tensor(target,device=env.device)
            command.no_yaw[:]=False
            command.no_lateral[:]=False
            command.is_standing_env[:]=False
            # Fixed velocity tests bypass heading feedback explicitly.
            command.is_heading_env[:]=False
            command.time_left[:]=1e6
        return label
