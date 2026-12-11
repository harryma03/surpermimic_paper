"""Velocity WM train/play/export. Launch with the project's Isaac Lab Python."""
import argparse
import contextlib
from dataclasses import replace
from importlib import import_module
import json
from datetime import datetime
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "source/basic_loco_lib"))


def learner_options(args, checkpoint, lifecycle):
    """Merge checkpoint, task defaults and explicit CLI overrides."""
    saved = checkpoint["args"] if checkpoint else {}
    options = dict(saved)
    lifecycle.checkpoint_options(args, checkpoint, options)
    if args.iterations is not None:
        options["iterations"] = args.iterations
    options.update(seed=args.seed if args.seed is not None else saved.get("seed", 1), task_id=args.task)
    options['inference_only'] = args.mode == 'play'
    options['console_interval']=getattr(args,'console_interval',10)
    options['verbose_console']=getattr(args,'verbose_logs',False)
    lifecycle.smoke_options(args, checkpoint, options)
    for name in ("amp","compile","compile_imagination","cuda_graph_updates","imagination_precision","imagination_tf32","ckpt_every","diagnostics_interval","wm_transition_mode","wm_event_mode","wm_norm_samples","wm_push_enabled","wm_experiment_metrics","wm_input_mode","wm_geometry_mode","horizon","wm_window","wm_batches","wm_batch","pi_batch","wm_only_iters","critic_warmup_iters","actor_ramp_iters","wm_ready_threshold","warmup_steps","buffer_steps",
                 'wm_height_spacing','utd','actor_lr_scale','actor_updates_per_iteration','gradient_diagnostics_interval','gradient_diagnostics_batch','explore_fraction','collection_noise_std','learn_action_std','actor_normalization','critic_normalization','critic_context','event_replay','coherent_wheel_exploration'):
        value = getattr(args,name,None)
        if value is not None:
            options[name] = value
    if getattr(args,'compile_imagination',None) is True and getattr(args,'imagination_precision',None) is None:
        options['imagination_precision']='fp32'
    return options


def resolve_wm_entry_point(entry):
    """Load a callable registered directly or as a module:attribute reference."""
    if isinstance(entry, str):
        module, attr = entry.split(":", 1)
        entry = getattr(import_module(module), attr)
    if not callable(entry):
        raise TypeError(f"Invalid WM entry point: {entry!r}")
    return entry


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("train", "play", "export"))
    parser.add_argument("--task", help="Registered WM task ID; defaults to the checkpoint task or D5W Flat WM Warp")
    parser.add_argument("--task-module", action="append", default=[], metavar="MODULE",
                        help="Import a Python module that registers tasks (repeatable for train/play).")
    parser.add_argument("--num_envs", type=int, default=None,
                        help="Default: 4096 for training, 32 for play/smoke")
    parser.add_argument("--iterations", type=int, default=None)
    parser.add_argument('--console_interval',type=int,default=10,help='Print progress every N updates; TensorBoard still records every update')
    parser.add_argument('--verbose_logs',action='store_true',help='Include all per-term metrics in console output')
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--checkpoint")
    parser.add_argument("--wm_eval_checkpoint", action="append", default=[],
                        help="Compare this checkpoint on fresh matched trajectories; repeat in play mode")
    parser.add_argument("--physical_diagnostics", action="store_true",
                        help="Frozen four-arm Titatit mechanism diagnostics in play mode")
    parser.add_argument("--diagnostic_batch", type=int, default=256)
    parser.add_argument("--diagnostic_samples", type=int, default=4,
                        help="Gradient and equivalence samples per delay and trajectory source")
    parser.add_argument("--wm_eval_ppo_policy", action="append", default=[],
                        help="Include an RSL-RL exported policy.pt as a frozen trajectory source")
    parser.add_argument("--init_from_flat", help="Start a new Rough run from a Flat Actor/WM checkpoint; fresh Critic/replay/optimizers")
    parser.add_argument("--log_dir", help="Optional output directory; defaults to a timestamped training/play directory, or checkpoint-adjacent export")
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--onnx", action="store_true")
    parser.add_argument("--amp", choices=("none","bf16"), default=None)
    parser.add_argument("--compile", action=argparse.BooleanOptionalAction, default=None,
                        help="Compile WM rollout/loss, reward/termination and critic features; "
                             "new runs enable this, resume preserves the checkpoint setting unless overridden")
    parser.add_argument("--compile_imagination",action=argparse.BooleanOptionalAction,default=None,
                        help="Compile deterministic imagined steps with explicit external noise; resume preserves saved settings")
    parser.add_argument('--imagination_precision',choices=('fp32','inherit'),default=None,
                        help='MLP precision in H32 imagination: new runs use fp32; inherit uses --amp as in old checkpoints')
    parser.add_argument('--imagination_tf32',action=argparse.BooleanOptionalAction,default=None,
                        help='Permit TF32 FP32-imagination matmuls alongside BF16 WM fitting; '
                             'new runs enable it, old checkpoints preserve their saved setting')
    parser.add_argument('--cuda_graph_updates',action=argparse.BooleanOptionalAction,default=None,
                        help='Capture full WM and actor/critic optimizer updates on CUDA; '
                             'new runs enable it, old checkpoints preserve saved settings')
    parser.add_argument('--ckpt_every', type=int, default=None, help='Checkpoint interval in updates (default 500; use 1 for a short audit)')
    parser.add_argument('--diagnostics_interval', type=int, default=None,
                        help='Sample parameter/action and WM per-channel diagnostics every N iterations (default 10; 1 restores full diagnostics)')
    parser.add_argument('--wm_batches',type=int,default=None,
                        help='WM updates per iteration (new Flat/Rough default 5; resume preserves saved value unless overridden)')
    parser.add_argument('--wm_transition_mode', choices=('velocity_increment', 'full_state_increment'),
                        help='State transition representation; new runs default to velocity_increment')
    parser.add_argument('--wm_event_mode', choices=('factorized', 'monolithic'))
    parser.add_argument('--wm_norm_samples', choices=('historical', 'valid'))
    parser.add_argument('--wm_push_enabled', action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument('--wm_experiment_metrics', action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument('--wm_input_mode', choices=('physical','legacy'),default=None,
                        help='New runs default to physical applied-action inputs; old checkpoints retain legacy semantics')
    parser.add_argument('--wm_height_spacing',type=float,choices=(0.1,0.05,0.04),default=None,
                        help='WM dynamics-only height grid spacing in metres; default 0.1, checkpoint value preserved')
    parser.add_argument('--wm_geometry_mode',choices=('none','wheel_geometry','sphere_mesh'),default=None,
                        help='Optional deterministic wheel geometry inputs; preserve checkpoint mode by default')
    parser.add_argument('--upgrade_from_checkpoint',action='store_true',
                        help='Keep a physical checkpoint Actor/WM, enable Go2 replay/exploration, rebuild full-state Critic and warm it up')
    for name in ('actor_normalization','critic_normalization','critic_context','event_replay','coherent_wheel_exploration'):
        parser.add_argument('--'+name,action=argparse.BooleanOptionalAction,default=None,
                            help='Optional ablation; new comparison runs disable normalization/context, '
                                 'and retain WM replay/exploration defaults; checkpoints preserve saved settings')
    parser.add_argument('--learn_action_std',action=argparse.BooleanOptionalAction,default=None,
                        help='Learn per-action Gaussian std through stochastic BPTT (new runs: disabled; resume preserves saved mode)')
    for name in ('horizon','wm_window','wm_batch','pi_batch','wm_only_iters','critic_warmup_iters','actor_ramp_iters','warmup_steps','buffer_steps'):
        parser.add_argument('--'+name,type=int,default=None)
    parser.add_argument('--wm_ready_threshold',type=float,default=None)
    parser.add_argument('--explore_fraction', type=float, default=None, help='Fraction of environments using OU action noise (new runs: 0; resume preserves saved value)')
    parser.add_argument('--collection_noise_std', type=float, default=None, help='Gaussian initial std for learned policies, fixed std otherwise (new runs: 0.2; resume preserves saved value)')
    parser.add_argument('--actor_lr_scale', type=float, default=None,
                        help='Scale the scheduled Actor learning rate independently of WM and Critic')
    parser.add_argument('--actor_updates_per_iteration', type=int, default=None,
                        help='Actor updates per collection/WM iteration; extra updates keep Critic fixed')
    parser.add_argument('--gradient_diagnostics_interval', type=int, default=None,
                        help='Independent objective-gradient probe interval; 0 disables')
    parser.add_argument('--gradient_diagnostics_batch', type=int, default=None)
    parser.add_argument('--utd', type=float, default=None,
                        help='Updates per real control step: 0.4 collects 2.5 steps/update; 1 collects one')
    parser.add_argument('--only_positive_rewards', action=argparse.BooleanOptionalAction, default=None,
                        help='Clip both real and imagined total reward at zero; default: environment/checkpoint setting')
    parser.add_argument("--eval_commands", action="store_true", help="Repeat forward/backward/lateral/yaw commands, switching every 100 steps")
    parser.add_argument("--velocity", type=float, nargs=3, metavar=("VX", "VY", "WZ"),
                        help="Fixed play velocity command in m/s, m/s, rad/s")
    parser.add_argument("--inspect-config", action="store_true",
                        help="Print the resolved environment and learner configs without launching a simulator.")
    parser.add_argument('--validate_steps',type=int,default=0,
                        help='Fresh held-out WM 1/8/32-step validation after training (0 disables; >=32)')
    if argv and argv[0] == "export":
        args = parser.parse_args(argv)
        if args.inspect_config:
            parser.error("--inspect-config requires train or play")
        from basic_loco_lib.envs.basic.surpermimic.export import export_policy

        return export_policy(args, parser)

    from isaaclab.app import add_launcher_args, launch_simulation
    from basic_loco_lib.algo.surpermimic.task_lifecycle import WmTaskLifecycle
    add_launcher_args(parser)
    parser.set_defaults(device="cuda:0")
    args = parser.parse_args(argv)
    if args.physical_diagnostics and (args.mode != "play" or not args.checkpoint
            or len(args.wm_eval_checkpoint) != 3 or args.wm_eval_ppo_policy
            or min(args.diagnostic_batch, args.diagnostic_samples) < 1):
        parser.error("Physical diagnostics require four WM checkpoints in A/B/C/D order and positive diagnostic sizes")
    if args.wm_eval_checkpoint or args.wm_eval_ppo_policy:
        if args.mode != "play" or not args.checkpoint or args.steps < 32:
            parser.error("Matched evaluation requires play, --checkpoint and at least 32 steps")
        args.wm_experiment_metrics = True
        args.eval_commands = True
    if args.velocity is not None and (args.mode != "play" or args.eval_commands):
        parser.error("--velocity requires play and cannot be combined with --eval_commands")
    if args.num_envs is None:
        args.num_envs = 4096 if args.mode == 'train' and not args.smoke else 32
    if args.init_from_flat and (args.mode != "train" or args.checkpoint or args.upgrade_from_checkpoint):
        parser.error('--init_from_flat requires train and cannot be combined with --checkpoint or --upgrade_from_checkpoint')
    if args.num_envs < 1 or (args.iterations is not None and args.iterations < 1) or args.steps < 1:
        parser.error("num_envs, iterations and steps must be positive")
    if args.validate_steps and args.validate_steps < 32:
        parser.error('validate_steps must be 0 or >=32')
    if args.ckpt_every is not None and args.ckpt_every < 1:
        parser.error('ckpt_every must be positive')
    if args.console_interval<1:
        parser.error('console_interval must be positive')
    if args.wm_batches is not None and args.wm_batches<1:
        parser.error('wm_batches must be positive')
    if args.upgrade_from_checkpoint and (args.mode!='train' or not args.checkpoint):
        parser.error('--upgrade_from_checkpoint requires train --checkpoint')
    import torch
    if not args.inspect_config and str(args.device).startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError(
            f"Requested {args.device}, but CUDA is inaccessible in this process. "
            "Check GPU permissions/runtime; training will not fall back to CPU.")
    runtime = contextlib.ExitStack()
    env = None
    try:
        if not args.inspect_config:
            args.require_kit = True
            runtime.enter_context(launch_simulation(None, args))
        import torch
        import gymnasium as gym
        import basic_loco_lib.tasks  # registers WM and preserves all PPO tasks
        from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
        from isaaclab_tasks.utils import load_cfg_from_registry
        saved_checkpoint = (torch.load(args.checkpoint,map_location="cpu",weights_only=True)
                            if args.checkpoint else None)
        if args.seed is None:
            args.seed = saved_checkpoint["args"].get("seed",0) if saved_checkpoint else 1
        args.task = args.task or (saved_checkpoint.get("task") if saved_checkpoint else None) or "D5W-EVT3-Velocity-Flat-WM-Warp"
        for module in args.task_module:
            import_module(module)
        try:
            spec = gym.spec(args.task)
        except gym.error.Error:
            parser.error(f"Unknown task {args.task!r}. Register it or pass --task-module MODULE.")
        wm_config_entry = spec.kwargs.get("wm_cfg_entry_point")
        learner_entry = spec.kwargs.get("wm_learner_entry_point")
        if not wm_config_entry or not learner_entry:
            parser.error(f"Task {args.task!r} must register wm_cfg_entry_point and wm_learner_entry_point")
        wm_config = resolve_wm_entry_point(wm_config_entry)
        make_learner = resolve_wm_entry_point(learner_entry)
        lifecycle_entry = spec.kwargs.get("wm_lifecycle_entry_point")
        lifecycle = resolve_wm_entry_point(lifecycle_entry)() if lifecycle_entry else WmTaskLifecycle()
        lifecycle.validate_args(args, parser)
        entry_key = "play_env_cfg_entry_point" if args.mode == "play" else "env_cfg_entry_point"
        if entry_key not in spec.kwargs and args.mode == "play":
            entry_key = "env_cfg_entry_point"
        cfg = load_cfg_from_registry(args.task,entry_key)
        lifecycle.configure_env(args, cfg, saved_checkpoint)
        cfg.scene.num_envs, cfg.seed = args.num_envs,args.seed
        if args.device:
            cfg.sim.device = args.device
        options = learner_options(args, saved_checkpoint, lifecycle)
        lifecycle.prepare_wrapper_options(args, options)
        lifecycle.prepare_learner_options(args, options)
        agent = wm_config(**options)
        configure_model_env = getattr(lifecycle, "configure_model_env", None)
        if configure_model_env is not None:
            configure_model_env(cfg, agent)
        if args.wm_eval_checkpoint or args.wm_eval_ppo_policy:
            cfg.curriculum.terrain_levels = None
        if args.inspect_config:
            from dataclasses import asdict, is_dataclass

            return {
                "task": args.task, "algorithm": "wm", "mode": args.mode,
                "checkpoint": args.checkpoint, "init_from_flat": args.init_from_flat,
                "environment": cfg.to_dict(),
                "agent": asdict(agent) if is_dataclass(agent) else agent.to_dict() if hasattr(agent, "to_dict") else vars(agent),
                "checkpoint_agent": saved_checkpoint.get("args") if saved_checkpoint else None,
                "checkpoint_objective": saved_checkpoint.get("mdp_config") if saved_checkpoint else None,
            }

        if args.log_dir is None:
            stamp = datetime.now().astimezone().strftime("%Y-%m-%d_%H-%M-%S_%f")
            if args.mode == "play" and args.checkpoint:
                args.log_dir = str(Path(args.checkpoint).resolve().parent / "play" / stamp)
            else:
                tag = saved_checkpoint['args'].get('comparison_version','legacy') if saved_checkpoint else 'ppo_wm_v2'
                log_root = Path("logs/velocity_wm") / args.task
                args.log_dir = str(log_root / f"{stamp}_{tag}_seed{args.seed}")
        print("Log directory:", args.log_dir, flush=True)
        from isaaclab.utils.io import dump_yaml

        wrapper = RslRlVecEnvWrapper
        wrapper_entry = spec.kwargs.get("wm_wrapper_entry_point")
        if wrapper_entry and lifecycle.use_wrapper(options):
            wrapper = resolve_wm_entry_point(wrapper_entry)
        # Keep runner metadata off the environment constructor.
        runner_keys = {"wm_cfg_entry_point", "wm_learner_entry_point", "wm_wrapper_entry_point", "wm_lifecycle_entry_point"}
        env_spec = replace(spec, kwargs={key: value for key, value in spec.kwargs.items() if key not in runner_keys})
        env = wrapper(gym.make(env_spec, cfg=cfg))
        env.env.reset(seed=args.seed)
        torch.manual_seed(args.seed)
        lifecycle.validate_env(args, env)
        learner = make_learner(env, agent, args.log_dir)
        lifecycle.initialize_learner(args, learner)
        devices = {
            "requested": args.device,
            "environment": str(env.device),
            "world_model": str(next(learner.wm.parameters()).device),
            "actor": str(next(learner.pi.parameters()).device),
            "critic": str(next(learner.critic.parameters()).device),
            "replay": str(learner.buffer.device),
            "matmul_allow_tf32": torch.backends.cuda.matmul.allow_tf32,
        }
        if str(args.device).startswith("cuda"):
            assert all(torch.device(devices[key]).type == "cuda" for key in (
                'environment','world_model','actor','critic','replay')), devices
            devices["gpu_name"] = torch.cuda.get_device_name(torch.device(args.device))
        (Path(args.log_dir)/"devices.json").write_text(json.dumps(devices,indent=2))
        print("Training devices:",devices,flush=True)
        dump_yaml(str(Path(args.log_dir)/"env.yaml"),cfg)
        if args.mode == "train":
            learner.train(resume=args.checkpoint)
            lifecycle.after_train(args, cfg, env, learner)
        else:
            if not args.checkpoint:
                parser.error("play requires --checkpoint")
            if args.wm_eval_checkpoint or args.wm_eval_ppo_policy:
                from basic_loco_lib.envs.basic.surpermimic.diff.matched_evaluation import evaluate_checkpoints
                report = evaluate_checkpoints(env, learner, lifecycle, args)
                path = Path(args.log_dir, "matched_evaluation_extended.json" if args.physical_diagnostics else "matched_evaluation.json")
                path.write_text(json.dumps(report, indent=2, allow_nan=False))
                print(path, flush=True)
                return
            learner.load(args.checkpoint,load_optimizers=False)
            obs=env.get_observations()
            totals={}
            per_command={}
            for step in range(args.steps):
                label = lifecycle.play_command(args, env, step)
                with torch.no_grad():
                    obs,_,_,extras=env.step(learner.pi(obs["policy"]))
                bucket = per_command.setdefault(label, {"samples": 0})
                for key, value in extras.get("velocity_metrics", {}).items():
                    totals[key] = totals.get(key, 0.) + float(value) / args.steps
                    bucket[key] = bucket.get(key, 0.) + float(value)
                bucket["samples"] += 1
            for bucket in per_command.values():
                for key in bucket:
                    if key != "samples":
                        bucket[key]/=bucket["samples"]
            totals["per_command"]=per_command
            Path(args.log_dir,"evaluation.json").write_text(json.dumps(totals,indent=2))
            print(totals)
    finally:
        if env is not None:
            env.close()
        runtime.__exit__(*sys.exc_info())


if __name__ == "__main__":
    if "--inspect-config" in sys.argv[1:]:
        with contextlib.redirect_stdout(sys.stderr):
            report = main()
        if report is not None:
            print(json.dumps(report, indent=2, default=str))
    else:
        main()
