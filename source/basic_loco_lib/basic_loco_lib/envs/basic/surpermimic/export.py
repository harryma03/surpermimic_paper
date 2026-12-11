"""D5W walking policy export without simulator startup."""

import json
from pathlib import Path


def trace_walking_actor(actor):
    import torch

    class WalkingActor(torch.nn.Module):
        def __init__(self, actor):
            super().__init__()
            self.actor = actor
            walking_to_actor = [0, 1, 2, 4, 5, 6, 8, 9, 10, 12, 13, 14, 3, 7, 11, 15]
            frames = torch.arange(366).reshape(6, 61).flip(0)
            terms = list(frames.split((3, 3, 3, 16, 16, 16, 4), dim=1))
            for index in (3, 4, 5):
                terms[index] = terms[index][:, walking_to_actor]
            self.register_buffer("term_order", torch.cat([term.flatten() for term in terms]))
            self.register_buffer("walking_order", torch.tensor(walking_to_actor).argsort())

        def forward(self, walking_obs_history):
            actions = self.actor(walking_obs_history.index_select(1, self.term_order))
            return actions.clamp(-10.0, 10.0).index_select(1, self.walking_order)

    return torch.jit.trace(WalkingActor(actor).eval(), torch.zeros(1, 366))


def export_policy(args, parser):
    wm_tasks = [
        f"{robot}-Velocity-{terrain}-WM{suffix}"
        for robot in ("D5W-EVT3", "Titatit", "Titatit-OfficialPD", "Titatit-OfficialPD-Filter", "Titatit-WheelDC")
        for terrain in ("Flat", "Rough")
        for suffix in ("", "-PhysX", "-Newton", "-Warp")
    ]
    wm_tasks.append("Basic-Velocity-Flat-WM-v0")
    if not args.checkpoint:
        parser.error("export requires --checkpoint")
    if args.task_module:
        parser.error("The built-in exporter uses the D5W observation and action layout")
    import torch
    # Import this pure-Torch module without task auto-discovery/Isaac Sim.
    from .agents.networks import VelocityActor
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if ckpt.get("task", "D5W-EVT3-Velocity-Flat-WM") not in wm_tasks or "vision_config" in ckpt:
        parser.error("The built-in exporter requires a built-in velocity WM checkpoint")
    args.log_dir = args.log_dir or str(Path(args.checkpoint).resolve().parent)
    cfg = ckpt["args"]
    pi = VelocityActor(366,16,cfg.get("test_hidden_dims") or cfg["policy_hidden"],
                       normalize=cfg.get('actor_normalization',False),style=cfg.get('network_style','legacy'),
                       learn_action_std=cfg.get('learn_action_std',False),
                       initial_std=cfg.get('collection_noise_std',.5)).eval()
    pi.load_state_dict(ckpt["pi"])
    dest = Path(args.log_dir)/"exported"
    dest.mkdir(parents=True,exist_ok=True)
    actor = trace_walking_actor(pi)
    actor.save(str(dest / "surpermimic_policy.pt"))
    if args.onnx:
        torch.onnx.export(
            actor, torch.zeros(1, 366), str(dest / "surpermimic_policy.onnx"),
            input_names=["walking_obs_history"], output_names=["actions"],
            opset_version=17, dynamo=False,
        )
    head = ckpt.get("mdp_config",{})
    metadata = dict(task=ckpt.get("task","D5W-EVT3-Velocity-Flat-WM"),observation_dim=366,history=6,history_layout="frame-major, newest first",
        terms=["command*{2,2,.25}","body_ang_vel*.25","gravity","relative_joint_pos",
               "joint_vel*.05","previous_raw_action","gait_sin_cos"],
        joint_order=[f"{leg}_{j}_joint" for leg in ("FL","FR","RL","RR") for j in ("hip","thigh","calf")]
                    +[f"{leg}_foot_joint" for leg in ("FL","FR","RL","RR")],
        raw_clip=[-10,10],leg_position_scale=head.get("leg_action_scale",.5),
        wheel_velocity_scale=head.get("wheel_action_scale",15.),dt=head.get("dt",.02),
        default_joint_pos=head.get("default_joint_pos"),
        controller="Reuse D5W motor PD/DC envelope; apply delay and assembly calibration outside actor")
    wheel_action_mode = head.get("wheel_action_mode")
    if wheel_action_mode in ("pd_offset", "velocity_dc"):
        metadata.update(
            wheel_action_mode=wheel_action_mode,
            base_height_target=head["base_height_target"],
            leg_action_rate_linear_tail=head.get("leg_action_rate_linear_tail", False),
            **head.get("nominal_pd_gains", dict(leg_kp=60.0, leg_kd=1.5, wheel_kd=0.5)),
            effort_limits=head["command_effort_limits"],
            controller_dt=head["dt"] / head["substeps"],
        )
        if wheel_action_mode == "pd_offset":
            metadata.pop("wheel_velocity_scale")
            metadata.update(
                wheel_position_offset_scale=head["wheel_action_scale"], wheel_kp=metadata.get("wheel_kp", 10.0),
                controller="Leg position PD and relative wheel PD; apply delay and assembly calibration outside actor",
            )
        else:
            metadata.update(
                wheel_dc_envelope=head["wheel_dc_envelope"],
                controller="Leg position PD and wheel velocity PD with an experimental DC torque envelope",
            )
    previous_weight = (head.get("ppo_alignment") or {}).get("action_filter_previous_weight")
    if previous_weight is not None:
        metadata["action_filter_previous_weight"] = previous_weight
    metadata["policy_joint_order"] = [
        f"{leg}_{joint}_joint" for leg in ("FL", "FR", "RL", "RR")
        for joint in ("hip", "thigh", "calf", "foot")
    ]
    if args.onnx:
        metadata["onnx_history_layout"] = metadata["history_layout"]
        metadata["onnx_batch_size"] = 1
    (dest/"metadata.json").write_text(json.dumps(metadata,indent=2))
    print(dest)
