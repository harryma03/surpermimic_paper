"""Backend-independent D5W task settings saved alongside every new PPO run.

This compares configuration semantics, not numerical equivalence of the Torch
and Warp implementations or physical engines. Physics is recorded separately.
"""
import hashlib
import json
from pathlib import Path


def normalize(value):
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, slice):
        return [value.start, value.stop, value.step]
    if isinstance(value, (tuple, list)):
        return [normalize(v) for v in value]
    if isinstance(value, dict):
        return {k: normalize(v) for k, v in value.items()
                if not k.startswith('_') and k != 'class_type'
                # Warp entity configs carry unpopulated execution index slots.
                and not (k in ('body_ids_wp', 'joint_ids_wp', 'joint_mask') and v is None)}
    if callable(value):
        return value.__name__
    if hasattr(value, '__dict__'):
        return normalize(vars(value))
    raise TypeError(f'Unsupported protocol value: {type(value)}')


def observations(cfg):
    groups = {}
    for name in ('policy', 'critic'):
        group = getattr(cfg.observations, name)
        terms = {}
        for key, term in vars(group).items():
            if not hasattr(term, 'func'):
                continue
            func = term.func
            wrapped = hasattr(func, 'source_func')
            history = getattr(func, 'history_length', None) if wrapped else (
                group.history_length if group.history_length is not None else term.history_length)
            history = max(1, history or 0)
            scale = term.scale
            if wrapped and isinstance(scale, (tuple, list)):
                scale = scale[:len(scale) // history]
            terms[key] = {
                'func': (func.source_func if wrapped else func).__name__,
                'params': normalize(term.params), 'scale': normalize(scale),
                'clip': normalize(term.clip), 'history': history,
                'noise': normalize(func.source_noise if wrapped else term.noise),
            }
        groups[name] = {'terms': terms, 'enable_corruption': group.enable_corruption,
                        'concatenate_terms': group.concatenate_terms}
    return groups


def build_protocol(env_cfg, agent_cfg):
    agent = agent_cfg.to_dict()
    excluded = {'experiment_name', 'run_name', 'logger', 'wandb_project', 'neptune_project',
                'resume', 'load_run', 'load_checkpoint', 'device'}
    return {
        'version': agent_cfg.d5w_config_version,
        'agent': normalize({k: v for k, v in agent.items() if k not in excluded}),
        'timing': {'dt': env_cfg.sim.dt, 'decimation': env_cfg.decimation,
                   'episode_length_s': env_cfg.episode_length_s,
                   'only_positive_rewards': env_cfg.only_positive_rewards,
                   'is_finite_horizon': env_cfg.is_finite_horizon},
        'num_envs': env_cfg.scene.num_envs,
        'robot': normalize(env_cfg.scene.robot),
        'terrain': normalize(env_cfg.scene.terrain),
        'observations': observations(env_cfg),
        **{name: normalize(getattr(env_cfg, name)) for name in (
            'actions', 'commands', 'rewards', 'events', 'terminations', 'curriculum')},
    }


def fingerprint(protocol):
    return hashlib.sha256(json.dumps(protocol, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def write_protocol(env_cfg, agent_cfg, log_dir):
    protocol = build_protocol(env_cfg, agent_cfg)
    digest = fingerprint(protocol)
    output = {'sha256': digest, 'protocol': protocol, 'physics': normalize(env_cfg.sim.physics)}
    path = Path(log_dir) / 'params' / 'd5w_protocol.json'
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(output, indent=2, ensure_ascii=False) + '\n')
    print(f'[D5W] Config version: {agent_cfg.d5w_config_version}; task protocol SHA256: {digest}')
    return output
