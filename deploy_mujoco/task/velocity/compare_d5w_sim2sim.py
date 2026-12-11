"""Evaluate blind PPO/WM exports under one fixed MuJoCo scoring protocol."""
import argparse
import csv
import json
from pathlib import Path
import subprocess
import sys

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--ppo', type=Path, required=True, help='Blind PPO ONNX/TorchScript export')
    parser.add_argument('--wm', type=Path, required=True, help='Blind WM ONNX/TorchScript export')
    parser.add_argument('--reward-env', type=Path, required=True, help='One common saved env.yaml for scoring both policies')
    parser.add_argument('--reward-profile', choices=('flat','rough'), default='rough')
    parser.add_argument('--terrain', default='mixed', choices=('flat','mixed','rough_flat','slope_up','slope_down','wave','stairs_up','stairs_down','discrete'))
    parser.add_argument('--difficulty', type=float, default=.3)
    parser.add_argument('--duration', type=float, default=20.)
    parser.add_argument('--eval-warmup', type=float, default=0., help='Zero includes startup, like episode return')
    parser.add_argument('--seeds', type=int, nargs='+', default=[42,43,44])
    parser.add_argument('--command', type=float, nargs=3, action='append', help='Repeat for multiple fixed commands')
    parser.add_argument('--delay', type=int, choices=(0,1,2), default=0)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() and any(args.output.iterdir()):
        parser.error('Use a new/empty --output directory to avoid mixing experiments')
    for path in (args.ppo,args.wm,args.reward_env):
        if not path.is_file():
            parser.error(f'File not found: {path}')
    args.output.mkdir(parents=True,exist_ok=True)
    commands=args.command or [[0.,0.,0.],[.5,0.,0.],[0.,.3,0.],[0.,0.,.5]]
    entry=Path(__file__).with_name('d5w_sim2sim.py')
    rows=[]
    signature=None
    common_control=None
    for case,command in enumerate(commands):
        for seed in args.seeds:
            for algorithm,policy in [('PPO',args.ppo),('WM',args.wm)]:
                report=args.output/f'{algorithm}_case{case}_seed{seed}.json'
                log=report.with_suffix('.log')
                cmd=[sys.executable,str(entry),'--policy',str(policy.resolve()),
                     '--reward-env',str(args.reward_env.resolve()),'--reward-profile',args.reward_profile,
                     '--headless','--no-keyboard','--terrain',args.terrain,'--difficulty',str(args.difficulty),
                     '--duration',str(args.duration),'--eval-warmup',str(args.eval_warmup),
                     '--seed',str(seed),'--delay',str(args.delay),'--command',*map(str,command),'--report',str(report.resolve())]
                print(f'{algorithm}: command={command}, seed={seed}',flush=True)
                with log.open('w') as stream:
                    subprocess.run(cmd,stdout=stream,stderr=subprocess.STDOUT,check=True)
                data=json.loads(report.read_text())
                current=data['reward_definition']['signature']
                if signature is not None and current!=signature:
                    raise ValueError('Reward definitions differ; refusing comparison')
                signature=current
                control=data['control_protocol']['config']
                keys=('simulation_dt','control_decimation','leg_kp','leg_kd','wheel_kd',
                      'leg_position_scale','wheel_velocity_scale','default_joint_pos',
                      'gait_frequency','gait_offset','phi_contact')
                if common_control is not None:
                    for key in keys:
                        if not np.allclose(control[key],common_control[key],rtol=1e-6,atol=1e-8):
                            raise ValueError(f'Controller/observation protocol differs: {key}')
                common_control=control
                e=data['evaluation']
                rows.append(dict(algorithm=algorithm,case=case,seed=seed,command=command,
                    full_reward_mean_rate=e['full_reward_mean_rate'],non_task_mean_rate=e['non_task_mean_rate'],
                    full_reward_return=e['full_reward_return'],non_task_return=e['non_task_return'],
                    tracking_mae=e['tracking_mae'],collision_fraction=e['undesirable_contact_fraction'],
                    mean_power_W=e['mean_absolute_mechanical_power_W'],failure=data['failure']['occurred']))
    summary=[]
    for case,command in enumerate(commands):
        for algorithm in ('PPO','WM'):
            group=[r for r in rows if r['case']==case and r['algorithm']==algorithm]
            row=dict(algorithm=algorithm,case=case,command=command,trials=len(group),
                     failure_fraction=float(np.mean([r['failure'] for r in group])))
            for key in ('full_reward_mean_rate','non_task_mean_rate','full_reward_return','non_task_return','collision_fraction','mean_power_W'):
                values=[r[key] for r in group]
                row[key+'_mean']=float(np.mean(values))
                row[key+'_std']=float(np.std(values,ddof=1)) if len(values)>1 else None
            summary.append(row)
    (args.output/'summary.json').write_text(json.dumps(dict(reward_signature=signature,rows=rows,summary=summary,
        protocol='Fixed horizon, no auto-reset/early stop, failures included and reported; no exploration, camera or terrain input to actor. Repeat seeds vary terrain/gait, not training seed. Training-log reward is not automatically comparable.'),indent=2)+'\n')
    with (args.output/'summary.csv').open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(summary[0]))
        writer.writeheader();writer.writerows(summary)
    print(f'Results: {args.output / "summary.csv"}')


if __name__=='__main__':
    main()
