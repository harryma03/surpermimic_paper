"""Run a manifest of blind D5W checkpoints and fixed sim2sim courses."""
import argparse
import csv
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--workers',type=int,default=2)
    parser.add_argument('--resume',action='store_true',help='Reuse completed reports only when saved manifest matches exactly')
    args=parser.parse_args()
    if args.workers<1 or args.workers>4:
        parser.error('--workers must be 1..4')
    cfg=json.loads(args.manifest.read_text())
    if args.output.exists() and any(args.output.iterdir()):
        saved=args.output/'manifest.json'
        if not args.resume or not saved.is_file() or json.loads(saved.read_text()) != cfg:
            parser.error('Output must be empty, or use --resume with an identical saved manifest')
    args.output.mkdir(parents=True,exist_ok=True)
    (args.output/'manifest.json').write_text(json.dumps(cfg,indent=2)+'\n')
    tasks=[]
    for group in cfg['groups']:
        for case in group['cases']:
            for seed in cfg['seeds']:
                for algorithm,policy in group['policies'].items():
                    tasks.append((group,case,seed,algorithm,policy))
    def run(task):
        group,case,seed,algorithm,policy=task
        name=f'{group["name"]}_{case["name"]}_{algorithm}_seed{seed}'
        report=args.output/(name+'.json')
        cmd=[sys.executable,str(Path(__file__).with_name('d5w_sim2sim.py')),
             '--policy',policy,'--headless','--no-keyboard',
             '--reward-env',group['reward_env'],'--reward-profile',group['name'],
             '--terrain',case['terrain'],'--difficulty',str(case.get('difficulty',.3)),
             '--duration',str(case['duration']),'--eval-warmup','0','--seed',str(seed),
             '--delay',str(cfg.get('delay',0)),'--command',*map(str,case['command']),
             '--report',str(report.resolve())]
        if 'start' in case:
            cmd.extend(['--start-position',*map(str,case['start'])])
        if 'goal' in case:
            cmd.extend(['--course-distance',str(case['goal'])])
        env=os.environ.copy()
        env.update(OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
        if not (args.resume and report.is_file()):
            with report.with_suffix('.log').open('w') as stream:
                subprocess.run(cmd,stdout=stream,stderr=subprocess.STDOUT,env=env,check=True)
        data=json.loads(report.read_text());e=data['evaluation'];course=data['course']
        if not np.allclose(data['command'],case['command']) or data['control_protocol']['seed'] != seed or Path(data['policy']).resolve() != Path(policy).resolve():
            raise ValueError(f'Report does not match manifest: {report}')
        return dict(group=group['name'],case=case['name'],algorithm=algorithm,seed=seed,
          reward_signature=data['reward_definition']['signature'],control_protocol=data['control_protocol'],
          full_return=e['full_reward_return'],non_task_return=e['non_task_return'],
          full_rate=e['full_reward_mean_rate'],non_task_rate=e['non_task_mean_rate'],
          collision_fraction=e['undesirable_contact_fraction'],power_W=e['mean_absolute_mechanical_power_W'],
          vx_mae=e['tracking_mae'][0],vy_mae=e['tracking_mae'][1],wz_mae=e['tracking_mae'][2],
          failure=data['failure']['occurred'],posture_failure=data['posture_failure'],
          completed=course['completed'] if case.get('goal') else None,
          forward_progress_m=course['final_forward_progress_m'],
          ground_rise_m=course['max_ground_rise_m'],ground_drop_m=course['max_ground_drop_m'],report=str(report))
    rows=[]
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures=[pool.submit(run,t) for t in tasks]
        for future in as_completed(futures):
            row=future.result();rows.append(row)
            print(f'{len(rows)}/{len(tasks)} {row["group"]}/{row["case"]}/{row["algorithm"]}/seed{row["seed"]}: reward={row["full_return"]:.3f}, failure={row["failure"]}',flush=True)
    summary=[]
    for group in cfg['groups']:
        selected=[r for r in rows if r['group']==group['name']]
        if len({r['reward_signature'] for r in selected})!=1:
            raise ValueError('Inconsistent reward definitions within a group')
        keys=('simulation_dt','control_decimation','leg_kp','leg_kd','wheel_kd','leg_position_scale',
              'wheel_velocity_scale','default_joint_pos','gait_frequency','gait_offset','phi_contact')
        reference=selected[0]['control_protocol']['config']
        for row in selected:
            for key in keys:
                if not np.allclose(row['control_protocol']['config'][key],reference[key],rtol=1e-6,atol=1e-8):
                    raise ValueError(f'Inconsistent control protocol: {key}')
        for case in group['cases']:
            for algorithm in group['policies']:
                trials=[r for r in selected if r['case']==case['name'] and r['algorithm']==algorithm]
                row=dict(group=group['name'],case=case['name'],algorithm=algorithm,n=len(trials),
                         failure_count=sum(r['failure'] for r in trials),
                         posture_failure_count=sum(r['posture_failure'] for r in trials),
                         completed_count=sum(bool(r['completed']) for r in trials) if 'goal' in case else None)
                for key in ('full_return','non_task_return','full_rate','non_task_rate','collision_fraction','power_W',
                            'vx_mae','vy_mae','wz_mae','forward_progress_m','ground_rise_m','ground_drop_m'):
                    values=[r[key] for r in trials]
                    row[key+'_mean']=float(np.mean(values))
                    row[key+'_std']=float(np.std(values,ddof=1)) if len(values)>1 else None
                summary.append(row)
    rows.sort(key=lambda r:(r['group'],r['case'],r['seed'],r['algorithm']))
    (args.output/'summary.json').write_text(json.dumps(dict(rows=rows,summary=summary,protocol=cfg),indent=2)+'\n')
    for name,data in [('summary',summary),('trials',[{k:v for k,v in r.items() if k!='control_protocol'} for r in rows])]:
        with (args.output/(name+'.csv')).open('w',newline='') as stream:
            writer=csv.DictWriter(stream,fieldnames=list(data[0]));writer.writeheader();writer.writerows(data)
    print('Saved:',args.output/'summary.csv')


if __name__=='__main__':
    main()
