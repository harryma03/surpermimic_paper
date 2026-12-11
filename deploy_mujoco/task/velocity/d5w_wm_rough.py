"""D5W and Titatit blind WM rough-terrain sim2sim with keyboard velocity commands.

Accepts a WM training checkpoint (exports its deterministic actor first) or an
already exported policy with adjacent metadata.json. No Isaac Lab simulation.
Defaults to the56m playground with5/10/12/15cm stairs.
"""
import argparse
from pathlib import Path
import subprocess
import sys

from d5w_sim2sim import main as simulate


def main(argv=None):
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument('--checkpoint', type=Path)
    args, remaining = parser.parse_known_args(argv)
    if '--help' in remaining or '-h' in remaining:
        print('WM rough entry: --checkpoint TRAINING_CHECKPOINT exports automatically; alternatively --policy EXPORTED_POLICY.\n')
        simulate(remaining, default_terrain='playground', default_keyboard=True, default_duration=600., wm_only=True, default_map_tiles=7)
        return
    if args.checkpoint:
        if any(a == '--policy' or a.startswith('--policy=') for a in remaining):
            parser.error('Choose either --checkpoint or --policy')
        checkpoint = args.checkpoint.resolve()
        if not checkpoint.is_file():
            parser.error(f'Checkpoint does not exist: {checkpoint}')
        repo = Path(__file__).resolve().parents[3]
        subprocess.run([sys.executable, str(repo/'scripts/velocity_wm.py'), 'export',
                        '--checkpoint', str(checkpoint)], cwd=repo, check=True)
        remaining = ['--policy', str(checkpoint.parent/'exported/surpermimic_policy.pt'), *remaining]
    simulate(remaining, default_terrain='playground', default_keyboard=True,
             default_duration=600., wm_only=True, default_map_tiles=7)


if __name__ == '__main__':
    main()
