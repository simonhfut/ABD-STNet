"""Run the configured seeds for explicitly selected categories."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config', type=Path, default=ROOT/'configs/main.json')
    p.add_argument('--dataset', required=True)
    p.add_argument('--category', nargs='+', required=True)
    p.add_argument('--processed_root', type=Path, default=Path('data/processed'))
    p.add_argument('--output_dir', type=Path, default=Path('results'))
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--monitor', choices=['MAE','Nonzero_MAE'])
    p.add_argument('--dry_run', action='store_true')
    args = p.parse_args()
    cfg = json.loads(args.config.read_text())
    params = dict(cfg['training'], **cfg['datasets'][args.dataset])
    if args.monitor:
        params['monitor'] = args.monitor
    for category in args.category:
        for seed in cfg['seeds']:
            output = args.output_dir / params['monitor'] / args.dataset / category / f'seed{seed}'
            kw = dict(params, dataset=args.dataset, category=category, seed=seed,
                      processed_root=args.processed_root.resolve(), device=args.device,
                      output_dir=output.resolve())
            cmd = [sys.executable, str(ROOT/'train.py')]
            for k,v in kw.items():
                cmd.extend(['--'+k, str(v)])
            if args.dry_run:
                print(subprocess.list2cmdline(cmd))
            else:
                subprocess.run(cmd, check=True)

if __name__ == '__main__':
    main()
