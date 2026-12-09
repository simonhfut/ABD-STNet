"""Aggregate test metrics across seeds and macro-average across categories."""
import argparse
import json
from pathlib import Path
import pandas as pd

METRICS = ['MAE','RMSE','Nonzero_MAE','Nonzero_RMSE']
SEEDS = {42,777,2024,2025,3407}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--results', type=Path, default=Path('results'))
    p.add_argument('--output', type=Path, default=Path('summary.csv'))
    p.add_argument('--allow_incomplete', action='store_true')
    args = p.parse_args()
    rows = []
    for path in sorted(args.results.rglob('*_metrics.json')):
        r = json.loads(path.read_text())
        rows.append(dict(dataset=r['dataset'], category=r['category'],
                         monitor=r['checkpoint_selection']['metric'], seed=r['seed'],
                         **{m:r['test'][m] for m in METRICS}))
    if not rows:
        p.error('No result files found')
    df = pd.DataFrame(rows)
    keys = ['dataset','monitor','category']
    if df.duplicated(keys+['seed']).any():
        p.error('Duplicate run keys; summarize one experiment at a time')
    if not args.allow_incomplete:
        for key,g in df.groupby(keys):
            if set(g.seed) != SEEDS or g[METRICS].isna().any().any():
                p.error(f'Missing seeds or undefined metrics: {key}')
    def stats(g, label):
        out = {'n_seeds':len(g), 'category':label}
        for m in METRICS:
            out[m+'_mean'] = g[m].mean()
            out[m+'_std'] = g[m].std(ddof=1)
        return out
    result = []
    for (dataset,monitor,category),g in df.groupby(keys):
        result.append(dict(dataset=dataset, monitor=monitor, **stats(g,category)))
    # Equal weight per included category; aggregate per seed before computing SD.
    for (dataset,monitor),g in df.groupby(['dataset','monitor']):
        if g.groupby('seed').category.nunique().nunique() != 1:
            p.error('Macro-average requires the same category coverage per seed')
        macro = g.groupby('seed')[METRICS].mean()
        result.append(dict(dataset=dataset, monitor=monitor, **stats(macro,'Macro')))
    args.output.parent.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(result).to_csv(args.output,index=False)
    print(f'Saved {args.output}; macro averages cover only the included categories.')

if __name__ == '__main__':
    main()
