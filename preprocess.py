"""Prepare chronological windows from standardized event records or daily counts.

This is a portable adapter, not a reconstruction of dataset-specific raw-data
cleaning, geocoding, or boundary filtering. All dates must use local calendar days.
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd


def aggregate_records(path, dates, h, w):
    """Each input row is a distinct, already-cleaned event in a known grid cell."""
    df = pd.read_csv(path, dtype={'category': str})
    required = {'date', 'row', 'col', 'category'}
    if not required.issubset(df.columns):
        raise ValueError(f'Missing columns: {required - set(df.columns)}')
    if df[list(required)].isna().any().any():
        raise ValueError('Missing required values; clean the source records first.')
    df['date'] = pd.to_datetime(df['date'], errors='raise').dt.normalize()
    for col, limit in [('row', h), ('col', w)]:
        v = pd.to_numeric(df[col], errors='raise')
        if not ((v >= 0) & (v < limit) & (v == np.floor(v))).all():
            raise ValueError(f'Invalid grid indices in {col}')
        df[col] = v.astype(int)
    if not df['date'].isin(dates).all():
        raise ValueError('Record dates outside the supplied date range.')
    # Deduplicate only on an explicitly supplied unique record ID; identical
    # date/grid/category combinations may be distinct events.
    if 'event_id' in df.columns:
        if df['event_id'].isna().any():
            raise ValueError('Missing event IDs.')
        conflicts = df.groupby('event_id')[list(required)].nunique().gt(1).any(axis=1)
        if conflicts.any():
            raise ValueError('Conflicting rows share an event ID.')
        df = df.drop_duplicates('event_id')
    for category, group in df.groupby('category', sort=True):
        counts = np.zeros((len(dates), h, w), dtype=np.int64)
        np.add.at(counts, (dates.get_indexer(group['date']), group['row'], group['col']), 1)
        yield category, counts


def save_windows(counts, dates, out, input_len, val_days, train_pool_size):
    if counts.ndim != 3 or len(counts) != len(dates):
        raise ValueError('Counts must have shape [T,H,W] and match date range.')
    if not np.isfinite(counts).all() or (counts < 0).any() or (counts != np.floor(counts)).any():
        raise ValueError('Counts must be finite nonnegative integers.')
    n = len(counts) - input_len
    pool = train_pool_size if train_pool_size is not None else n * 7 // 8
    if not 0 < val_days < pool < n:
        raise ValueError('Invalid chronological split.')
    x = np.stack([counts[i:i+input_len] for i in range(n)]).transpose(0,2,3,1).astype(np.float32)
    y = counts[input_len:].astype(np.float32)
    out.mkdir(parents=True, exist_ok=True)
    for name, a, b in [('train',0,pool-val_days),('val',pool-val_days,pool),('test',pool,n)]:
        np.save(out / f'X_{name}.npy', x[a:b])
        np.save(out / f'Y_{name}.npy', y[a:b])
        print(f'{out.name}: {name}={b-a}, target dates {dates[input_len+a].date()} to {dates[input_len+b-1].date()}')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument('--records', type=Path, help='Cleaned CSV with date,row,col,category; optional event_id')
    src.add_argument('--counts', type=Path, help='Daily count array [T,H,W] for one category')
    p.add_argument('--category', help='English category identifier for --counts')
    p.add_argument('--dataset', required=True)
    p.add_argument('--start', required=True)
    p.add_argument('--end', required=True)
    p.add_argument('--grid_h', type=int, required=True)
    p.add_argument('--grid_w', type=int, required=True)
    p.add_argument('--input_len', type=int, default=14)
    p.add_argument('--val_days', type=int, default=30)
    p.add_argument('--train_pool_size', type=int, help='Number of training + validation windows; default floor(7/8 of all windows)')
    p.add_argument('--output_root', type=Path, default=Path('data/processed'))
    args = p.parse_args()
    dates = pd.date_range(args.start, args.end, freq='D')
    if args.input_len < 1 or args.grid_h < 1 or args.grid_w < 1 or len(dates) <= args.input_len:
        p.error('Invalid date range, history length, or grid size')
    out = args.output_root / args.dataset
    out.mkdir(parents=True, exist_ok=True)
    date_file = out / 'date_index.csv'
    if date_file.exists():
        old = pd.to_datetime(pd.read_csv(date_file)['date'])
        if not np.array_equal(old.to_numpy(), dates.to_numpy()):
            raise ValueError('Existing dataset date index differs.')
    pd.DataFrame({'date': dates.strftime('%Y-%m-%d')}).to_csv(date_file,index=False)
    if args.counts:
        if not args.category:
            p.error('--category is required with --counts')
        groups = [(args.category, np.load(args.counts, allow_pickle=False))]
    else:
        groups = aggregate_records(args.records, dates, args.grid_h, args.grid_w)
    for category, counts in groups:
        if not category.isascii() or not category.strip() or Path(category).name != category or category in ('.','..') or '\\' in category:
            raise ValueError('Use a safe English category identifier.')
        if counts.shape != (len(dates),args.grid_h,args.grid_w):
            raise ValueError(f'Unexpected count shape: {counts.shape}')
        save_windows(counts, dates, out/category, args.input_len,args.val_days,args.train_pool_size)

if __name__ == '__main__':
    main()
