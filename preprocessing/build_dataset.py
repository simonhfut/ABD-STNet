"""Build daily count tensors and chronological forecasting windows.

Adapted from the historical 03-Tensor-data.py tensor and split functions.
"""
import argparse
import os
from pathlib import Path
import numpy as np
import pandas as pd

R, C = 8, 8
LOOKBACK, PRED_STEP, VAL_LEN = 14, 1, 30
APPLY_LOG1P = False


def safe_filename(name):
    # Keep English category folder names consistent with the training launcher.
    name = str(name)
    if not name.isascii() or not name.strip() or name in (".", "..") or "/" in name or chr(92) in name:
        raise ValueError("Use safe English category identifiers")
    return name

def build_full_dates(df, time_col='date'):
    df[time_col] = pd.to_datetime(df[time_col])
    start_date = df[time_col].min()
    end_date = df[time_col].max()
    all_dates = pd.date_range(start_date, end_date, freq='D')
    date_to_idx = {d.date(): i for i, d in enumerate(all_dates)}
    return (all_dates, date_to_idx)

def build_event_tensor(daily_df, event_name, all_dates, date_to_idx):
    T = len(all_dates)
    X = np.zeros((R, C, T), dtype=np.float32)
    sub = daily_df[daily_df['category'] == event_name].copy()
    for _, row in sub.iterrows():
        date_key = pd.to_datetime(row['date']).date()
        if date_key not in date_to_idx:
            continue
        r = int(row['grid_row'])
        c = int(row['grid_col'])
        t = date_to_idx[date_key]
        count = float(row['count'])
        if 0 <= r < R and 0 <= c < C:
            X[r, c, t] += count
    if APPLY_LOG1P:
        X = np.log1p(X)
    return X

def make_sliding_window_samples(X, lookback=14, pred_step=1):
    T = X.shape[2]
    Xs, Ys = ([], [])
    for t in range(lookback, T - pred_step + 1):
        x_window = X[:, :, t - lookback:t]
        y_target = X[:, :, t + pred_step - 1]
        Xs.append(x_window)
        Ys.append(y_target)
    Xs = np.stack(Xs).astype(np.float32)
    Ys = np.stack(Ys).astype(np.float32)
    return (Xs, Ys)

def split_train_val_test(Xs, Ys, val_len=30):
    num_samples = Xs.shape[0]
    train_end = int(num_samples * 7 / 8)
    X_train_full = Xs[:train_end]
    Y_train_full = Ys[:train_end]
    X_test = Xs[train_end:]
    Y_test = Ys[train_end:]
    actual_val_len = min(val_len, max(1, len(X_train_full) // 5))
    X_train = X_train_full[:-actual_val_len]
    Y_train = Y_train_full[:-actual_val_len]
    X_val = X_train_full[-actual_val_len:]
    Y_val = Y_train_full[-actual_val_len:]
    return (X_train, Y_train, X_val, Y_val, X_test, Y_test, actual_val_len)

def save_event_dataset(save_dir, event_name, X, X_train, Y_train, X_val, Y_val, X_test, Y_test):
    event_dir = os.path.join(save_dir, safe_filename(event_name))
    os.makedirs(event_dir, exist_ok=True)
    np.save(os.path.join(event_dir, 'tensor_RCT.npy'), X)
    np.save(os.path.join(event_dir, 'X_train.npy'), X_train)
    np.save(os.path.join(event_dir, 'Y_train.npy'), Y_train)
    np.save(os.path.join(event_dir, 'X_val.npy'), X_val)
    np.save(os.path.join(event_dir, 'Y_val.npy'), Y_val)
    np.save(os.path.join(event_dir, 'X_test.npy'), X_test)
    np.save(os.path.join(event_dir, 'Y_test.npy'), Y_test)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, required=True, help="Daily grid count CSV")
    p.add_argument("--output-root", type=Path, default=Path("data/processed"))
    p.add_argument("--categories", nargs="+", help="Explicit original category list; default: five highest count categories")
    args = p.parse_args()
    daily = pd.read_csv(args.input)
    required = {"date", "grid_row", "grid_col", "category", "count"}
    if not required.issubset(daily.columns) or daily.empty:
        raise ValueError("Input must contain nonempty daily grid records")
    daily["date"] = pd.to_datetime(daily["date"], errors="raise")
    all_dates, date_to_idx = build_full_dates(daily)
    if len(all_dates) < LOOKBACK + 3:
        raise ValueError("Insufficient daily history")
    counts = daily.groupby("category")["count"].sum().sort_values(ascending=False)
    categories = args.categories or counts.head(5).index.tolist()
    if not categories or len(set(categories)) != len(categories) or not set(categories).issubset(counts.index):
        raise ValueError("Missing or duplicate selected categories")
    for category in categories:
        safe_filename(category)
    out = args.output_root / "HF"
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"t": range(len(all_dates)), "date": all_dates.date}).to_csv(out / "date_index.csv", index=False)
    pd.DataFrame({"event_id": range(len(categories)), "event_name": categories}).to_csv(out / "event_index.csv", index=False)
    counts.to_csv(out / "category_counts.csv")
    summary = []
    for category in categories:
        tensor = build_event_tensor(daily, category, all_dates, date_to_idx)
        x, y = make_sliding_window_samples(tensor, LOOKBACK, PRED_STEP)
        xt, yt, xv, yv, xs, ys, val_len = split_train_val_test(x, y, VAL_LEN)
        save_event_dataset(str(out), category, tensor, xt, yt, xv, yv, xs, ys)
        summary.append(dict(category=category, days=len(all_dates), total_count=float(tensor.sum()),
                            nonzero_ratio=float(np.count_nonzero(tensor)/tensor.size),
                            train=len(xt), val=len(xv), test=len(xs)))
    pd.DataFrame(summary).to_csv(out / "build_summary.csv", index=False)
    print(pd.DataFrame(summary).to_string(index=False))

if __name__ == "__main__":
    main()
