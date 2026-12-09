"""HF spatial filtering and daily grid aggregation, adapted from 02-grid.py."""
import argparse
import json
from pathlib import Path
import pandas as pd
from shapely.geometry import Point, shape

R, C = 8, 8
lon_col, lat_col = "longitude", "latitude"
category_col, time_col = "category", "accepted_at"

def read_and_clean(df):
    df[lon_col] = pd.to_numeric(df[lon_col], errors='coerce')
    df[lat_col] = pd.to_numeric(df[lat_col], errors='coerce')
    df[time_col] = pd.to_datetime(df[time_col], errors='coerce')
    df = df.dropna(subset=[lon_col, lat_col, time_col]).copy()
    df["date"] = df[time_col].dt.date
    return df

def generate_daily_grid(df, min_lon, max_lon, min_lat, max_lat):
    df['grid_col'] = ((df[lon_col] - min_lon) / (max_lon - min_lon) * C).astype(int)
    df['grid_row'] = ((df[lat_col] - min_lat) / (max_lat - min_lat) * R).astype(int)
    df['grid_col'] = df['grid_col'].clip(0, C-1)
    df['grid_row'] = df['grid_row'].clip(0, R-1)
    daily_grid_major = (
        df
        .groupby(["date", "grid_row", "grid_col", category_col])
        .size()
        .reset_index(name="count")
    )
    return daily_grid_major


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, required=True, help="Geocoded CSV or Excel records")
    p.add_argument("--boundary", type=Path, required=True, help="Original GeoJSON boundary file (e.g., XXXX.json) in the same coordinate system as the points")
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    df = pd.read_csv(args.input) if args.input.suffix.lower() == ".csv" else pd.read_excel(args.input)
    required = {lon_col, lat_col, category_col, time_col}
    if not required.issubset(df.columns):
        raise ValueError(f"Missing columns: {required - set(df.columns)}")
    df = read_and_clean(df)
    with args.boundary.open(encoding="utf-8") as f:
        geojson = json.load(f)
    polygons = [shape(feature["geometry"]) for feature in geojson["features"]]
    valid = df.loc[df.apply(lambda row: any(polygon.contains(Point(row[lon_col], row[lat_col]))
                                           for polygon in polygons), axis=1)].copy()
    if valid.empty:
        raise ValueError("No records within the boundary; verify region and coordinate system")
    min_lon, max_lon = valid[lon_col].min(), valid[lon_col].max()
    min_lat, max_lat = valid[lat_col].min(), valid[lat_col].max()
    if min_lon == max_lon or min_lat == max_lat:
        raise ValueError("Degenerate observed coordinate extent")
    daily = generate_daily_grid(valid, min_lon, max_lon, min_lat, max_lat)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    daily.to_csv(args.output, index=False, encoding="utf-8-sig")
    metadata = dict(rows_after_date_coordinate_cleaning=len(df), rows_inside_boundary=len(valid),
                    min_lon=float(min_lon), max_lon=float(max_lon), min_lat=float(min_lat), max_lat=float(max_lat),
                    grid_h=R, grid_w=C)
    args.output.with_suffix(".grid.json").write_text(json.dumps(metadata, indent=2)+"\n")
    print(f"[DONE] {len(valid)}/{len(df)} records inside boundary; {len(daily)} daily grid rows")

if __name__ == "__main__":
    main()
