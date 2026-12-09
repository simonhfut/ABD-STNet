"""HF record filtering and geocoding, adapted from the historical HF scripts.

Input columns must be standardized locally; actual address values must remain
unchanged. The API key is read from the environment and is not saved by this script.
"""
import argparse
import os
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import pandas as pd
import requests

STREET_COL = "street"
LOCATION_COLS = ["street", "road", "location", "manual_location", "precise_location"]
LOCATION_PRIORITY = ["location", "manual_location", "precise_location", "road", "street"]
# Preserve the historical missing-location marker by its Unicode code point.
INVALID_LOCATION_VALUES = {"", chr(0x65e0), "nan", "none", "null", "nat", "<na>", "[]"}


def read_table(path):
    if path.suffix.lower() == ".csv":
        return pd.read_csv(path, encoding="utf-8-sig")
    return pd.read_excel(path)

def validate_columns(df: pd.DataFrame, cols: Tuple[str, ...], dataset_name: str) -> None:
    missing = [col for col in cols if col not in df.columns]
    if missing:
        raise ValueError(f"{dataset_name} missing required columns: {missing}")

def filter_hf(df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, int]]:
    validate_columns(df, (STREET_COL,), "HF")
    raw_rows = len(df)
    street = df[STREET_COL].astype("string").str.strip()
    keep_mask = street.notna() & (street != "") & (street != "[]")
    filtered = df.loc[keep_mask].copy()
    stats = {
        "raw_rows": int(raw_rows),
        "kept_rows": int(len(filtered)),
        "removed_rows": int(raw_rows - len(filtered)),
        "removed_blank_or_empty_array_street_rows": int(raw_rows - len(filtered)),
    }
    return filtered, stats

def format_duration(seconds: float) -> str:
    seconds = max(0, int(seconds))
    hours, remainder = divmod(seconds, 3600)
    minutes, seconds = divmod(remainder, 60)
    if hours:
        return f"{hours}h{minutes:02d}m{seconds:02d}s"
    if minutes:
        return f"{minutes}m{seconds:02d}s"
    return f"{seconds}s"

def normalize_text(value: object) -> str:
    text = str(value).strip()
    if text.lower() in INVALID_LOCATION_VALUES:
        return ""
    return text

def clean_location_columns(df: pd.DataFrame) -> pd.DataFrame:
    cleaned = df.copy()
    for col in LOCATION_COLS:
        if col not in cleaned.columns:
            cleaned[col] = ""
        cleaned[col] = cleaned[col].map(normalize_text)
    return cleaned

def choose_location(row: pd.Series) -> str:
    for col in LOCATION_PRIORITY:
        value = normalize_text(row.get(col, ""))
        if value:
            return value
    return ""

def build_address(row: pd.Series, province: str, city: str, district: str) -> str:
    loc = choose_location(row)
    street = normalize_text(row.get("street", ""))

    if not loc:
        return ""

    if any(x and x in loc for x in [province, city, district]):
        return loc

    if street and street not in loc:
        return f"{province}{city}{district}{street}{loc}"

    return f"{province}{city}{district}{loc}"

def amap_geocode(address: str, amap_key: str, city: str, timeout: int) -> Dict[str, Optional[object]]:
    if not address:
        return {
            "lon": None,
            "lat": None,
            "formatted_address": "",
            "geocode_level": "",
            "geocode_district": "",
            "geocode_status": "empty_address",
        }

    url = "https://restapi.amap.com/v3/geocode/geo"
    params = {
        "key": amap_key,
        "address": address,
        "city": city,
        "output": "JSON",
    }

    try:
        response = requests.get(url, params=params, timeout=timeout)
        response.raise_for_status()
        data = response.json()

        if data.get("status") == "1" and int(data.get("count", 0)) > 0:
            geo = data["geocodes"][0]
            lon, lat = geo["location"].split(",")
            return {
                "lon": float(lon),
                "lat": float(lat),
                "formatted_address": geo.get("formatted_address", ""),
                "geocode_level": geo.get("level", ""),
                "geocode_district": geo.get("district", ""),
                "geocode_status": "success",
            }

        return {
            "lon": None,
            "lat": None,
            "formatted_address": "",
            "geocode_level": "",
            "geocode_district": "",
            "geocode_status": "not_found",
        }
    except Exception as exc:
        return {
            "lon": None,
            "lat": None,
            "formatted_address": "",
            "geocode_level": "",
            "geocode_district": "",
            "geocode_status": f"error: {type(exc).__name__}",
        }

def load_cache(cache_path: Optional[Path]) -> pd.DataFrame:
    if cache_path is None or not cache_path.exists():
        return pd.DataFrame()
    cache_df = pd.read_csv(cache_path, encoding="utf-8-sig")
    if "address_for_geocode" not in cache_df.columns:
        raise ValueError(f"Cache file missing address_for_geocode column: {cache_path}")
    return cache_df.drop_duplicates(subset=["address_for_geocode"], keep="last")

def save_cache(cache_path: Optional[Path], rows: List[Dict[str, Optional[object]]]) -> None:
    if cache_path is None or not rows:
        return
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_df = pd.DataFrame(rows).drop_duplicates(subset=["address_for_geocode"], keep="last")
    cache_df.to_csv(cache_path, index=False, encoding="utf-8-sig")

def geocode_dataframe(
    df: pd.DataFrame,
    amap_key: str,
    province: str,
    city: str,
    district: str,
    timeout: int,
    sleep_seconds: float,
    progress_every: int,
    limit: Optional[int],
    cache_path: Optional[Path],
) -> pd.DataFrame:
    df = clean_location_columns(df)
    df["address_for_geocode"] = df.apply(
        lambda row: build_address(row, province=province, city=city, district=district),
        axis=1,
    )

    unique_addr = df[["address_for_geocode"]].drop_duplicates().copy()
    if limit is not None and limit > 0:
        unique_addr = unique_addr.head(limit).copy()
    addresses = unique_addr["address_for_geocode"].tolist()

    cache_df = load_cache(cache_path)
    cache_rows: List[Dict[str, Optional[object]]] = cache_df.to_dict("records") if not cache_df.empty else []
    cached_by_address = {
        str(row["address_for_geocode"]): row
        for row in cache_rows
        if pd.notna(row.get("address_for_geocode"))
    }

    total = len(addresses)
    empty_address_count = sum(1 for address in addresses if not address)
    cache_hit_count = sum(1 for address in addresses if address in cached_by_address)
    api_request_count = sum(1 for address in addresses if address and address not in cached_by_address)
    print(f"[INFO] total rows={len(df)}", flush=True)
    print(f"[INFO] unique addresses before API calls={total}", flush=True)
    print(f"[INFO] empty unique addresses={empty_address_count}", flush=True)
    print(f"[INFO] cache hits={cache_hit_count}", flush=True)
    print(f"[INFO] API calls needed={api_request_count}", flush=True)
    if api_request_count > 10000:
        print("[WARN] API calls are high; keep cache enabled so interrupted runs can resume.", flush=True)

    results: List[Dict[str, Optional[object]]] = []
    started_at = time.time()
    for index, address in enumerate(addresses, start=1):
        if address in cached_by_address:
            result = dict(cached_by_address[address])
            result.pop("address_for_geocode", None)
        else:
            result = amap_geocode(address, amap_key=amap_key, city=city, timeout=timeout)
            cache_row = {"address_for_geocode": address, **result}
            cached_by_address[address] = cache_row
            cache_rows.append(cache_row)

        results.append(result)

        if progress_every > 0 and (index == 1 or index % progress_every == 0 or index == total):
            elapsed = time.time() - started_at
            rate = index / elapsed if elapsed > 0 else 0
            remaining = (total - index) / rate if rate > 0 else 0
            print(
                f"[INFO] geocoded {index}/{total} | "
                f"elapsed={format_duration(elapsed)} | "
                f"rate={rate:.2f}/s | "
                f"eta={format_duration(remaining)}",
                flush=True,
            )
            save_cache(cache_path, cache_rows)

        if sleep_seconds > 0 and index < len(addresses):
            time.sleep(sleep_seconds)

    save_cache(cache_path, cache_rows)
    geo_df = pd.concat(
        [unique_addr.reset_index(drop=True), pd.DataFrame(results)],
        axis=1,
    )
    return df.merge(geo_df, on="address_for_geocode", how="left")

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--province", required=True)
    p.add_argument("--city", required=True)
    p.add_argument("--district", required=True)
    p.add_argument("--cache", type=Path, default=Path("data/private/hf_geocode_cache.csv"))
    p.add_argument("--timeout", type=int, default=3)
    p.add_argument("--sleep", type=float, default=0)
    p.add_argument("--progress-every", type=int, default=100)
    p.add_argument("--export-addresses", type=Path, help="Export unique addresses locally without calling the API")
    args = p.parse_args()
    df = read_table(args.input)
    validate_columns(df, ("accepted_at", "street", "category"), "HF")
    df, stats = filter_hf(df)
    print(f"[FILTER] {stats}")
    if df.empty:
        raise ValueError("No records after HF street filtering")
    if args.export_addresses:
        normalized = clean_location_columns(df)
        addresses = normalized.apply(lambda row: build_address(row, args.province, args.city, args.district), axis=1)
        unique = addresses.drop_duplicates().loc[lambda x: x != ""]
        args.export_addresses.parent.mkdir(parents=True, exist_ok=True)
        unique.to_frame("address_for_geocode").to_csv(args.export_addresses, index=False, encoding="utf-8-sig")
        print(f"[DONE] Exported {len(unique)} unique addresses locally; no API calls")
        return
    key = os.getenv("AMAP_KEY")
    if not key:
        p.error("Set AMAP_KEY in the environment before geocoding")
    result = geocode_dataframe(df, key, args.province, args.city, args.district,
                               args.timeout, args.sleep, args.progress_every, None, args.cache)
    # Amap outputs GCJ-02 coordinates. Match the grid input field names.
    result = result.rename(columns={"lon": "longitude", "lat": "latitude"})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(args.output, index=False, encoding="utf-8-sig")
    print(f"[DONE] Saved {len(result)} records to the private output path")

if __name__ == "__main__":
    main()
