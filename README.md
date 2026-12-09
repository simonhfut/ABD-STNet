# ABD-STNet

Adaptive Baseline-Deviation Spatio-Temporal Network for urban event count forecasting.

This repository provides the ABD-STNet implementation, preprocessing utilities, training and auxiliary-loss computation, evaluation, and experimental configurations.

## Installation

Python 3.10+ is required. Install the dependencies from the repository root:

```bash
python -m pip install -r requirements.txt
```

For GPU training, use a PyTorch build compatible with your CUDA environment.

## Datasets

| Dataset | Grid size | Days | Categories |
| --- | --- | ---: | ---: |
| CD-Event | 8 x 8 | 1096 | 6 |
| HF-Event | 8 x 8 | 424 | 5 |
| CHI | 14 x 12 | 731 | 4 |

CD-Event and HF-Event follow the same preprocessing procedure, with HF-Event provided as a representative implementation. CHI contains geographical coordinates and can proceed directly to spatial grid assignment. All datasets use daily event counts, zero filling, 14-day input windows, one-day prediction targets, and chronological splits. The training/validation pool and test set follow a 7:1 temporal split, with the last 30 windows of the former reserved for validation.

### Preprocessing

The HF example includes record filtering, address geocoding, spatial filtering, grid assignment, and tensor construction. Prepare local input records with English column names: `accepted_at`, `category`, `street`, and optional address fields (`road`, `location`, `manual_location`, `precise_location`). Retain original address values and category membership.

Set the `AMAP_KEY`, `HF_PROVINCE`, `HF_CITY`, and `HF_DISTRICT` environment variables locally. Skip geocoding if original coordinates are available; use the column names `longitude` and `latitude`.

Replace `XXXX.json` with the study-area GeoJSON boundary (FeatureCollection), using the same coordinate system as the event locations.

### Input layout

```text
data/processed/
  CD_3Y/
    date_index.csv
    Consumer Disputes/
      X_train.npy, Y_train.npy
      X_val.npy,   Y_val.npy
      X_test.npy,  Y_test.npy
  HF/
  CHI/
```

Use English category folder names, raw nonnegative counts, input arrays of shape `[samples,H,W,14]` or `[samples,14,H,W]`, and targets of shape `[samples,H,W]`. Supply `date_index.csv` with a `date` column containing the complete consecutive calendar dates, including the initial history window, for correct weekday alignment.

## Training and evaluation

The model, training objective (including baseline and hotspot auxiliary losses), checkpoint selection, and evaluation are implemented in `train.py`.

## Data and code availability

The repository includes the main ABD-STNet implementation. Use authorized local data and the original dataset-specific preprocessing settings.