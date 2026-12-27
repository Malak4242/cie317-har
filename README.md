# CIE 317: Human activity recognition from a phone in the pocket

Our project recognises six activities from phone motion with a random forest trained on [MotionSense](https://www.kaggle.com/datasets/malekzadeh/motionsense-dataset). We then test it on our own recordings and run an adaptation experiment.

## Results

| Test | Macro F1 | Accuracy |
|---|---|---|
| MotionSense, 5-fold cross-validation split by participant | 0.929 | 0.941 |
| Frozen model on all four local participants | 0.649 | 0.652 |
| Frozen model on the reserved participants (P3, P4) | 0.763 | 0.773 |
| Adapted model (P1 and P2 added) on P3 and P4 | 0.756 | 0.769 |

## Activity labels

| Label | Activity |
|---|---|
| `wlk` | walking |
| `jog` | jogging |
| `ups` | walking upstairs |
| `dws` | walking downstairs |
| `sit` | sitting |
| `std` | standing |

## Files

| File | What it is |
|---|---|
| `starter_notebook.ipynb` | The whole project, sections 1 to 9 |
| `har.py` | Labels, loading, windows, feature sets, saving, prediction and measurements |
| `convert_sensorlogger.py`, `convert_clean.py` | Sensor Logger export to MotionSense format |
| `RECORDING_GUIDE.md` | How the recordings were made |
| `requirements.txt` | Python packages |

The recordings, models and results are in the submitted Drive folder: `recordings/`, `artifacts/`, `results/`.

- `artifacts/phase1_model_v2.joblib`: frozen Phase 1 model (features `movement_v2`)
- `artifacts/adapted_model.joblib`: Phase 1 data plus P1 and P2

## Reproduce the results

1. `pip install -r requirements.txt`
2. Put the `A_DeviceMotion_data` folder of MotionSense inside `MotionSense/`, the phone recordings inside `recordings/`, and the saved models inside `artifacts/`.
3. Run `starter_notebook.ipynb` from top to bottom. For Phase 2 only, run the first setup cells, then everything from the cell marked **QUICK START** in section 6.

Section 6a of the notebook prepares the recordings. It cuts recordings with logging gaps into continuous parts and rotates the data of a phone that was upside down in the pocket. The originals are not changed, and every fix is listed in `results/data_quality_notes.csv`.

## Predict on new recordings

```
python convert_clean.py recordings --out converted --overwrite
python har.py artifacts/adapted_model.joblib converted results/predictions.csv
```

Add `--proba` to also save the probabilities. File names must look like `wlk_T03P1_S1.zip`. These two commands do not apply the fixes from section 6a.

AI assistance was used and is described in the report.
