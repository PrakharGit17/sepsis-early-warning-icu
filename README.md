# Sepsis Early Warning from ICU Vital Signs

Hourly sepsis-risk prediction on ICU time-series (PhysioNet/CinC Challenge 2019 format) with **XGBoost, GRU and LSTM**,
Challenge **utility score**, lead-time / alarm-burden analysis, external-hospital test and a **Streamlit ICU dashboard**.

## Quick start (Mac)
```bash
cd sepsis_project
python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt
bash run_all.sh          # trains everything, builds the report, opens the dashboard
```
Or step by step:
```bash
python3 src/make_synthetic_data.py   # only if you have no real data (creates data/training_setA, training_setB)
python3 src/train.py                 # ~1 minute; writes results/, artifacts/
python3 src/make_report.py           # writes report/Sepsis_Early_Warning_Report.docx
streamlit run app.py                 # dashboard at http://localhost:8501
```

## Using the REAL PhysioNet data
1. Download from https://physionet.org/content/challenge-2019/1.0.0/ (free). Put the `.psv` files in
   `data/training_setA/` and `data/training_setB/` (delete the synthetic `.psv` files first).
2. `python3 src/train.py --data_source physionet` (add `--max_patients 5000` for a faster run), then `python3 src/make_report.py`.
   All tables, figures and the report update automatically.

## Layout
| Path | Purpose |
|---|---|
| `src/make_synthetic_data.py` | offline stand-in cohort in the exact PhysioNet file format |
| `src/data.py`, `src/features.py` | loading, patient-level split, causal feature engineering |
| `src/sequence_models.py` | causal GRU / LSTM (PyTorch) |
| `src/utility.py`, `src/evaluate.py` | official-style utility score, AUROC/AUPRC, lead time, alarm burden |
| `src/train.py` | full experiment |
| `src/make_report.py` | builds the Word/Pages report |
| `app.py` | dashboard |
| `results/`, `report/`, `artifacts/` | outputs |

Research prototype - not a medical device.
