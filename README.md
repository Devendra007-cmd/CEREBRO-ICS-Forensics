# CEREBRO: ICS Cyber-Physical Forensic Investigation

Research companion for **CEREBRO: A Cyber-Physical Forensic Investigation Framework for Industrial Control Systems Using Modbus/TCP Analysis and Machine Learning**.

Manuscript authors: Devendra Uikey, H. Shabaz and Aman Kumar Verma.

## Scope

This is a **partial research-source release**, not a complete deployable CEREBRO platform. It contains the original platform modules supplied by the author and the separate process-telemetry evaluation script with its archived outputs. The experiment evaluates Isolation Forest, a PyTorch LSTM predictor, equal-weight fusion and a robust median/IQR threshold baseline. It does not validate the complete Modbus/TCP forensic pipeline.

## Reproduce the telemetry experiment

Use a Python environment compatible with PyTorch 2.10.0 and the listed dependencies.

```bash
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# Linux/macOS: source .venv/bin/activate
python -m pip install -r requirements.txt
python cerebro_evaluation.py
```

Before running the last command, obtain the exact authorised input files `normal.csv` and `attack.csv` and put them beside `cerebro_evaluation.py`. Required columns include `Timestamp`, `Normal/Attack` and the original process variables. Timestamps must match the format `%d/%m/%Y %I:%M:%S %p`. Dataset provenance and redistribution rights must be confirmed by the authors; no datasets are distributed here. See `DATA.md` for file fingerprints and details.

The script removes duplicate rows, partitions normal observations before 28 December 2015 chronologically (80/20), and tests on remaining normal and attack records. Training-only scaling and normal validation thresholds are used. Both models operate on process telemetry; they are not trained on packet fields. The script writes `cerebro_results.json` and `cerebro_lstm.pt` in its own directory, overwriting existing files of those names. Preserve the archived JSON before rerunning.

The original run recorded PyTorch 2.10.0+cpu; exact versions of the other packages and original hardware are not recorded in the supplied result file. Results may vary across environments.

## Archived results

| Method | Accuracy (%) | Precision (%) | Recall (%) | F1 (%) | FPR (%) |
|---|---:|---:|---:|---:|---:|
| Robust threshold | 82.78 | 37.27 | 77.86 | 50.41 | 16.60 |
| Isolation Forest | 93.17 | 71.54 | 65.10 | 68.17 | 3.28 |
| LSTM predictor | 93.39 | 72.54 | 66.25 | 69.25 | 3.18 |
| Hybrid | 94.05 | 79.70 | 63.21 | 70.51 | 2.04 |

The archived JSON includes confusion matrices, thresholds, bootstrap intervals and 35 contiguous attack-labelled intervals (not independently verified attack scenario identities). Fifteen intervals were detected. Delay is measured only for detected intervals.

## Original platform excerpts

- `backend/causality_engine.py`: rule-based semantic gap analysis with 120-second search windows and up to five samples on each side.
- `backend/lstm_detector.py`: TensorFlow/Keras autoencoder class and statistical fallback. The supplied detection/validation paths do not implement full LSTM inference.
- `backend/parsers/modbus_parser.py`: original Modbus/TCP parsing logic, transcribed from supplied code.
- `backend/chain_of_custody.py`: SHA-256 record hashing, Merkle tree utilities and stored-hash comparison.
- `backend/config.py`: new environment-variable configuration shim for release packaging.

The platform excerpts require the original database schema and other integration files not supplied in this release. They have not been end-to-end tested here. `requirements-platform.txt` lists their dependencies separately from the research experiment. Use only authorised laboratory traffic.

## Limitations

The PCAP sample, datasets, trained weights, full frontend and database are not distributed. No independent causal-link accuracy, timeline completeness, WADI-only metrics, constrained-hardware benchmark or adversarial robustness results are claimed. The parser does not preserve original packet timestamps in its offline records. Missing sensor measurements can bias the semantic deviation score, and minimum-change rules are not enforced. Stored hashes do not establish legal admissibility or independently authenticate the entire evidence history.

## Citation and licensing

Cite the manuscript using its final publication details once available. This package does not assign a software licence on the authors' behalf. Before publishing, confirm permission from the relevant copyright holders and choose an appropriate licence. Public visibility alone does not grant reuse rights.
