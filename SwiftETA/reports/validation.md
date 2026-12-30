# Validation

- rush_hour: PASS
- weekend: PASS
- interaction: PASS
- leakage_heuristic: PASS
- baseline: PASS
- linear: PASS
- forest: PASS

Training-only CV, disjoint random split, fold-fitted preprocessing, excluded target and identifier, and model reload equivalence verified. PDF guide extraction unavailable; starter notebook and START-HERE were inspected.

- Pytest: 7 passed, 0 failed, 0 skipped.
- Notebook: 25 executed code cells, no error outputs.
- Source CSV SHA-256 matches the original kit file.
- Reference MAE: baseline 8.56, linear 4.80, forest 5.17 minutes (starter rounding).
