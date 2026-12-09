# Neural-network run

Preliminary real-data run; cleaning decisions must match the group.

- Run: `20261209T023725758818_Jaxon_Hill`
- Data signature: `0a5147358d527608aac6f2ac3608570cb37126afdff53119d29deb6dba9b4050`
- Best epoch: 17
- Selected global threshold: 0.2
- Training macro-F1: 0.3028
- Validation macro-F1: 0.2723
- Validation micro-F1: 0.4772
- Neural fit/evaluation/checkpoint time: 10.02 seconds
- Validation end-to-end prediction time: 0.05 seconds
- Supplied split membership is retained.
- Review duplicate/overlap audit before treating results as final.

## Files for teammates

- Evaluation: result ZIP, threshold table, per-emotion tables, error examples, and timings.
- Linear comparison: mlp_reduced_*.npz with X, Y, IDs, labels, and data signature.
- Dashboard: matching *_live.joblib, result ZIP, preprocessing, and checkpoint.
- Report/presentation: loss PNG/HTML, history CSV, metrics, and this summary.

## Shared preprocessing

Shawyan's exact fitted TF-IDF/SVD/scaler and supplied reduced arrays were reused without refitting.
Missing text and labels were recovered by comment ID and the complete data signature was verified.
Text cleaning: whitespace normalization; case preserved; TF-IDF lowercases internally.
Validation feature replay maximum error: 0.0.
Artifact hashes and verification details are in mlp_preprocessing_provenance.json.

Test performance was not evaluated; FINAL_TEST remained False.
