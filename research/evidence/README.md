# Initial measured evidence (2026-12-04)

`environment-local.json` is actual CLI hardware/package detection; `hardware-local.json` records read-only Windows hardware queries. The local Python environment supports CPU execution; CUDA and Colab were not run.

`software-tests.json` and `software-tests.txt` record 23 tests: 22 passed, 1 skipped for missing CUDA, no failures/errors. Dependency consistency and compilation passed. Synthetic software fixtures are not dataset or model results.

`sample-acquisition.json` records real Oxford sample and annotation provenance. The annotation archive was fully downloaded and matched the published MD5. `dataset-validation.json` checks official split metadata plus one image/trimap/head XML. Its `full_validation` is false. The complete image archive could not be reasonably downloaded at the observed server throughput and remains a blocker before training.

`smoke.json` records three separate CPU CLI processes for the real `boxer_16` input: checkpoint creation, resumed completion, and completed-run recognition. The checkpoint hash did not change. This randomly initialized network performed zero optimizer steps. No prediction quality or distribution-shift result is claimed.

`source-snapshot.json` fingerprints implementation/configuration/dependency files associated with these checks. The delivery commit identity is supplied in the final report and is also available from Git. Large inputs and checkpoints are intentionally excluded from Git. See `docs/licenses.md` for the discrepancy between older archive terms and the current dataset webpage, and the pending pretrained-artifact review.
