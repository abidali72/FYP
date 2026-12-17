# Verification Probe Report: `tinybert-4l-credibility-v3-4` v`3.4.0`

- **Calibrated**: `True` (temperature=`1.4`)
- **Confidence Threshold**: `0.5`
- **Decisive & Correct**: `5/7`
- **Uncertain**: `2/7`

| Case | Expected | Predicted | Verdict | Risk | Confidence | Latency | Pass |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `fake_1_cancer_hoax` | `potentially_fake` | `fake` | `potentially_fake` | `0.9307` | `0.8614` | 305.4 ms | YES |
| `fake_2_bank_biometric_hoax` | `potentially_fake` | `fake` | `uncertain` | `0.7388` | `0.4776` | 40.7 ms | no |
| `fake_3_free_energy_hoax` | `potentially_fake` | `fake` | `potentially_fake` | `0.8665` | `0.733` | 33.7 ms | YES |
| `true_1_wmo_climate_report` | `potentially_reliable` | `reliable` | `uncertain` | `0.2841` | `0.4318` | 35.9 ms | no |
| `true_2_statscan_labor_survey` | `potentially_reliable` | `reliable` | `potentially_reliable` | `0.1292` | `0.7416` | 47.5 ms | YES |
| `true_3_zurich_water_utility` | `potentially_reliable` | `reliable` | `potentially_reliable` | `0.0707` | `0.8586` | 26.1 ms | YES |
| `true_4_geneva_rail_inspection` | `potentially_reliable` | `reliable` | `potentially_reliable` | `0.0835` | `0.833` | 31.2 ms | YES |
