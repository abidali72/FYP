# Verification Probe Report: `electra-small-credibility-commercial-v5-1` v`5.1.0`

- **Calibrated**: `True` (temperature=`1.32`)
- **Confidence Threshold**: `0.5`
- **Decisive & Correct**: `3/7`
- **Uncertain**: `3/7`

| Case | Expected | Predicted | Verdict | Risk | Confidence | Latency | Pass |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `fake_1_cancer_hoax` | `potentially_fake` | `fake` | `potentially_fake` | `0.9063` | `0.8126` | 387.3 ms | YES |
| `fake_2_bank_biometric_hoax` | `potentially_fake` | `fake` | `potentially_fake` | `0.8864` | `0.7728` | 29.2 ms | YES |
| `fake_3_free_energy_hoax` | `potentially_fake` | `fake` | `potentially_fake` | `0.9056` | `0.8112` | 28.0 ms | YES |
| `true_1_wmo_climate_report` | `potentially_reliable` | `reliable` | `uncertain` | `0.3899` | `0.2202` | 27.5 ms | no |
| `true_2_statscan_labor_survey` | `potentially_reliable` | `reliable` | `uncertain` | `0.2963` | `0.4074` | 32.9 ms | no |
| `true_3_zurich_water_utility` | `potentially_reliable` | `fake` | `uncertain` | `0.6813` | `0.3626` | 35.0 ms | no |
| `true_4_geneva_rail_inspection` | `potentially_reliable` | `fake` | `potentially_fake` | `0.7853` | `0.5706` | 31.1 ms | no |
