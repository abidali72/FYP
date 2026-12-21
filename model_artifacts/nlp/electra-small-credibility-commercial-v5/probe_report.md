# Verification Probe Report: `electra-small-credibility-commercial-v5` v`5.0.0`

- **Calibrated**: `True` (temperature=`1.1`)
- **Confidence Threshold**: `0.5`
- **Decisive & Correct**: `3/7`
- **Uncertain**: `3/7`

| Case | Expected | Predicted | Verdict | Risk | Confidence | Latency | Pass |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `fake_1_cancer_hoax` | `potentially_fake` | `fake` | `potentially_fake` | `0.9181` | `0.8362` | 323.2 ms | YES |
| `fake_2_bank_biometric_hoax` | `potentially_fake` | `fake` | `potentially_fake` | `0.8926` | `0.7852` | 32.6 ms | YES |
| `fake_3_free_energy_hoax` | `potentially_fake` | `fake` | `potentially_fake` | `0.9174` | `0.8348` | 24.5 ms | YES |
| `true_1_wmo_climate_report` | `potentially_reliable` | `fake` | `uncertain` | `0.5457` | `0.0914` | 23.7 ms | no |
| `true_2_statscan_labor_survey` | `potentially_reliable` | `reliable` | `uncertain` | `0.3885` | `0.223` | 22.9 ms | no |
| `true_3_zurich_water_utility` | `potentially_reliable` | `fake` | `uncertain` | `0.7439` | `0.4878` | 24.0 ms | no |
| `true_4_geneva_rail_inspection` | `potentially_reliable` | `fake` | `potentially_fake` | `0.8206` | `0.6412` | 22.9 ms | no |
