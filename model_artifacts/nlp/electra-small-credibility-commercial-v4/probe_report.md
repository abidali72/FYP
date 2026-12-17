# Verification Probe Report: `electra-small-credibility-commercial-v4` v`4.0.0`

- **Calibrated**: `True` (temperature=`1.44`)
- **Confidence Threshold**: `0.5`
- **Decisive & Correct**: `5/7`
- **Uncertain**: `0/7`

| Case | Expected | Predicted | Verdict | Risk | Confidence | Latency | Pass |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `fake_1_cancer_hoax` | `potentially_fake` | `reliable` | `potentially_reliable` | `0.1653` | `0.6694` | 758.0 ms | no |
| `fake_2_bank_biometric_hoax` | `potentially_fake` | `fake` | `potentially_fake` | `0.7811` | `0.5622` | 56.7 ms | YES |
| `fake_3_free_energy_hoax` | `potentially_fake` | `reliable` | `potentially_reliable` | `0.164` | `0.672` | 56.5 ms | no |
| `true_1_wmo_climate_report` | `potentially_reliable` | `reliable` | `potentially_reliable` | `0.1693` | `0.6614` | 60.8 ms | YES |
| `true_2_statscan_labor_survey` | `potentially_reliable` | `reliable` | `potentially_reliable` | `0.1843` | `0.6314` | 60.4 ms | YES |
| `true_3_zurich_water_utility` | `potentially_reliable` | `reliable` | `potentially_reliable` | `0.1721` | `0.6558` | 52.0 ms | YES |
| `true_4_geneva_rail_inspection` | `potentially_reliable` | `reliable` | `potentially_reliable` | `0.2399` | `0.5202` | 51.4 ms | YES |
