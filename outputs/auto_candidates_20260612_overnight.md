# Overnight auto-screen (2026-06-12)

6 new 3-seed eval configs on crossview base. Full pipeline: `test_env/run_overnight.ps1`.

| eval | TEST_mF1 | sharp |
| --- | --- | --- |
| cv_pure | 0.9317 | 0.031 |
| cv_sslw07 | 0.9317 | 0.031 |
| cv_negratio3 | 0.9317 | 0.031 |
| cv_ssltemp015 | 0.9317 | 0.031 |
| cv_crossview7_dump | 0.9317 | 0.031 |
| cv_sslw5_dump | 0.9317 | 0.031 |

Kaggle CSVs: `auto_cv_pure.csv`, `auto_cv_sslw07.csv`, `auto_cv_negratio3.csv`, `auto_cv_ssltemp015.csv`, `auto_v20_champion.csv`.
Blend (fix threshold): `auto_cv_pool2.csv`, `auto_cv_v20_xview_logit.csv`.
