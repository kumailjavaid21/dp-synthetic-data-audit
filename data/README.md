# Public data and local preprocessing

Only aggregate results, sufficient class counts and experiment ledgers are
distributed here. Public individual records and generator releases stay out of
Git. The download helper uses Python's standard library and writes ZIPs into
the ignored `data/raw/` directory:

```sh
python scripts/download_public_data.py --list
python scripts/download_public_data.py --dataset acs2018_ca
python scripts/download_public_data.py --dataset adult
python scripts/download_public_data.py --dataset bank
python scripts/download_public_data.py --dataset dropout
python scripts/download_public_data.py --dataset heart
python scripts/download_public_data.py --dataset oulad
```

The helper refuses to overwrite an existing download and reports its SHA-256.
Downloading and preprocessing are separate steps; do not substitute an
unprocessed archive for a scored research artifact.

| Dataset | Official source | File/variant used and preprocessing source |
| --- | --- | --- |
| ACS | [Census 2018 PUMS access](https://www.census.gov/programs-surveys/acs/microdata/access.2018.html), [California person ZIP](https://www2.census.gov/programs-surveys/acs/data/pums/2018/1-Year/csv_pca.zip) | California, 2018, one-year person sample; the ZIP contains `psam_p06.csv`. The small-grid ACSEmployment transform is in `dp_tabaudit/datasets/_fetch_scripts/fetch_acs_pums.py` (uses folktables). The census-scale, package-free transform and fixed nested-size preparation are in `scripts/phase9/phase9_t2_data.py`. These are different evaluation cohorts. |
| Adult | [UCI Adult](https://archive.ics.uci.edu/dataset/2/adult) | Original `adult.data` and `adult.test`; preparation in `dp_tabaudit/datasets/_fetch_scripts/fetch_uci_adult.py`. |
| Bank Marketing | [UCI Bank Marketing](https://archive.ics.uci.edu/dataset/222/bank+marketing) | `bank-additional/bank-additional-full.csv`, semicolon separated; may be inside `bank-additional.zip`. Preparation in `dp_tabaudit/datasets/_fetch_scripts/fetch_uci_bank_marketing.py`; do not replace with `bank-full.csv`. |
| Dropout | [UCI Predict Students' Dropout and Academic Success](https://archive.ics.uci.edu/dataset/697/predict+students+dropout+and+academic+success) | `data.csv`; retain original field spelling, including `Nacionality`. Dataset wrapper `dp_tabaudit/datasets/uci_dropout.py` expects the historical processed `D` cohort. |
| Heart Disease | [UCI Heart Disease](https://archive.ics.uci.edu/dataset/45/heart+disease) | `processed.cleveland.data`; preparation in `dp_tabaudit/datasets/_fetch_scripts/fetch_uci_heart_disease.py`. This audit uses Cleveland, not a concatenation of all source databases. |
| OULAD | [UCI OULAD mirror](https://archive.ics.uci.edu/dataset/349/open+university+learning+analytics+dataset), [Open University project](https://research.stem.open.ac.uk/ouanalyse/) | Keep the original linked tables, including `studentInfo.csv`. The historical processed `B` cohort and its public QI/target definitions are referenced by `dp_tabaudit/datasets/oulad.py` and the recovered scripts under `scripts/v3_revision/from_phase4_session/`. |

For ACS, Adult, Bank and Heart, the existing fetch/preprocess entrypoints can be
run as modules, for example
`python -m dp_tabaudit.datasets._fetch_scripts.fetch_uci_adult`.
ACS additionally requires the optional folktables dependency. OULAD and Dropout
use the archived study's processed schemas; raw downloads alone do not recreate
those schemas or guarantee the original splits. Full historical reruns also
need the scored prediction/release caches referenced by the archived scripts.
Those record-level artifacts are deliberately not published. The exact-null
smoke replay instead uses the sufficient counts in `results/phase9/`.

See [ledger.md](ledger.md) for release-level and target-level denominators.
Respect the original providers' data terms and cite their dataset pages when
using the records. No raw downloads were made as part of this repository update.
