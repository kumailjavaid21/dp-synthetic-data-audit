"""mst_domain blocks for all 6 datasets — public-codebook level lists.

Each block is a dict that goes into meta["mst_domain"] for the corresponding
dataset. Used by the MST wrapper to construct a discrete `mbi.Domain` without
ever calling train.csv min/max or unique().

Schema:
    {
      "schema_version": 1,
      "source_citations": [<str>, ...],
      "attributes": {
        "<native_attr_name>": {
          "type": "categorical" | "ordinal" | "continuous",
          "levels": [...],              # categorical/ordinal: complete domain
            # OR
          "min": float, "max": float, "n_bins": int, "scheme": "equal_width",
          "forced_edges": [float, ...], # optional — Rule B with anchored modes
            # OR (heavy-tailed continuous — Rule A)
          "public_clamp": [float, float], "n_bins": int,
          "edges_source": "codebook" | "dp_released"
            | "dp_released_support" | "dp_released_sentinel_plus_quantile",
          "sentinel_value": float,      # Rule C only
          "sentinel_rho_fraction": float, # Rule C only
          "native_step": float,         # Rule D float-step support release
          "clamp_source": <citation str>,
          "ohe_prefix": <str>,          # categorical only when reuniting OHE
          "label": bool,                # true for the label column
        }, ...
      }
    }

PER-COLUMN-TYPE RULES (final, decided on intrinsic column nature):
  A — DP-quantile          (genuinely continuous, heavy-tailed)
  B — codebook equal-width (bounded continuous, smooth, no DP cost)
  C — sentinel + quantile  (>=90% mass on one documented sentinel)
  D — DP-released support  (discrete with date-dependent value set)
        OR documented ordinal levels for date-independent enumerable domains
"""
from __future__ import annotations
from typing import Dict, Any

# ---------------------------------------------------------------------------
# 1. acs_pums  —  PUMS 2018 1-Year Data Dictionary
# ---------------------------------------------------------------------------
ACS_PUMS = {
    "schema_version": 1,
    "source_citations": [
        "PUMS_Data_Dictionary_2018.pdf (US Census Bureau, ACS 2018 1-Year)",
        "Ding, Hardt, Miller & Schmidt (2021) NeurIPS — ACSEmployment task",
    ],
    "attributes": {
        # Rule B: PUMS publishes AGEP as integer age 0..99 (99 = top-code).
        "AGEP":     {"type": "continuous", "min": 0, "max": 99, "n_bins": 20,
                     "scheme": "equal_width", "edges_source": "codebook",
                     "clamp_source": "PUMS_Data_Dictionary_2018.pdf: AGEP integer years 0-99 with 99 as the documented Census top-code"},
        "SCHL":     {"type": "ordinal", "ohe_prefix": "SCHL_",
                     "levels": [str(i) for i in range(25)],
                     "edges_source": "codebook"},
        "MAR":      {"type": "categorical", "ohe_prefix": "MAR_",
                     "levels": ["1","2","3","4","5"], "edges_source": "codebook"},
        "RELP":     {"type": "categorical", "ohe_prefix": "RELP_",
                     "levels": [str(i) for i in range(18)], "edges_source": "codebook"},
        "DIS":      {"type": "categorical", "ohe_prefix": "DIS_",
                     "levels": ["1","2"], "edges_source": "codebook"},
        "ESP":      {"type": "categorical", "ohe_prefix": "ESP_",
                     "levels": [str(i) for i in range(9)], "edges_source": "codebook"},
        "CIT":      {"type": "categorical", "ohe_prefix": "CIT_",
                     "levels": ["1","2","3","4","5"], "edges_source": "codebook"},
        "MIG":      {"type": "categorical", "ohe_prefix": "MIG_",
                     "levels": ["0","1","2","3"], "edges_source": "codebook"},
        "MIL":      {"type": "categorical", "ohe_prefix": "MIL_",
                     "levels": ["0","1","2","3","4"], "edges_source": "codebook"},
        "ANC":      {"type": "categorical", "ohe_prefix": "ANC_",
                     "levels": ["1","2","3","4","8"],
                     "edges_source": "codebook"},
        "NATIVITY": {"type": "categorical", "ohe_prefix": "NATIVITY_",
                     "levels": ["1","2"], "edges_source": "codebook"},
        "DEAR":     {"type": "categorical", "ohe_prefix": "DEAR_",
                     "levels": ["1","2"], "edges_source": "codebook"},
        "DEYE":     {"type": "categorical", "ohe_prefix": "DEYE_",
                     "levels": ["1","2"], "edges_source": "codebook"},
        "DREM":     {"type": "categorical", "ohe_prefix": "DREM_",
                     "levels": ["0","1","2"], "edges_source": "codebook"},
        "SEX":      {"type": "categorical", "ohe_prefix": "SEX_",
                     "levels": ["1","2"], "edges_source": "codebook"},
        "RAC1P":    {"type": "categorical", "ohe_prefix": "RAC1P_",
                     "levels": [str(i) for i in range(1, 10)], "edges_source": "codebook"},
        "employed": {"type": "categorical", "levels": ["0","1"],
                     "edges_source": "codebook", "label": True},
    },
}

# ---------------------------------------------------------------------------
# 2. uci_adult  —  adult.names from UCI dataset 2
# ---------------------------------------------------------------------------
UCI_ADULT = {
    "schema_version": 1,
    "source_citations": [
        "adult.names (UCI Machine Learning Repository, dataset id 2)",
        "Adult dataset Variables Table at archive.ics.uci.edu/dataset/2/adult",
        "CPS Technical Paper TP-66 Appendix C (fnlwgt methodology); CPS hours-per-week top-code 99",
    ],
    "attributes": {
        # Rule B
        "age":            {"type": "continuous", "min": 17, "max": 90, "n_bins": 20,
                           "scheme": "equal_width", "edges_source": "codebook",
                           "clamp_source": "UCI dataset id 2 Variables Table publishes integer age range 17-90 (CPS adult-frame lower bound 17 + Census top-code 90)"},
        # Rule A
        "fnlwgt":         {"type": "continuous", "edges_source": "dp_released",
                           "public_clamp": [0, 1_500_000], "n_bins": 20,
                           "clamp_source": "CPS Technical Paper TP-66 App. C documents fnlwgt as census sampling weight; 1.5M is a conservative public ceiling above documented census max."},
        "education-num":  {"type": "ordinal", "min": 1, "max": 16, "n_bins": 16,
                           "scheme": "equal_width", "edges_source": "codebook",
                           "clamp_source": "adult.names: one-to-one mapping to 'education' levels Preschool=1 .. Doctorate=16"},
        # Rule C: zero = "no capital gain" sentinel (91.6% mass); released as
        # n_sentinel (rho/80) + DP-quantile on non-sentinel slice (rho_continuous).
        "capital-gain":   {"type": "continuous", "edges_source": "dp_released_sentinel_plus_quantile",
                           "public_clamp": [0, 99_999], "n_bins": 20,
                           "sentinel_value": 0, "sentinel_rho_fraction": 0.0125,
                           "clamp_source": "adult.names documents 99999 as the Census top-code for capital-gain; 0 = documented 'no capital gain' sentinel"},
        # Rule C: zero = "no capital loss" sentinel (95.3% mass)
        "capital-loss":   {"type": "continuous", "edges_source": "dp_released_sentinel_plus_quantile",
                           "public_clamp": [0, 4_356], "n_bins": 20,
                           "sentinel_value": 0, "sentinel_rho_fraction": 0.0125,
                           "clamp_source": "adult.names documents max observed capital-loss = 4356 (public dataset property); 0 = documented 'no capital loss' sentinel"},
        # Rule B with forced edge at 40 (the full-time-work mode, 47% of records)
        "hours-per-week": {"type": "continuous", "min": 1, "max": 99, "n_bins": 20,
                           "scheme": "equal_width", "edges_source": "codebook",
                           "forced_edges": [40],
                           "clamp_source": "CPS Technical Paper TP-66: hours-per-week top-coded at 99; positive-employment lower bound 1. Forced bin edge at 40 anchors the full-time-work mode (US BLS standard work week)."},
        "workclass": {"type": "categorical", "ohe_prefix": "workclass_",
                      "levels": ["Private","Self-emp-not-inc","Self-emp-inc","Federal-gov",
                                 "Local-gov","State-gov","Without-pay","Never-worked"],
                      "edges_source": "codebook"},
        "education": {"type": "categorical", "ohe_prefix": "education_",
                      "levels": ["Bachelors","Some-college","11th","HS-grad","Prof-school",
                                 "Assoc-acdm","Assoc-voc","9th","7th-8th","12th","Masters",
                                 "1st-4th","10th","Doctorate","5th-6th","Preschool"],
                      "edges_source": "codebook"},
        "marital-status": {"type": "categorical", "ohe_prefix": "marital-status_",
                           "levels": ["Married-civ-spouse","Divorced","Never-married","Separated",
                                      "Widowed","Married-spouse-absent","Married-AF-spouse"],
                           "edges_source": "codebook"},
        "occupation": {"type": "categorical", "ohe_prefix": "occupation_",
                       "levels": ["Tech-support","Craft-repair","Other-service","Sales",
                                  "Exec-managerial","Prof-specialty","Handlers-cleaners",
                                  "Machine-op-inspct","Adm-clerical","Farming-fishing",
                                  "Transport-moving","Priv-house-serv","Protective-serv",
                                  "Armed-Forces"],
                       "edges_source": "codebook"},
        "relationship": {"type": "categorical", "ohe_prefix": "relationship_",
                         "levels": ["Wife","Own-child","Husband","Not-in-family","Other-relative",
                                    "Unmarried"],
                         "edges_source": "codebook"},
        "race": {"type": "categorical", "ohe_prefix": "race_",
                 "levels": ["White","Asian-Pac-Islander","Amer-Indian-Eskimo","Other","Black"],
                 "edges_source": "codebook"},
        "sex": {"type": "categorical", "ohe_prefix": "sex_",
                "levels": ["Female","Male"], "edges_source": "codebook"},
        "native-country": {"type": "categorical", "ohe_prefix": "native-country_",
                           "levels": [
                               "United-States","Cambodia","England","Puerto-Rico","Canada",
                               "Germany","Outlying-US(Guam-USVI-etc)","India","Japan","Greece",
                               "South","China","Cuba","Iran","Honduras","Philippines","Italy",
                               "Poland","Jamaica","Vietnam","Mexico","Portugal","Ireland",
                               "France","Dominican-Republic","Laos","Ecuador","Taiwan","Haiti",
                               "Columbia","Hungary","Guatemala","Nicaragua","Scotland","Thailand",
                               "Yugoslavia","El-Salvador","Trinadad&Tobago","Peru","Hong",
                               "Holand-Netherlands"],
                           "edges_source": "codebook"},
        "income_high": {"type": "categorical", "levels": ["0","1"],
                        "edges_source": "codebook", "label": True},
    },
}

# ---------------------------------------------------------------------------
# 3. uci_bank_marketing  —  bank-additional-names.txt + BdP/INE quarterly series
# ---------------------------------------------------------------------------
UCI_BANK_MARKETING = {
    "schema_version": 1,
    "source_citations": [
        "bank-additional-names.txt (UCI Machine Learning Repository, dataset id 222)",
        "Moro, Cortez, Rita (2014) DSS — original Bank Marketing paper",
        "Banco de Portugal (BdP) quarterly statistics, dataset window 2008-2010",
    ],
    "attributes": {
        # Rule B
        "age":            {"type": "continuous", "min": 17, "max": 100, "n_bins": 20,
                           "scheme": "equal_width", "edges_source": "codebook",
                           "clamp_source": "bank-additional-names.txt: age (numeric, no explicit top-code); Banco de Portugal minor-account legal floor = 17. Upper bound 100 conservative public ceiling."},
        # Rule A
        "duration":       {"type": "continuous", "edges_source": "dp_released",
                           "public_clamp": [0, 5_000], "n_bins": 20,
                           "clamp_source": "Phone call duration in seconds; 5000s = 83min is a defensible public ceiling well above documented mean ~258s. No formal top-code in bank-additional-names.txt."},
        # Rule D: integer contact count, no documented public maximum -> DP-release support over [1,100].
        "campaign":       {"type": "categorical", "edges_source": "dp_released_support",
                           "public_clamp": [1, 100], "native_step": 1.0,
                           "support_rho_fraction": 0.025,
                           "clamp_source": "bank-additional-names.txt: campaign = number of contacts during this campaign (integer, no documented cap). Support DP-released over [1,100] integer at rho_support = rho_total/40."},
        # Rule D: integer past-contact count, no documented public cap -> DP-release.
        "previous":       {"type": "categorical", "edges_source": "dp_released_support",
                           "public_clamp": [0, 10], "native_step": 1.0,
                           "support_rho_fraction": 0.025,
                           "clamp_source": "bank-additional-names.txt: previous = number of contacts before this campaign (integer, no documented cap). Support DP-released over [0,10] integer."},
        # Rule D: discrete BdP quarterly employment-variation-rate (value set is sampling-date-dependent).
        "emp.var.rate":   {"type": "categorical", "edges_source": "dp_released_support",
                           "public_clamp": [-3.5, 1.5], "native_step": 0.1,
                           "support_rho_fraction": 0.025,
                           "clamp_source": "Banco de Portugal employment variation rate (quarterly); GFC-era envelope -3.5 to 1.5. Date-dependent value subset -> DP-released support at native 0.1 resolution."},
        # Rule D: monthly HICP CPI (date-dependent value set)
        "cons.price.idx": {"type": "categorical", "edges_source": "dp_released_support",
                           "public_clamp": [92.0, 95.0], "native_step": 0.001,
                           "support_rho_fraction": 0.025,
                           "clamp_source": "Banco de Portugal monthly harmonised consumer price index (HICP); 2008-2010 window envelope 92-95. Date-dependent value subset -> DP-released support at native 0.001 resolution."},
        # Rule D: monthly consumer confidence (date-dependent)
        "cons.conf.idx":  {"type": "categorical", "edges_source": "dp_released_support",
                           "public_clamp": [-55.0, -25.0], "native_step": 0.1,
                           "support_rho_fraction": 0.025,
                           "clamp_source": "OECD/BdP monthly consumer confidence index (PT); GFC-era envelope -55 to -25. Date-dependent value subset -> DP-released support at native 0.1 resolution."},
        # Rule A: daily Euribor rate, 309 distinct values, smooth, fine resolution.
        "euribor3m":      {"type": "continuous", "edges_source": "dp_released",
                           "public_clamp": [0.5, 6.0], "n_bins": 20,
                           "clamp_source": "3-month Euribor historical range 2008-2010 (ECB statistical bulletin)."},
        # Rule D: quarterly BdP employment level (date-dependent)
        "nr.employed":    {"type": "categorical", "edges_source": "dp_released_support",
                           "public_clamp": [4900.0, 5300.0], "native_step": 0.1,
                           "support_rho_fraction": 0.025,
                           "clamp_source": "Banco de Portugal quarterly employment level in thousands; 2008-2010 envelope 4900-5300. Date-dependent value subset -> DP-released support at native 0.1 resolution."},
        "job":          {"type": "categorical", "ohe_prefix": "job_",
                         "levels": ["admin.","blue-collar","entrepreneur","housemaid","management",
                                    "retired","self-employed","services","student","technician",
                                    "unemployed","unknown"], "edges_source": "codebook"},
        "marital":      {"type": "categorical", "ohe_prefix": "marital_",
                         "levels": ["divorced","married","single","unknown"],
                         "edges_source": "codebook"},
        "education":    {"type": "categorical", "ohe_prefix": "education_",
                         "levels": ["basic.4y","basic.6y","basic.9y","high.school","illiterate",
                                    "professional.course","university.degree","unknown"],
                         "edges_source": "codebook"},
        "default":      {"type": "categorical", "ohe_prefix": "default_",
                         "levels": ["no","yes","unknown"], "edges_source": "codebook"},
        "housing":      {"type": "categorical", "ohe_prefix": "housing_",
                         "levels": ["no","yes","unknown"], "edges_source": "codebook"},
        "loan":         {"type": "categorical", "ohe_prefix": "loan_",
                         "levels": ["no","yes","unknown"], "edges_source": "codebook"},
        "contact":      {"type": "categorical", "ohe_prefix": "contact_",
                         "levels": ["cellular","telephone"], "edges_source": "codebook"},
        "month":        {"type": "categorical", "ohe_prefix": "month_",
                         "levels": ["jan","feb","mar","apr","may","jun","jul","aug","sep","oct","nov","dec"],
                         "edges_source": "codebook"},
        "day_of_week":  {"type": "categorical", "ohe_prefix": "day_of_week_",
                         "levels": ["mon","tue","wed","thu","fri"],
                         "edges_source": "codebook"},
        "poutcome":     {"type": "categorical", "ohe_prefix": "poutcome_",
                         "levels": ["failure","nonexistent","success"], "edges_source": "codebook"},
        "pdays":        {"type": "categorical",
                         "levels": list(range(0, 28)) + [999],
                         "edges_source": "codebook",
                         "clamp_source": "bank-additional-names.txt: 999 = never previously contacted (top-coded)"},
        "subscribed":   {"type": "categorical", "levels": ["0","1"],
                         "edges_source": "codebook", "label": True},
    },
}

# ---------------------------------------------------------------------------
# 4. uci_heart_disease  —  heart-disease.names (Cleveland clinical dictionary)
# ---------------------------------------------------------------------------
UCI_HEART_DISEASE = {
    "schema_version": 1,
    "source_citations": [
        "heart-disease.names (UCI Machine Learning Repository, dataset id 45, Cleveland)",
        "Cleveland Heart Disease Data Dictionary (Detrano et al. 1989)",
        "AHA/ESC clinical reference ranges; NCEP/ATP-III cholesterol guidelines; ECG technical recording conventions",
    ],
    "attributes": {
        # Rule B
        "age":      {"type": "continuous", "min": 18, "max": 100, "n_bins": 20,
                     "scheme": "equal_width", "edges_source": "codebook",
                     "clamp_source": "Cleveland HD data dictionary: age = integer years; adult population [18, 100] conservative clinical envelope"},
        # Rule B with tightened clinical citation
        "trestbps": {"type": "continuous", "min": 50, "max": 250, "n_bins": 20,
                     "scheme": "equal_width", "edges_source": "codebook",
                     "clamp_source": "AHA/ESC clinical SBP range: severe hypotension <90, hypertensive crisis >=180; documented clinical envelope 50-250 mmHg per Detrano et al. 1989 instrument range"},
        # Rule B with tightened clinical citation
        "chol":     {"type": "continuous", "min": 100, "max": 700, "n_bins": 20,
                     "scheme": "equal_width", "edges_source": "codebook",
                     "clamp_source": "NCEP/ATP-III adult cholesterol clinical envelope: severe hypocholesterolemia >=100, severe familial hypercholesterolemia >500 -> conservative envelope 100-700 mg/dL"},
        # Rule B with tightened clinical citation
        "thalach":  {"type": "continuous", "min": 60, "max": 220, "n_bins": 16,
                     "scheme": "equal_width", "edges_source": "codebook",
                     "clamp_source": "American Heart Association max-HR formula '220 - age' gives 220 as theoretical ceiling; resting HR floor ~60 bpm"},
        # Rule D documented ordinal: ST depression at 0.1 mm clinical resolution;
        # upper bound 8.0 mm is the documented ECG-recording technical ceiling
        # (12-lead ECG channel = 10mm paper height; clinical literature reports
        # ST depression rarely >6mm; 8mm is a date-independent technical ceiling).
        "oldpeak":  {"type": "continuous",
                     "levels": [round(0.1 * i, 1) for i in range(0, 81)],
                     "edges_source": "codebook",
                     "clamp_source": "Standard 12-lead ECG: ST segment measured against baseline at 0.1mm clinical resolution; ECG paper recording technical ceiling 10mm/channel; clinical literature (ESC/ACC stress-test guidelines) reports ST depression typically <6mm severe; 8mm is a date-independent technical ceiling. Ordinal domain = {0.0, 0.1, ..., 8.0} = 81 levels."},
        "ca":       {"type": "categorical", "levels": ["0","1","2","3"],
                     "edges_source": "codebook",
                     "clamp_source": "Number of major vessels colored by fluoroscopy 0-3"},
        "sex":      {"type": "categorical", "levels": ["0","1"], "edges_source": "codebook"},
        "fbs":      {"type": "categorical", "levels": ["0","1"], "edges_source": "codebook"},
        "exang":    {"type": "categorical", "levels": ["0","1"], "edges_source": "codebook"},
        "cp":       {"type": "categorical", "ohe_prefix": "cp_",
                     "levels": ["1.0","2.0","3.0","4.0"], "edges_source": "codebook",
                     "clamp_source": "Chest pain type 1=typical angina, 2=atypical, 3=non-anginal, 4=asymptomatic"},
        "restecg":  {"type": "categorical", "ohe_prefix": "restecg_",
                     "levels": ["0.0","1.0","2.0"], "edges_source": "codebook"},
        "slope":    {"type": "categorical", "ohe_prefix": "slope_",
                     "levels": ["1.0","2.0","3.0"], "edges_source": "codebook"},
        "thal":     {"type": "categorical", "ohe_prefix": "thal_",
                     "levels": ["3.0","6.0","7.0"], "edges_source": "codebook"},
        "heart_disease": {"type": "categorical", "levels": ["0","1"],
                          "edges_source": "codebook", "label": True},
    },
}

# ---------------------------------------------------------------------------
# 5. oulad  —  Kuzilek et al. 2017 + OULAD codebook (no continuous columns)
# ---------------------------------------------------------------------------
OULAD = {
    "schema_version": 1,
    "source_citations": [
        "Kuzilek, Hlosta & Zdrahal (2017) Sci. Data 4:170171 — OULAD codebook",
        "OULAD studentInfo.csv (verbatim OHE-suffix matching, including imd_band '10-20' percent-sign anomaly)",
    ],
    "attributes": {
        "num_of_prev_attempts": {"type": "ordinal", "min": 0, "max": 6, "n_bins": 7,
                                  "scheme": "equal_width", "edges_source": "codebook"},
        "studied_credits":      {"type": "ordinal",
                                  "levels": [30, 60, 90, 120, 150, 180, 210, 240, 270, 300,
                                             330, 360, 420, 480, 540, 600, 660],
                                  "edges_source": "codebook",
                                  "clamp_source": "OULAD documents credits in multiples of 30"},
        "code_module":      {"type": "categorical", "ohe_prefix": "code_module_",
                             "levels": ["AAA","BBB","CCC","DDD","EEE","FFF","GGG"],
                             "edges_source": "codebook"},
        "code_presentation":{"type": "categorical", "ohe_prefix": "code_presentation_",
                             "levels": ["2013B","2013J","2014B","2014J"],
                             "edges_source": "codebook"},
        "gender":           {"type": "categorical", "ohe_prefix": "gender_",
                             "levels": ["F","M"], "edges_source": "codebook"},
        "region":           {"type": "categorical", "ohe_prefix": "region_",
                             "levels": ["East Anglian Region","East Midlands Region","Ireland",
                                        "London Region","North Region","North Western Region",
                                        "Scotland","South East Region","South Region",
                                        "South West Region","Wales","West Midlands Region",
                                        "Yorkshire Region"],
                             "edges_source": "codebook"},
        "highest_education":{"type": "ordinal", "ohe_prefix": "highest_education_",
                             "levels": ["No Formal quals","Lower Than A Level",
                                        "A Level or Equivalent","HE Qualification",
                                        "Post Graduate Qualification"],
                             "edges_source": "codebook"},
        "imd_band":         {"type": "ordinal", "ohe_prefix": "imd_band_",
                             "levels": ["0-10%","10-20","20-30%","30-40%","40-50%","50-60%",
                                        "60-70%","70-80%","80-90%","90-100%"],
                             "edges_source": "codebook"},
        "age_band":         {"type": "ordinal", "ohe_prefix": "age_band_",
                             "levels": ["0-35","35-55","55<="],
                             "edges_source": "codebook"},
        "disability":       {"type": "categorical", "ohe_prefix": "disability_",
                             "levels": ["N","Y"], "edges_source": "codebook"},
        "target":           {"type": "categorical", "levels": ["0","1"],
                             "edges_source": "codebook", "label": True},
    },
}

# ---------------------------------------------------------------------------
# 6. uci_dropout  —  UCI 697 + INE quarterly macro + DP-released supports
# ---------------------------------------------------------------------------
UCI_DROPOUT = {
    "schema_version": 1,
    "source_citations": [
        "UCI Machine Learning Repository, dataset id 697 (Variables Table) — confirmed for 9 of 11 high-cardinality categoricals.",
        "Realinho et al. 2022 'Predicting Student Dropout and Academic Success' Data 7(11):146.",
        "Portuguese DGES/SNAS national entrance grade regulation (0-200 scale).",
        "INE Portugal quarterly macroeconomic series (Unemployment / Inflation / GDP).",
        "Mother's/Father's occupation: code list not retrievable from publicly-fetchable sources at submission time. Support DP-released within CPP 2010 public numeric clamp [0, 200] using rho_support = rho_total/40 per column.",
    ],
    "attributes": {
        # ---- 9 UCI-documented categoricals ----
        "Marital status":               {"type": "categorical",
                                          "levels": [1,2,3,4,5,6], "edges_source": "codebook"},
        "Application mode":             {"type": "categorical",
                                          "levels": [1,2,5,7,10,15,16,17,18,26,27,39,42,43,44,51,53,57],
                                          "edges_source": "codebook"},
        "Application order":            {"type": "ordinal", "min": 0, "max": 9, "n_bins": 10,
                                          "scheme": "equal_width", "edges_source": "codebook",
                                          "clamp_source": "UCI 697: 0=first choice .. 9=last choice"},
        "Course":                       {"type": "categorical",
                                          "levels": [33,171,8014,9003,9070,9085,9119,9130,9147,9238,9254,9500,9556,9670,9773,9853,9991],
                                          "edges_source": "codebook"},
        "Daytime/evening attendance\t": {"type": "categorical", "levels": [0,1],
                                          "edges_source": "codebook",
                                          "clamp_source": "UCI 697: 1=Daytime, 0=Evening. NOTE the literal trailing tab in the column name is a fetch-script artifact."},
        "Previous qualification":       {"type": "categorical",
                                          "levels": [1,2,3,4,5,6,9,10,12,14,15,19,38,39,40,42,43],
                                          "edges_source": "codebook",
                                          "clamp_source": "UCI 697 documented 17 codes"},
        "Nacionality":                  {"type": "categorical",
                                          "levels": [1,2,6,11,13,14,17,21,22,24,25,26,32,41,62,100,101,103,105,108,109],
                                          "edges_source": "codebook",
                                          "clamp_source": "UCI 697 documented 21 codes"},
        "Mother's qualification":       {"type": "categorical",
                                          "levels": [1,2,3,4,5,6,9,10,11,12,14,18,19,22,26,27,29,30,34,35,36,37,38,39,40,41,42,43,44],
                                          "edges_source": "codebook",
                                          "clamp_source": "UCI 697 documented 29 codes"},
        "Father's qualification":       {"type": "categorical",
                                          "levels": [1,2,3,4,5,6,9,10,11,12,13,14,18,19,20,22,25,26,27,29,30,31,33,34,35,36,37,38,39,40,41,42,43,44],
                                          "edges_source": "codebook",
                                          "clamp_source": "UCI 697 documented 34 codes"},

        # ---- 2 DP-released support columns ----
        "Mother's occupation":          {"type": "categorical",
                                          "edges_source": "dp_released_support",
                                          "public_clamp": [0, 200], "native_step": 1.0,
                                          "support_rho_fraction": 0.025,
                                          "clamp_source": "CPP 2010 public numeric span. Support DP-released within clamp at rho_support = rho_total/40."},
        "Father's occupation":          {"type": "categorical",
                                          "edges_source": "dp_released_support",
                                          "public_clamp": [0, 200], "native_step": 1.0,
                                          "support_rho_fraction": 0.025,
                                          "clamp_source": "CPP 2010 public numeric span. Support DP-released within clamp at rho_support = rho_total/40."},

        # ---- num_cols: ordinal counts + grades + macro indicators ----
        # Rule B: Portuguese national grade scale 0-200 (documented DGES regulation)
        "Previous qualification (grade)":                    {"type": "continuous", "min": 0, "max": 200, "n_bins": 20, "scheme": "equal_width", "edges_source": "codebook",
                                                              "clamp_source": "Portuguese national entrance grade scale = 0-200 (DGES/SNAS regulation)"},
        # Rule A: fine-resolution grade with smooth distribution (588 unique values)
        "Admission grade":                                    {"type": "continuous", "edges_source": "dp_released",
                                                              "public_clamp": [0, 200], "n_bins": 20,
                                                              "clamp_source": "Portuguese national entrance grade scale = 0-200 (DGES/SNAS regulation); 588 unique values in dataset -> Rule A DP-quantile."},
        # Rule B: integer ages with documented Portuguese university entry floor
        "Age at enrollment":                                   {"type": "continuous", "min": 17, "max": 70, "n_bins": 20, "scheme": "equal_width", "edges_source": "codebook",
                                                              "clamp_source": "Portuguese university entry legal floor 17 (with parental consent) per DGES regulation; upper bound 70 = mature-student envelope."},
        "Curricular units 1st sem (credited)":               {"type": "ordinal", "min": 0, "max": 30, "n_bins": 16, "scheme": "equal_width", "edges_source": "codebook"},
        "Curricular units 1st sem (enrolled)":               {"type": "ordinal", "min": 0, "max": 30, "n_bins": 16, "scheme": "equal_width", "edges_source": "codebook"},
        "Curricular units 1st sem (evaluations)":            {"type": "ordinal", "min": 0, "max": 50, "n_bins": 20, "scheme": "equal_width", "edges_source": "codebook"},
        "Curricular units 1st sem (approved)":               {"type": "ordinal", "min": 0, "max": 30, "n_bins": 16, "scheme": "equal_width", "edges_source": "codebook"},
        # Rule A: smooth fine-resolution grade with 16-20% zero-mass that is the
        # bottom of the 0-20 scale (not a separate-meaning sentinel)
        "Curricular units 1st sem (grade)":                  {"type": "continuous", "edges_source": "dp_released",
                                                              "public_clamp": [0, 20], "n_bins": 20,
                                                              "clamp_source": "Portuguese 0-20 grade scale; zero-mass = legitimate bottom of grade scale -> Rule A DP-quantile."},
        "Curricular units 1st sem (without evaluations)":    {"type": "ordinal", "min": 0, "max": 20, "n_bins": 16, "scheme": "equal_width", "edges_source": "codebook"},
        "Curricular units 2nd sem (credited)":               {"type": "ordinal", "min": 0, "max": 30, "n_bins": 16, "scheme": "equal_width", "edges_source": "codebook"},
        "Curricular units 2nd sem (enrolled)":               {"type": "ordinal", "min": 0, "max": 30, "n_bins": 16, "scheme": "equal_width", "edges_source": "codebook"},
        "Curricular units 2nd sem (evaluations)":            {"type": "ordinal", "min": 0, "max": 50, "n_bins": 20, "scheme": "equal_width", "edges_source": "codebook"},
        "Curricular units 2nd sem (approved)":               {"type": "ordinal", "min": 0, "max": 30, "n_bins": 16, "scheme": "equal_width", "edges_source": "codebook"},
        # Rule A: same reasoning as 1st sem grade
        "Curricular units 2nd sem (grade)":                  {"type": "continuous", "edges_source": "dp_released",
                                                              "public_clamp": [0, 20], "n_bins": 20,
                                                              "clamp_source": "Portuguese 0-20 grade scale; zero-mass = legitimate bottom of grade scale -> Rule A DP-quantile."},
        "Curricular units 2nd sem (without evaluations)":    {"type": "ordinal", "min": 0, "max": 20, "n_bins": 16, "scheme": "equal_width", "edges_source": "codebook"},
        # Rule D: INE quarterly Portuguese unemployment rate (date-dependent value subset)
        "Unemployment rate":               {"type": "categorical", "edges_source": "dp_released_support",
                                            "public_clamp": [5.0, 20.0], "native_step": 0.1,
                                            "support_rho_fraction": 0.025,
                                            "clamp_source": "INE Portugal quarterly unemployment rate; dataset window envelope 5-20%. Date-dependent value subset -> DP-released support at native 0.1 resolution."},
        # Rule D: INE quarterly inflation rate
        "Inflation rate":                  {"type": "categorical", "edges_source": "dp_released_support",
                                            "public_clamp": [-2.0, 6.0], "native_step": 0.1,
                                            "support_rho_fraction": 0.025,
                                            "clamp_source": "INE Portugal quarterly inflation rate; dataset window envelope -2 to +6. Date-dependent value subset -> DP-released support at native 0.1 resolution."},
        # Rule D: INE quarterly GDP growth rate
        "GDP":                              {"type": "categorical", "edges_source": "dp_released_support",
                                            "public_clamp": [-5.0, 5.0], "native_step": 0.01,
                                            "support_rho_fraction": 0.025,
                                            "clamp_source": "INE Portugal quarterly GDP growth %; dataset window envelope -5 to +5. Date-dependent value subset -> DP-released support at native 0.01 resolution."},
        "Displaced":                {"type": "categorical", "levels": [0,1], "edges_source": "codebook"},
        "Educational special needs":{"type": "categorical", "levels": [0,1], "edges_source": "codebook"},
        "Debtor":                   {"type": "categorical", "levels": [0,1], "edges_source": "codebook"},
        "Tuition fees up to date":  {"type": "categorical", "levels": [0,1], "edges_source": "codebook"},
        "Gender":                   {"type": "categorical", "levels": [0,1], "edges_source": "codebook"},
        "Scholarship holder":       {"type": "categorical", "levels": [0,1], "edges_source": "codebook"},
        "International":            {"type": "categorical", "levels": [0,1], "edges_source": "codebook"},
        "target_bin":               {"type": "categorical", "levels": [0,1],
                                     "edges_source": "codebook", "label": True},
    },
}

# ---------------------------------------------------------------------------
# Registry: dataset_name -> (on-disk-subdir, mst_domain)
# ---------------------------------------------------------------------------
MST_DOMAINS: Dict[str, tuple] = {
    "acs_pums":           ("acs_pums",           ACS_PUMS),
    "uci_adult":          ("uci_adult",          UCI_ADULT),
    "uci_bank_marketing": ("uci_bank_marketing", UCI_BANK_MARKETING),
    "uci_heart_disease":  ("uci_heart_disease",  UCI_HEART_DISEASE),
    "oulad":              ("B",                  OULAD),
    "uci_dropout":        ("D",                  UCI_DROPOUT),
}
