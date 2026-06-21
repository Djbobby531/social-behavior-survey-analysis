"""
simulate_data.py
Generates a mock dataset of 150 survey responses for the study:
"Social Media Usage and Mental Health Outcomes Among Young Adults (18-35)"
"""

import os
import numpy as np
import pandas as pd

OUTPUT_CSV = os.path.join("data", "mock_survey_data.csv")


def _likert(base, z_factor, weight, rng, n, lo=1, hi=5):
    raw = base + weight * z_factor + rng.normal(0, 0.75, n)
    return np.clip(np.round(raw), lo, hi).astype(int)


def simulate_survey(n: int = 150, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    # ── Section 1: Demographics ───────────────────────────────────────────────
    age        = rng.integers(18, 36, n)
    gender     = rng.choice(
        ["Male", "Female", "Non-binary", "Prefer not to say"],
        n, p=[0.44, 0.48, 0.05, 0.03],
    )
    education  = rng.choice(
        ["High School", "Some College", "Bachelor's", "Master's", "PhD"],
        n, p=[0.10, 0.20, 0.45, 0.20, 0.05],
    )
    employment = rng.choice(
        ["Student", "Full-time", "Part-time", "Unemployed", "Other"],
        n, p=[0.35, 0.40, 0.15, 0.07, 0.03],
    )
    location   = rng.choice(["Urban", "Suburban", "Rural"], n, p=[0.45, 0.40, 0.15])

    # ── Section 2: Social Media Usage ─────────────────────────────────────────
    age_z    = (35 - age) / 17                               # younger → more usage
    raw_hrs  = 2.0 + 4.0 * age_z + rng.normal(0, 1.4, n)
    daily_hours  = np.clip(raw_hrs, 0.5, 12.0).round(1)
    h_z          = (daily_hours - daily_hours.mean()) / daily_hours.std()

    years_usage  = np.clip(age - 13 + rng.normal(0, 1.5, n), 1, 15).round(0).astype(int)
    platform     = rng.choice(
        ["Instagram", "TikTok", "Twitter/X", "Facebook", "LinkedIn", "Snapchat"],
        n, p=[0.30, 0.25, 0.15, 0.15, 0.10, 0.05],
    )
    purpose      = rng.choice(
        ["Entertainment", "Social Connection", "News/Info", "Professional", "Shopping"],
        n, p=[0.40, 0.30, 0.15, 0.10, 0.05],
    )
    device       = rng.choice(
        ["Smartphone", "Laptop", "Tablet", "Desktop"],
        n, p=[0.75, 0.15, 0.06, 0.04],
    )

    # ── Section 3: Mental Health & Wellbeing (Likert 1-5, except Q13 = 1-10) ─
    depression      = _likert(2.5, h_z, +0.65, rng, n)           # Q11
    anxiety_sm      = _likert(2.5, h_z, +0.55, rng, n)           # Q12
    life_satisf     = _likert(7.0, h_z, -0.90, rng, n, 1, 10)    # Q13 (1-10)
    sleep_quality   = _likert(3.0, h_z, -0.45, rng, n)           # Q14
    social_compare  = _likert(2.5, h_z, +0.60, rng, n)           # Q15

    # ── Section 4: Privacy & Online Behaviour ─────────────────────────────────
    ed_map = {"High School": 1, "Some College": 2,
              "Bachelor's": 3, "Master's": 4, "PhD": 5}
    ed_num = np.array([ed_map[e] for e in education], dtype=float)
    ed_z   = (ed_num - ed_num.mean()) / ed_num.std()

    privacy_concern = _likert(3.0, ed_z, +0.45, rng, n)          # Q16
    info_sharing    = _likert(2.5, h_z,  +0.30, rng, n)          # Q17
    privacy_review  = rng.choice(
        ["Yes", "No", "Sometimes"], n, p=[0.25, 0.45, 0.30]
    )                                                              # Q18

    # ── Section 5: Social Behaviour ───────────────────────────────────────────
    fomo             = _likert(2.5, h_z, +0.55, rng, n)          # Q19
    social_valid     = _likert(2.5, h_z, +0.45, rng, n)          # Q20
    online_relation  = _likert(3.0, h_z, +0.20, rng, n)          # Q21
    cyberbullying    = rng.choice(
        ["Yes", "No", "Unsure"], n, p=[0.28, 0.57, 0.15]
    )                                                              # Q22
    online_confid    = _likert(3.0, h_z, +0.30, rng, n)          # Q23

    # ── Open-ended (Q24-Q25, coded) ───────────────────────────────────────────
    perceived_impact = rng.choice(
        ["Positive", "Negative", "Mixed", "Neutral"],
        n, p=[0.22, 0.38, 0.30, 0.10],
    )                                                              # Q24 (coded)
    ideal_hours      = np.clip(daily_hours - rng.uniform(0.5, 2.5, n), 0, 10).round(1)  # Q25

    df = pd.DataFrame({
        "participant_id":     range(1, n + 1),
        # Sec 1
        "Q01_age":            age,
        "Q02_gender":         gender,
        "Q03_education":      education,
        "Q04_employment":     employment,
        "Q05_location":       location,
        # Sec 2
        "Q06_platform":       platform,
        "Q07_daily_hours":    daily_hours,
        "Q08_years_usage":    years_usage,
        "Q09_purpose":        purpose,
        "Q10_device":         device,
        # Sec 3
        "Q11_depression":     depression,
        "Q12_anxiety_sm":     anxiety_sm,
        "Q13_life_satisf":    life_satisf,
        "Q14_sleep_quality":  sleep_quality,
        "Q15_social_compare": social_compare,
        # Sec 4
        "Q16_privacy_concern":privacy_concern,
        "Q17_info_sharing":   info_sharing,
        "Q18_privacy_review": privacy_review,
        # Sec 5
        "Q19_fomo":           fomo,
        "Q20_social_valid":   social_valid,
        "Q21_online_relation":online_relation,
        "Q22_cyberbullying":  cyberbullying,
        "Q23_online_confid":  online_confid,
        # Open-ended
        "Q24_impact_coded":   perceived_impact,
        "Q25_ideal_hours":    ideal_hours,
    })
    return df


if __name__ == "__main__":
    os.makedirs("data", exist_ok=True)
    df = simulate_survey(n=150)
    df.to_csv(OUTPUT_CSV, index=False)
    print(f"Dataset saved → {OUTPUT_CSV}")
    print(f"Shape : {df.shape}  ({df.shape[0]} participants, {df.shape[1]} variables)")
    print(df.describe(include="all").T[["count", "mean", "std", "min", "max"]].to_string())
