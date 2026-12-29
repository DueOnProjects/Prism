import os
import numpy as np
import pandas as pd

def generate_student_fatigue_dataset(filepath="student_fatigue_data.csv"):
    np.random.seed(42)
    n = 500
    study_mins = np.random.uniform(10, 180, n).round(1)
    ear_mean = np.clip(0.32 - (study_mins / 180) * 0.09 + np.random.normal(0, 0.02, n), 0.14, 0.36).round(3)
    drowsy_events = np.clip(np.round((0.26 - ear_mean) * 80 + (study_mins / 45) + np.random.normal(0, 1.5, n)), 0, 35).astype(int)
    yawns = np.clip(np.round((study_mins / 35) * 1.4 + (drowsy_events * 0.25) + np.random.normal(0, 1.2, n)), 0, 20).astype(int)
    neck_angle = np.clip(172 - (study_mins / 180) * 24 + np.random.normal(0, 5.0, n), 125, 180).round(1)
    slouch_pct = np.clip(((170 - neck_angle) / 35) * 75 + np.random.normal(0, 6.0, n), 0, 100).round(1)

    raw_fatigue = (
        0.22 * (study_mins / 180 * 100) +
        0.33 * (drowsy_events / 25 * 100) +
        0.20 * (yawns / 12 * 100) +
        0.25 * slouch_pct +
        6.5 * np.sin(study_mins / 30) +
        np.random.normal(0, 3.2, n)
    )
    fatigue_score = np.clip(raw_fatigue, 2.0, 99.5).round(1)
    risk_cat = np.where(fatigue_score < 35, "Optimal Focus", np.where(fatigue_score < 68, "Moderate Fatigue", "High Burnout Risk"))

    df = pd.DataFrame({
        "session_id": [f"PRISM-{1001+i}" for i in range(n)],
        "study_minutes": study_mins,
        "ear_mean": ear_mean,
        "drowsy_eye_events": drowsy_events,
        "yawn_count": yawns,
        "neck_angle_deg": neck_angle,
        "slouch_percentage": slouch_pct,
        "cognitive_fatigue_score": fatigue_score,
        "risk_category": risk_cat
    })
    df.to_csv(filepath, index=False)
    print(f"Generated {len(df)} records to {filepath}")
    return df

if __name__ == "__main__":
    output_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "student_fatigue_data.csv")
    generate_student_fatigue_dataset(output_path)
