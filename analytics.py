import os
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

DATA_PATH = os.path.join(os.path.dirname(__file__), "student_fatigue_data.csv")

def load_or_create_dataset():
    """
    Loads existing 600-student fatigue dataset or deterministically generates it.
    Features: Study_Minutes, PERCLOS_Eye_Closure_Pct, Avg_Head_Tilt_Degrees, Yawn_Count, MicroSleep_Events.
    Target: Cognitive_Fatigue_Score (0 - 100%).
    """
    if os.path.exists(DATA_PATH):
        df = pd.read_csv(DATA_PATH)
        if "PERCLOS_Eye_Closure_Pct" in df.columns and len(df) >= 500:
            return df

    np.random.seed(42)
    n = 600
    study_mins = np.random.uniform(10, 180, n)
    perclos_pct = np.clip(np.random.normal(4 + (study_mins * 0.09), 4.5, n), 0, 100)
    head_tilt_deg = np.clip(np.random.normal(5 + (study_mins * 0.08), 5.0, n), 0, 45)
    yawn_count = np.random.poisson(lam=study_mins / 40, size=n)
    microsleeps = np.random.poisson(lam=perclos_pct / 12, size=n)

    fatigue_index = np.clip(
        (study_mins * 0.18) +
        (perclos_pct * 1.45) +
        (head_tilt_deg * 0.85) +
        (yawn_count * 3.5) +
        (microsleeps * 6.0) +
        np.random.normal(0, 2.5, n),
        0, 100
    )

    risk_cat = np.where(fatigue_index < 40, "Optimal Focus", np.where(fatigue_index < 65, "Moderate Strain", "High Burnout Risk"))

    df = pd.DataFrame({
        "Student_Session_ID": [f"PRISM-{1001+i}" for i in range(n)],
        "Study_Minutes": np.round(study_mins, 1),
        "PERCLOS_Eye_Closure_Pct": np.round(perclos_pct, 2),
        "Avg_Head_Tilt_Degrees": np.round(head_tilt_deg, 1),
        "Yawn_Count": yawn_count,
        "MicroSleep_Events": microsleeps,
        "Cognitive_Fatigue_Score": np.round(fatigue_index, 1),
        "Burnout_Risk_Tier": risk_cat
    })
    df.to_csv(DATA_PATH, index=False)
    return df

def train_burnout_model():
    """
    Trains an optimized GradientBoostingRegressor for 60 FPS Cognitive Fatigue Prediction
    with 5-fold cross-validation and holdout evaluation.
    """
    df = load_or_create_dataset()
    features = ["Study_Minutes", "PERCLOS_Eye_Closure_Pct", "Avg_Head_Tilt_Degrees", "Yawn_Count", "MicroSleep_Events"]
    X = df[features]
    y = df["Cognitive_Fatigue_Score"]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    model = GradientBoostingRegressor(
        n_estimators=220,
        learning_rate=0.05,
        max_depth=4,
        subsample=0.85,
        min_samples_leaf=3,
        random_state=42
    )
    model.fit(X_train, y_train)
    preds = np.clip(model.predict(X_test), 0.0, 100.0)
    cv_r2 = float(np.mean(cross_val_score(model, X, y, cv=5, scoring="r2")))

    metrics = {
        "R2": float(r2_score(y_test, preds)),
        "CV_R2": cv_r2,
        "RMSE": float(np.sqrt(mean_squared_error(y_test, preds))),
        "MAE": float(mean_absolute_error(y_test, preds)),
        "y_test": y_test.tolist(),
        "preds": preds.tolist(),
        "features": features,
        "importances": model.feature_importances_
    }
    return model, df, metrics, features

def evaluate_student_behavior(
    study_mins: float,
    perclos_pct: float,
    head_tilt_deg: float,
    yawn_count: int,
    microsleep_count: int,
    pred_fatigue: float,
    head_yaw_deg: float = 0.0,
    squint_score: float = 0.12,
    smile_score: float = 0.28,
    head_nod_count: int = 4,
    cervical_load_kg: float = 5.8
) -> dict:
    """
    Comprehensive 6-Dimensional Student Behavioral Intelligence Engine:
    1. Stress & Muscle Tension (Calm vs Strained vs Overwhelmed)
    2. Mood & Affective Valence (Positive 😊, Absorbed 🧐, Neutral 😐, Bored 🥱, Frustrated 😤)
    3. Attention & Concentration (Laser Focus 🎯 vs Distracted ⚠️)
    4. Active Listening & Comprehension (Nodding Affirmation 🎧 vs Preoccupied 📵)
    5. Cervical Spine Ergonomics (Hansraj Spinal Biomechanics in kg)
    6. Cognitive Fatigue & Micro-Sleep Hazards (Scikit-Learn ML Model)
    """

    # --- 1. ACADEMIC STRESS & MUSCLE TENSION ---
    stress_raw = (
        (study_mins / 180.0) * 28.0 +
        (squint_score * 35.0) +
        (microsleep_count * 8.0) +
        (max(0, cervical_load_kg - 5.0) / 15.0) * 25.0
    )
    stress_score = float(np.clip(round(stress_raw, 1), 4.0, 98.0))

    if stress_score < 30:
        stress_tier = "Low Stress (Calm & Mindful)"
        stress_color = "#10b981"
        stress_icon = "🟢"
        stress_desc = "Optimal autonomic balance. Student exhibits relaxed ocular kinematics and balanced muscle tone."
        stress_action = "Maintain flow state. Take a brief hydration sip at the 45-minute mark."
    elif stress_score < 60:
        stress_tier = "Moderate Tension (Productive Flow)"
        stress_color = "#3b82f6"
        stress_icon = "🔵"
        stress_desc = "Normal academic cognitive workload observed with mild ocular squint or neck tension."
        stress_action = "Perform gentle shoulder rolls and take 3 deep diaphragmatic breaths."
    elif stress_score < 78:
        stress_tier = "Elevated Academic Strain"
        stress_color = "#f59e0b"
        stress_icon = "🟠"
        stress_desc = "Elevated squint strain, posture load, or micro-movement restlessness detected. Risk of mental block."
        stress_action = "Execute Box Breathing (4s Inhale, 4s Hold, 4s Exhale, 4s Hold) to calm the nervous system."
    else:
        stress_tier = "High Stress / Overwhelmed"
        stress_color = "#ef4444"
        stress_icon = "🔴"
        stress_desc = "Acute physiological strain: high visual squint, cervical pressure, and accumulated session fatigue."
        stress_action = "Step away from computer screen immediately. 5-minute movement break and eye rest."

    # --- 2. MOOD & EMOTIONAL AFFECT ---
    if yawn_count >= 3 or perclos_pct >= 18.0:
        mood_status = "Bored / Low Energy"
        mood_score = 35.0
        mood_color = "#f59e0b"
        mood_emoji = "🥱"
        mood_desc = "Frequent yawns and elevated eyelid closure signify low dopamine / academic boredom."
        mood_action = "Switch to interactive problem-solving, flashcards, or active recall to boost stimulation."
    elif stress_score > 72 and pred_fatigue > 60:
        mood_status = "Frustrated / Agitated"
        mood_score = 26.0
        mood_color = "#ef4444"
        mood_emoji = "😤"
        mood_desc = "Combined elevated squint strain, excessive head tilt, and fatigue indicate frustration."
        mood_action = "Deconstruct complex topics into bite-sized micro-tasks to restore momentum."
    elif smile_score >= 0.38:
        mood_status = "Positive & Enthusiastic"
        mood_score = 94.0
        mood_color = "#10b981"
        mood_emoji = "😊"
        mood_desc = "High facial valence detected. Student shows positive engagement, curiosity, and high morale."
        mood_action = "Excellent learning state. Channel this positive energy into challenging concepts."
    elif smile_score >= 0.18 and stress_score < 45:
        mood_status = "Curious & Absorbed"
        mood_score = 84.0
        mood_color = "#06b6d4"
        mood_emoji = "🧐"
        mood_desc = "Curious expression with steady cranial alignment. Ideal state for deep conceptual encoding."
        mood_action = "Deep immersion detected. Preserve student focus without interruptions."
    else:
        mood_status = "Neutral / Contemplative"
        mood_score = 66.0
        mood_color = "#8b5cf6"
        mood_emoji = "😐"
        mood_desc = "Steady, reflective neutral affect. Student is processing information deliberately."
        mood_action = "Maintain steady study cadence with regular active note-taking."

    # --- 3. ATTENTION & CONCENTRATION ---
    abs_yaw = abs(head_yaw_deg)
    attention_raw = 100.0 - (abs_yaw * 2.2) - (perclos_pct * 1.1) - (microsleep_count * 10.0)
    attention_score = float(np.clip(round(attention_raw, 1), 8.0, 99.0))

    if attention_score >= 85 and abs_yaw < 12.0:
        attention_status = "Laser Attention / Deep Flow State"
        attention_color = "#10b981"
        attention_badge = "LOCKED IN 🎯"
        attention_desc = "Direct cranial gaze sustained on study material. Negligible attentional drift."
        attention_action = "Keep notifications muted to protect uninterrupted flow."
    elif attention_score >= 68:
        attention_status = "Attentive & Focused"
        attention_color = "#3b82f6"
        attention_badge = "FOCUSED ⚡"
        attention_desc = "Healthy active attention span with occasional natural gaze shifts."
        attention_action = "Good momentum. Continue with current chapter or lecture section."
    elif attention_score >= 48:
        attention_status = "Occasional Mind Wandering"
        attention_color = "#f59e0b"
        attention_badge = "MILD DRIFT 💭"
        attention_desc = "Periodic head yaw turns away from workspace. Concentration beginning to fade."
        attention_action = "Commit to a 10-minute uninterrupted Pomodoro focus sprint."
    else:
        attention_status = "High Distraction / Focus Reset Suggested"
        attention_color = "#ef4444"
        attention_badge = "OFF-TASK DRIFT ⚠️"
        attention_desc = "Frequent looking away from study screen, micro-sleep lapses, and restlessness."
        attention_action = "Close external browser tabs, put phone in another room, and do a 60-second reset."

    # --- 4. ACTIVE LISTENING & AUDITORY COMPREHENSION ---
    if head_nod_count >= 3 and attention_score >= 65:
        listening_status = "Actively Listening (Nodding Detected)"
        listening_score = 95.0
        listening_color = "#10b981"
        listening_icon = "🎧"
        listening_desc = "Rhythmic vertical head pitch cycles detected! Strong indication of affirmative auditory comprehension."
        listening_action = "Reinforce comprehension by writing a 1-sentence verbal synthesis."
    elif attention_score >= 70 and abs_yaw < 14.0 and microsleep_count == 0:
        listening_status = "Attentive & Receptive Listener"
        listening_score = 86.0
        listening_color = "#3b82f6"
        listening_icon = "👂"
        listening_desc = "Facing lecture screen directly with open ocular aperture. Receptive auditory processing."
        listening_action = "Encourage active question formulation to deepen retention."
    elif attention_score >= 45:
        listening_status = "Passive Hearing (Low Dynamics)"
        listening_score = 54.0
        listening_color = "#f59e0b"
        listening_icon = "📻"
        listening_desc = "Present in front of screen, but lack of dynamic head response suggests passive daydreaming."
        listening_action = "Ask an interactive check-in question or prompt student to write key terms."
    elif pred_fatigue > 65 or microsleep_count > 0:
        listening_status = "Zoned Out / Disconnected"
        listening_score = 22.0
        listening_color = "#ef4444"
        listening_icon = "🌫️"
        listening_desc = "Micro-sleep lapses or heavy eye closure. Audio input is no longer being encoded into memory."
        listening_action = "Pause lecture. Stand up, stretch spine, and drink cold water."
    else:
        listening_status = "Attention Directed Elsewhere"
        listening_score = 15.0
        listening_color = "#ef4444"
        listening_icon = "📵"
        listening_desc = "Head turned away from lecture stream for prolonged period. Attention directed elsewhere."
        listening_action = "Redirect attention back to speaker or presentation slides."

    # --- 5. CERVICAL SPINE ERGONOMICS & BIOMECHANICS ---
    if cervical_load_kg <= 7.0:
        posture_status = "Optimal Ergonomic Alignment"
        posture_score = 96.0
        posture_color = "#10b981"
        posture_desc = f"Cervical spine load is {cervical_load_kg:.1f} kg. Head tilt is {head_tilt_deg:.1f}°. Minimal spine strain."
        posture_action = "Maintain monitor height at eye level."
    elif cervical_load_kg <= 11.5:
        posture_status = "Mild Forward Text-Neck"
        posture_score = 66.0
        posture_color = "#f59e0b"
        posture_desc = f"Cervical spine load increased to {cervical_load_kg:.1f} kg (approx 2x neutral load) due to {head_tilt_deg:.1f}° tilt."
        posture_action = "Perform 5 chin tucks: gently glide head backward, aligning ears over shoulders."
    else:
        posture_status = "Severe Kyphosis & Spine Compression"
        posture_score = 28.0
        posture_color = "#ef4444"
        posture_desc = f"Cervical spine load is {cervical_load_kg:.1f} kg! Excessive forward/downward droop stresses vertebrae."
        posture_action = "Sit fully against chair backrest. Raise laptop stand by 3-4 inches immediately."

    # --- 6. COGNITIVE FATIGUE & ALERTNESS ---
    alertness_score = float(np.clip(100.0 - pred_fatigue, 2.0, 99.0))
    if pred_fatigue < 40.0:
        fatigue_status = "Peak Mental Alertness"
        fatigue_color = "#10b981"
        fatigue_tier = "Optimal Focus"
    elif pred_fatigue < 65.0:
        fatigue_status = "Moderate Cognitive Fatigue"
        fatigue_color = "#f59e0b"
        fatigue_tier = "Moderate Strain"
    else:
        fatigue_status = "High Burnout Risk / Micro-Sleep Hazard"
        fatigue_color = "#ef4444"
        fatigue_tier = "High Burnout Risk"

    # --- 7. HOLISTIC OVERALL GRADE ---
    holistic_score = round(
        0.25 * attention_score +
        0.20 * listening_score +
        0.18 * alertness_score +
        0.15 * (100.0 - stress_score) +
        0.12 * posture_score +
        0.10 * mood_score,
        1
    )

    if holistic_score >= 82:
        overall_grade = "A+ (Exemplary Academic Flow)"
        overall_verdict = "Student exhibits peak cognitive flow, high attention, active listening, and ergonomic posture."
    elif holistic_score >= 68:
        overall_grade = "B (Good Productive State)"
        overall_verdict = "Student is well engaged with minor fatigue or posture flexion."
    elif holistic_score >= 50:
        overall_grade = "C (Declining Engagement)"
        overall_verdict = "Emerging signs of distraction, rising academic stress, or cervical load."
    else:
        overall_grade = "D (Break & Reset Recommended)"
        overall_verdict = "High cognitive fatigue, micro-sleeps, or cervical strain detected. A short recovery break is recommended."

    radar_data = {
        "metrics": [
            "Attention & Focus",
            "Active Listening",
            "Alertness / Energy",
            "Stress Resilience",
            "Posture Alignment",
            "Mood Positivity"
        ],
        "values": [
            attention_score,
            listening_score,
            alertness_score,
            round(100.0 - stress_score, 1),
            posture_score,
            mood_score
        ]
    }

    return {
        "stress": {
            "score": stress_score,
            "status": stress_tier,
            "color": stress_color,
            "icon": stress_icon,
            "desc": stress_desc,
            "action": stress_action
        },
        "mood": {
            "score": mood_score,
            "status": mood_status,
            "color": mood_color,
            "emoji": mood_emoji,
            "desc": mood_desc,
            "action": mood_action
        },
        "attention": {
            "score": attention_score,
            "status": attention_status,
            "color": attention_color,
            "badge": attention_badge,
            "desc": attention_desc,
            "action": attention_action
        },
        "listening": {
            "score": listening_score,
            "status": listening_status,
            "color": listening_color,
            "icon": listening_icon,
            "desc": listening_desc,
            "action": listening_action
        },
        "posture": {
            "score": posture_score,
            "status": posture_status,
            "color": posture_color,
            "desc": posture_desc,
            "action": posture_action
        },
        "fatigue": {
            "score": pred_fatigue,
            "alertness_score": alertness_score,
            "status": fatigue_status,
            "tier": fatigue_tier,
            "color": fatigue_color
        },
        "holistic": {
            "score": holistic_score,
            "grade": overall_grade,
            "verdict": overall_verdict
        },
        "radar": radar_data
    }

# Backward compatibility aliases
load_or_create_neuro_dataset = load_or_create_dataset
train_neuro_model = train_burnout_model

_CACHED_MODEL = None
_CACHED_METRICS = None
_CACHED_FEATURES = None

def _get_cached_model():
    global _CACHED_MODEL, _CACHED_METRICS, _CACHED_FEATURES
    if _CACHED_MODEL is None:
        _CACHED_MODEL, _, _CACHED_METRICS, _CACHED_FEATURES = train_burnout_model()
    return _CACHED_MODEL, _CACHED_METRICS, _CACHED_FEATURES

def diagnose_session_condition(payload: dict) -> dict:
    """
    Runs the trained GradientBoostingRegressor on live CV telemetry from the Studio
    and returns the exact diagnosed condition, severity, CV evidence, and recommendations.
    """
    model, metrics, features = _get_cached_model()

    study_mins = float(np.clip(payload.get("study_minutes", 5.0), 0.5, 180.0))
    perclos_pct = float(np.clip(payload.get("perclos_pct", 0.0), 0.0, 100.0))
    head_tilt_deg = float(np.clip(payload.get("head_tilt_deg", 0.0), 0.0, 45.0))
    yawn_count = int(max(0, payload.get("yawn_count", 0)))
    microsleep_count = int(max(0, payload.get("microsleep_count", 0)))
    head_yaw_deg = float(payload.get("head_yaw_deg", 0.0))
    squint_score = float(np.clip(payload.get("squint_score", 0.1), 0.0, 1.0))
    smile_score = float(np.clip(payload.get("smile_score", 0.0), 0.0, 1.0))
    head_nod_count = int(max(0, payload.get("head_nod_count", 0)))
    cervical_load_kg = float(np.clip(payload.get("cervical_load_kg", 5.0), 4.5, 28.0))
    on_task_pct = float(np.clip(payload.get("on_task_pct", 100.0), 0.0, 100.0))
    gaze_drift_events = int(max(0, payload.get("gaze_drift_events", 0)))
    brow_furrow = float(np.clip(payload.get("brow_furrow", 0.0), 0.0, 1.0))
    jaw_tension = float(np.clip(payload.get("jaw_tension", 0.0), 0.0, 1.0))
    eye_rubs = int(max(0, payload.get("eye_rubs", 0)))
    temple_presses = int(max(0, payload.get("temple_presses", 0)))
    drop_off_ts = str(payload.get("drop_off_ts", "")).strip()

    X_live = pd.DataFrame(
        [[study_mins, perclos_pct, head_tilt_deg, yawn_count, microsleep_count]],
        columns=features
    )
    ml_fatigue = float(np.clip(model.predict(X_live)[0], 0.0, 100.0))
    ml_readiness = round(100.0 - ml_fatigue, 1)

    eval_res = evaluate_student_behavior(
        study_mins=study_mins,
        perclos_pct=perclos_pct,
        head_tilt_deg=head_tilt_deg,
        yawn_count=yawn_count,
        microsleep_count=microsleep_count,
        pred_fatigue=ml_fatigue,
        head_yaw_deg=head_yaw_deg,
        squint_score=squint_score,
        smile_score=smile_score,
        head_nod_count=head_nod_count,
        cervical_load_kg=cervical_load_kg,
    )

    conditions = []
    recommendations = []

    if microsleep_count >= 1 or perclos_pct >= 18.0:
        conditions.append("Acute Oculomotor Fatigue & Micro-Sleep Risk")
        recommendations.append(
            f"Pause immediately for a 2-3 minute standing break, splash cold water, and do the 20-20-20 eye rest (look 20 ft away for 20s) — CV detected {microsleep_count} micro-sleep(s) and {perclos_pct:.1f}% eye closure."
        )
    elif yawn_count >= 2 or eye_rubs >= 2:
        conditions.append("Early Drowsiness & Ocular Strain")
        recommendations.append(
            f"Hydrate and step away from the screen for 90 seconds — CV logged {yawn_count} yawn(s) and {eye_rubs} eye rub(s)."
        )

    if cervical_load_kg >= 11.0 or head_tilt_deg >= 15.0:
        conditions.append("Cervical Spine Tech-Neck Strain")
        recommendations.append(
            f"Raise your laptop/monitor to eye level and do 5 slow chin tucks — your head tilt ({head_tilt_deg:.1f}°) placed {cervical_load_kg:.1f} kg of load on your C7 vertebra."
        )

    if brow_furrow >= 0.30 or jaw_tension >= 0.35 or temple_presses >= 1 or eval_res["stress"]["score"] >= 58.0:
        conditions.append("Elevated Cognitive Stress & Perplexity")
        recommendations.append(
            f"Do 3 rounds of Box Breathing (4s inhale, 4s hold, 4s exhale) and review the tough concept slowly — CV detected {int(brow_furrow*100)}% brow tension and {temple_presses} temple press(es)."
        )

    if on_task_pct < 75.0 or gaze_drift_events >= 4:
        conditions.append("Visual Attentional Drift / Distraction")
        recommendations.append(
            f"Switch to full-screen lecture mode and silence notifications — on-task gaze dropped to {on_task_pct:.0f}% with {gaze_drift_events} off-screen drift(s)."
        )

    if not conditions:
        if ml_fatigue >= 45.0:
            conditions.append("Mild Session Fatigue")
            recommendations.append(
                "Take a 60-second stretch and sip water before starting your next study block to keep focus sharp."
            )
        else:
            conditions.append("Optimal Cognitive Flow & Healthy Ergonomics")
            recommendations.append(
                f"Maintain your current posture ({cervical_load_kg:.1f} kg neck load) and steady pace — you are in peak learning flow ({ml_readiness:.0f}/100 ML readiness)."
            )

    if drop_off_ts and (len(conditions) > 1 or conditions[0] != "Optimal Cognitive Flow & Healthy Ergonomics"):
        recommendations.append(f"Rewatch the lecture segment around {drop_off_ts}, where your CV stress/fatigue peaked.")

    if microsleep_count >= 1 or ml_fatigue >= 65.0 or len(conditions) >= 3:
        severity = "High Risk"
    elif ml_fatigue >= 40.0 or len(conditions) >= 2:
        severity = "Moderate"
    elif conditions[0] == "Optimal Cognitive Flow & Healthy Ergonomics":
        severity = "Optimal"
    else:
        severity = "Mild"

    # Build prioritized, measurable improvement plan from current session results
    improvement_plan = []
    if cervical_load_kg > 7.5 or head_tilt_deg >= 10.0:
        improvement_plan.append({
            "domain": "Posture & Neck",
            "current": f"{cervical_load_kg:.1f} kg ({head_tilt_deg:.1f}° tilt)",
            "target": "< 7.0 kg (< 8° tilt)",
            "potential_gain": int(round(max(2, (100 - eval_res["posture"]["score"]) * 0.18))),
            "action": "Raise laptop/monitor to eye level on a stand or books and do 5 slow chin tucks.",
        })
    if perclos_pct >= 10.0 or microsleep_count >= 1 or yawn_count >= 2:
        improvement_plan.append({
            "domain": "Alertness & Fatigue",
            "current": f"{perclos_pct:.1f}% closure • {microsleep_count} micro-sleep(s)",
            "target": "< 8% closure • 0 micro-sleeps",
            "potential_gain": int(round(max(3, (100 - eval_res["fatigue"]["alertness_score"]) * 0.25))),
            "action": "Take a 3-minute standing break, hydrate, and follow the 20-20-20 eye rule.",
        })
    if on_task_pct < 85.0 or gaze_drift_events >= 2:
        improvement_plan.append({
            "domain": "Attention & Focus",
            "current": f"{on_task_pct:.0f}% on-task • {gaze_drift_events} drift(s)",
            "target": "≥ 88% on-task",
            "potential_gain": int(round(max(2, (100 - eval_res["attention"]["score"]) * 0.25))),
            "action": "Use full-screen lecture mode, silence phone notifications, or enable Notes Mode if writing on paper.",
        })
    if eval_res["stress"]["score"] >= 45.0 or brow_furrow >= 0.28 or jaw_tension >= 0.30:
        improvement_plan.append({
            "domain": "Stress & Tension",
            "current": f"{eval_res['stress']['score']:.0f}% strain • {int(brow_furrow * 100)}% brow",
            "target": "< 30% strain",
            "potential_gain": int(round(max(2, eval_res["stress"]["score"] * 0.15))),
            "action": "Unclench jaw, drop shoulders, and do 3 rounds of 4-4-4 Box Breathing.",
        })
    if not improvement_plan:
        improvement_plan.append({
            "domain": "Sustained Flow",
            "current": f"{ml_readiness:.0f}/100 readiness",
            "target": "Maintain > 85/100",
            "potential_gain": 0,
            "action": "Lock in this setup! Schedule a 2-minute stretch every 40 minutes to prevent late-session fatigue.",
        })

    improvement_plan.sort(key=lambda x: x["potential_gain"], reverse=True)
    top_plan = improvement_plan[:3]

    return {
        "primary_condition": " + ".join(conditions[:2]),
        "all_conditions": conditions,
        "severity": severity,
        "ml_fatigue_score": round(ml_fatigue, 1),
        "ml_readiness_score": ml_readiness,
        "model_r2": round(float(metrics["R2"]), 4),
        "is_synthetic_baseline": True,
        "disclaimer": "Educational & ergonomic self-coaching prototype; ML model is trained on synthetic physiological data and is not a clinical diagnostic tool.",
        "recommendations": recommendations,
        "improvement_plan": top_plan,
        "potential_score_gain": sum(item["potential_gain"] for item in top_plan),
        "evaluation": eval_res,
    }
