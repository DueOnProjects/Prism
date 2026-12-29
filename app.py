import streamlit as st
import streamlit.components.v1 as components
import numpy as np
import pandas as pd
import plotly.express as px
import analytics

st.set_page_config(
    page_title="Prism | Classroom Behavioral & Ergonomic Dossier",
    page_icon="📘",
    layout="wide"
)

# Swiss Editorial / Clinical Academic Theme (Warm Stone, Obsidian, Forest & Terracotta)
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&family=JetBrains+Mono:wght@500;600;700&display=swap');
    html, body, .stApp { max-width: 100%; overflow-x: hidden; background-color: #040B07; color: #ECFDF5; }
    .block-container { padding-top: 1.2rem; padding-bottom: 2rem; max-width: 1460px; width: 100%; }
    h1, h2, h3, h4, p, span, label { color: #ECFDF5 !important; font-family: 'Plus Jakarta Sans', -apple-system, sans-serif; }
    .stTabs [data-baseweb="tab-list"] { gap: 6px; background-color: #0A1A12; padding: 5px; border-radius: 10px; border: 1px solid #1B432E; }
    .stTabs [data-baseweb="tab"] { background-color: transparent; border-radius: 7px; padding: 8px 18px; font-weight: 600; font-size: 13.5px; color: #86B8A2 !important; }
    .stTabs [aria-selected="true"] { background-color: #122D1F !important; color: #ECFDF5 !important; border: 1px solid #34D399 !important; box-shadow: 0 1px 6px rgba(16,185,129,0.18); }
    [data-testid="stMetric"] {
        background: #0A1A12;
        border: 1px solid #1B432E;
        border-radius: 12px;
        padding: 14px 16px;
        box-shadow: inset 0 1px 0 rgba(167, 243, 208, 0.06), 0 6px 18px rgba(0, 0, 0, 0.22);
    }
    [data-testid="stMetricValue"] { font-family: 'JetBrains Mono', monospace; font-variant-numeric: tabular-nums; color: #34D399 !important; }
</style>
""", unsafe_allow_html=True)

# --- 1. UNIFIED CBSE MACHINE LEARNING MODEL (GRADIENT BOOSTING REGRESSOR) ---
@st.cache_resource
def load_unified_model():
    return analytics.train_burnout_model()

rf_model, dataset_df, ml_metrics, feature_names = load_unified_model()

# --- 2. EDITORIAL HEADER ---
st.markdown("""
<div style="background: #0A1A12; padding: 18px 24px; border-radius: 12px; border: 1px solid #1B432E; box-shadow: 0 1px 2px rgba(0,0,0,0.03); margin-bottom: 14px; display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 12px;">
    <div>
        <div style="display: flex; align-items: center; gap: 8px;">
            <span style="background: #10B981; color: #040B07 !important; font-weight: 700; font-size: 11px; padding: 3px 9px; border-radius: 4px; letter-spacing: 0.6px; text-transform: uppercase;">PRISM CLINICAL v3.0</span>
            <span style="background: #06321C; color: #6EE7B7 !important; font-weight: 600; font-size: 11.5px; padding: 3px 10px; border-radius: 4px; border: 1px solid #10B981;">Volatile RAM Stream • Zero Video Stored</span>
        </div>
        <h2 style="color: #ECFDF5; margin: 7px 0 2px 0; font-size: 21px; font-weight: 800; letter-spacing: -0.4px;">Student Behavioral, Psychological & Ergonomic Observation Suite</h2>
        <p style="color: #86B8A2 !important; margin: 0; font-size: 13px;">
            60 FPS 3D PnP Cranial Kinematics, FACS Emotional Affect Decoupling & Oculomotor Vigilance Dossier for Educators and School Counselors.
        </p>
    </div>
</div>
""", unsafe_allow_html=True)

tab1, tab2, tab3 = st.tabs([
    "Live Observation & Teacher Report Card",
    "Teacher 'What-If' Readiness Simulator",
    "CBSE AI (Code 843) Model Evaluation"
])

# --- TAB 1: 60 FPS IN-BROWSER CLINICAL ENGINE + REPORT CARD ---
with tab1:
    clinical_webgl_html = """
    <!DOCTYPE html>
    <html>
    <head>
        <meta charset="utf-8">
        <style>
            @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&family=JetBrains+Mono:wght@500;600;700&display=swap');
            * { box-sizing: border-box; margin: 0; padding: 0; font-family: 'Plus Jakarta Sans', -apple-system, sans-serif; }
            html, body { max-width: 100%; overflow-x: hidden; }
            body { background: #040B07; color: #ECFDF5; padding: 4px; }
            .mono { font-family: 'JetBrains Mono', monospace; }

            /* Layout Grid */
            .workspace { display: grid; grid-template-columns: 1.28fr 1fr; gap: 16px; max-width: 1440px; margin: 0 auto; }
            .workspace > *, .domains-grid > *, .summary-strip > *, .grid-3 > *, .config-bar > * { min-width: 0; }
            @media (max-width: 980px) { .workspace { grid-template-columns: 1fr; } }

            /* Swiss Editorial Cards */
            .card { background: #0A1A12; border: 1px solid #1B432E; border-radius: 10px; padding: 15px; box-shadow: inset 0 1px 0 rgba(167, 243, 208, 0.06), 0 8px 22px rgba(0, 0, 0, 0.26); }
            .card-header { display: flex; justify-content: space-between; align-items: center; margin-bottom: 11px; padding-bottom: 8px; border-bottom: 1px solid #143322; }
            .card-title { font-size: 11.5px; font-weight: 800; text-transform: uppercase; letter-spacing: 0.7px; color: #86B8A2; }

            /* Tactile Mechanical Buttons */
            .controls-bar { display: flex; flex-wrap: wrap; gap: 8px; margin-bottom: 12px; align-items: center; justify-content: space-between; }
            .btn { padding: 8px 14px; border-radius: 7px; font-weight: 700; font-size: 12px; cursor: pointer; transition: all 0.12s ease; display: inline-flex; align-items: center; gap: 6px; border: 1px solid transparent; user-select: none; }
            .btn:active { transform: translateY(1.5px); }
            .btn-obsidian { background: #10B981; color: #040B07; border-color: #059669; box-shadow: 0 2px 0 #064E3B; }
            .btn-obsidian:hover { background: #34D399; }
            .btn-stone { background: #0F2419; color: #ECFDF5; border-color: #1B432E; box-shadow: 0 2px 0 #07150E; }
            .btn-stone:hover { background: #143322; }
            .btn-forest { background: #166534; color: #ECFDF5; border-color: #14532D; box-shadow: 0 2px 0 #052E16; }
            .btn-forest:hover { background: #166534; }

            /* Video Canvas Container */
            .canvas-wrap { position: relative; width: 100%; aspect-ratio: 16/10; background: #020704; border-radius: 8px; overflow: hidden; border: 1px solid #1B432E; }
            video { display: none; }
            canvas { width: 100%; height: 100%; object-fit: cover; transform: scaleX(-1); }

            /* Floating HUD Pills */
            .hud-top { position: absolute; top: 10px; left: 10px; right: 10px; display: flex; justify-content: space-between; gap: 6px; flex-wrap: wrap; z-index: 10; pointer-events: none; }
            .hud-pill { background: rgba(7, 19, 13, 0.92); color: #ECFDF5; border: 1px solid #1B432E; padding: 4px 10px; border-radius: 5px; font-size: 11px; font-weight: 700; box-shadow: 0 2px 5px rgba(0,0,0,0.12); }
            .hud-banner { position: absolute; bottom: 10px; left: 50%; transform: translateX(-50%); width: 95%; text-align: center; padding: 9px 14px; border-radius: 6px; font-weight: 700; font-size: 12.5px; z-index: 10; box-shadow: 0 4px 12px rgba(0,0,0,0.18); transition: 0.15s; }
            .banner-ok { background: #062817; color: #6EE7B7; border: 1px solid #10B981; }
            .banner-warn { background: #271E07; color: #FCD34D; border: 1px solid #F59E0B; }
            .banner-danger { background: #2B0B11; color: #FCA5A5; border: 1px solid #F43F5E; }

            /* Config Bar */
            .config-bar { display: grid; grid-template-columns: 1.1fr 1fr 1fr; gap: 12px; margin-top: 12px; padding-top: 11px; border-top: 1px solid #143322; font-size: 11.5px; color: #86B8A2; }
            .input-field { padding: 6px 9px; border: 1px solid #1B432E; border-radius: 6px; font-size: 12px; font-weight: 600; width: 100%; color: #ECFDF5; background: #0F2419; }
            input[type=range] { width: 100%; accent-color: #10B981; cursor: pointer; }

            /* Telemetry Stack */
            .telemetry-stack { display: flex; flex-direction: column; gap: 12px; }
            .grid-3 { display: grid; grid-template-columns: repeat(3, 1fr); gap: 8px; }
            .stat-cell { background: #0F2419; border: 1px solid #1B432E; border-radius: 7px; padding: 9px 11px; }
            .stat-label { font-size: 10.5px; font-weight: 700; text-transform: uppercase; letter-spacing: 0.4px; color: #86B8A2; }
            .stat-val { font-size: 18px; font-weight: 800; color: #ECFDF5; margin-top: 3px; font-family: 'JetBrains Mono', monospace; font-variant-numeric: tabular-nums; }
            .stat-sub { font-size: 11px; font-weight: 600; color: #A7F3D0; margin-top: 2px; }

            /* Meters */
            .meter-row { margin-top: 9px; }
            .meter-label { display: flex; justify-content: space-between; font-size: 11px; font-weight: 700; color: #A7F3D0; margin-bottom: 4px; }
            .meter-track { width: 100%; height: 7px; background: #143322; border-radius: 99px; overflow: hidden; }
            .meter-fill { height: 100%; width: 0%; border-radius: 99px; transition: width 0.32s cubic-bezier(0.22, 1, 0.36, 1), background-color 0.25s ease; will-change: width; }

            /* Status Tags */
            .tag { padding: 3px 8px; border-radius: 4px; font-size: 10.5px; font-weight: 800; letter-spacing: 0.3px; display: inline-block; text-transform: uppercase; }
            .tag-forest { background: #06321C; color: #6EE7B7; border: 1px solid #10B981; }
            .tag-slate { background: #0F291E; color: #A7F3D0; border: 1px solid #2DD4BF; }
            .tag-ochre { background: #1A2E05; color: #BEF264; border: 1px solid #84CC16; }
            .tag-crimson { background: #1F3306; color: #D9F99D; border: 1px solid #A3E635; }

            /* --- REPORT CARD DOSSIER --- */
            .report-section { max-width: 1440px; margin: 18px auto 0 auto; background: #0A1A12; border: 1px solid #1B432E; border-radius: 12px; padding: 22px; box-shadow: 0 2px 8px rgba(0, 0, 0, 0.04); }
            .report-top { display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 16px; padding-bottom: 16px; border-bottom: 2px solid #143322; }
            .score-hero { display: flex; align-items: center; gap: 16px; background: #0F2419; border: 1px solid #1B432E; padding: 12px 18px; border-radius: 10px; }
            .score-box { width: 70px; height: 70px; border-radius: 10px; background: #14532D; color: #FFFFFF; display: flex; flex-direction: column; align-items: center; justify-content: center; font-weight: 800; font-family: 'JetBrains Mono', monospace; }
            .score-num { font-size: 24px; line-height: 1; }
            .score-den { font-size: 10px; opacity: 0.85; margin-top: 2px; }

            .domains-grid { display: grid; grid-template-columns: repeat(3, 1fr); gap: 14px; margin-top: 16px; }
            @media (max-width: 980px) { .domains-grid { grid-template-columns: 1fr; } }
            .domain-card { background: #0F2419; border: 1px solid #1B432E; border-radius: 9px; padding: 14px; display: flex; flex-direction: column; justify-content: space-between; }
            .domain-head { display: flex; justify-content: space-between; align-items: flex-start; gap: 8px; margin-bottom: 6px; }
            .domain-name { font-size: 13px; font-weight: 800; color: #ECFDF5; }
            .domain-score { font-size: 15px; font-weight: 800; color: #34D399; font-family: 'JetBrains Mono', monospace; }
            .domain-desc { font-size: 11.5px; color: #86B8A2; line-height: 1.45; margin-top: 6px; }
            .domain-meta { font-size: 11px; color: #A7F3D0; margin-top: 9px; padding-top: 7px; border-top: 1px dashed #1B432E; font-weight: 600; font-family: 'JetBrains Mono', monospace; }

            .summary-strip { display: grid; grid-template-columns: repeat(6, 1fr); gap: 8px; margin-top: 14px; background: #07150E; padding: 10px; border-radius: 8px; border: 1px solid #1B432E; }
            @media (max-width: 980px) { .summary-strip { grid-template-columns: repeat(3, 1fr); } }
            @media (max-width: 768px) { .config-bar { grid-template-columns: 1fr; } }
            @media (max-width: 560px) {
                .grid-3 { grid-template-columns: repeat(2, 1fr); }
                .summary-strip { grid-template-columns: repeat(2, 1fr); }
                .score-hero { flex-direction: column; align-items: flex-start; }
                .report-section { padding: 14px; }
            }
            @media (max-width: 380px) { .grid-3 { grid-template-columns: 1fr; } }
            .strip-item { text-align: center; }
            .strip-lbl { font-size: 10px; font-weight: 700; text-transform: uppercase; color: #86B8A2; }
            .strip-val { font-size: 13.5px; font-weight: 800; color: #ECFDF5; font-family: 'JetBrains Mono', monospace; margin-top: 2px; }

            .teacher-box { margin-top: 16px; background: #072214; border: 1px solid #1B432E; border-left: 4px solid #10B981; border-radius: 8px; padding: 14px 18px; }
            .teacher-title { font-size: 11.5px; font-weight: 800; color: #34D399; text-transform: uppercase; letter-spacing: 0.6px; margin-bottom: 5px; }
            .teacher-text { font-size: 13px; color: #D1FAE5; line-height: 1.5; font-weight: 500; }

            @page {
                size: auto;
                margin: 12mm;
                background: #040B07;
            }
            @media print {
                * { -webkit-print-color-adjust: exact !important; print-color-adjust: exact !important; }
                html, body { background: #040B07 !important; color: #ECFDF5 !important; }
                .workspace { display: none !important; }
                .report-section { border: 1px solid rgba(52, 211, 153, 0.24) !important; background: #0A1A12 !important; box-shadow: none !important; margin: 0; padding: 16px; }
            }
        </style>
    </head>
    <body>
        <div class="workspace">
            <!-- LEFT: 60 FPS VISION & CALIBRATION -->
            <div class="card">
                <div class="controls-bar">
                    <div style="display:flex; gap:8px; flex-wrap:wrap;">
                        <button id="startBtn" class="btn btn-obsidian">Start 60 FPS Observation</button>
                        <button id="calBtn" class="btn btn-stone" title="Sit straight and click to lock your 0.0° neutral head & eye baseline">Calibrate Neutral Zero (0.0°)</button>
                        <button id="audioBtn" class="btn btn-stone">Sound FX: ON</button>
                    </div>
                    <div style="display:flex; gap:6px;">
                        <button id="resetBtn" class="btn btn-stone">Reset Counters</button>
                        <button id="csvBtn" class="btn btn-forest">Export CSV Log</button>
                    </div>
                </div>

                <div class="canvas-wrap">
                    <div class="hud-top">
                        <div style="display:flex; gap:6px; flex-wrap:wrap;">
                            <div class="hud-pill mono" id="fpsBadge">60 FPS GPU</div>
                            <div class="hud-pill mono" id="calBadge">Baseline: Auto-Lock</div>
                            <div class="hud-pill mono" id="spineBadge">C7 Load: 5.0 kg</div>
                        </div>
                        <div class="hud-pill" id="affectHudPill" style="background:#062817; color:#6EE7B7; border-color:#10B981;">Affect: Calm & Receptive</div>
                    </div>
                    <video id="webcam" autoplay playsinline></video>
                    <canvas id="output_canvas" width="960" height="600"></canvas>
                    <div id="alertBanner" class="hud-banner banner-ok">
                        Click "Start 60 FPS Observation" to initialize 3D PnP Cranial Matrix & FACS Tracking
                    </div>
                </div>

                <div class="config-bar">
                    <div>
                        <label style="font-weight:700; display:block; margin-bottom:4px;">Student Identifier:</label>
                        <input type="text" id="studentNameInput" class="input-field" value="Student #01 (Class 12)">
                    </div>
                    <div>
                        <label style="font-weight:700; display:block; margin-bottom:4px;">Head Tilt Sensitivity: <span id="tiltSensVal" class="mono">5.5°</span></label>
                        <input type="range" id="tiltSens" min="3.0" max="14.0" step="0.5" value="5.5">
                    </div>
                    <div>
                        <label style="font-weight:700; display:block; margin-bottom:4px;">Eye Closure Sensitivity: <span id="eyeSensVal" class="mono">0.42</span></label>
                        <input type="range" id="eyeSens" min="0.28" max="0.62" step="0.02" value="0.42">
                    </div>
                </div>
            </div>

            <!-- RIGHT: REAL-TIME CLINICAL TELEMETRY -->
            <div class="telemetry-stack">
                <!-- 1. OCULOMOTOR, 2.0S MICRO-SLEEP & YAWN ENGINE -->
                <div class="card">
                    <div class="card-header">
                        <span class="card-title">Oculomotor Vigilance (2.00s Micro-Sleep & Yawn Counter)</span>
                        <span id="eyeStateBadge" class="tag tag-forest">EYES OPEN</span>
                    </div>
                    <div class="grid-3">
                        <div class="stat-cell">
                            <div class="stat-label">Eye Closed Timer</div>
                            <div class="stat-val" id="closedMsVal">0.00 s</div>
                            <div class="stat-sub" id="earLiveSub">3D EAR: 0.30</div>
                        </div>
                        <div class="stat-cell">
                            <div class="stat-label">2s Micro-Sleeps</div>
                            <div class="stat-val" id="microSleepVal" style="color:#D9F99D;">0</div>
                            <div class="stat-sub" id="blinkSub">Blinks: 0</div>
                        </div>
                        <div class="stat-cell">
                            <div class="stat-label">Yawns Counted</div>
                            <div class="stat-val" id="yawnCountVal" style="color:#A3E635;">0</div>
                            <div class="stat-sub" id="yawnHoldSub">Hold: 0.0s / 0.8s</div>
                        </div>
                    </div>
                    <div class="meter-row">
                        <div class="meter-label">
                            <span>2.00-Second Micro-Sleep Threshold Progress</span>
                            <span id="eyeClosurePctTxt" class="mono">0.00s / 2.00s</span>
                        </div>
                        <div class="meter-track"><div id="eyeBar" class="meter-fill" style="background:#10B981;"></div></div>
                    </div>
                    <div class="meter-row" style="margin-top:6px;">
                        <div class="meter-label">
                            <span>Yawn Opening Ratio (Counts +1 at 0.8s Hold)</span>
                            <span id="yawnMeterTxt" class="mono">0%</span>
                        </div>
                        <div class="meter-track"><div id="yawnBar" class="meter-fill" style="background:#A3E635;"></div></div>
                    </div>
                </div>

                <!-- 2. SMILE-DECOUPLED AFFECT & MUSCLE TENSION -->
                <div class="card">
                    <div class="card-header">
                        <span class="card-title">FACS Emotional Affect & Muscle Tension (Smile-Proof)</span>
                        <span id="moodStateBadge" class="tag tag-slate">CALM & RECEPTIVE</span>
                    </div>
                    <div class="grid-3">
                        <div class="stat-cell">
                            <div class="stat-label">Smile Affinity (AU12)</div>
                            <div class="stat-val" id="smileVal" style="color:#34D399;">0%</div>
                            <div class="stat-sub" id="smileLockSub">Duchenne Filter: Idle</div>
                        </div>
                        <div class="stat-cell">
                            <div class="stat-label">Brow Furrow (AU4)</div>
                            <div class="stat-val" id="browStressVal">0%</div>
                            <div class="stat-sub" id="jawSub">Jaw Clench: 0%</div>
                        </div>
                        <div class="stat-cell">
                            <div class="stat-label">Academic Stress</div>
                            <div class="stat-val" id="stressIndexVal">4%</div>
                            <div class="stat-sub">Smile-Compensated</div>
                        </div>
                    </div>
                </div>

                <!-- 3. 3D PNP MATRIX CRANIAL KINEMATICS -->
                <div class="card">
                    <div class="card-header">
                        <span class="card-title">3D Skull Matrix Kinematics (Roll, Pitch, Yaw)</span>
                        <span id="postureStateBadge" class="tag tag-forest">ALIGNED (0.0°)</span>
                    </div>
                    <div class="grid-3">
                        <div class="stat-cell">
                            <div class="stat-label">Roll (Head Tilt)</div>
                            <div class="stat-val" id="rollVal">0.0°</div>
                            <div class="stat-sub" id="rollSub">Level Horizon</div>
                        </div>
                        <div class="stat-cell">
                            <div class="stat-label">Pitch (Neck Flex)</div>
                            <div class="stat-val" id="pitchVal">0.0°</div>
                            <div class="stat-sub" id="pitchSub">Neutral C7</div>
                        </div>
                        <div class="stat-cell">
                            <div class="stat-label">Yaw (Gaze Turn)</div>
                            <div class="stat-val" id="yawVal">0.0°</div>
                            <div class="stat-sub" id="nodSub">Head Nods: 0</div>
                        </div>
                    </div>
                </div>
            </div>
        </div>

        <!-- BOTTOM: TEACHER & COUNSELOR DIAGNOSTIC REPORT CARD -->
        <div class="report-section" id="printableReport">
            <div class="report-top">
                <div>
                    <div style="display:flex; align-items:center; gap:8px;">
                        <span class="tag tag-slate">OFFICIAL TEACHER & COUNSELOR DIAGNOSTIC DOSSIER</span>
                        <span id="sessionDurationBadge" class="mono" style="font-size:11.5px; color:#86B8A2; font-weight:700;">Session Time: 00:00</span>
                    </div>
                    <h3 style="font-size: 19px; font-weight: 800; color: #ECFDF5; margin-top: 6px;">
                        Student Behavioral & Psychological Report Card — <span id="reportStudentName" style="color:#34D399;">Student #01 (Class 12)</span>
                    </h3>
                    <p style="font-size: 12px; color: #86B8A2; margin-top: 2px;">
                        Real-time psychological, attentional, and biomechanical assessment enabling teachers to understand the student's internal state and adapt instruction.
                    </p>
                </div>

                <div style="display:flex; align-items:center; gap:14px; flex-wrap:wrap;">
                    <div class="score-hero">
                        <div class="score-box" id="overallScoreCircle">
                            <span class="score-num" id="overallScoreVal">95</span>
                            <span class="score-den">/ 100</span>
                        </div>
                        <div>
                            <div style="font-size:10.5px; font-weight:800; text-transform:uppercase; letter-spacing:0.5px; color:#86B8A2;">Classroom Attentiveness Verdict</div>
                            <div id="attentiveVerdictTxt" style="font-size:15.5px; font-weight:800; color:#34D399; margin-top:2px;">ATTENTIVE IN CLASS (GRADE A+)</div>
                            <div id="verdictSubTxt" style="font-size:11.5px; color:#A7F3D0; margin-top:1px;">Sustained visual focus, calm facial musculature & aligned posture</div>
                        </div>
                    </div>
                    <button id="printReportBtn" class="btn btn-obsidian" style="padding:10px 15px;">Print / Save PDF Dossier</button>
                </div>
            </div>

            <!-- EXISTING TELEMETRY SUMMARY BAR -->
            <div class="summary-strip">
                <div class="strip-item">
                    <div class="strip-lbl">PERCLOS Vigilance</div>
                    <div class="strip-val" id="stripPerclos">0.0%</div>
                </div>
                <div class="strip-item">
                    <div class="strip-lbl">2.0s Micro-Sleeps</div>
                    <div class="strip-val" id="stripMs" style="color:#FCA5A5;">0</div>
                </div>
                <div class="strip-item">
                    <div class="strip-lbl">Yawn Count</div>
                    <div class="strip-val" id="stripYawns" style="color:#FCD34D;">0</div>
                </div>
                <div class="strip-item">
                    <div class="strip-lbl">Spontaneous Blinks</div>
                    <div class="strip-val" id="stripBlinks">0</div>
                </div>
                <div class="strip-item">
                    <div class="strip-lbl">C7 Spine Load</div>
                    <div class="strip-val" id="stripSpine">5.0 kg</div>
                </div>
                <div class="strip-item">
                    <div class="strip-lbl">On-Task Gaze</div>
                    <div class="strip-val" id="stripGaze">100%</div>
                </div>
            </div>

            <!-- 6 REQUIRED CLINICAL & PSYCHOLOGICAL DOMAINS -->
            <div class="domains-grid">
                <!-- 1. Academic Stress & Muscle Tension -->
                <div class="domain-card">
                    <div>
                        <div class="domain-head">
                            <span class="domain-name">1. Academic Stress & Muscle Tension</span>
                            <span class="tag tag-forest" id="d1Badge">RELAXED</span>
                        </div>
                        <div class="domain-score" id="d1Score">96 / 100</div>
                        <div class="meter-track" style="margin-top:6px;"><div id="d1Bar" class="meter-fill" style="width:96%; background:#14532D;"></div></div>
                        <p class="domain-desc">
                            Measures corrugator supercilii brow furrowing (AU4), inner-brow compression, and masseter jaw clenching while zeroing out false squint strain during smiles.
                        </p>
                    </div>
                    <div class="domain-meta" id="d1Meta">Stress: 4% | Brow Furrow: 0% | Jaw Clench: 0%</div>
                </div>

                <!-- 2. Mood & Emotional Affect -->
                <div class="domain-card">
                    <div>
                        <div class="domain-head">
                            <span class="domain-name">2. Mood & Emotional Affect</span>
                            <span class="tag tag-slate" id="d2Badge">CALM & RECEPTIVE</span>
                        </div>
                        <div class="domain-score" id="d2Score">94 / 100</div>
                        <div class="meter-track" style="margin-top:6px;"><div id="d2Bar" class="meter-fill" style="width:94%; background:#4ADE80;"></div></div>
                        <p class="domain-desc">
                            Classifies student emotional valence (Joyful/Smiling, Calm & Receptive, Curious, Perplexed, or Frustrated) via Duchenne zygomaticus and brow geometry.
                        </p>
                    </div>
                    <div class="domain-meta" id="d2Meta">Affect: Calm & Receptive | Smile Affinity: 0%</div>
                </div>

                <!-- 3. Attention & Concentration -->
                <div class="domain-card">
                    <div>
                        <div class="domain-head">
                            <span class="domain-name">3. Attention & Concentration</span>
                            <span class="tag tag-forest" id="d3Badge">FOCUSED ON CLASS</span>
                        </div>
                        <div class="domain-score" id="d3Score">98 / 100</div>
                        <div class="meter-track" style="margin-top:6px;"><div id="d3Bar" class="meter-fill" style="width:98%; background:#22C55E;"></div></div>
                        <p class="domain-desc">
                            Quantifies percentage of classroom observation with cranial yaw and gaze locked inside the primary instructional zone (±14°) without off-task drift.
                        </p>
                    </div>
                    <div class="domain-meta" id="d3Meta">On-Task Gaze: 100% | Distraction Drifts: 0</div>
                </div>

                <!-- 4. Active Listening & Comprehension -->
                <div class="domain-card">
                    <div>
                        <div class="domain-head">
                            <span class="domain-name">4. Active Listening & Comprehension</span>
                            <span class="tag tag-forest" id="d4Badge">HIGH ABSORPTION</span>
                        </div>
                        <div class="domain-score" id="d4Score">92 / 100</div>
                        <div class="meter-track" style="margin-top:6px;"><div id="d4Bar" class="meter-fill" style="width:92%; background:#A3E635;"></div></div>
                        <p class="domain-desc">
                            Synthesizes affirmative vertical head-nod kinematics, attentive brow elevation, and low perplexity frowning to gauge real-time concept comprehension.
                        </p>
                    </div>
                    <div class="domain-meta" id="d4Meta">Affirmative Nods: 0 | Perplexity Index: 0%</div>
                </div>

                <!-- 5. Cervical Spine & Ergonomics -->
                <div class="domain-card">
                    <div>
                        <div class="domain-head">
                            <span class="domain-name">5. Cervical Spine & Ergonomics</span>
                            <span class="tag tag-forest" id="d5Badge">OPTIMAL SPINE</span>
                        </div>
                        <div class="domain-score" id="d5Score">95 / 100</div>
                        <div class="meter-track" style="margin-top:6px;"><div id="d5Bar" class="meter-fill" style="width:95%; background:#14532D;"></div></div>
                        <p class="domain-desc">
                            Calculates C7 cervical vertebra mechanical load (Hansraj Physics Model) from 3D PnP skull matrix Roll (lateral tilt) and Pitch (forward neck flexion).
                        </p>
                    </div>
                    <div class="domain-meta" id="d5Meta">C7 Load: 5.0 kg | Upright Alignment: 100%</div>
                </div>

                <!-- 6. Cognitive Fatigue & Alertness -->
                <div class="domain-card">
                    <div>
                        <div class="domain-head">
                            <span class="domain-name">6. Cognitive Fatigue & Alertness</span>
                            <span class="tag tag-forest" id="d6Badge">PEAK VIGILANCE</span>
                        </div>
                        <div class="domain-score" id="d6Score">96 / 100</div>
                        <div class="meter-track" style="margin-top:6px;"><div id="d6Bar" class="meter-fill" style="width:96%; background:#14532D;"></div></div>
                        <p class="domain-desc">
                            Tracks Locus Coeruleus arousal via rolling PERCLOS eyelid closure, 2.0-second clinical micro-sleeps, spontaneous blink rate, and yawning frequency.
                        </p>
                    </div>
                    <div class="domain-meta" id="d6Meta">PERCLOS: 0.0% | 2s Micro-Sleeps: 0 | Yawns: 0</div>
                </div>
            </div>

            <!-- TEACHER PEDAGOGICAL GUIDANCE -->
            <div class="teacher-box" id="teacherBoxWrap">
                <div class="teacher-title" id="teacherTitleEl">Teacher & Counselor Psychological & Pedagogical Guidance</div>
                <div class="teacher-text" id="teacherAdviceTxt">
                    Student is demonstrating calm facial musculature, strong visual attentiveness, and healthy cervical posture. Current classroom pacing matches the student's cognitive readiness.
                </div>
            </div>
        </div>

        <script type="module">
            try {
                if (window.frameElement) {
                    window.frameElement.setAttribute("allow", "camera *; microphone *; autoplay *");
                }
                if (window.parent && window.parent.document) {
                    const iframes = window.parent.document.querySelectorAll("iframe");
                    iframes.forEach(f => f.setAttribute("allow", "camera *; microphone *; autoplay *"));
                }
            } catch (e) {}

            import { FaceLandmarker, FilesetResolver } from "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/+esm";

            const video = document.getElementById("webcam");
            const canvas = document.getElementById("output_canvas");
            const ctx = canvas.getContext("2d");

            const startBtn = document.getElementById("startBtn");
            const calBtn = document.getElementById("calBtn");
            const audioBtn = document.getElementById("audioBtn");
            const resetBtn = document.getElementById("resetBtn");
            const csvBtn = document.getElementById("csvBtn");
            const printReportBtn = document.getElementById("printReportBtn");
            const studentNameInput = document.getElementById("studentNameInput");
            const tiltSensSlider = document.getElementById("tiltSens");
            const eyeSensSlider = document.getElementById("eyeSens");

            let faceLandmarker = null;
            let running = false;
            let audioEnabled = true;
            let audioCtx = null;
            let lastAlertToneMs = 0;

            // --- TACTILE MECHANICAL SOUND SYNTHESIZER ---
            function ensureAudio() {
                if (!audioCtx) {
                    audioCtx = new (window.AudioContext || window.webkitAudioContext)();
                }
                if (audioCtx.state === "suspended") {
                    audioCtx.resume();
                }
            }

            function playMechanicalClick(freq = 820) {
                if (!audioEnabled) return;
                try {
                    ensureAudio();
                    const t = audioCtx.currentTime;
                    const osc = audioCtx.createOscillator();
                    const gain = audioCtx.createGain();
                    osc.type = "triangle";
                    osc.frequency.setValueAtTime(freq, t);
                    osc.frequency.exponentialRampToValueAtTime(140, t + 0.028);
                    gain.gain.setValueAtTime(0.22, t);
                    gain.gain.exponentialRampToValueAtTime(0.001, t + 0.028);
                    osc.connect(gain);
                    gain.connect(audioCtx.destination);
                    osc.start(t);
                    osc.stop(t + 0.032);
                } catch (e) {}
            }

            function playEventChime(f1 = 587.33, f2 = 880, dur = 0.18) {
                if (!audioEnabled) return;
                const now = performance.now();
                if (now - lastAlertToneMs < 750) return;
                lastAlertToneMs = now;
                try {
                    ensureAudio();
                    [f1, f2].forEach((f, i) => {
                        const t = audioCtx.currentTime + i * 0.085;
                        const osc = audioCtx.createOscillator();
                        const gain = audioCtx.createGain();
                        osc.type = "sine";
                        osc.frequency.setValueAtTime(f, t);
                        gain.gain.setValueAtTime(0.16, t);
                        gain.gain.exponentialRampToValueAtTime(0.001, t + dur);
                        osc.connect(gain);
                        gain.connect(audioCtx.destination);
                        osc.start(t);
                        osc.stop(t + dur + 0.01);
                    });
                } catch (e) {}
            }

            document.querySelectorAll("button").forEach(btn => {
                btn.addEventListener("pointerdown", () => playMechanicalClick(840));
            });
            document.querySelectorAll("input[type=range]").forEach(s => {
                s.addEventListener("input", () => playMechanicalClick(620));
            });

            studentNameInput.oninput = () => {
                document.getElementById("reportStudentName").innerText = studentNameInput.value || "Student #01";
            };
            tiltSensSlider.oninput = () => document.getElementById("tiltSensVal").innerText = parseFloat(tiltSensSlider.value).toFixed(1) + "°";
            eyeSensSlider.oninput = () => document.getElementById("eyeSensVal").innerText = parseFloat(eyeSensSlider.value).toFixed(2);

            audioBtn.onclick = () => {
                audioEnabled = !audioEnabled;
                audioBtn.innerText = audioEnabled ? "Sound FX: ON" : "Sound FX: OFF";
            };

            printReportBtn.onclick = () => window.print();

            // Calibration & State
            let cal = { roll: 0, pitch: 0, yaw: 0, earOpen: 0.29, browDistRatio: 0.65, mouthWidthRatio: 0.38, calibrated: false };
            let smooth = {
                roll: 0, pitch: 0, yaw: 0,
                leftClosure: 0, rightClosure: 0, earL: 0.29, earR: 0.29,
                smile: 0, browFurrow: 0, browRaise: 0, jawTension: 0, stress: 4,
                yawnSignal: 0
            };
            let rawCurrent = { roll: 0, pitch: 0, yaw: 0, ear: 0.29, browDistRatio: 0.65, mouthWidthRatio: 0.38 };

            // Counters
            let sessionStartMs = null;
            let totalFrames = 0;
            let attentiveFrames = 0;
            let uprightFrames = 0;
            let gazeDriftEvents = 0;
            let isDrifting = false;

            // 2.00s Micro-Sleep State Machine
            let isEyeClosed = false;
            let eyeClosedStartMs = null;
            let microSleepLatched = false;
            let blinkCount = 0;
            let microSleepCount = 0;
            let perclosWindow = [];

            // Yawn State Machine
            let yawnStartMs = null;
            let yawnLatched = false;
            let yawnCount = 0;

            // Affirmative Head Nod Detector
            let pitchHistory = [];
            let nodCount = 0;
            let lastNodMs = 0;

            let telemetryLog = [];
            let frameCount = 0;
            let lastFpsTime = performance.now();
            let currentFps = 60;

            resetBtn.onclick = () => {
                sessionStartMs = performance.now();
                totalFrames = 0;
                attentiveFrames = 0;
                uprightFrames = 0;
                gazeDriftEvents = 0;
                blinkCount = 0;
                microSleepCount = 0;
                yawnCount = 0;
                nodCount = 0;
                perclosWindow = [];
                telemetryLog = [];
            };

            calBtn.onclick = () => {
                cal.roll = rawCurrent.roll;
                cal.pitch = rawCurrent.pitch;
                cal.yaw = rawCurrent.yaw;
                cal.earOpen = Math.max(0.21, rawCurrent.ear);
                cal.browDistRatio = rawCurrent.browDistRatio;
                cal.mouthWidthRatio = rawCurrent.mouthWidthRatio;
                cal.calibrated = true;
                document.getElementById("calBadge").innerText = "Baseline: Locked (0.0°)";
                playEventChime(587.33, 880, 0.16);
            };

            csvBtn.onclick = () => {
                if (telemetryLog.length === 0) {
                    alert("Run the observation camera for a few seconds first to record telemetry rows.");
                    return;
                }
                const headers = Object.keys(telemetryLog[0]).join(",");
                const rows = telemetryLog.map(r => Object.values(r).join(",")).join("\\n");
                const blob = new Blob([headers + "\\n" + rows], { type: "text/csv" });
                const url = URL.createObjectURL(blob);
                const a = document.createElement("a");
                a.href = url;
                a.download = "prism_clinical_dossier.csv";
                a.click();
            };

            function dist3D(p1, p2, w, h) {
                return Math.hypot((p1.x - p2.x) * w, (p1.y - p2.y) * h, (p1.z - p2.z) * w);
            }

            function calc3DEAR(lms, idx, w, h) {
                const v1 = dist3D(lms[idx[1]], lms[idx[5]], w, h);
                const v2 = dist3D(lms[idx[2]], lms[idx[4]], w, h);
                const horiz = dist3D(lms[idx[0]], lms[idx[3]], w, h);
                return (v1 + v2) / (2.0 * horiz + 1e-6);
            }

            // Extract Euler Angles (Roll, Pitch, Yaw) in degrees from MediaPipe 4x4 Facial Transformation Matrix
            function extractMatrixEuler(matrixData) {
                const m = matrixData;
                // Column-major 4x4 matrix from MediaPipe
                const r00 = m[0], r01 = m[4], r02 = m[8];
                const r10 = m[1], r11 = m[5], r12 = m[9];
                const r20 = m[2], r21 = m[6], r22 = m[10];

                const pitch = Math.atan2(-r12, Math.hypot(r02, r22)) * (180 / Math.PI);
                const yaw = Math.atan2(r02, r22) * (180 / Math.PI);
                const roll = Math.atan2(r10, r11) * (180 / Math.PI);
                return { roll: -roll, pitch: -pitch, yaw: -yaw };
            }

            const LEFT_EYE_IDX = [33, 160, 158, 133, 153, 144];
            const RIGHT_EYE_IDX = [362, 385, 387, 263, 373, 380];

            async function initEngine() {
                startBtn.disabled = true;
                startBtn.innerText = "Loading 3D PnP Vision...";
                const vision = await FilesetResolver.forVisionTasks(
                    "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/wasm"
                );
                try {
                    faceLandmarker = await FaceLandmarker.createFromOptions(vision, {
                        baseOptions: {
                            modelAssetPath: "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task",
                            delegate: "GPU"
                        },
                        outputFaceBlendshapes: true,
                        outputFacialTransformationMatrixes: true,
                        runningMode: "VIDEO",
                        numFaces: 1
                    });
                } catch (gpuErr) {
                    console.warn("GPU delegate fallback to CPU:", gpuErr);
                    faceLandmarker = await FaceLandmarker.createFromOptions(vision, {
                        baseOptions: {
                            modelAssetPath: "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task",
                            delegate: "CPU"
                        },
                        outputFaceBlendshapes: true,
                        outputFacialTransformationMatrixes: true,
                        runningMode: "VIDEO",
                        numFaces: 1
                    });
                }
                startBtn.disabled = false;
            }

            startBtn.onclick = async () => {
                if (running) {
                    running = false;
                    if (video.srcObject) video.srcObject.getTracks().forEach(t => t.stop());
                    startBtn.innerText = "Start 60 FPS Observation";
                    return;
                }
                if (!faceLandmarker) await initEngine();
                try {
                    let stream;
                    try {
                        stream = await navigator.mediaDevices.getUserMedia({
                            video: { width: { ideal: 960 }, height: { ideal: 600 }, frameRate: { ideal: 60 } },
                            audio: false
                        });
                    } catch (e1) {
                        stream = await navigator.mediaDevices.getUserMedia({ video: true, audio: false });
                    }
                    video.srcObject = stream;
                    await video.play();
                    if (!sessionStartMs) sessionStartMs = performance.now();
                    running = true;
                    startBtn.innerText = "Pause Observation";
                    requestAnimationFrame(processFrame);
                } catch (err) {
                    alert("Camera Access Error: Please allow browser camera permission. " + err.message);
                }
            };

            function processFrame(now) {
                if (!running) return;

                frameCount++;
                if (now - lastFpsTime >= 500) {
                    currentFps = Math.round((frameCount * 1000) / (now - lastFpsTime));
                    document.getElementById("fpsBadge").innerText = `${currentFps} FPS GPU`;
                    frameCount = 0;
                    lastFpsTime = now;
                }

                const elapsedSec = Math.max(1, Math.floor((now - sessionStartMs) / 1000));
                const mins = String(Math.floor(elapsedSec / 60)).padStart(2, "0");
                const secs = String(elapsedSec % 60).padStart(2, "0");
                document.getElementById("sessionDurationBadge").innerText = `Session Time: ${mins}:${secs}`;

                const w = canvas.width;
                const h = canvas.height;
                ctx.drawImage(video, 0, 0, w, h);

                const res = faceLandmarker.detectForVideo(video, now);

                if (res.faceLandmarks && res.faceLandmarks.length > 0) {
                    totalFrames++;
                    const lms = res.faceLandmarks[0];
                    const blends = {};
                    if (res.faceBlendshapes && res.faceBlendshapes.length > 0) {
                        for (const b of res.faceBlendshapes[0].categories) {
                            blends[b.categoryName] = b.score;
                        }
                    }

                    // Reference invariant cranial distances
                    const interOcularDist = dist3D(lms[33], lms[263], w, h) + 1e-6;
                    const faceWidthDist = dist3D(lms[234], lms[454], w, h) + 1e-6;

                    // --- 1. DUAL-CHECK SMILE DETECTOR (BLENDSHAPE + GEOMETRIC LIP PULL) ---
                    const blendSmile = ((blends["mouthSmileLeft"] || 0) + (blends["mouthSmileRight"] || 0)) / 2.0;
                    const mouthWidthRatio = dist3D(lms[61], lms[291], w, h) / faceWidthDist;
                    const mouthCenterY = (lms[13].y + lms[14].y) / 2.0;
                    const cornersY = (lms[61].y + lms[291].y) / 2.0;
                    const cornerLift = Math.max(0, (mouthCenterY - cornersY) * 14.0);
                    const geomSmile = Math.min(1.0, Math.max(0, (mouthWidthRatio - cal.mouthWidthRatio) * 4.5 + cornerLift));

                    const fusedSmile = Math.min(1.0, Math.max(blendSmile, (blendSmile * 0.65) + (geomSmile * 0.35)));
                    smooth.smile = smooth.smile * 0.68 + fusedSmile * 0.32;
                    rawCurrent.mouthWidthRatio = mouthWidthRatio;

                    // --- 2. SMILE-PROOF STRESS & MUSCLE TENSION ENGINE ---
                    // Geometric inner-brow pinch (landmarks 107 & 336)
                    const browDistRatio = dist3D(lms[107], lms[336], w, h) / interOcularDist;
                    rawCurrent.browDistRatio = browDistRatio;
                    const geomBrowPinch = Math.min(1.0, Math.max(0, (cal.browDistRatio - browDistRatio) * 6.5));

                    const rawBrowDown = ((blends["browDownLeft"] || 0) + (blends["browDownRight"] || 0)) / 2.0;
                    const rawBrowInnerUp = blends["browInnerUp"] || 0;
                    const rawBrowOuterUp = ((blends["browOuterUpLeft"] || 0) + (blends["browOuterUpRight"] || 0)) / 2.0;
                    const rawJawPress = ((blends["mouthPressLeft"] || 0) + (blends["mouthPressRight"] || 0) + (blends["mouthShrugLower"] || 0)) / 3.0;
                    const rawSquint = ((blends["eyeSquintLeft"] || 0) + (blends["eyeSquintRight"] || 0)) / 2.0;
                    const rawFrown = ((blends["mouthFrownLeft"] || 0) + (blends["mouthFrownRight"] || 0)) / 2.0;

                    // HARD DUCHENNE SMILE LOCK:
                    // When smiling (smooth.smile > 0.16), cheek bunching naturally triggers eyeSquint, mouthPress, and slight browDown.
                    // We completely zero out those false-positive tension channels whenever a smile is present!
                    const isSmilingNow = smooth.smile > 0.18;
                    const smileDampener = isSmilingNow ? 0.0 : Math.max(0.0, 1.0 - (smooth.smile * 4.5));

                    const cleanBrowFurrow = ((rawBrowDown * 0.65) + (geomBrowPinch * 0.35)) * smileDampener;
                    const cleanJawTension = rawJawPress * smileDampener;
                    const cleanSquintStrain = Math.max(0.0, rawSquint - (smooth.smile * 1.8)) * smileDampener;

                    smooth.browFurrow = smooth.browFurrow * 0.72 + cleanBrowFurrow * 0.28;
                    smooth.browRaise = smooth.browRaise * 0.75 + (rawBrowInnerUp * 0.5 + rawBrowOuterUp * 0.5) * 0.25;
                    smooth.jawTension = smooth.jawTension * 0.72 + cleanJawTension * 0.28;

                    const targetStress = isSmilingNow
                        ? Math.max(2.0, 5.0 - smooth.smile * 4.0)
                        : ((smooth.browFurrow * 62.0) + (smooth.jawTension * 28.0) + (cleanSquintStrain * 14.0) + (rawFrown * 22.0));

                    smooth.stress = Math.min(100, Math.max(2, smooth.stress * 0.78 + targetStress * 0.22));

                    let moodLabel = "Calm & Receptive";
                    let moodTagClass = "tag tag-slate";
                    if (smooth.smile > 0.20) {
                        moodLabel = "Positive & Joyful (Smiling)";
                        moodTagClass = "tag tag-forest";
                    } else if (smooth.browFurrow > 0.32) {
                        moodLabel = "Perplexed / Concentrating Hard";
                        moodTagClass = "tag tag-ochre";
                    } else if (smooth.stress > 45) {
                        moodLabel = "Stressed / Muscular Tension";
                        moodTagClass = "tag tag-crimson";
                    } else if (smooth.browRaise > 0.26) {
                        moodLabel = "Curious & Engaged";
                        moodTagClass = "tag tag-forest";
                    }

                    // --- 3. PRECISION EYE CLOSURE & EXACT 2.00-SECOND MICRO-SLEEP ENGINE ---
                    const earL = calc3DEAR(lms, LEFT_EYE_IDX, w, h);
                    const earR = calc3DEAR(lms, RIGHT_EYE_IDX, w, h);
                    const rawEarAvg = (earL + earR) / 2.0;
                    // Compensate EAR for cheek lift only during strong smiles
                    const avgEar = rawEarAvg + (smooth.smile * 0.025);
                    rawCurrent.ear = rawEarAvg;

                    const earClosureL = Math.min(1, Math.max(0, (cal.earOpen - (earL + smooth.smile * 0.025)) / (cal.earOpen * 0.44)));
                    const earClosureR = Math.min(1, Math.max(0, (cal.earOpen - (earR + smooth.smile * 0.025)) / (cal.earOpen * 0.44)));

                    const neuralBlinkL = Math.max(0, (blends["eyeBlinkRight"] || 0) - (smooth.smile * 0.16));
                    const neuralBlinkR = Math.max(0, (blends["eyeBlinkLeft"] || 0) - (smooth.smile * 0.16));
                    const maxNeuralBlink = Math.max(neuralBlinkL, neuralBlinkR);

                    const fusedL = Math.max(neuralBlinkL, (neuralBlinkL * 0.65) + (earClosureL * 0.35));
                    const fusedR = Math.max(neuralBlinkR, (neuralBlinkR * 0.65) + (earClosureR * 0.35));

                    smooth.leftClosure = smooth.leftClosure * 0.35 + fusedL * 0.65;
                    smooth.rightClosure = smooth.rightClosure * 0.35 + fusedR * 0.65;
                    smooth.earL = smooth.earL * 0.6 + earL * 0.4;
                    smooth.earR = smooth.earR * 0.6 + earR * 0.4;

                    const meanClosure = (smooth.leftClosure + smooth.rightClosure) / 2.0;
                    const eyeThresh = parseFloat(eyeSensSlider.value);

                    // Multi-criteria eye closure trigger so closing eyes is detected 100% reliably
                    const eyesCurrentlyShut = (
                        meanClosure >= eyeThresh ||
                        maxNeuralBlink >= (eyeThresh + 0.04) ||
                        (avgEar < cal.earOpen * 0.66 && smooth.smile < 0.45)
                    );

                    let closedDurationMs = 0;
                    if (eyesCurrentlyShut) {
                        if (!isEyeClosed) {
                            isEyeClosed = true;
                            eyeClosedStartMs = now;
                            microSleepLatched = false;
                        }
                        closedDurationMs = Math.round(now - eyeClosedStartMs);

                        // EXACT 2.00 SECOND (2000 ms) MICRO-SLEEP COUNTER
                        if (closedDurationMs >= 2000 && !microSleepLatched) {
                            microSleepCount++;
                            microSleepLatched = true;
                            playEventChime(880, 440, 0.30);
                        }
                    } else {
                        if (isEyeClosed) {
                            const totalClosed = now - eyeClosedStartMs;
                            if (totalClosed >= 55 && totalClosed < 600) {
                                blinkCount++;
                            }
                            isEyeClosed = false;
                            eyeClosedStartMs = null;
                            microSleepLatched = false;
                        }
                    }

                    perclosWindow.push(eyesCurrentlyShut ? 1 : 0);
                    if (perclosWindow.length > 1800) perclosWindow.shift();
                    const perclosPct = (perclosWindow.reduce((a, b) => a + b, 0) / perclosWindow.length) * 100;

                    // --- 4. SCALE-INVARIANT YAWN COUNTER (INTER-OCULAR NORMALIZED + JAW OPEN) ---
                    const innerLipVert = dist3D(lms[13], lms[14], w, h);
                    const outerLipVert = dist3D(lms[0], lms[17], w, h);
                    // Normalize vertical mouth opening against inter-ocular distance (invariant when mouth opens!)
                    const mouthOpenRatio = ((innerLipVert * 0.65) + (outerLipVert * 0.35)) / interOcularDist;
                    const jawOpenBlend = blends["jawOpen"] || 0;

                    const rawYawn = (smooth.smile > 0.40)
                        ? 0.0
                        : Math.max(jawOpenBlend, (jawOpenBlend * 0.55) + (Math.min(1.0, mouthOpenRatio / 0.52) * 0.45));

                    smooth.yawnSignal = smooth.yawnSignal * 0.60 + rawYawn * 0.40;

                    let yawnHoldSec = 0;
                    if (smooth.yawnSignal >= 0.42 && mouthOpenRatio >= 0.34) {
                        if (!yawnStartMs) {
                            yawnStartMs = now;
                            yawnLatched = false;
                        }
                        yawnHoldSec = (now - yawnStartMs) / 1000;
                        if ((now - yawnStartMs >= 800) && !yawnLatched) {
                            yawnCount++;
                            yawnLatched = true;
                            playEventChime(440, 587.33, 0.22);
                        }
                    } else {
                        yawnStartMs = null;
                        yawnLatched = false;
                    }

                    // --- 5. 3D PNP SKULL MATRIX CRANIAL KINEMATICS (ROLL, PITCH, YAW) ---
                    const pLeftEye = lms[33];
                    const pRightEye = lms[263];
                    const pForehead = lms[10];
                    const pChin = lms[152];
                    const pLeftCheek = lms[234];
                    const pRightCheek = lms[454];

                    // Geometric angles
                    const geomRoll = Math.atan2((pRightEye.y - pLeftEye.y) * h, (pRightEye.x - pLeftEye.x) * w) * (180 / Math.PI);
                    const geomPitch = Math.atan2((pChin.z - pForehead.z) * w, (pChin.y - pForehead.y) * h) * (180 / Math.PI) + 10.0;
                    const geomYaw = Math.atan2((pRightCheek.z - pLeftCheek.z) * w, (pRightCheek.x - pLeftCheek.x) * w) * (180 / Math.PI);

                    let rawRoll = geomRoll;
                    let rawPitch = geomPitch;
                    let rawYaw = geomYaw;

                    if (res.facialTransformationMatrixes && res.facialTransformationMatrixes.length > 0) {
                        const matAngles = extractMatrixEuler(res.facialTransformationMatrixes[0].data);
                        rawRoll = (matAngles.roll * 0.70) + (geomRoll * 0.30);
                        rawPitch = (matAngles.pitch * 0.70) + (geomPitch * 0.30);
                        rawYaw = (matAngles.yaw * 0.75) + (geomYaw * 0.25);
                    }

                    rawCurrent.roll = rawRoll;
                    rawCurrent.pitch = rawPitch;
                    rawCurrent.yaw = rawYaw;

                    // Auto-lock neutral baseline on frame 15
                    if (!cal.calibrated && totalFrames === 15) {
                        cal.roll = rawRoll;
                        cal.pitch = rawPitch;
                        cal.yaw = rawYaw;
                        cal.earOpen = Math.max(0.22, rawEarAvg);
                        cal.browDistRatio = browDistRatio;
                        cal.mouthWidthRatio = mouthWidthRatio;
                    }

                    smooth.roll = smooth.roll * 0.65 + (rawRoll - cal.roll) * 0.35;
                    smooth.pitch = smooth.pitch * 0.65 + (rawPitch - cal.pitch) * 0.35;
                    smooth.yaw = smooth.yaw * 0.65 + (rawYaw - cal.yaw) * 0.35;

                    // Affirmative Head Nod Detector
                    pitchHistory.push(smooth.pitch);
                    if (pitchHistory.length > 24) pitchHistory.shift();
                    if (pitchHistory.length === 24 && (now - lastNodMs > 1500)) {
                        const minP = Math.min(...pitchHistory);
                        const maxP = Math.max(...pitchHistory);
                        if ((maxP - minP) >= 4.8 && (maxP - minP) <= 22.0 && Math.abs(smooth.yaw) < 12.0) {
                            nodCount++;
                            lastNodMs = now;
                        }
                    }

                    const tiltLimit = parseFloat(tiltSensSlider.value);
                    const isTilted = Math.abs(smooth.roll) >= tiltLimit;
                    const isPitched = Math.abs(smooth.pitch) >= (tiltLimit + 1.5);
                    const isYawed = Math.abs(smooth.yaw) >= 14.0;

                    if (!isTilted && !isPitched) uprightFrames++;
                    if (!isYawed && !isEyeClosed) {
                        attentiveFrames++;
                        isDrifting = false;
                    } else if (isYawed && !isDrifting) {
                        gazeDriftEvents++;
                        isDrifting = true;
                    }

                    const effectiveTiltDeg = Math.min(60, Math.hypot(smooth.roll, Math.max(0, smooth.pitch)));
                    const cervicalKg = (5.0 + 0.42 * effectiveTiltDeg - 0.0025 * Math.pow(effectiveTiltDeg, 2)).toFixed(1);

                    // --- 6. DRAW CLINICAL HUD OVERLAY ON VIDEO CANVAS ---
                    const drawEyeContour = (indices, isShut) => {
                        ctx.beginPath();
                        indices.forEach((idx, i) => {
                            const x = lms[idx].x * w;
                            const y = lms[idx].y * h;
                            if (i === 0) ctx.moveTo(x, y);
                            else ctx.lineTo(x, y);
                        });
                        ctx.closePath();
                        ctx.strokeStyle = isShut ? "#E11D48" : "#10B981";
                        ctx.lineWidth = isShut ? 3 : 1.8;
                        ctx.stroke();
                    };
                    drawEyeContour(LEFT_EYE_IDX, eyesCurrentlyShut);
                    drawEyeContour(RIGHT_EYE_IDX, eyesCurrentlyShut);

                    // Draw Cranial Horizon Axis & Plumb Line
                    ctx.beginPath();
                    ctx.moveTo(pLeftCheek.x * w, pLeftCheek.y * h);
                    ctx.lineTo(pRightCheek.x * w, pRightCheek.y * h);
                    ctx.strokeStyle = (isTilted || isPitched) ? "#F59E0B" : "rgba(16, 185, 129, 0.8)";
                    ctx.lineWidth = 2.2;
                    ctx.stroke();

                    ctx.beginPath();
                    ctx.moveTo(pForehead.x * w, pForehead.y * h);
                    ctx.lineTo(pChin.x * w, pChin.y * h);
                    ctx.strokeStyle = (isTilted || isPitched) ? "#EF4444" : "rgba(255, 255, 255, 0.65)";
                    ctx.lineWidth = 1.6;
                    ctx.stroke();

                    // --- 7. UPDATE TELEMETRY DOM ---
                    document.getElementById("spineBadge").innerText = `C7 Load: ${cervicalKg} kg`;
                    document.getElementById("affectHudPill").innerText = `Affect: ${moodLabel}`;

                    document.getElementById("closedMsVal").innerText = `${(closedDurationMs / 1000).toFixed(2)} s`;
                    document.getElementById("earLiveSub").innerText = `3D EAR: ${rawEarAvg.toFixed(2)}`;
                    document.getElementById("microSleepVal").innerText = microSleepCount;
                    document.getElementById("blinkSub").innerText = `Blinks: ${blinkCount}`;
                    document.getElementById("yawnCountVal").innerText = yawnCount;
                    document.getElementById("yawnHoldSub").innerText = yawnLatched ? "Yawn Counted (+1)!" : `Hold: ${Math.min(0.8, yawnHoldSec).toFixed(1)}s / 0.8s`;

                    const msProgressPct = isEyeClosed ? Math.min(100, Math.round((closedDurationMs / 2000) * 100)) : Math.round(meanClosure * 35);
                    document.getElementById("eyeClosurePctTxt").innerText = `${(closedDurationMs / 1000).toFixed(2)}s / 2.00s`;
                    const eyeBar = document.getElementById("eyeBar");
                    eyeBar.style.width = `${msProgressPct}%`;
                    eyeBar.style.background = closedDurationMs >= 2000 ? "#F43F5E" : (isEyeClosed ? "#F59E0B" : "#10B981");

                    const yawnPct = Math.min(100, Math.round(smooth.yawnSignal * 100));
                    document.getElementById("yawnMeterTxt").innerText = `${yawnPct}%`;
                    document.getElementById("yawnBar").style.width = `${yawnPct}%`;

                    const eyeBadge = document.getElementById("eyeStateBadge");
                    if (closedDurationMs >= 2000) {
                        eyeBadge.className = "tag tag-crimson";
                        eyeBadge.innerText = "2.0s MICRO-SLEEP LOGGED";
                    } else if (isEyeClosed) {
                        eyeBadge.className = "tag tag-ochre";
                        eyeBadge.innerText = `EYES SHUT (${(closedDurationMs / 1000).toFixed(1)}s)`;
                    } else {
                        eyeBadge.className = "tag tag-forest";
                        eyeBadge.innerText = "EYES OPEN & ALERT";
                    }

                    // Affect & Smile-Proof Stress UI
                    const moodBadge = document.getElementById("moodStateBadge");
                    moodBadge.className = moodTagClass;
                    moodBadge.innerText = moodLabel;
                    document.getElementById("smileVal").innerText = `${Math.round(smooth.smile * 100)}%`;
                    document.getElementById("smileLockSub").innerText = isSmilingNow ? "Smile Lock: Active (Stress=Low)" : "Neutral Baseline";
                    document.getElementById("browStressVal").innerText = `${Math.round(smooth.browFurrow * 100)}%`;
                    document.getElementById("jawSub").innerText = `Jaw Clench: ${Math.round(smooth.jawTension * 100)}%`;
                    document.getElementById("stressIndexVal").innerText = `${Math.round(smooth.stress)}%`;

                    // 3D Angles UI
                    document.getElementById("rollVal").innerText = `${smooth.roll > 0 ? "+" : ""}${smooth.roll.toFixed(1)}°`;
                    document.getElementById("rollSub").innerText = !isTilted ? "Level Horizon" : (smooth.roll > 0 ? "Tilted Left" : "Tilted Right");
                    document.getElementById("pitchVal").innerText = `${smooth.pitch > 0 ? "+" : ""}${smooth.pitch.toFixed(1)}°`;
                    document.getElementById("pitchSub").innerText = !isPitched ? "Neutral C7" : (smooth.pitch > 0 ? "Forward Droop" : "Chin Extended");
                    document.getElementById("yawVal").innerText = `${smooth.yaw > 0 ? "+" : ""}${smooth.yaw.toFixed(1)}°`;
                    document.getElementById("nodSub").innerText = `Head Nods: ${nodCount}`;

                    const posBadge = document.getElementById("postureStateBadge");
                    if (isTilted || isPitched) {
                        posBadge.className = "tag tag-ochre";
                        posBadge.innerText = `HEAD TILTED (${Math.max(Math.abs(smooth.roll), Math.abs(smooth.pitch)).toFixed(1)}°)`;
                    } else {
                        posBadge.className = "tag tag-forest";
                        posBadge.innerText = "ALIGNED (0.0°)";
                    }

                    // Live Banner
                    const banner = document.getElementById("alertBanner");
                    if (closedDurationMs >= 2000) {
                        banner.className = "hud-banner banner-danger";
                        banner.innerText = `CRITICAL: 2.0-Second Micro-Sleep Logged (${(closedDurationMs/1000).toFixed(2)}s)! Total Micro-Sleeps: ${microSleepCount}`;
                    } else if (yawnLatched) {
                        banner.className = "hud-banner banner-warn";
                        banner.innerText = `YAWN COUNTED (+1): Total Classroom Yawns: ${yawnCount} — Early sign of cognitive arousal dip.`;
                    } else if (isTilted || isPitched) {
                        banner.className = "hud-banner banner-warn";
                        banner.innerText = `HEAD TILT DETECTED: Roll ${smooth.roll.toFixed(1)}° | Pitch ${smooth.pitch.toFixed(1)}° — Placing ${cervicalKg} kg load on C7 spine.`;
                    } else if (isSmilingNow) {
                        banner.className = "hud-banner banner-ok";
                        banner.innerText = `POSITIVE AFFECT (SMILING): Duchenne smile compensation active — Academic Stress locked at ${Math.round(smooth.stress)}%.`;
                    } else {
                        banner.className = "hud-banner banner-ok";
                        banner.innerText = `OPTIMAL CLASSROOM STATE — Roll: ${smooth.roll.toFixed(1)}° | Pitch: ${smooth.pitch.toFixed(1)}° | Eyes Alert`;
                    }

                    // --- 8. UPDATE REPORT CARD & 6 DOMAINS ---
                    const uprightRatio = (uprightFrames / totalFrames) * 100;
                    const onTaskRatio = (attentiveFrames / totalFrames) * 100;

                    const scoreD1 = Math.round(Math.max(10, Math.min(100, 100 - smooth.stress)));
                    const scoreD2 = Math.round(Math.max(25, Math.min(100, 88 + (smooth.smile * 16) - (smooth.browFurrow * 34) - (rawFrown * 24))));
                    const scoreD3 = Math.round(Math.max(15, Math.min(100, (onTaskRatio * 0.86) + Math.max(0, 14 - Math.abs(smooth.yaw)) - (gazeDriftEvents * 1.5))));
                    const scoreD4 = Math.round(Math.max(20, Math.min(100, 85 + Math.min(12, nodCount * 3) + (smooth.browRaise * 10) - (smooth.browFurrow * 30) - (microSleepCount * 8))));
                    const scoreD5 = Math.round(Math.max(15, Math.min(100, (uprightRatio * 0.72) + Math.max(0, 28 - effectiveTiltDeg * 1.4))));
                    const scoreD6 = Math.round(Math.max(10, Math.min(100, 98 - (perclosPct * 1.6) - (microSleepCount * 14) - (yawnCount * 6))));

                    const overallScore = Math.round(
                        (scoreD1 * 0.14) +
                        (scoreD2 * 0.14) +
                        (scoreD3 * 0.24) +
                        (scoreD4 * 0.18) +
                        (scoreD5 * 0.12) +
                        (scoreD6 * 0.18)
                    );

                    document.getElementById("overallScoreVal").innerText = overallScore;
                    const circle = document.getElementById("overallScoreCircle");
                    const verdictEl = document.getElementById("attentiveVerdictTxt");
                    const verdictSub = document.getElementById("verdictSubTxt");

                    // Update summary strip
                    document.getElementById("stripPerclos").innerText = `${perclosPct.toFixed(1)}%`;
                    document.getElementById("stripMs").innerText = microSleepCount;
                    document.getElementById("stripYawns").innerText = yawnCount;
                    document.getElementById("stripBlinks").innerText = blinkCount;
                    document.getElementById("stripSpine").innerText = `${cervicalKg} kg`;
                    document.getElementById("stripGaze").innerText = `${onTaskRatio.toFixed(0)}%`;

                    let grade = overallScore >= 90 ? "A+" : (overallScore >= 80 ? "A" : (overallScore >= 70 ? "B" : (overallScore >= 60 ? "C" : "D")));
                    if (overallScore >= 78 && microSleepCount === 0) {
                        circle.style.background = "#14532D";
                        verdictEl.style.color = "#34D399";
                        verdictEl.innerText = `ATTENTIVE IN CLASS (GRADE ${grade})`;
                        verdictSub.innerText = "Student is actively attentive, emotionally comfortable, and maintaining sound spinal alignment.";
                    } else if (overallScore >= 58) {
                        circle.style.background = "#B45309";
                        verdictEl.style.color = "#FBBF24";
                        verdictEl.innerText = `PARTIALLY ATTENTIVE (GRADE ${grade})`;
                        verdictSub.innerText = "Moderate fatigue, head tilt, or conceptual perplexity observed — teacher check-in recommended.";
                    } else {
                        circle.style.background = "#991B1B";
                        verdictEl.style.color = "#F87171";
                        verdictEl.innerText = `LOW VIGILANCE / BREAK ADVISED (GRADE ${grade})`;
                        verdictSub.innerText = "Repeated micro-sleeps, yawning, or attentional drift — a short recovery break or check-in is recommended.";
                    }

                    // Domain 1
                    document.getElementById("d1Score").innerText = `${scoreD1} / 100`;
                    document.getElementById("d1Bar").style.width = `${scoreD1}%`;
                    document.getElementById("d1Badge").innerText = smooth.stress < 20 ? "RELAXED" : (smooth.stress < 45 ? "MODERATE STRAIN" : "HIGH STRESS");
                    document.getElementById("d1Badge").className = smooth.stress < 20 ? "tag tag-forest" : (smooth.stress < 45 ? "tag tag-ochre" : "tag tag-crimson");
                    document.getElementById("d1Meta").innerText = `Stress: ${Math.round(smooth.stress)}% | Brow Furrow: ${Math.round(smooth.browFurrow * 100)}% | Jaw: ${Math.round(smooth.jawTension * 100)}%`;

                    // Domain 2
                    document.getElementById("d2Score").innerText = `${scoreD2} / 100`;
                    document.getElementById("d2Bar").style.width = `${scoreD2}%`;
                    document.getElementById("d2Badge").innerText = moodLabel;
                    document.getElementById("d2Badge").className = moodTagClass;
                    document.getElementById("d2Meta").innerText = `Affect: ${moodLabel} | Smile Affinity: ${Math.round(smooth.smile * 100)}%`;

                    // Domain 3
                    document.getElementById("d3Score").innerText = `${scoreD3} / 100`;
                    document.getElementById("d3Bar").style.width = `${scoreD3}%`;
                    document.getElementById("d3Badge").innerText = scoreD3 >= 80 ? "FOCUSED ON CLASS" : "GAZE DRIFTING";
                    document.getElementById("d3Badge").className = scoreD3 >= 80 ? "tag tag-forest" : "tag tag-ochre";
                    document.getElementById("d3Meta").innerText = `On-Task Gaze: ${onTaskRatio.toFixed(1)}% | Distraction Drifts: ${gazeDriftEvents}`;

                    // Domain 4
                    document.getElementById("d4Score").innerText = `${scoreD4} / 100`;
                    document.getElementById("d4Bar").style.width = `${scoreD4}%`;
                    document.getElementById("d4Badge").innerText = smooth.browFurrow > 0.32 ? "NEEDS CLARIFICATION" : "HIGH ABSORPTION";
                    document.getElementById("d4Badge").className = smooth.browFurrow > 0.32 ? "tag tag-ochre" : "tag tag-forest";
                    document.getElementById("d4Meta").innerText = `Affirmative Nods: ${nodCount} | Perplexity Index: ${Math.round(smooth.browFurrow * 100)}%`;

                    // Domain 5
                    document.getElementById("d5Score").innerText = `${scoreD5} / 100`;
                    document.getElementById("d5Bar").style.width = `${scoreD5}%`;
                    document.getElementById("d5Badge").innerText = (!isTilted && !isPitched) ? "OPTIMAL SPINE" : "HEAD TILTED";
                    document.getElementById("d5Badge").className = (!isTilted && !isPitched) ? "tag tag-forest" : "tag tag-ochre";
                    document.getElementById("d5Meta").innerText = `C7 Load: ${cervicalKg} kg | Upright Ratio: ${uprightRatio.toFixed(1)}%`;

                    // Domain 6
                    document.getElementById("d6Score").innerText = `${scoreD6} / 100`;
                    document.getElementById("d6Bar").style.width = `${scoreD6}%`;
                    document.getElementById("d6Badge").innerText = (microSleepCount > 0 || yawnCount >= 2) ? "FATIGUE DETECTED" : "PEAK VIGILANCE";
                    document.getElementById("d6Badge").className = (microSleepCount > 0 || yawnCount >= 2) ? "tag tag-crimson" : "tag tag-forest";
                    document.getElementById("d6Meta").innerText = `PERCLOS: ${perclosPct.toFixed(1)}% | 2s Micro-Sleeps: ${microSleepCount} | Yawns: ${yawnCount}`;

                    // Teacher Guidance
                    const adviceEl = document.getElementById("teacherAdviceTxt");
                    if (microSleepCount > 0 || yawnCount >= 2) {
                        adviceEl.innerText = `Fatigue Intervention Required: Student has recorded ${microSleepCount} micro-sleep event(s) (eyes closed ≥ 2.0s) and ${yawnCount} yawn(s). Recommend a 2-minute standing stretch, hydration break, or direct interactive question to restore Locus Coeruleus alertness.`;
                    } else if (smooth.browFurrow > 0.32) {
                        adviceEl.innerText = `Concept Clarification Advised: Elevated brow furrowing (${Math.round(smooth.browFurrow*100)}%) without smiling indicates the student is trying hard to follow along but is perplexed by the current step. Pause and walk through a concrete example.`;
                    } else if (scoreD3 < 75) {
                        adviceEl.innerText = `Attention Re-Engagement: Student has looked away from the instructional zone ${gazeDriftEvents} times (On-task ratio: ${onTaskRatio.toFixed(0)}%). Re-engage with an interactive check-in.`;
                    } else if (isSmilingNow) {
                        adviceEl.innerText = `Optimal Positive Engagement: Student displays genuine positive affect (Smile Affinity: ${Math.round(smooth.smile*100)}%) with low muscle tension (${Math.round(smooth.stress)}%) and ${overallScore}/100 overall readiness. Ideal window for deep problem-solving.`;
                    } else {
                        adviceEl.innerText = `Steady Classroom Readiness: Student maintains a ${overallScore}/100 mark with ${onTaskRatio.toFixed(0)}% on-task focus and ${cervicalKg} kg cervical spine load. Current teaching pace is well-matched.`;
                    }

                    if (frameCount === 1) {
                        telemetryLog.push({
                            Time: new Date().toLocaleTimeString(),
                            Student: studentNameInput.value,
                            Mark_100: overallScore,
                            Attentive_Verdict: overallScore >= 75 ? "Attentive" : "Needs_Support",
                            Stress_Pct: Math.round(smooth.stress),
                            Smile_Pct: Math.round(smooth.smile * 100),
                            Mood: moodLabel,
                            Roll_Deg: smooth.roll.toFixed(1),
                            Pitch_Deg: smooth.pitch.toFixed(1),
                            Yaw_Deg: smooth.yaw.toFixed(1),
                            Spine_Kg: cervicalKg,
                            MicroSleeps_2s: microSleepCount,
                            Yawns: yawnCount
                        });
                    }
                }
                requestAnimationFrame(processFrame);
            }
        </script>
    </body>
    </html>
    """
    components.html(clinical_webgl_html, height=1220, scrolling=True)

# --- TAB 2: INTERACTIVE TEACHER SIMULATOR ---
with tab2:
    st.subheader("Self-Coaching & Teacher 'What-If' Readiness Simulator (Unified Gradient Boosting ML)")
    st.caption("Adjust behavioral parameters to see how the unified Scikit-Learn Gradient Boosting model (shared with Prism Studio) predicts cognitive readiness:")
    c1, c2, c3, c4, c5, c6 = st.columns(6)
    s_mins = c1.slider("Class Time (Mins)", 10, 180, 45)
    s_perclos = c2.slider("PERCLOS (%)", 0.0, 40.0, 4.0, 0.5)
    s_tilt = c3.slider("Head Tilt (°)", 0.0, 35.0, 5.0, 0.5)
    s_yawns = c4.number_input("Yawns Counted", 0, 15, 0)
    s_ms = c5.number_input("2s Micro-Sleeps", 0, 10, 0)
    s_squint = c6.slider("Ocular Squint (%)", 0, 100, 12, 1) / 100.0

    X_sim = pd.DataFrame([[s_mins, s_perclos, s_tilt, s_yawns, s_ms]], columns=feature_names)
    pred_fatigue = float(np.clip(rf_model.predict(X_sim)[0], 0.0, 100.0))
    pred_mark = round(100.0 - pred_fatigue, 1)
    spine_kg = round(5.0 + 0.42 * s_tilt - 0.0025 * (s_tilt ** 2), 1)
    sim_eval = analytics.evaluate_student_behavior(
        study_mins=s_mins,
        perclos_pct=s_perclos,
        head_tilt_deg=s_tilt,
        yawn_count=s_yawns,
        microsleep_count=s_ms,
        pred_fatigue=pred_fatigue,
        squint_score=s_squint,
        cervical_load_kg=spine_kg,
    )

    m1, m2, m3 = st.columns(3)
    m1.metric("ML Predicted Readiness", f"{pred_mark:.1f} / 100", sim_eval["fatigue"]["tier"])
    m2.metric("C7 Cervical Spine Load", f"{spine_kg:.1f} kg", sim_eval["posture"]["status"])
    m3.metric("Holistic Coaching Grade", sim_eval["holistic"]["grade"], sim_eval["stress"]["status"])
    st.info(f"**Suggested Action:** {sim_eval['fatigue']['status']} — {sim_eval['posture']['action']} ({sim_eval['stress']['action']})")

# --- TAB 3: CBSE AI MODEL EVALUATION ---
with tab3:
    st.subheader("CBSE Class 12 AI (Code 843) Gradient Boosting Model Metrics")
    st.info(
        "**Data Transparency Note:** This prototype model is trained on the shared 600-row synthetic physiological dataset "
        "(`student_fatigue_data.csv`) to demonstrate CBSE AI (Code 843) regression & evaluation workflows. "
        "It is an educational/ergonomic self-coaching aid, not a clinical diagnostic tool."
    )
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Holdout R² Score", f"{ml_metrics['R2']:.4f}", "Target > 0.90")
    k2.metric("5-Fold CV R² Score", f"{ml_metrics['CV_R2']:.4f}", "Generalization")
    k3.metric("Root Mean Squared Error (RMSE)", f"{ml_metrics['RMSE']:.2f}", "In Fatigue Points (/100)")
    k4.metric("Mean Absolute Error (MAE)", f"{ml_metrics['MAE']:.2f}", "Low Error")

    imp_df = pd.DataFrame({
        "Student Behavioral Feature": feature_names,
        "Importance": rf_model.feature_importances_
    }).sort_values(by="Importance", ascending=True)

    c_left, c_right = st.columns(2)
    with c_left:
        fig = px.bar(
            imp_df, x="Importance", y="Student Behavioral Feature", orientation="h",
            title="Gradient Boosting Feature Importance: Drivers of Cognitive Fatigue",
            color="Importance", color_continuous_scale=["#064E3B", "#10B981", "#6EE7B7"]
        )
        fig.update_layout(template="plotly_dark", plot_bgcolor="#0A1A12", paper_bgcolor="#0A1A12", font_color="#ECFDF5")
        st.plotly_chart(fig, use_container_width=True)

    with c_right:
        eval_df = pd.DataFrame({
            "Actual Fatigue Score": ml_metrics["y_test"],
            "Predicted Fatigue Score": ml_metrics["preds"]
        })
        fig_scatter = px.scatter(
            eval_df, x="Actual Fatigue Score", y="Predicted Fatigue Score",
            title="Holdout Calibration: Predicted vs. Actual Fatigue Score",
            color_discrete_sequence=["#34D399"], opacity=0.75
        )
        fig_scatter.add_shape(type="line", x0=0, y0=0, x1=100, y1=100, line=dict(color="#A3E635", dash="dash"))
        fig_scatter.update_layout(template="plotly_dark", plot_bgcolor="#0A1A12", paper_bgcolor="#0A1A12", font_color="#ECFDF5")
        st.plotly_chart(fig_scatter, use_container_width=True)

    st.dataframe(dataset_df.head(10), use_container_width=True)
