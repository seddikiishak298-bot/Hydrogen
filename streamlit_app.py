from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from matminer.featurizers.composition import ElementProperty, Stoichiometry, ValenceOrbital
from plotly.subplots import make_subplots
from pymatgen.core import Composition, Element

APP_NAME = "HydraVault H2"
APP_TAGLINE = "Hydrogen Storage Intelligence"
BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "xgboost_hydrogen_model.onnx"
FEATURE_MAP_PATH = BASE_DIR / "xgboost_feature_mapping.json"
TRAINING_DATA_PATH = BASE_DIR / "final_hydrogen_training_dataset_with_fractions1.csv"
COMPANION_DATA_PATH = BASE_DIR / "final_hydrogen_training_dataset_with_fractions.csv"
TOUR_SCHEMA_VERSION = 2

KNOWN_CLASSES = ["A2B", "AB", "AB2", "AB5", "Complex", "MIC", "Mg", "SS"]


@st.cache_data(show_spinner=False)
def load_feature_names() -> list[str]:
    mapping = json.loads(FEATURE_MAP_PATH.read_text(encoding="utf-8"))
    return [mapping[f"f{i}"] for i in range(len(mapping))]


@st.cache_data(show_spinner=False)
def load_training_assets() -> dict[str, Any]:
    feature_names = load_feature_names()
    training_df = pd.read_csv(TRAINING_DATA_PATH)

    companion_df: pd.DataFrame | None = None
    if COMPANION_DATA_PATH.exists():
        extra = pd.read_csv(COMPANION_DATA_PATH, usecols=["material_class", "composition_formula"])
        if len(extra) == len(training_df):
            companion_df = extra

    feature_df = training_df[feature_names].astype(np.float32)
    feature_matrix = feature_df.to_numpy(dtype=np.float32)
    feature_means = feature_matrix.mean(axis=0)
    feature_stds = feature_matrix.std(axis=0)
    feature_stds = np.where(feature_stds == 0, 1.0, feature_stds)
    scaled_feature_matrix = (feature_matrix - feature_means) / feature_stds
    medians = feature_df.median(numeric_only=True).to_dict()
    numeric_stats = {
        "heat_min": float(training_df["heat_of_formation_imputed"].min()),
        "heat_max": float(training_df["heat_of_formation_imputed"].max()),
        "heat_median": float(training_df["heat_of_formation_imputed"].median()),
        "temp_min": float(training_df["temperature_imputed"].min()),
        "temp_max": float(training_df["temperature_imputed"].max()),
        "temp_median": float(training_df["temperature_imputed"].median()),
        "pressure_min": float(training_df["pressure_imputed"].min()),
        "pressure_max": float(training_df["pressure_imputed"].max()),
        "pressure_median": float(training_df["pressure_imputed"].median()),
        "target_max": float(training_df["hydrogen_weight_percent"].max()),
        "target_mean": float(training_df["hydrogen_weight_percent"].mean()),
        "sample_count": int(len(training_df)),
    }

    supported_fraction_symbols = sorted(
        name.removeprefix("frac_") for name in feature_names if name.startswith("frac_")
    )

    return {
        "feature_names": feature_names,
        "feature_df": feature_df,
        "feature_matrix": feature_matrix,
        "scaled_feature_matrix": scaled_feature_matrix,
        "feature_means": feature_means,
        "feature_stds": feature_stds,
        "medians": medians,
        "stats": numeric_stats,
        "training_df": training_df,
        "companion_df": companion_df,
        "supported_fraction_symbols": supported_fraction_symbols,
    }


@st.cache_resource(show_spinner=False)
def load_model() -> tuple[ort.InferenceSession, str]:
    session = ort.InferenceSession(str(MODEL_PATH), providers=["CPUExecutionProvider"])
    return session, session.get_inputs()[0].name


@st.cache_resource(show_spinner=False)
def load_featurizers() -> dict[str, Any]:
    return {
        "stoich": Stoichiometry(),
        "element_property": ElementProperty.from_preset("magpie"),
        "valence": ValenceOrbital(props=["avg", "frac"]),
    }


def inject_css() -> None:
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@400;500;600;700&family=Space+Grotesk:wght@500;700&display=swap');

        :root {
            --ink: #102536;
            --deep: #07273d;
            --deep-2: #0f3e57;
            --mist: #eef6f4;
            --panel: rgba(255, 255, 255, 0.84);
            --accent: #0ca7a0;
            --accent-2: #ffb84d;
            --line: rgba(16, 37, 54, 0.12);
        }

        html, body, [class*="css"] {
            font-family: 'IBM Plex Sans', sans-serif;
            color: var(--ink);
        }

        .stApp {
            background:
                radial-gradient(circle at top left, rgba(12, 167, 160, 0.14), transparent 28%),
                radial-gradient(circle at top right, rgba(255, 184, 77, 0.16), transparent 24%),
                linear-gradient(180deg, #eef8f7 0%, #f7fbfa 30%, #ffffff 100%);
        }

        h1, h2, h3, .brand-title, .hero-title, .section-title {
            font-family: 'Space Grotesk', sans-serif;
            letter-spacing: -0.02em;
        }

        section[data-testid="stSidebar"] {
            background: linear-gradient(180deg, #051f31 0%, #0f3349 100%);
            border-right: 1px solid rgba(255, 255, 255, 0.08);
        }

        section[data-testid="stSidebar"] * {
            color: #eef8ff;
        }

        section[data-testid="stSidebar"] [role="radiogroup"] label {
            background: rgba(255, 255, 255, 0.06);
            border: 1px solid rgba(255, 255, 255, 0.08);
            border-radius: 16px;
            margin-bottom: 0.55rem;
            padding: 0.3rem 0.15rem;
        }

        section[data-testid="stSidebar"] [role="radiogroup"] label p {
            font-size: 14pt !important;
            font-weight: 700 !important;
            line-height: 1.2 !important;
        }

        section[data-testid="stSidebar"] .stMarkdown {
            color: #eef8ff;
        }

        .brand-shell {
            display: flex;
            align-items: center;
            gap: 0.9rem;
            margin-bottom: 1.2rem;
            padding: 0.4rem 0 0.9rem 0;
            border-bottom: 1px solid rgba(255, 255, 255, 0.12);
        }

        .brand-logo {
            width: 56px;
            height: 56px;
            border-radius: 18px;
            background:
                radial-gradient(circle at 30% 28%, rgba(255,255,255,0.55), transparent 26%),
                linear-gradient(135deg, #0fb9b1 0%, #45d6ba 48%, #ffd26a 100%);
            display: flex;
            align-items: center;
            justify-content: center;
            color: #042031;
            font-family: 'Space Grotesk', sans-serif;
            font-size: 1.15rem;
            font-weight: 700;
            box-shadow: 0 14px 34px rgba(0, 0, 0, 0.25);
        }

        .brand-title {
            font-size: 1.25rem;
            font-weight: 700;
            color: #ffffff;
        }

        .brand-subtitle {
            font-size: 0.86rem;
            opacity: 0.84;
        }

        .hero-shell {
            position: relative;
            overflow: hidden;
            background:
                radial-gradient(circle at 18% 22%, rgba(87, 215, 203, 0.18), transparent 20%),
                radial-gradient(circle at 78% 24%, rgba(255, 204, 103, 0.24), transparent 18%),
                linear-gradient(135deg, #081f2f 0%, #0b3147 52%, #0d4256 100%);
            color: #f7fcff;
            border-radius: 28px;
            padding: 2.4rem 2.2rem;
            min-height: 420px;
            box-shadow: 0 26px 54px rgba(7, 29, 47, 0.2);
        }

        .hero-grid {
            position: relative;
            z-index: 2;
            display: grid;
            grid-template-columns: 1.2fr 0.8fr;
            gap: 1.5rem;
            align-items: center;
        }

        .hero-kicker {
            display: inline-flex;
            gap: 0.5rem;
            align-items: center;
            padding: 0.45rem 0.85rem;
            border-radius: 999px;
            background: rgba(255, 255, 255, 0.12);
            border: 1px solid rgba(255, 255, 255, 0.1);
            font-size: 0.84rem;
            letter-spacing: 0.06em;
            text-transform: uppercase;
        }

        .hero-title {
            margin: 1rem 0 0.8rem 0;
            font-size: clamp(2rem, 3vw, 3.3rem);
            line-height: 1.02;
        }

        .hero-copy {
            font-size: 1.02rem;
            line-height: 1.7;
            max-width: 44rem;
            color: rgba(247, 252, 255, 0.9);
        }

        .hero-panel {
            display: grid;
            gap: 0.9rem;
            justify-items: end;
        }

        .storage-tank {
            position: relative;
            width: 280px;
            height: 280px;
            border-radius: 40px;
            background:
                linear-gradient(180deg, rgba(255,255,255,0.18) 0%, rgba(255,255,255,0.08) 100%),
                linear-gradient(160deg, rgba(255,255,255,0.1), rgba(255,255,255,0.02));
            border: 1px solid rgba(255, 255, 255, 0.14);
            backdrop-filter: blur(8px);
            display: flex;
            align-items: center;
            justify-content: center;
            box-shadow: inset 0 0 0 1px rgba(255,255,255,0.06);
        }

        .tank-core {
            position: relative;
            width: 190px;
            height: 190px;
            border-radius: 50%;
            background:
                radial-gradient(circle at 50% 40%, rgba(255,255,255,0.24), rgba(255,255,255,0.06) 48%, rgba(6,24,34,0.2) 100%);
            border: 1px solid rgba(255, 255, 255, 0.16);
            overflow: hidden;
        }

        .tank-wave {
            position: absolute;
            left: -10%;
            bottom: 22%;
            width: 120%;
            height: 54%;
            background: linear-gradient(180deg, rgba(87, 215, 203, 0.82), rgba(12, 167, 160, 0.62));
            border-radius: 42% 58% 46% 54% / 56% 48% 52% 44%;
            animation: sway 6s ease-in-out infinite;
            box-shadow: 0 0 40px rgba(48, 210, 191, 0.28);
        }

        .tank-wave.secondary {
            bottom: 18%;
            opacity: 0.5;
            animation-duration: 8s;
            animation-direction: reverse;
        }

        .tank-mark {
            position: absolute;
            inset: 0;
            display: flex;
            flex-direction: column;
            align-items: center;
            justify-content: center;
            font-family: 'Space Grotesk', sans-serif;
            z-index: 2;
        }

        .tank-mark .big {
            font-size: 2.5rem;
            font-weight: 700;
        }

        .tank-mark .small {
            font-size: 0.95rem;
            opacity: 0.86;
            letter-spacing: 0.06em;
            text-transform: uppercase;
        }

        .gas {
            position: absolute;
            display: inline-flex;
            align-items: center;
            justify-content: center;
            min-width: 48px;
            height: 48px;
            padding: 0 0.7rem;
            border-radius: 999px;
            font-size: 0.84rem;
            font-weight: 700;
            background: rgba(255, 255, 255, 0.12);
            border: 1px solid rgba(255, 255, 255, 0.12);
            backdrop-filter: blur(4px);
            animation: floaty 10s linear infinite;
        }

        .gas.g1 { top: 18%; left: 58%; animation-delay: 0s; }
        .gas.g2 { top: 64%; left: 72%; animation-delay: 1.2s; }
        .gas.g3 { top: 72%; left: 10%; animation-delay: 2.2s; }
        .gas.g4 { top: 36%; left: 84%; animation-delay: 3.1s; }
        .gas.g5 { top: 82%; left: 44%; animation-delay: 4.4s; }

        .glass-card {
            background: var(--panel);
            border: 1px solid rgba(255, 255, 255, 0.8);
            box-shadow: 0 16px 38px rgba(16, 37, 54, 0.08);
            border-radius: 24px;
            padding: 1.35rem;
        }

        .metric-card {
            background: rgba(255, 255, 255, 0.92);
            border: 1px solid var(--line);
            border-radius: 22px;
            padding: 1.1rem 1.2rem;
            box-shadow: 0 14px 26px rgba(16, 37, 54, 0.05);
        }

        .metric-card .label {
            font-size: 0.84rem;
            text-transform: uppercase;
            letter-spacing: 0.08em;
            color: #527087;
        }

        .metric-card .value {
            margin-top: 0.2rem;
            font-family: 'Space Grotesk', sans-serif;
            font-size: 1.8rem;
            font-weight: 700;
            color: var(--deep);
        }

        .periodic-caption {
            font-size: 0.92rem;
            color: #516f86;
        }

        div[data-testid="stButton"] > button {
            border-radius: 14px;
            border: 1px solid rgba(12, 44, 66, 0.12);
            background: rgba(255, 255, 255, 0.86);
            color: var(--deep);
            font-weight: 700;
            min-height: 2.45rem;
            box-shadow: 0 10px 18px rgba(8, 38, 52, 0.04);
        }

        div[data-testid="stButton"] > button:hover {
            border-color: rgba(12, 167, 160, 0.42);
            color: #084a4f;
        }

        .prediction-shell {
            background: rgba(255,255,255,0.88);
            border: 1px solid rgba(16,37,54,0.1);
            border-radius: 28px;
            padding: 1.4rem;
            box-shadow: 0 18px 34px rgba(16,37,54,0.08);
        }

        .circle-wrap {
            display: grid;
            place-items: center;
            padding: 1rem 0;
        }

        .circle-gauge {
            width: 260px;
            height: 260px;
            border-radius: 50%;
            display: grid;
            place-items: center;
            box-shadow: 0 18px 34px rgba(12, 44, 66, 0.12);
        }

        .circle-inner {
            width: 180px;
            height: 180px;
            border-radius: 50%;
            background: linear-gradient(180deg, rgba(255,255,255,0.98), rgba(237,247,245,0.98));
            display: flex;
            flex-direction: column;
            align-items: center;
            justify-content: center;
            text-align: center;
            border: 1px solid rgba(16,37,54,0.08);
        }

        .circle-value {
            font-family: 'Space Grotesk', sans-serif;
            font-size: 2.3rem;
            font-weight: 700;
            color: var(--deep);
            line-height: 1;
        }

        .circle-unit {
            margin-top: 0.3rem;
            font-size: 0.92rem;
            color: #4f7088;
            letter-spacing: 0.06em;
            text-transform: uppercase;
        }

        .note-strip {
            margin-top: 0.9rem;
            padding: 0.9rem 1rem;
            border-radius: 18px;
            background: rgba(12, 167, 160, 0.08);
            border: 1px solid rgba(12, 167, 160, 0.12);
            color: #22536b;
            font-size: 0.95rem;
        }

        .commercial-strip {
            display: grid;
            grid-template-columns: repeat(3, minmax(0, 1fr));
            gap: 1rem;
            margin-top: 1.2rem;
        }

        .commercial-card {
            background: rgba(255,255,255,0.9);
            border: 1px solid rgba(16,37,54,0.08);
            border-radius: 24px;
            padding: 1.2rem 1.25rem;
            box-shadow: 0 18px 34px rgba(16,37,54,0.06);
        }

        .commercial-card .eyebrow {
            font-size: 0.78rem;
            text-transform: uppercase;
            letter-spacing: 0.08em;
            color: #557185;
        }

        .commercial-card .headline {
            margin-top: 0.4rem;
            font-family: 'Space Grotesk', sans-serif;
            font-size: 1.2rem;
            font-weight: 700;
            color: var(--deep);
        }

        .commercial-card .copy {
            margin-top: 0.35rem;
            line-height: 1.65;
            color: #36566c;
        }

        .workflow-banner {
            display: grid;
            grid-template-columns: 1.2fr 0.8fr;
            gap: 1rem;
            align-items: center;
            background: linear-gradient(135deg, rgba(8,31,47,0.97), rgba(13,66,86,0.94));
            color: #f6fbff;
            border-radius: 28px;
            padding: 1.45rem 1.5rem;
            box-shadow: 0 18px 40px rgba(8,31,47,0.16);
        }

        .workflow-banner .title {
            font-family: 'Space Grotesk', sans-serif;
            font-size: 1.75rem;
            font-weight: 700;
            line-height: 1.02;
        }

        .workflow-banner .copy {
            margin-top: 0.45rem;
            line-height: 1.7;
            color: rgba(246,251,255,0.88);
        }

        .workflow-pills {
            display: flex;
            gap: 0.55rem;
            flex-wrap: wrap;
            justify-content: flex-end;
        }

        .workflow-pill {
            padding: 0.45rem 0.8rem;
            border-radius: 999px;
            background: rgba(255,255,255,0.1);
            border: 1px solid rgba(255,255,255,0.12);
            font-size: 0.82rem;
            font-weight: 600;
        }

        .tour-shell {
            margin-top: 1rem;
            background: linear-gradient(135deg, rgba(255,255,255,0.97), rgba(238,247,245,0.99));
            border: 1px solid rgba(12,167,160,0.16);
            border-radius: 26px;
            padding: 1.2rem 1.25rem;
            box-shadow: 0 18px 36px rgba(16,37,54,0.07);
        }

        .tour-title {
            font-family: 'Space Grotesk', sans-serif;
            font-size: 1.35rem;
            font-weight: 700;
            color: var(--deep);
        }

        .tour-copy {
            margin-top: 0.35rem;
            color: #45657b;
            line-height: 1.7;
        }

        .tour-grid {
            display: grid;
            grid-template-columns: repeat(4, minmax(0, 1fr));
            gap: 0.8rem;
            margin-top: 0.95rem;
        }

        .tour-progress {
            margin-top: 0.95rem;
            height: 10px;
            background: rgba(12, 44, 66, 0.08);
            border-radius: 999px;
            overflow: hidden;
        }

        .tour-progress-fill {
            height: 100%;
            border-radius: 999px;
            background: linear-gradient(90deg, #43c9b5, #ffd26a);
            transition: width 320ms ease;
        }

        .tour-badge-row {
            display: flex;
            gap: 0.55rem;
            flex-wrap: wrap;
            margin-top: 0.8rem;
        }

        .tour-badge {
            padding: 0.38rem 0.7rem;
            border-radius: 999px;
            background: rgba(12, 44, 66, 0.06);
            border: 1px solid rgba(12, 44, 66, 0.08);
            font-size: 0.8rem;
            font-weight: 600;
            color: #36566c;
        }

        .tour-badge.current {
            background: rgba(12, 167, 160, 0.12);
            border-color: rgba(12, 167, 160, 0.24);
            color: #0d5e62;
        }

        .tour-step-card {
            background: rgba(255,255,255,0.96);
            border: 1px solid rgba(16,37,54,0.08);
            border-radius: 20px;
            padding: 0.95rem 1rem;
            box-shadow: 0 14px 28px rgba(16,37,54,0.04);
            opacity: 0.72;
            transform: translateY(0);
            transition: transform 240ms ease, box-shadow 240ms ease, opacity 240ms ease, border-color 240ms ease;
        }

        .tour-step-card.active {
            opacity: 1;
            border: 2px solid rgba(12,167,160,0.42);
            box-shadow: 0 0 0 4px rgba(12,167,160,0.08), 0 18px 36px rgba(16,37,54,0.08);
            animation: tourPulse 1.9s ease-in-out infinite;
        }

        .tour-step-card.completed {
            opacity: 0.96;
            border-color: rgba(12,167,160,0.24);
        }

        .tour-step-no {
            width: 34px;
            height: 34px;
            border-radius: 50%;
            display: inline-flex;
            align-items: center;
            justify-content: center;
            background: linear-gradient(135deg, #0ca7a0, #43c9b5);
            color: #ffffff;
            font-family: 'Space Grotesk', sans-serif;
            font-weight: 700;
            margin-bottom: 0.5rem;
        }

        .tour-step-title {
            font-family: 'Space Grotesk', sans-serif;
            font-size: 1rem;
            font-weight: 700;
            color: var(--deep);
        }

        .tour-step-copy {
            margin-top: 0.3rem;
            color: #4a6a7e;
            line-height: 1.55;
            font-size: 0.92rem;
        }

        .tour-detail-shell {
            margin-top: 0.95rem;
            background: linear-gradient(135deg, rgba(8,31,47,0.97), rgba(13,66,86,0.94));
            color: #f6fbff;
            border-radius: 22px;
            padding: 1rem 1.05rem;
            box-shadow: 0 18px 36px rgba(8,31,47,0.14);
        }

        .tour-detail-title {
            font-family: 'Space Grotesk', sans-serif;
            font-size: 1.06rem;
            font-weight: 700;
            color: #ffffff;
        }

        .tour-detail-copy {
            margin-top: 0.35rem;
            color: rgba(246,251,255,0.86);
            line-height: 1.65;
        }

        .tour-detail-note {
            margin-top: 0.5rem;
            color: rgba(246,251,255,0.78);
            line-height: 1.6;
        }

        .tour-detail-note strong {
            color: #ffd26a;
        }

        .tour-panel {
            margin-top: 1rem;
            background: rgba(255,255,255,0.9);
            border: 1px solid rgba(16,37,54,0.08);
            border-radius: 22px;
            padding: 1rem 1.05rem;
            box-shadow: 0 14px 28px rgba(16,37,54,0.05);
            opacity: 0.78;
            transition: transform 240ms ease, box-shadow 240ms ease, opacity 240ms ease, border-color 240ms ease;
        }

        .tour-panel.active {
            opacity: 1;
            border: 2px solid rgba(12,167,160,0.42);
            box-shadow: 0 0 0 4px rgba(12,167,160,0.08), 0 18px 36px rgba(16,37,54,0.08);
            animation: tourPulse 1.9s ease-in-out infinite;
        }

        .tour-panel.completed {
            opacity: 0.96;
            border-color: rgba(12,167,160,0.24);
        }

        .tour-panel.dimmed {
            opacity: 0.58;
        }

        .tour-panel-title {
            font-family: 'Space Grotesk', sans-serif;
            font-size: 1.05rem;
            font-weight: 700;
            color: var(--deep);
        }

        .tour-panel-copy {
            margin-top: 0.28rem;
            color: #47667c;
            line-height: 1.65;
        }

        .tour-focus {
            display: inline-flex;
            align-items: center;
            gap: 0.45rem;
            font-size: 0.86rem;
            font-weight: 600;
            color: #0d5e62;
            margin-bottom: 0.55rem;
        }

        .tour-focus-dot {
            width: 10px;
            height: 10px;
            border-radius: 50%;
            background: #0ca7a0;
            box-shadow: 0 0 0 0 rgba(12,167,160,0.5);
            animation: pulse-ring 1.8s infinite;
        }

        .micro-kicker {
            font-size: 0.78rem;
            text-transform: uppercase;
            letter-spacing: 0.08em;
            color: #5b788d;
            margin-bottom: 0.25rem;
        }
        @keyframes floaty {
            0%   { transform: translate3d(0, 0, 0); opacity: 0.14; }
            12%  { opacity: 0.92; }
            50%  { transform: translate3d(-10px, -24px, 0); }
            100% { transform: translate3d(12px, -76px, 0); opacity: 0; }
        }

        @keyframes sway {
            0%, 100% { transform: translateX(-5%) rotate(0deg); }
            50% { transform: translateX(5%) rotate(3deg); }
        }

        @keyframes pulse-ring {
            0% { box-shadow: 0 0 0 0 rgba(12,167,160,0.55); }
            70% { box-shadow: 0 0 0 14px rgba(12,167,160,0); }
            100% { box-shadow: 0 0 0 0 rgba(12,167,160,0); }
        }

        @keyframes tourPulse {
            0%, 100% { transform: translateY(0); }
            50% { transform: translateY(-3px); }
        }

        @media (max-width: 980px) {
            .hero-grid {
                grid-template-columns: 1fr;
            }

            .hero-panel {
                justify-items: start;
            }

            .storage-tank {
                width: 100%;
                max-width: 320px;
            }

            .commercial-strip,
            .workflow-banner,
            .workflow-banner,
            .tour-grid {
                grid-template-columns: 1fr;
            }

            .workflow-pills {
                justify-content: flex-start;
            }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_sidebar(assets: dict[str, Any]) -> str:
    st.sidebar.markdown(
        f"""
        <div class="brand-shell">
            <div class="brand-logo">H2</div>
            <div>
                <div class="brand-title">{APP_NAME}</div>
                <div class="brand-subtitle">{APP_TAGLINE}</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    page = st.sidebar.radio(
        "Navigation",
        options=["HM | Home", "WTP | Predict wt%"],
        label_visibility="collapsed",
    )
    st.session_state["tour_enabled"] = st.sidebar.checkbox(
        "First-Time Guided Tour",
        value=st.session_state.get("tour_enabled", True),
        help="Shows a professional step-by-step walkthrough on the prediction page for first-time users.",
    )
    return page


def periodic_layout() -> tuple[list[dict[int, str]], list[str], list[str]]:
    main_rows = [dict() for _ in range(7)]
    lanthanoids: list[str] = []
    actinoids: list[str] = []

    for atomic_number in range(1, 119):
        element = Element.from_Z(atomic_number)
        if element.is_lanthanoid:
            lanthanoids.append(element.symbol)
            continue
        if element.is_actinoid:
            actinoids.append(element.symbol)
            continue
        main_rows[element.row - 1][element.group] = element.symbol

    return main_rows, lanthanoids, actinoids


def ensure_builder_state() -> None:
    current_tour_schema = st.session_state.get("tour_schema_version")
    if current_tour_schema != TOUR_SCHEMA_VERSION:
        for legacy_key in (
            "tour_step",
            "tour_enabled",
            "guide_mode",
            "guide_step",
            "tutorial_mode",
            "tour_active",
        ):
            st.session_state.pop(legacy_key, None)
        st.session_state["tour_schema_version"] = TOUR_SCHEMA_VERSION

    st.session_state.setdefault("builder_amounts", {})
    st.session_state.setdefault("formula_text", "LaNi5")
    st.session_state.setdefault("latest_prediction", None)
    st.session_state.setdefault("demo_heat", None)
    st.session_state.setdefault("demo_temperature", None)
    st.session_state.setdefault("demo_pressure", None)
    st.session_state.setdefault("tour_enabled", True)
    st.session_state.setdefault("tour_step", 1)
    st.session_state["tour_step"] = normalized_tour_step()


def load_demo_material(formula: str, heat: float, temperature: float, pressure: float) -> None:
    success, error = set_builder_from_formula(formula)
    if not success:
        st.error(f"Could not load demo material: {error}")
        return
    st.session_state["demo_heat"] = float(heat)
    st.session_state["demo_temperature"] = float(temperature)
    st.session_state["demo_pressure"] = float(pressure)
    st.success(f"Demo example loaded: {st.session_state['formula_text']}")


def beginner_tour_steps() -> list[dict[str, str]]:
    return [
        {
            "title": "Start with a formula",
            "copy": "Begin with a trusted formula such as LaNi5 or NaAlH4, or use a demo button for a quick first prediction.",
            "outcome": "Success looks like seeing the formula loaded into the builder and the correct atoms prepared below.",
        },
        {
            "title": "Build the composition",
            "copy": "Use the periodic table and stoichiometric amounts to refine the exact material candidate you want to evaluate.",
            "outcome": "Success looks like the builder preview matching the target composition you want to test.",
        },
        {
            "title": "Set the conditions",
            "copy": "Enter heat of formation, temperature, and pressure so the model reflects the operating window you care about.",
            "outcome": "Success looks like all three condition fields matching your intended experiment window.",
        },
        {
            "title": "Read the result",
            "copy": "Review the wt% value, tank fill, explanation cards, nearby examples, and condition graph as one decision screen.",
            "outcome": "Success looks like a complete result block that is easy to explain to a supervisor, team, or client.",
        },
    ]


def normalized_tour_step() -> int:
    max_step = len(beginner_tour_steps())
    try:
        current_step = int(st.session_state.get("tour_step", 1))
    except (TypeError, ValueError):
        current_step = 1
    return max(1, min(max_step, current_step))


def set_tour_step(step_number: int) -> None:
    max_step = len(beginner_tour_steps())
    try:
        numeric_step = int(step_number)
    except (TypeError, ValueError):
        numeric_step = 1
    st.session_state["tour_step"] = max(1, min(max_step, numeric_step))


def close_tour() -> None:
    st.session_state["tour_enabled"] = False
    st.session_state["tour_step"] = 1


def advance_tour() -> None:
    current_step = normalized_tour_step()
    max_step = len(beginner_tour_steps())
    if current_step >= max_step:
        close_tour()
    else:
        st.session_state["tour_step"] = current_step + 1


def tour_state(step_number: int) -> str:
    current_step = normalized_tour_step()
    if step_number < current_step:
        return "completed"
    if step_number == current_step:
        return "active"
    return "dimmed"


def render_beginner_tour() -> None:
    steps = beginner_tour_steps()
    current_step = normalized_tour_step()
    st.session_state["tour_step"] = current_step
    active_step = steps[current_step - 1]
    progress = int((current_step / len(steps)) * 100)
    st.markdown("### First-Time Walkthrough")
    st.caption("A guided beginner flow for the prediction page.")
    st.progress(progress / 100.0)
    st.info(
        f"**Step {current_step} of {len(steps)}: {active_step['title']}**\n\n"
        f"{active_step['copy']}\n\n"
        f"**What good looks like:** {active_step['outcome']}"
    )

    tour_cols = st.columns(len(steps))
    for index, step in enumerate(steps, start=1):
        state = tour_state(index)
        body = f"**{index}. {step['title']}**\n\n{step['copy']}"
        with tour_cols[index - 1]:
            if state == "active":
                st.success(body)
            elif state == "completed":
                st.markdown(body)
            else:
                st.caption(f"{index}. {step['title']}")

    nav_cols = st.columns([0.74, 0.26])
    with nav_cols[0]:
        if st.button("Next", key="tour_next", use_container_width=True):
            advance_tour()
            st.rerun()
    with nav_cols[1]:
        if st.button("Skip", key="tour_skip", use_container_width=True):
            close_tour()
            st.rerun()


def render_tour_panel(step_number: int, title: str, copy: str) -> None:
    state = tour_state(step_number)
    if state == "active":
        st.info(f"**Step {step_number}: {title}**\n\n{copy}")
    elif state == "completed":
        st.caption(f"Completed step {step_number}: {title}")
    else:
        st.caption(f"Upcoming step {step_number}: {title}")




def valid_element_symbols() -> dict[str, str]:
    return {Element.from_Z(z).symbol.lower(): Element.from_Z(z).symbol for z in range(1, 119)}


def normalize_formula_input(formula: str) -> str:
    symbol_lookup = valid_element_symbols()
    normalized_parts: list[str] = []
    index = 0

    while index < len(formula):
        char = formula[index]
        if char.isalpha():
            start = index
            while index < len(formula) and formula[index].isalpha():
                index += 1
            segment = formula[start:index]
            lower_segment = segment.lower()
            segment_parts: list[str] = []
            inner_index = 0

            while inner_index < len(lower_segment):
                matched_symbol = None
                for width in (2, 1):
                    candidate = lower_segment[inner_index : inner_index + width]
                    if candidate in symbol_lookup:
                        matched_symbol = symbol_lookup[candidate]
                        inner_index += width
                        segment_parts.append(matched_symbol)
                        break
                if matched_symbol is None:
                    raise ValueError(f"Could not recognize element sequence near '{segment}'.")

            normalized_parts.append("".join(segment_parts))
            continue

        normalized_parts.append(char)
        index += 1

    return "".join(normalized_parts)


def set_builder_from_formula(formula: str) -> tuple[bool, str | None]:
    try:
        normalized_formula = normalize_formula_input(formula.strip())
        composition = Composition(normalized_formula)
    except Exception as exc:
        return False, str(exc)

    amount_map = composition.get_el_amt_dict()
    for symbol in amount_map:
        Element(symbol)
    st.session_state["builder_amounts"] = {symbol: float(amount) for symbol, amount in amount_map.items()}
    st.session_state["formula_text"] = normalized_formula
    return True, None


def format_formula_from_amounts(amounts: dict[str, float]) -> str:
    if not amounts:
        return ""

    def sort_key(item: tuple[str, float]) -> tuple[int, int, str]:
        element = Element(item[0])
        try:
            iupac_order = int(element.iupac_ordering)
            return (0, iupac_order, element.symbol)
        except Exception:
            # Some pymatgen element records do not expose IUPAC ordering.
            # Fall back to atomic number so multi-element formulas still render safely.
            return (1, int(element.Z), element.symbol)

    ordered = sorted(amounts.items(), key=sort_key)
    parts: list[str] = []
    for symbol, amount in ordered:
        if abs(amount - round(amount)) <= 1e-9:
            rounded = int(round(amount))
            suffix = "" if rounded == 1 else str(rounded)
        else:
            suffix = f"{amount:.3f}".rstrip("0").rstrip(".")
        parts.append(f"{symbol}{suffix}")
    return "".join(parts)


def extract_active_amounts() -> dict[str, float]:
    builder = dict(st.session_state.get("builder_amounts", {}))
    clean_amounts: dict[str, float] = {}
    valid_symbols = set(valid_element_symbols().values())

    for symbol, value in builder.items():
        if symbol not in valid_symbols or value is None:
            continue
        try:
            numeric_value = float(value)
        except (TypeError, ValueError):
            continue
        if numeric_value > 0:
            clean_amounts[symbol] = numeric_value

    st.session_state["builder_amounts"] = clean_amounts
    return clean_amounts


def infer_material_class(amounts: dict[str, float]) -> str:
    if not amounts:
        return "Complex"
    if len(amounts) == 1:
        only_symbol = next(iter(amounts))
        return "Mg" if only_symbol == "Mg" else "SS"

    values = sorted(amounts.values(), reverse=True)
    if len(values) == 2:
        ratio = values[0] / values[1] if values[1] else math.inf
        if math.isfinite(ratio) and abs(ratio - 1.0) <= 0.12:
            return "AB"
        if math.isfinite(ratio) and abs(ratio - 5.0) <= 0.25:
            return "AB5"
    return "Complex"


def safe_float(value: Any, fallback: float) -> float:
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return float(fallback)
    if not math.isfinite(numeric):
        return float(fallback)
    return numeric


def build_prediction_payload(
    raw_amounts: dict[str, float],
    material_class: str,
    heat_of_formation: float,
    temperature: float,
    pressure: float,
    assets: dict[str, Any],
) -> dict[str, Any]:
    composition = Composition(raw_amounts)
    feature_vector, metadata = build_feature_vector(
        composition=composition,
        raw_amounts=raw_amounts,
        material_class=material_class,
        heat_of_formation=heat_of_formation,
        temperature=temperature,
        pressure=pressure,
        assets=assets,
    )
    prediction = predict_wt_percent(feature_vector, assets)
    similar_examples = nearest_examples(feature_vector, assets)
    return {
        "prediction": prediction,
        "metadata": metadata,
        "examples": similar_examples,
        "raw_amounts": dict(raw_amounts),
        "material_class": material_class,
        "conditions": {
            "heat": float(heat_of_formation),
            "temperature": float(temperature),
            "pressure": float(pressure),
        },
    }


def build_feature_vector(
    composition: Composition,
    raw_amounts: dict[str, float],
    material_class: str,
    heat_of_formation: float,
    temperature: float,
    pressure: float,
    assets: dict[str, Any],
) -> tuple[dict[str, float], dict[str, Any]]:
    feature_names = assets["feature_names"]
    medians = assets["medians"]
    supported_symbols = set(assets["supported_fraction_symbols"])
    feature_vector = {name: 0.0 for name in feature_names}

    featurizers = load_featurizers()
    stoich = featurizers["stoich"]
    element_property = featurizers["element_property"]
    valence = featurizers["valence"]

    feature_vector["heat_of_formation_imputed"] = heat_of_formation
    feature_vector["temperature_imputed"] = temperature
    feature_vector["pressure_imputed"] = pressure

    for known_class in KNOWN_CLASSES:
        feature_vector[f"material_class_{known_class}"] = 1.0 if known_class == material_class else 0.0

    stoich_labels = stoich.feature_labels()
    stoich_values = stoich.featurize(composition)
    ep_labels = element_property.feature_labels()
    ep_values = element_property.featurize(composition)
    valence_labels = valence.feature_labels()
    valence_values = valence.featurize(composition)

    computed = {
        "num_elements": stoich_values[stoich_labels.index("0-norm")],
        "avg_atomic_mass": ep_values[ep_labels.index("MagpieData mean AtomicWeight")],
        "avg_electronegativity": ep_values[ep_labels.index("MagpieData mean Electronegativity")],
        "electronegativity_difference": ep_values[ep_labels.index("MagpieData range Electronegativity")],
        "avg s valence electrons": valence_values[valence_labels.index("avg s valence electrons")],
        "avg p valence electrons": valence_values[valence_labels.index("avg p valence electrons")],
        "avg d valence electrons": valence_values[valence_labels.index("avg d valence electrons")],
        "frac s valence electrons": valence_values[valence_labels.index("frac s valence electrons")],
        "frac d valence electrons": valence_values[valence_labels.index("frac d valence electrons")],
        "frac f valence electrons": valence_values[valence_labels.index("frac f valence electrons")],
    }

    for name, value in computed.items():
        feature_vector[name] = safe_float(value, medians.get(name, 0.0))

    normalized_amounts = composition.fractional_composition.get_el_amt_dict()
    supported_selected = []
    unsupported_selected = []
    for symbol, amount in normalized_amounts.items():
        fraction_name = f"frac_{symbol}"
        if symbol in supported_symbols and fraction_name in feature_vector:
            feature_vector[fraction_name] = safe_float(amount, 0.0)
            supported_selected.append(symbol)
        else:
            unsupported_selected.append(symbol)

    for name in feature_vector:
        feature_vector[name] = safe_float(feature_vector[name], medians.get(name, 0.0))

    metadata = {
        "formula_preview": format_formula_from_amounts(raw_amounts),
        "reduced_formula": composition.reduced_formula,
        "supported_selected": supported_selected,
        "unsupported_selected": unsupported_selected,
        "normalized_amounts": normalized_amounts,
        "num_elements": int(round(feature_vector["num_elements"])),
        "material_class": material_class,
    }
    return feature_vector, metadata


def raw_model_prediction(feature_vector: dict[str, float], assets: dict[str, Any]) -> float:
    session, input_name = load_model()
    ordered_values = np.array(
        [[feature_vector[name] for name in assets["feature_names"]]],
        dtype=np.float32,
    )
    prediction = session.run(None, {input_name: ordered_values})[0]
    return max(float(prediction[0][0]), 0.0)


def linear_extrapolation_adjustment(
    base_feature_vector: dict[str, float],
    feature_name: str,
    requested_value: float,
    lower_bound: float,
    upper_bound: float,
    assets: dict[str, Any],
) -> float:
    if lower_bound <= requested_value <= upper_bound:
        return 0.0

    train_span = max(upper_bound - lower_bound, 1e-6)
    boundary_value = lower_bound if requested_value < lower_bound else upper_bound
    outside_delta = requested_value - boundary_value

    boundary_vector = dict(base_feature_vector)
    boundary_vector[feature_name] = boundary_value
    boundary_prediction = raw_model_prediction(boundary_vector, assets)
    slope = 0.0

    for step_factor in (0.02, 0.05, 0.1, 0.2, 0.4, 0.7, 1.0):
        step = max(train_span * step_factor, 1e-3)
        inner_value = min(boundary_value + step, upper_bound) if requested_value < lower_bound else max(boundary_value - step, lower_bound)
        if inner_value == boundary_value:
            continue

        inner_vector = dict(base_feature_vector)
        inner_vector[feature_name] = inner_value
        inner_prediction = raw_model_prediction(inner_vector, assets)
        trial_slope = (boundary_prediction - inner_prediction) / (boundary_value - inner_value)
        if abs(trial_slope) > 1e-9:
            slope = trial_slope
            break

    return slope * outside_delta


def predict_wt_percent(feature_vector: dict[str, float], assets: dict[str, Any]) -> float:
    stats = assets["stats"]
    requested_heat = float(feature_vector["heat_of_formation_imputed"])
    requested_temp = float(feature_vector["temperature_imputed"])
    requested_pressure = float(feature_vector["pressure_imputed"])

    clipped_vector = dict(feature_vector)
    clipped_vector["heat_of_formation_imputed"] = min(max(requested_heat, stats["heat_min"]), stats["heat_max"])
    clipped_vector["temperature_imputed"] = min(max(requested_temp, stats["temp_min"]), stats["temp_max"])
    clipped_vector["pressure_imputed"] = min(max(requested_pressure, stats["pressure_min"]), stats["pressure_max"])

    prediction = raw_model_prediction(clipped_vector, assets)
    prediction += linear_extrapolation_adjustment(
        clipped_vector,
        "heat_of_formation_imputed",
        requested_heat,
        stats["heat_min"],
        stats["heat_max"],
        assets,
    )
    prediction += linear_extrapolation_adjustment(
        clipped_vector,
        "temperature_imputed",
        requested_temp,
        stats["temp_min"],
        stats["temp_max"],
        assets,
    )
    prediction += linear_extrapolation_adjustment(
        clipped_vector,
        "pressure_imputed",
        requested_pressure,
        stats["pressure_min"],
        stats["pressure_max"],
        assets,
    )
    return max(float(prediction), 0.0)


def nearest_examples(feature_vector: dict[str, float], assets: dict[str, Any], top_k: int = 3) -> pd.DataFrame:
    ordered = np.array([feature_vector[name] for name in assets["feature_names"]], dtype=np.float32)
    ordered = (ordered - assets["feature_means"]) / assets["feature_stds"]
    distances = np.linalg.norm(assets["scaled_feature_matrix"] - ordered, axis=1)
    nearest_indices = np.argsort(distances)[:top_k]

    rows = []
    companion = assets["companion_df"]
    training_df = assets["training_df"]

    for index in nearest_indices:
        base_row = training_df.iloc[index]
        rows.append(
            {
                "Reference": companion.iloc[index]["composition_formula"] if companion is not None else f"Sample {index + 1}",
                "Class": companion.iloc[index]["material_class"] if companion is not None else "Training row",
                "Observed wt%": round(float(base_row["hydrogen_weight_percent"]), 3),
                "Temperature (K)": round(float(base_row["temperature_imputed"]), 2),
                "Pressure (bar)": round(float(base_row["pressure_imputed"]), 3),
                "Distance": round(float(distances[index]), 3),
            }
        )
    return pd.DataFrame(rows)


def build_condition_effect_figure(
    raw_amounts: dict[str, float],
    material_class: str,
    base_conditions: dict[str, float],
    assets: dict[str, Any],
) -> go.Figure:
    composition = Composition(raw_amounts)
    stats = assets["stats"]

    heat_base = float(base_conditions["heat"])
    temp_base = float(base_conditions["temperature"])
    pressure_base = float(base_conditions["pressure"])

    heat_values = np.linspace(heat_base - 60.0, heat_base + 60.0, 17)
    temp_values = np.linspace(temp_base - 150.0, temp_base + 150.0, 17)
    pressure_span = max(5.0, pressure_base * 1.5)
    pressure_values = np.linspace(max(0.0, pressure_base - pressure_span), pressure_base + pressure_span, 17)

    def sweep_predictions(
        varying_name: str,
        varying_values: np.ndarray,
    ) -> list[float]:
        predictions: list[float] = []
        for current_value in varying_values:
            feature_vector, _ = build_feature_vector(
                composition=composition,
                raw_amounts=raw_amounts,
                material_class=material_class,
                heat_of_formation=float(current_value if varying_name == "heat" else heat_base),
                temperature=float(current_value if varying_name == "temperature" else temp_base),
                pressure=float(current_value if varying_name == "pressure" else pressure_base),
                assets=assets,
            )
            predictions.append(predict_wt_percent(feature_vector, assets))
        return predictions

    heat_predictions = sweep_predictions("heat", heat_values)
    temp_predictions = sweep_predictions("temperature", temp_values)
    pressure_predictions = sweep_predictions("pressure", pressure_values)

    figure = make_subplots(
        rows=1,
        cols=3,
        subplot_titles=(
            "Heat Of Formation",
            "Temperature",
            "Pressure",
        ),
    )

    traces = [
        (
            heat_values,
            heat_predictions,
            "#0ca7a0",
            "Heat",
            heat_base,
            "kJ/mol",
            1,
        ),
        (
            temp_values,
            temp_predictions,
            "#f49d37",
            "Temperature",
            temp_base,
            "K",
            2,
        ),
        (
            pressure_values,
            pressure_predictions,
            "#1f78b4",
            "Pressure",
            pressure_base,
            "bar",
            3,
        ),
    ]

    for x_values, y_values, color, name, base_value, unit, col in traces:
        figure.add_trace(
            go.Scatter(
                x=x_values,
                y=y_values,
                mode="lines+markers",
                name=name,
                line={"color": color, "width": 3},
                marker={"size": 6},
                showlegend=False,
                hovertemplate=f"{name}: %{{x:.3f}} {unit}<br>Predicted wt%%: %{{y:.3f}}<extra></extra>",
            ),
            row=1,
            col=col,
        )
        figure.add_vline(
            x=base_value,
            line_dash="dash",
            line_color=color,
            opacity=0.65,
            row=1,
            col=col,
        )

    figure.update_yaxes(title_text="Predicted wt%", row=1, col=1)
    figure.update_yaxes(title_text="Predicted wt%", row=1, col=2)
    figure.update_yaxes(title_text="Predicted wt%", row=1, col=3)
    figure.update_xaxes(title_text="kJ/mol", row=1, col=1)
    figure.update_xaxes(title_text="K", row=1, col=2)
    figure.update_xaxes(title_text="bar", row=1, col=3)
    figure.update_layout(
        height=390,
        margin={"l": 20, "r": 20, "t": 60, "b": 20},
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(255,255,255,0.85)",
        font={"family": "IBM Plex Sans, sans-serif", "color": "#102536"},
    )
    return figure


def render_home_page(assets: dict[str, Any]) -> None:
    st.markdown(
        """
        <div class="hero-shell">
            <div class="hero-grid">
                <div>
                    <div class="hero-kicker">Hydrogen storage, composition design, and wt% forecasting</div>
                    <div class="hero-title">Model-backed exploration for hydrogen storage compounds.</div>
                    <div class="hero-copy">
                        Build materials from the periodic table, tune experimental conditions, and estimate hydrogen
                        weight percent with the ONNX model loaded directly from this workspace. The home view sets the tone;
                        the predictor view is where you can assemble a new candidate and see how full the storage tank becomes.
                    </div>
                </div>
                <div class="hero-panel">
                    <div class="storage-tank">
                        <div class="tank-core">
                            <div class="tank-wave"></div>
                            <div class="tank-wave secondary"></div>
                            <div class="tank-mark">
                                <div class="big">H2</div>
                                <div class="small">Storage Tank</div>
                            </div>
                        </div>
                    </div>
                </div>
            </div>
            <div class="gas g1">H2</div>
            <div class="gas g2">H2</div>
            <div class="gas g3">H2</div>
            <div class="gas g4">H2</div>
            <div class="gas g5">H2</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.write("")
    card_columns = st.columns(2)
    stats = assets["stats"]
    supported_count = len(assets["supported_fraction_symbols"])

    card_columns[0].markdown(
        f"""
        <div class="metric-card">
            <div class="label">Training Set</div>
            <div class="value">{stats["sample_count"]:,}</div>
            <div>Screened experiments feeding the current predictor.</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    card_columns[1].markdown(
        f"""
        <div class="metric-card">
            <div class="label">Element Channels</div>
            <div class="value">{supported_count}</div>
            <div>Direct `frac_X` inputs learned by the ONNX model.</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.write("")
    st.markdown(
        """
        <div class="commercial-strip">
            <div class="commercial-card">
                <div class="eyebrow">Decision support</div>
                <div class="headline">Executive-ready screening</div>
                <div class="copy">Turn complex hydrogen-storage chemistry into a short, visual decision workflow that is easier to share with clients, supervisors, and non-specialist stakeholders.</div>
            </div>
            <div class="commercial-card">
                <div class="eyebrow">Usability</div>
                <div class="headline">Friendly formula builder</div>
                <div class="copy">Move between direct formula entry, periodic-table selection, stoichiometric editing, and operating-condition tuning without leaving the same page.</div>
            </div>
            <div class="commercial-card">
                <div class="eyebrow">Interpretation</div>
                <div class="headline">Context around every result</div>
                <div class="copy">Each prediction is paired with storage-tank visuals, nearby historical examples, and condition-response graphs so the output feels understandable rather than opaque.</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.write("")
    st.markdown(
        """
        <div class="glass-card">
            <div class="section-title" style="font-size: 1.4rem; margin-bottom: 0.6rem;">What the second page does</div>
            <div style="line-height: 1.75;">
                The prediction page lets you select atoms from a periodic table, assign custom stoichiometric amounts,
                optionally type a formula directly, and add experimental conditions before running the wt% forecast.
                When you click <strong>Predict</strong>, the result appears beside a circular storage tank and a short explanation panel with nearby training examples.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_periodic_selector(supported_symbols: set[str]) -> None:
    main_rows, lanthanoids, actinoids = periodic_layout()
    builder = dict(st.session_state["builder_amounts"])

    st.markdown("#### Periodic Table Selector")
    st.caption(
        "Click once to add or remove an atom. Elements outside the training fraction channels can still be explored; "
        "their effect comes through aggregate chemistry descriptors rather than dedicated `frac_X` inputs."
    )

    for row_index, row in enumerate(main_rows, start=1):
        columns = st.columns(18, gap="small")
        for group_index in range(1, 19):
            symbol = row.get(group_index)
            if not symbol:
                columns[group_index - 1].write("")
                continue

            label = f"[{symbol}]" if symbol in builder else symbol
            support_text = (
                "Direct fraction feature available"
                if symbol in supported_symbols
                else "Descriptor-only support"
            )
            help_text = f"{Element(symbol).long_name} (Z={Element(symbol).Z}) | {support_text}"
            if columns[group_index - 1].button(
                label,
                key=f"main_{row_index}_{group_index}_{symbol}",
                help=help_text,
                use_container_width=True,
            ):
                if symbol in builder:
                    builder.pop(symbol, None)
                else:
                    builder[symbol] = 1.0
                st.session_state["builder_amounts"] = builder
                st.rerun()

    st.caption("Lanthanoids")
    lanth_cols = st.columns(15, gap="small")
    for index, symbol in enumerate(lanthanoids):
        label = f"[{symbol}]" if symbol in builder else symbol
        if lanth_cols[index].button(label, key=f"lanth_{symbol}", use_container_width=True):
            if symbol in builder:
                builder.pop(symbol, None)
            else:
                builder[symbol] = 1.0
            st.session_state["builder_amounts"] = builder
            st.rerun()

    st.caption("Actinoids")
    act_cols = st.columns(15, gap="small")
    for index, symbol in enumerate(actinoids):
        label = f"[{symbol}]" if symbol in builder else symbol
        if act_cols[index].button(label, key=f"act_{symbol}", use_container_width=True):
            if symbol in builder:
                builder.pop(symbol, None)
            else:
                builder[symbol] = 1.0
            st.session_state["builder_amounts"] = builder
            st.rerun()


def render_prediction_circle(prediction: float, ceiling: float) -> None:
    fullness = 0.0 if ceiling <= 0 else max(0.0, min(prediction / ceiling, 1.0)) * 100
    st.markdown(
        f"""
        <div class="circle-wrap">
            <div class="circle-gauge" style="background: conic-gradient(#0ca7a0 {fullness:.2f}%, rgba(12, 44, 66, 0.12) 0);">
                <div class="circle-inner">
                    <div class="circle-value">{prediction:.2f}</div>
                    <div class="circle-unit">wt% H2</div>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.caption(f"Tank fullness is normalized against the highest observed training value: {ceiling:.1f} wt%.")


def render_prediction_page(assets: dict[str, Any]) -> None:
    stats = assets["stats"]
    supported_symbols = set(assets["supported_fraction_symbols"])
    tour_enabled = st.session_state.get("tour_enabled", True)

    st.markdown(
        """
        <div class="workflow-banner">
            <div>
                <div class="micro-kicker" style="color: rgba(246,251,255,0.75); margin-bottom: 0.35rem;">Commercial workflow</div>
                <div class="title">Hydrogen-storage prediction studio</div>
                <div class="copy">
                    Build a candidate compound, apply operating conditions, and return a clear capacity estimate with decision-ready visuals. The interface below is arranged in a client-friendly sequence.
                </div>
            </div>
            <div class="workflow-pills">
                <div class="workflow-pill">Formula input</div>
                <div class="workflow-pill">Periodic builder</div>
                <div class="workflow-pill">Condition tuning</div>
                <div class="workflow-pill">Result interpretation</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if tour_enabled:
        render_beginner_tour()

    st.markdown(
        """
        <div class="glass-card" style="margin-top: 1rem;">
            <div class="section-title" style="font-size: 1.2rem; margin-bottom: 0.45rem;">Build And Predict</div>
            <div style="line-height: 1.75;">
                Enter a known formula or build a custom composition from the periodic table, adjust the atomic ratios,
                set the operating conditions, and press <strong>Predict</strong> to estimate hydrogen wt%.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if tour_enabled:
        render_tour_panel(
            1,
            "Begin with a known formula or a demo example",
            "If this is your first time, press `Load Demo: LaNi5`. Otherwise type a formula and press `Load Formula Into Builder` so the platform prepares the atoms for you.",
        )

    action_cols = st.columns(3)
    with action_cols[0]:
        if st.button("Load Demo: LaNi5", use_container_width=True):
            load_demo_material("LaNi5", 50.0, 300.0, 10.0)
            st.rerun()
    with action_cols[1]:
        if st.button("Load Demo: NaAlH4", use_container_width=True):
            load_demo_material("NaAlH4", 35.0, 370.0, 1.0)
            st.rerun()
    with action_cols[2]:
        if st.button("Clear All Inputs", use_container_width=True):
            st.session_state["builder_amounts"] = {}
            st.session_state["formula_text"] = ""
            st.session_state["latest_prediction"] = None
            st.session_state["demo_heat"] = None
            st.session_state["demo_temperature"] = None
            st.session_state["demo_pressure"] = None
            st.rerun()

    formula_col, helper_col = st.columns([0.7, 0.3], vertical_alignment="bottom")
    with formula_col:
        st.session_state["formula_text"] = st.text_input(
            "Formula (optional direct entry)",
            value=st.session_state["formula_text"],
            placeholder="Examples: LaNi5, Mg2Ni, Pr2Al, La0.7Ni4.8Al0.2",
        )
    with helper_col:
        if st.button("Load Formula Into Builder", use_container_width=True):
            success, error = set_builder_from_formula(st.session_state["formula_text"])
            if success:
                st.success("Formula loaded into the builder.")
            else:
                st.error(f"Could not parse the formula: {error}")

    if tour_enabled:
        render_tour_panel(
            2,
            "Refine your material with atoms and stoichiometric ratios",
            "Use the periodic table to add or remove atoms, then edit the stoichiometric amounts until the builder preview matches your target material.",
        )

    render_periodic_selector(supported_symbols)

    selected_amounts = extract_active_amounts()
    st.write("")
    st.markdown("#### Selected Atoms And Fractions")

    if not selected_amounts:
        st.info("Select at least one element from the periodic table, or load a formula into the builder.")
    else:
        editor_columns = st.columns(3)
        ordered_symbols = sorted(selected_amounts, key=lambda symbol: Element(symbol).Z)
        for index, symbol in enumerate(ordered_symbols):
            with editor_columns[index % 3]:
                st.markdown(f"**{symbol}**  \n{Element(symbol).long_name}")
                updated = st.number_input(
                    f"{symbol} stoichiometric amount",
                    min_value=0.0,
                    value=float(selected_amounts[symbol]),
                    step=0.1,
                    format="%.4f",
                    key=f"amount_{symbol}",
                )
                st.session_state["builder_amounts"][symbol] = float(updated)
                if st.button(f"Remove {symbol}", key=f"remove_{symbol}", use_container_width=True):
                    st.session_state["builder_amounts"].pop(symbol, None)
                    st.rerun()

        st.caption(
            f"Builder preview: `{format_formula_from_amounts(extract_active_amounts())}`. "
            "The values above are ratios, not percentages."
        )

    clear_col, preview_col = st.columns([0.2, 0.8], vertical_alignment="center")
    with clear_col:
        if st.button("Clear Builder", use_container_width=True):
            st.session_state["builder_amounts"] = {}
            st.session_state["latest_prediction"] = None
            st.rerun()
    with preview_col:
        active_amounts = extract_active_amounts()
        inferred_class = infer_material_class(active_amounts)
        material_choice = st.selectbox(
            "Material class used by the model",
            options=["Auto"] + KNOWN_CLASSES,
            index=0,
            help="Auto defaults to AB or AB5 when the ratio is clear, Mg for pure Mg, and Complex otherwise.",
        )
        material_class = inferred_class if material_choice == "Auto" else material_choice
        st.caption(f"Resolved material class: **{material_class}**")

    st.write("")
    if tour_enabled:
        render_tour_panel(
            3,
            "Set the operating conditions before prediction",
            "Choose the heat of formation, temperature, and pressure you want the model to represent for this exact material candidate.",
        )
    st.markdown("#### Experimental Conditions")
    condition_cols = st.columns(3)
    heat = condition_cols[0].number_input(
        "Heat of formation (kJ/mol)",
        value=float(st.session_state.get("demo_heat") or stats["heat_median"]),
        step=1.0,
        format="%.3f",
    )
    temperature = condition_cols[1].number_input(
        "Temperature (K)",
        value=float(st.session_state.get("demo_temperature") or round(stats["temp_median"], 1)),
        step=1.0,
        format="%.3f",
    )
    pressure = condition_cols[2].number_input(
        "Pressure (bar)",
        min_value=0.0,
        value=float(st.session_state.get("demo_pressure") or stats["pressure_median"]),
        step=0.1,
        format="%.4f",
    )

    predict_col = st.columns([1])[0]
    with predict_col:
        predict_clicked = st.button("Predict", use_container_width=True)

    if predict_clicked:
        active_amounts = extract_active_amounts()
        if not active_amounts:
            st.error("Select at least one element or load a formula before prediction.")
        else:
            try:
                st.session_state["latest_prediction"] = build_prediction_payload(
                    raw_amounts=active_amounts,
                    material_class=material_class,
                    heat_of_formation=float(heat),
                    temperature=float(temperature),
                    pressure=float(pressure),
                    assets=assets,
                )
            except Exception as exc:
                st.session_state["latest_prediction"] = None
                st.error(
                    "Prediction could not be completed for this input combination. "
                    "Try a valid chemical formula, positive stoichiometric amounts, "
                    "and realistic operating conditions."
                )
                st.caption(f"Technical detail: {exc}")

    latest = st.session_state.get("latest_prediction")
    if latest:
        if tour_enabled:
            render_tour_panel(
                4,
                "Review the final output like a decision screen",
                "Use the predicted wt%, tank fullness, explanation cards, nearby examples, and the condition-effect graph together when presenting the result.",
            )
        result_cols = st.columns([0.56, 0.44], gap="large")
        with result_cols[0]:
            st.metric("Predicted hydrogen capacity", f'{latest["prediction"]:.3f} wt%')
            metadata = latest["metadata"]
            st.markdown(
                f"""
                **Compound preview:** `{metadata["formula_preview"]}`  
                **Reduced formula:** `{metadata["reduced_formula"]}`  
                **Material class:** `{metadata["material_class"]}`  
                **Elements used:** {metadata["num_elements"]}
                """
            )
            if metadata["unsupported_selected"]:
                st.warning(
                    "These elements do not have dedicated `frac_X` channels in the training model and are handled through aggregate descriptors only: "
                    + ", ".join(metadata["unsupported_selected"])
                )
            else:
                st.success("Every selected element has a direct fraction input in the training feature space.")

        with result_cols[1]:
            render_prediction_circle(latest["prediction"], stats["target_max"])

        st.write("")
        st.markdown("### Explanation")
        explanation_cols = st.columns(3)
        explanation_cols[0].markdown(
            f"""
            <div class="metric-card">
                <div class="label">Condition Snapshot</div>
                <div style="line-height: 1.7; margin-top: 0.4rem;">
                    Heat: {latest["conditions"]["heat"]:.3f} kJ/mol<br>
                    Temperature: {latest["conditions"]["temperature"]:.1f} K<br>
                    Pressure: {latest["conditions"]["pressure"]:.4f} bar
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        explanation_cols[1].markdown(
            f"""
            <div class="metric-card">
                <div class="label">Model Context</div>
                <div style="line-height: 1.7; margin-top: 0.4rem;">
                    Training mean: {stats["target_mean"]:.2f} wt%<br>
                    Visual ceiling: {stats["target_max"]:.1f} wt%<br>
                    Formula basis: {latest["metadata"]["formula_preview"]}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        explanation_cols[2].markdown(
            f"""
            <div class="metric-card">
                <div class="label">Feature Coverage</div>
                <div style="line-height: 1.7; margin-top: 0.4rem;">
                    Direct fraction channels: {len(latest["metadata"]["supported_selected"])}<br>
                    Descriptor-only elements: {len(latest["metadata"]["unsupported_selected"])}<br>
                    Material family: {latest["metadata"]["material_class"]}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.write("")
        st.caption("Nearest historical examples from the available training data. This is included as interpretation support, not as the model logic itself.")
        st.dataframe(latest["examples"], use_container_width=True, hide_index=True)

        st.write("")
        st.markdown("### Condition Effect Graph")
        st.caption(
            "Each curve varies one experimental condition while keeping the selected compound and the other two conditions fixed at the last predicted values."
        )
        try:
            condition_figure = build_condition_effect_figure(
                raw_amounts=latest["raw_amounts"],
                material_class=latest["material_class"],
                base_conditions=latest["conditions"],
                assets=assets,
            )
            st.plotly_chart(condition_figure, use_container_width=True)
        except Exception as exc:
            st.warning("The prediction was created, but the condition-effect graph could not be drawn for this case.")
            st.caption(f"Technical detail: {exc}")
def main() -> None:
    st.set_page_config(
        page_title=APP_NAME,
        page_icon=None,
        layout="wide",
        initial_sidebar_state="expanded",
    )
    ensure_builder_state()
    inject_css()
    assets = load_training_assets()
    page = render_sidebar(assets)

    if page.startswith("HM"):
        render_home_page(assets)
    else:
        render_prediction_page(assets)


if __name__ == "__main__":
    main()
