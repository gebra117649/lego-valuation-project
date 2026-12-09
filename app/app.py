import joblib
import pandas as pd
import streamlit as st

LEGO_ICON_SVG = (
    '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 64 64">'
    '<rect x="14" y="8" width="14" height="10" rx="2" fill="#E6B800"/>'
    '<rect x="36" y="8" width="14" height="10" rx="2" fill="#E6B800"/>'
    '<rect x="6" y="16" width="52" height="40" rx="4" fill="#FFD500" stroke="#D4A000" stroke-width="2"/>'
    '<rect x="14" y="8" width="14" height="8" rx="2" fill="#FFE033" stroke="#D4A000" stroke-width="1.5"/>'
    '<rect x="36" y="8" width="14" height="8" rx="2" fill="#FFE033" stroke="#D4A000" stroke-width="1.5"/>'
    "</svg>"
)

MINIFIG_NOT_FOUND_SVG = (
    '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 180 210">'
    '<path d="M58 46 C58 24, 122 24, 122 46 L124 54 L56 54 Z" fill="#5C3A21" stroke="#3E2514" stroke-width="2"/>'
    '<rect x="78" y="20" width="24" height="10" rx="2" fill="#FFD500" stroke="#D4A000" stroke-width="2"/>'
    '<rect x="60" y="42" width="60" height="52" rx="14" fill="#FFD500" stroke="#D4A000" stroke-width="2.5"/>'
    '<rect x="76" y="94" width="28" height="8" fill="#E6B800" stroke="#D4A000" stroke-width="1.5"/>'
    '<path d="M72 58 Q78 53 84 57" fill="none" stroke="#1E1E1E" stroke-width="2.5" stroke-linecap="round"/>'
    '<path d="M96 55 Q102 52 108 57" fill="none" stroke="#1E1E1E" stroke-width="2.5" stroke-linecap="round"/>'
    '<circle cx="78" cy="66" r="3.5" fill="#1E1E1E"/>'
    '<circle cx="102" cy="66" r="3.5" fill="#1E1E1E"/>'
    '<path d="M81 81 Q90 76 99 81" fill="none" stroke="#1E1E1E" stroke-width="2.5" stroke-linecap="round"/>'
    '<polygon points="52,102 128,102 136,168 44,168" fill="#D9232E" stroke="#9E161E" stroke-width="2.5" stroke-linejoin="round"/>'
    '<path d="M50 108 L32 142 L42 148 L56 120" fill="#D9232E" stroke="#9E161E" stroke-width="2" stroke-linejoin="round"/>'
    '<path d="M29 144 A8 8 0 1 0 41 151" fill="none" stroke="#FFD500" stroke-width="5" stroke-linecap="round"/>'
    '<path d="M130 108 L148 134 L138 141 L124 120" fill="#D9232E" stroke="#9E161E" stroke-width="2" stroke-linejoin="round"/>'
    '<path d="M139 139 A8 8 0 1 0 151 132" fill="none" stroke="#FFD500" stroke-width="5" stroke-linecap="round"/>'
    '<line x1="146" y1="134" x2="156" y2="116" stroke="#333333" stroke-width="4.5" stroke-linecap="round"/>'
    '<circle cx="160" cy="100" r="16" fill="#E8F4FD" stroke="#333333" stroke-width="4"/>'
    '<text x="160" y="107" font-family="Arial, sans-serif" font-size="19" font-weight="bold" fill="#D9232E" text-anchor="middle">?</text>'
    '<rect x="48" y="168" width="84" height="10" fill="#1D4ED8" stroke="#15399E" stroke-width="2"/>'
    '<rect x="50" y="178" width="37" height="26" rx="2" fill="#2563EB" stroke="#15399E" stroke-width="2"/>'
    '<rect x="93" y="178" width="37" height="26" rx="2" fill="#2563EB" stroke="#15399E" stroke-width="2"/>'
    "</svg>"
)

# Page configuration
st.set_page_config(
    page_title="LEGO Secondary Market Valuation",
    page_icon=LEGO_ICON_SVG,
    layout="wide",
)

# Exact feature list expected by the trained XGBoost pipeline
FEATURE_COLS = [
    "year",