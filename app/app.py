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
    # Hairpiece (classic brown LEGO hair)
    '<path d="M58 46 C58 24, 122 24, 122 46 L124 54 L56 54 Z" fill="#5C3A21" stroke="#3E2514" stroke-width="2"/>'
    # Top stud
    '<rect x="78" y="20" width="24" height="10" rx="2" fill="#FFD500" stroke="#D4A000" stroke-width="2"/>'
    # Classic yellow minifigure head
    '<rect x="60" y="42" width="60" height="52" rx="14" fill="#FFD500" stroke="#D4A000" stroke-width="2.5"/>'
    # Neck
    '<rect x="76" y="94" width="28" height="8" fill="#E6B800" stroke="#D4A000" stroke-width="1.5"/>'
    # Puzzled eyebrows & eyes
    '<path d="M72 58 Q78 53 84 57" fill="none" stroke="#1E1E1E" stroke-width="2.5" stroke-linecap="round"/>'
    '<path d="M96 55 Q102 52 108 57" fill="none" stroke="#1E1E1E" stroke-width="2.5" stroke-linecap="round"/>'
    '<circle cx="78" cy="66" r="3.5" fill="#1E1E1E"/>'
    '<circle cx="102" cy="66" r="3.5" fill="#1E1E1E"/>'
    # Questioning / uncertain mouth
    '<path d="M81 81 Q90 76 99 81" fill="none" stroke="#1E1E1E" stroke-width="2.5" stroke-linecap="round"/>'
    # Torso (classic red LEGO shirt)
    '<polygon points="52,102 128,102 136,168 44,168" fill="#D9232E" stroke="#9E161E" stroke-width="2.5" stroke-linejoin="round"/>'
    # Left arm & yellow C-hand
    '<path d="M50 108 L32 142 L42 148 L56 120" fill="#D9232E" stroke="#9E161E" stroke-width="2" stroke-linejoin="round"/>'
    '<path d="M29 144 A8 8 0 1 0 41 151" fill="none" stroke="#FFD500" stroke-width="5" stroke-linecap="round"/>'
    # Right arm holding magnifying glass
    '<path d="M130 108 L148 134 L138 141 L124 120" fill="#D9232E" stroke="#9E161E" stroke-width="2" stroke-linejoin="round"/>'
    '<path d="M139 139 A8 8 0 1 0 151 132" fill="none" stroke="#FFD500" stroke-width="5" stroke-linecap="round"/>'
    # Magnifying glass with question mark
    '<line x1="146" y1="134" x2="156" y2="116" stroke="#333333" stroke-width="4.5" stroke-linecap="round"/>'
    '<circle cx="160" cy="100" r="16" fill="#E8F4FD" stroke="#333333" stroke-width="4"/>'
    '<text x="160" y="107" font-family="Arial, sans-serif" font-size="19" font-weight="bold" fill="#D9232E" text-anchor="middle">?</text>'
    # Belt & Blue LEGO legs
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
    "pieces",
    "minifigures",
    "owned",
    "rating",
    "usd_msrp",
    "msrp_per_piece",
    "minifigs_per_100_pieces",
    "set_age",
    "is_licensed",
    "theme",
    "theme_group",
    "packaging",
    "availability",
]


@st.cache_data
def load_data() -> pd.DataFrame:
    df = pd.read_csv("data/clean/lego_clean.csv")
    df["base_set_id"] = df["set_id"].astype(str).str.split("-").str[0]
    df["display_label"] = (
        df["set_id"].astype(str)
        + " | "
        + df["name"].astype(str)
        + " ("
        + df["year"].astype(str)
        + ")"
    )
    return df


@st.cache_data
def load_top_picks() -> pd.DataFrame:
    return pd.read_csv("data/clean/top_20_test_investments.csv")


@st.cache_resource
def load_model():
    return joblib.load("models/full_xgb_pipeline.joblib")


def render_signal_badge(prob: float) -> None:
    st.progress(prob, text=f"Model Conviction Score: {prob * 100:.1f}%")
    if prob >= 0.75:
        st.success("**Strong Buy Signal (High Conviction):** Model strongly predicts ≥ +30% secondary market appreciation.")
    elif prob >= 0.50:
        st.info("**Moderate Buy Signal:** Model leans toward High ROI, though with moderate certainty.")
    else:
        st.warning("**Low / Standard ROI Signal:** Model predicts appreciation below the +30% threshold.")


df = load_data()
top_20_df = load_top_picks()
model = load_model()

# Header with yellow LEGO brick logo
col_logo, col_title = st.columns([0.06, 0.94], vertical_alignment="center")
with col_logo:
    st.image(LEGO_ICON_SVG, width=52)
with col_title:
    st.title("LEGO Secondary Market Investment Valuation")

st.markdown(
    "Predict the probability of **High Secondary Market ROI (≥ +30% over retail MSRP)** "
    "using our trained **XGBoost** pipeline (`ROC-AUC = 0.9077`, `Accuracy = 83.4%`)."
)

# Main navigation tabs
tab_lookup, tab_sim, tab_top = st.tabs(
    [
        "🔍 Set Lookup (Historical Catalog)",
        "🎛️ What-If Simulator (Custom / New Sets)",
        "🏆 Top-20 High-Conviction Picks",
    ]
)

# ============================================================
# TAB 1: EXACT SET LOOKUP
# ============================================================
with tab_lookup:
    st.subheader("🔍 Set Lookup & Historical Evaluation")
    st.caption(
        f"Search across **{len(df):,} priced LEGO sets (1991–2023)** with verified retail (`usd_msrp`) "
        "and secondary market (`current_price`) prices."
    )

    search_query = st.text_input(
        "Enter Set ID (e.g., 75192 or 75192-1) or Set Name:",
        value="75192-1",
        placeholder="Type a Set ID or set name and press Enter...",
    ).strip()

    if not search_query:
        st.info("Enter a LEGO Set ID (such as `75192-1`, `10283-1`, or `75192`) or a set name above to inspect its valuation.")
    else:
        q_lower = search_query.lower()

        exact_matches = df[
            (df["set_id"].str.lower() == q_lower) | (df["base_set_id"].str.lower() == q_lower)
        ]

        if not exact_matches.empty:
            matches = exact_matches
        else:
            if q_lower.replace("-", "").isdigit():
                matches = pd.DataFrame()
            else:
                matches = df[df["name"].str.lower().str.contains(q_lower, na=False)]

if matches.empty:
            col_fig, col_msg = st.columns([0.22, 0.78], vertical_alignment="center")
            with col_fig:
                st.image(MINIFIG_NOT_FOUND_SVG, width=155)
            with col_msg:
                st.warning(
                    f"**Set `{search_query}` was not found** in the cleaned catalog of **{len(df):,} priced sets (1991–2023)**.\n\n"
                    "This catalog only includes sets where both original retail and secondary market prices are recorded. "
                    "Switch to the **🎛️ What-If Simulator** tab to score newer, upcoming, or custom set specifications."
                )
        else:
            if len(matches) > 1:
                chosen_label = st.selectbox(
                    f"Found {len(matches)} matching sets — select one:",
                    options=matches["display_label"].tolist(),
                )
                row = matches[matches["display_label"] == chosen_label].iloc[0]
            else:
                row = matches.iloc[0]

            input_df = pd.DataFrame([row[FEATURE_COLS]])
            high_roi_prob = float(model.predict_proba(input_df)[0, 1])

            col_img, col_info = st.columns([1, 2], gap="large")

            with col_img:
                st.image(
                    row["img_url"],
                    caption=f"{row['set_id']} — {row['name']}",
                    width="stretch",
                )

            with col_info:
                st.markdown(f"### {row['name']} (`{row['set_id']}`)")
                st.markdown(
                    f"**Theme:** {row['theme']} ({row['theme_group']})  |  "
                    f"**Year:** {int(row['year'])}  |  "
                    f"**Availability:** {row['availability']}"
                )

                m1, m2, m3, m4 = st.columns(4)
                m1.metric("Original MSRP", f"${row['usd_msrp']:.2f}")
                m2.metric("Current Price", f"${row['current_price']:.2f}")
                m3.metric("Actual ROI", f"{row['roi_pct'] * 100:+.1f}%")
                m4.metric("High-ROI Prob.", f"{high_roi_prob * 100:.1f}%")

                render_signal_badge(high_roi_prob)

                with st.expander("View Intrinsic Set Characteristics"):
                    c1, c2, c3 = st.columns(3)
                    c1.write(f"**Pieces:** {int(row['pieces']):,}")
                    c1.write(f"**Price / Piece:** ${row['msrp_per_piece']:.3f}")
                    c2.write(f"**Minifigures:** {int(row['minifigures'])}")
                    c2.write(f"**Minifigs / 100 pcs:** {row['minifigs_per_100_pieces']:.2f}")
                    c3.write(f"**Community Rating:** {row['rating']:.1f} / 5.0")
                    c3.write(f"**Licensed IP:** {'Yes' if row['is_licensed'] == 1 else 'No'}")


# ============================================================
# TAB 2: WHAT-IF SIMULATOR
# ============================================================
with tab_sim:
    st.subheader("🎛️ What-If Investment Simulator")
    st.caption(
        "Adjust set specifications below to simulate the High-ROI probability of a new, retiring, or hypothetical LEGO set."
    )

    # Pre-compute theme -> theme_group mapping and sorted options
    theme_to_group = (
        df.groupby("theme")["theme_group"]
        .agg(lambda s: s.mode().iloc[0] if not s.mode().empty else "Miscellaneous")
        .to_dict()
    )
    themes_sorted = sorted(df["theme"].dropna().unique().tolist())
    default_theme_idx = themes_sorted.index("Star Wars") if "Star Wars" in themes_sorted else 0

    avail_options = sorted(df["availability"].dropna().unique().tolist())
    default_avail_idx = avail_options.index("Retail") if "Retail" in avail_options else 0

    pkg_options = sorted(df["packaging"].dropna().unique().tolist())
    default_pkg_idx = pkg_options.index("Box") if "Box" in pkg_options else 0

    sim_col_inputs, sim_col_results = st.columns([1.3, 1], gap="large")

    with sim_col_inputs:
        c_left, c_right = st.columns(2)
        with c_left:
            sim_theme = st.selectbox("LEGO Theme:", options=themes_sorted, index=default_theme_idx)
            inferred_group = theme_to_group.get(sim_theme, "Miscellaneous")
            sim_is_licensed = st.checkbox(
                "Licensed IP Theme (e.g., Star Wars, Marvel, Icons)",
                value=(inferred_group == "Licensed"),
            )
            sim_year = st.slider("Release Year:", min_value=1991, max_value=2024, value=2022)
            sim_msrp = st.number_input("Retail Price — USD MSRP ($):", min_value=1.0, max_value=1500.0, value=199.99, step=10.0)
            sim_pieces = st.slider("Piece Count:", min_value=10, max_value=10000, value=1800, step=50)

        with c_right:
            sim_minifigs = st.slider("Minifigures Included:", min_value=0, max_value=40, value=6)
            sim_rating = st.slider("Expected Community Rating (1.0–5.0):", min_value=1.0, max_value=5.0, value=4.5, step=0.1)
            sim_owned = st.slider("Collector Ownership Count (Brickset):", min_value=50, max_value=30000, value=4500, step=250)
            sim_avail = st.selectbox("Distribution Channel:", options=avail_options, index=default_avail_idx)
            sim_pkg = st.selectbox("Packaging Type:", options=pkg_options, index=default_pkg_idx)

    # Compute engineered features identically to notebook 01
    sim_msrp_per_piece = sim_msrp / sim_pieces
    sim_minifigs_per_100 = (sim_minifigs / sim_pieces) * 100.0
    sim_set_age = max(0, 2024 - sim_year)
    sim_theme_group = "Licensed" if sim_is_licensed else inferred_group

    sim_input_df = pd.DataFrame(
        [
            {
                "year": sim_year,
                "pieces": sim_pieces,
                "minifigures": sim_minifigs,
                "owned": sim_owned,
                "rating": sim_rating,
                "usd_msrp": sim_msrp,
                "msrp_per_piece": sim_msrp_per_piece,
                "minifigs_per_100_pieces": sim_minifigs_per_100,
                "set_age": sim_set_age,
                "is_licensed": int(sim_is_licensed),
                "theme": sim_theme,
                "theme_group": sim_theme_group,
                "packaging": sim_pkg,
                "availability": sim_avail,
            }
        ]
    )[FEATURE_COLS]

    sim_prob = float(model.predict_proba(sim_input_df)[0, 1])

    with sim_col_results:
        st.markdown("### Simulated Valuation Forecast")
        st.metric("Predicted High-ROI Probability (≥ +30%)", f"{sim_prob * 100:.1f}%")
        render_signal_badge(sim_prob)

        st.markdown("#### Auto-Engineered Feature Ratios")
        r1, r2, r3 = st.columns(3)
        r1.metric("Price / Piece", f"${sim_msrp_per_piece:.3f}")
        r2.metric("Minifigs / 100 pcs", f"{sim_minifigs_per_100:.2f}")
        r3.metric("Set Age (yrs)", f"{sim_set_age}")

# ============================================================
# TAB 3: TOP-20 HIGH-CONVICTION PICKS
# ============================================================
with tab_top:
    st.subheader("🏆 Top-20 Highest-Conviction Investment Candidates (Unseen Test Set)")
    st.caption(
        "Out-of-sample test sets ($n = 721$) ranked by the winning XGBoost model's `.predict_proba()` score."
    )

    display_top = top_20_df[
        ["set_id", "name", "year", "theme", "pieces", "usd_msrp", "current_price", "roi_pct_display", "high_roi_prob", "is_high_roi"]
    ].rename(
        columns={
            "set_id": "Set ID",
            "name": "Set Name",
            "year": "Year",
            "theme": "Theme",
            "pieces": "Pieces",
            "usd_msrp": "MSRP ($)",
            "current_price": "Secondary Price ($)",
            "roi_pct_display": "Actual ROI (%)",
            "high_roi_prob": "XGBoost Prob.",
            "is_high_roi": "High ROI (Actual)",
        }
    )

    st.dataframe(
        display_top.style.format(
            {
                "MSRP ($)": "${:.2f}",
                "Secondary Price ($)": "${:.2f}",
                "Actual ROI (%)": "{:+.1f}%",
                "XGBoost Prob.": "{:.4f}",
            }
        ),
        use_container_width=True,
        hide_index=True,
    )