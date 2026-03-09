import streamlit as st
import joblib
import pandas as pd
from lime.lime_text import LimeTextExplainer
import matplotlib.pyplot as plt
from datetime import datetime
import re

try:
    import requests
    from bs4 import BeautifulSoup
    HAVE_URL_LIBS = True
except ImportError:
    HAVE_URL_LIBS = False

# Page configuration
st.set_page_config(
    page_title="News Credibility Analyzer",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 3.5rem;
        font-weight: bold;
        color: #1e88e5;
        text-align: center;
        margin-bottom: 1rem;
        text-shadow: 2px 2px 4px rgba(0,0,0,0.1);
    }
    .subtitle {
        font-size: 1.2rem;
        color: #666;
        text-align: center;
        margin-bottom: 2rem;
    }
    .credibility-meter {
        padding: 2.4rem 2.6rem;
        border-radius: 24px;
        text-align: center;
        margin: 1.4rem 0 1.8rem 0;
        color: #f9fafb;
        box-shadow:
            0 32px 80px rgba(15, 23, 42, 0.9),
            0 0 0 1px rgba(148, 163, 184, 0.28);
        position: relative;
        overflow: hidden;
    }
    .credibility-meter::before {
        content: "";
        position: absolute;
        inset: -30%;
        background:
            radial-gradient(circle at 0% 0%, rgba(244, 114, 182, 0.9), transparent 60%),
            radial-gradient(circle at 100% 0%, rgba(56, 189, 248, 0.6), transparent 55%),
            radial-gradient(circle at 50% 110%, rgba(251, 191, 36, 0.9), transparent 60%);
        opacity: 0.9;
        filter: blur(2px);
        z-index: 0;
    }
    .credibility-meter-inner {
        position: relative;
        z-index: 1;
    }
    .high-credibility {
        background: radial-gradient(circle at 0% 0%, #4ade80 0%, #065f46 45%, #020617 100%);
    }
    .medium-credibility {
        background: radial-gradient(circle at 0% 0%, #f97316 0%, #7c2d12 45%, #020617 100%);
    }
    .low-credibility {
        background: radial-gradient(circle at 0% 0%, #f97373 0%, #7f1d1d 45%, #020617 100%);
    }
    .metric-box {
        background: radial-gradient(circle at 0% 0%, #1e40af 0%, #020617 55%);
        padding: 1.3rem 1.4rem;
        border-radius: 14px;
        border: 1px solid rgba(148, 163, 184, 0.45);
        margin: 1rem 0;
        color: #e5e7eb;
        box-shadow:
            0 18px 40px rgba(15, 23, 42, 0.8),
            0 0 0 1px rgba(15, 23, 42, 0.9) inset;
    }
    .metric-card-title {
        font-size: 0.85rem;
        text-transform: uppercase;
        letter-spacing: 0.14em;
        color: #9ca3af;
        margin-bottom: 0.4rem;
    }
    .metric-card-value {
        font-size: 1.8rem;
        font-weight: 700;
        color: #f9fafb;
        margin-bottom: 0.1rem;
    }
    .metric-card-caption {
        font-size: 0.85rem;
        color: #cbd5f5;
        opacity: 0.85;
    }
    .metric-pill {
        display: inline-flex;
        align-items: center;
        gap: 0.4rem;
        padding: 0.2rem 0.8rem;
        border-radius: 999px;
        font-size: 0.8rem;
        margin-bottom: 0.4rem;
    }
    .metric-pill-real {
        background: rgba(22, 163, 74, 0.16);
        border: 1px solid rgba(34, 197, 94, 0.8);
        color: #bbf7d0;
    }
    .metric-pill-fake {
        background: rgba(239, 68, 68, 0.16);
        border: 1px solid rgba(248, 113, 113, 0.85);
        color: #fecaca;
    }
    .metric-progress {
        margin-top: 0.6rem;
        height: 6px;
        border-radius: 999px;
        background: rgba(15, 23, 42, 0.8);
        overflow: hidden;
    }
    .metric-progress-bar {
        height: 100%;
        border-radius: 999px;
        background: linear-gradient(90deg, #22c55e, #a3e635);
    }
    .stButton>button {
        width: 100%;
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
        color: white;
        font-size: 1.1rem;
        font-weight: bold;
        border: none;
        padding: 0.75rem;
        border-radius: 10px;
    }
    .example-counter {
        font-size: 0.75rem;
        color: #999;
        text-align: center;
        margin-top: -0.5rem;
        margin-bottom: 0.5rem;
    }
    .fade-in {
        animation: fadeInUp 0.5s ease-in-out;
    }
    @keyframes fadeInUp {
        from {
            opacity: 0;
            transform: translateY(10px);
        }
        to {
            opacity: 1;
            transform: translateY(0);
        }
    }

    /* Hero banner for title */
    .hero-banner {
        position: relative;
        margin: 0 auto 2.5rem auto;
        max-width: 1100px;
        padding: 1.75rem 2.5rem;
        border-radius: 18px;
        background: radial-gradient(circle at 0% 0%, #4c6fff 0%, #0b1020 40%, #050814 100%);
        box-shadow:
            0 32px 80px rgba(15, 23, 42, 0.75),
            0 0 0 1px rgba(148, 163, 184, 0.25);
        overflow: hidden;
        color: #e5e7eb;
        animation: heroZoomIn 0.9s cubic-bezier(0.19, 1, 0.22, 1);
        transform-origin: center;
    }
    .hero-banner::before {
        content: "";
        position: absolute;
        inset: -40%;
        background:
            radial-gradient(circle at 10% 20%, rgba(96, 165, 250, 0.24), transparent 55%),
            radial-gradient(circle at 80% 0%, rgba(244, 114, 182, 0.28), transparent 55%),
            radial-gradient(circle at 80% 80%, rgba(56, 189, 248, 0.24), transparent 55%);
        opacity: 0.9;
        filter: blur(4px);
        z-index: 0;
    }
    .hero-inner {
        position: relative;
        z-index: 1;
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 1.5rem;
    }
    .hero-text {
        max-width: 70%;
    }
    .hero-title {
        font-size: 2.4rem;
        font-weight: 800;
        letter-spacing: 0.03em;
        color: #f9fafb;
        text-shadow: 0 12px 35px rgba(15, 23, 42, 0.9);
    }
    .hero-highlight {
        display: inline-flex;
        align-items: center;
        gap: 0.5rem;
        margin-top: 0.35rem;
        padding: 0.2rem 0.9rem;
        border-radius: 999px;
        background: rgba(15, 23, 42, 0.4);
        border: 1px solid rgba(148, 163, 184, 0.55);
        font-size: 0.8rem;
        text-transform: uppercase;
        letter-spacing: 0.14em;
        color: #c7d2fe;
    }
    .hero-subtitle {
        margin-top: 0.9rem;
        font-size: 0.98rem;
        color: #e5e7eb;
        opacity: 0.92;
    }
    .hero-badge {
        display: flex;
        flex-direction: column;
        align-items: flex-end;
        gap: 0.5rem;
        min-width: 210px;
    }
    .hero-score-tag {
        padding: 0.3rem 0.9rem;
        border-radius: 999px;
        background: linear-gradient(135deg, rgba(34, 197, 94, 0.15), rgba(52, 211, 153, 0.32));
        border: 1px solid rgba(52, 211, 153, 0.65);
        font-size: 0.8rem;
        color: #bbf7d0;
    }
    .hero-score-label {
        font-size: 0.75rem;
        letter-spacing: 0.12em;
        text-transform: uppercase;
        color: #9ca3af;
    }
    .hero-score-value {
        font-size: 1.7rem;
        font-weight: 700;
        color: #e5e7eb;
    }
    .hero-score-caption {
        font-size: 0.78rem;
        color: #9ca3af;
    }
    @keyframes heroZoomIn {
        0% {
            opacity: 0;
            transform: translateY(-12px) scale(0.96) perspective(1200px) rotateX(3deg);
            box-shadow: 0 40px 80px rgba(15, 23, 42, 0.9);
        }
        60% {
            opacity: 1;
            transform: translateY(2px) scale(1.01) perspective(1200px) rotateX(0deg);
        }
        100% {
            opacity: 1;
            transform: translateY(0) scale(1) perspective(1200px) rotateX(0deg);
            box-shadow:
                0 24px 70px rgba(15, 23, 42, 0.85),
                0 0 0 1px rgba(148, 163, 184, 0.25);
        }
    }
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
# 10 Rotating Real News Examples
# ─────────────────────────────────────────────
REAL_EXAMPLES = [
    "The Federal Reserve announced today that it will maintain interest rates at current levels, citing ongoing economic uncertainty. Economists had widely anticipated this decision following recent inflation data showing a modest decline.",
    "NASA successfully completed a spacewalk outside the International Space Station, with astronauts spending over six hours conducting routine maintenance and upgrading the station's power systems.",
    "A new study published in the New England Journal of Medicine suggests that regular moderate exercise reduces the risk of cardiovascular disease by up to 35 percent among adults over 50.",
    "The United Nations climate summit concluded with 190 countries signing a landmark agreement to reduce carbon emissions by 45 percent before the year 2035.",
    "Scientists from the European Space Agency confirmed the discovery of water ice deposits near the lunar south pole, a significant finding that could support future crewed Moon missions.",
    "The World Health Organization reported a significant decline in malaria cases across sub-Saharan Africa, crediting expanded access to bed nets and antimalarial medications.",
    "Parliament approved a $2 billion infrastructure bill aimed at rebuilding bridges, expanding broadband internet access, and upgrading public transit systems across rural areas.",
    "Researchers at MIT have developed a new battery technology that charges in under five minutes and retains 90 percent capacity after 10,000 charge cycles, a breakthrough for electric vehicles.",
    "The International Monetary Fund revised its global growth forecast upward to 3.2 percent for the coming year, citing stronger performance in emerging markets and easing supply chain pressures.",
    "A team of archaeologists announced the discovery of a previously unknown ancient city beneath a cornfield in Mexico, dating back more than 2,000 years and spanning over 20 square kilometers.",
]

# ─────────────────────────────────────────────
# 10 Rotating Fake News Examples
# ─────────────────────────────────────────────
FAKE_EXAMPLES = [
    "BREAKING: Scientists discover that drinking coffee cures all diseases! Doctors are SHOCKED by this simple trick that Big Pharma doesn't want you to know about!",
    "EXPOSED: Bill Gates caught on camera admitting that vaccines contain microchips to track the population. The mainstream media is HIDING this from you!",
    "SHOCKING TRUTH: NASA scientist CONFIRMS the Moon landing was filmed on a secret Hollywood set. Leaked documents PROVE the cover-up!",
    "This miracle fruit from the Amazon DESTROYS cancer cells overnight! Doctors are FURIOUS they didn't discover it first. Share before it's deleted!",
    "BREAKING: 5G towers are secretly emitting mind-control signals. Hundreds of whistleblowers come forward with UNDENIABLE PROOF!",
    "SECRET MEETING: World leaders gathered in underground bunker to plan total global takeover by 2025. One brave insider LEAKS everything!",
    "Ancient Egyptian scroll PROVES time travel exists and the government has been using it since the 1950s. SHARE THIS BEFORE IT GETS TAKEN DOWN!",
    "Local man CURES his type 2 diabetes in just 3 days using this one weird spice from his kitchen! Big Pharma is paying Google to hide this page!",
    "ALIENS CONFIRMED: Top Pentagon official admits extraterrestrials have been living among us since 1947. The deep state can no longer HIDE the truth!",
    "URGENT: New law being secretly passed will allow the government to READ YOUR THOUGHTS using smartphone signals. Wake up before it's too late!!",
]

# ─────────────────────────────────────────────
# Session State Initialization
# ─────────────────────────────────────────────
if "real_idx" not in st.session_state:
    st.session_state["real_idx"] = 0
if "fake_idx" not in st.session_state:
    st.session_state["fake_idx"] = 0
# "text_area_input" must match the key= on st.text_area below
if "text_area_input" not in st.session_state:
    st.session_state["text_area_input"] = ""
if "history" not in st.session_state:
    # Stores per-session analysis results for the dashboard
    st.session_state["history"] = []
if "show_dashboard_tools" not in st.session_state:
    st.session_state["show_dashboard_tools"] = False
if "dashboard_filter_fake_only" not in st.session_state:
    st.session_state["dashboard_filter_fake_only"] = False

# Load models
@st.cache_resource
def load_models():
    try:
        model = joblib.load('model.pkl')
        vectorizer = joblib.load('vectorizer.pkl')
        model_info = joblib.load('model_info.pkl')
        return model, vectorizer, model_info
    except Exception as e:
        st.error(f"❌ Model files not found! Please run train_model.py first.\n\nError: {e}")
        st.stop()

model, vectorizer, model_info = load_models()

# Preprocessing
def preprocess_text(text):
    text = text.lower()
    text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    text = ' '.join(text.split())
    return text

# Credibility score
def calculate_credibility_score(probability, text_length, url_count, caps_ratio):
    base_score = (1 - probability[1]) * 100
    length_adjustment = -10 if text_length < 100 else (5 if text_length > 500 else 0)
    url_adjustment = min(url_count * 2, 10)
    caps_adjustment = -min(caps_ratio * 50, 15)
    final_score = base_score + length_adjustment + url_adjustment + caps_adjustment
    return max(0, min(100, final_score))

# Text feature analysis
def analyze_text_features(text):
    original_length = len(text)
    url_count = len(re.findall(r'http\S+|www\S+', text))
    caps_count = sum(1 for c in text if c.isupper())
    caps_ratio = caps_count / max(original_length, 1)
    return {'length': original_length, 'url_count': url_count, 'caps_ratio': caps_ratio}

# ─────────────────────────────────────────────
# Header
# ─────────────────────────────────────────────
st.markdown(
    """
    <div class="hero-banner">
      <div class="hero-inner">
        <div class="hero-text">
          <div class="hero-highlight">
            <span>🔍 News Credibility Score</span>
            <span style="opacity:0.65;">AI-powered risk assessment</span>
          </div>
          <h1 class="hero-title">News Credibility Analyzer</h1>
          <p class="hero-subtitle">
            Evaluate how trustworthy a news article appears using machine learning,
            credibility scoring, and explainable AI visualizations.
          </p>
        </div>
        <div class="hero-badge">
          <div class="hero-score-tag">Session overview</div>
          <div>
            <div class="hero-score-label">Credibility scale</div>
            <div class="hero-score-value">0 – 100</div>
            <div class="hero-score-caption">Lower scores indicate higher fake‑news risk.</div>
          </div>
        </div>
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# Sidebar
with st.sidebar:
    st.markdown("### 🧠 Model Overview")
    st.info(f"""
    **Algorithm:** {model_info['name']}  
    **Accuracy:** {model_info['accuracy']*100:.1f}%  
    **Training Data:** 40 articles (demo)  
    **Explainability:** LIME  
    """)
    st.markdown("### 🎯 How It Works")
    st.write("""
    1. **Enter** news article text or URL
    2. **AI analyzes** content patterns
    3. **Get** credibility score (0-100)
    4. **See** which words influenced decision
    5. **Understand** the reasoning
    """)
    st.markdown("### ⚙️ Features")
    st.success("""
    ✅ Real-time analysis  
    ✅ Credibility scoring  
    ✅ Word importance visualization  
    ✅ Explainable AI (LIME)  
    ✅ Rotating example articles  
    """)

# ─────────────────────────────────────────────
# Tabs (Dashboard + Tools)
# ─────────────────────────────────────────────
dashboard_tab, tab1, tab2, tab3 = st.tabs(
    ["📊 Dashboard", "📝 Analyze Text", "🌐 Analyze URL", "📈 Model Insights"]
)

with dashboard_tab:
    top_col1, top_col2 = st.columns([5, 1])
    with top_col1:
        st.markdown("### Session Dashboard")
    with top_col2:
        if st.button("⋮", key="dashboard_menu", help="Dashboard tools", use_container_width=True):
            st.session_state["show_dashboard_tools"] = not st.session_state["show_dashboard_tools"]

    history = st.session_state.get("history", [])

    if not history:
        st.info("Run at least one analysis in the **Analyze Text** tab to populate this dashboard.")
    else:
        df_hist = pd.DataFrame(history)

        if st.session_state["show_dashboard_tools"]:
            tool_col1, tool_col2, tool_col3 = st.columns(3)
            with tool_col1:
                if st.button("🧹 Clear History"):
                    st.session_state["history"] = []
                    st.session_state["dashboard_filter_fake_only"] = False
                    st.experimental_rerun()
            with tool_col2:
                if st.button(
                    "🚨 Toggle Fake Only"
                ):
                    st.session_state["dashboard_filter_fake_only"] = not st.session_state["dashboard_filter_fake_only"]
            with tool_col3:
                if st.button("📝 Latest Summary"):
                    last = df_hist.sort_values("timestamp", ascending=False).iloc[0]
                    st.success(
                        f"Last analysis at **{last['timestamp']}** → "
                        f"**{last['label']}**, credibility **{last['credibility_score']:.0f}/100**, "
                        f"fake probability **{last['fake_probability']:.1f}%**, "
                        f"text length **{last['text_length']} chars**."
                    )

        # Apply optional fake-only filter
        if st.session_state["dashboard_filter_fake_only"]:
            df_view = df_hist[df_hist["label"] == "FAKE"]
        else:
            df_view = df_hist

        c1, c2, c3, c4 = st.columns(4)
        with c1:
            st.metric("Total Analyses", len(df_view))
        with c2:
            if len(df_view) > 0:
                fake_rate = (df_view["label"].eq("FAKE").mean()) * 100
            else:
                fake_rate = 0.0
            st.metric("Fake Rate", f"{fake_rate:.1f}%")
        with c3:
            if len(df_view) > 0:
                avg_cred = df_view["credibility_score"].mean()
            else:
                avg_cred = 0.0
            st.metric("Avg. Credibility Score", f"{avg_cred:.1f}/100")
        with c4:
            if len(df_view) > 0:
                avg_conf = df_view["confidence"].mean()
            else:
                avg_conf = 0.0
            st.metric("Avg. AI Confidence", f"{avg_conf:.1f}%")

        st.markdown("#### Recent Analyses")
        st.dataframe(
            df_view.sort_values("timestamp", ascending=False)[
                ["timestamp", "label", "credibility_score", "fake_probability", "text_length"]
            ].head(10),
            use_container_width=True,
        )

with tab1:
    st.markdown("### Enter News Article")

    # Example buttons — each click cycles to the next example
    col1, col2, col3 = st.columns(3)

    with col1:
        if st.button("📰 Example: Real News"):
            idx = st.session_state["real_idx"]
            # Write directly to the text_area's key so Streamlit picks it up
            st.session_state["text_area_input"] = REAL_EXAMPLES[idx]
            st.session_state["real_idx"] = (idx + 1) % len(REAL_EXAMPLES)

        shown_real = st.session_state["real_idx"]  # already advanced after click
        prev_real = (shown_real - 1) % len(REAL_EXAMPLES)
        st.markdown(
            f'<p class="example-counter">Example {prev_real + 1} of {len(REAL_EXAMPLES)}</p>',
            unsafe_allow_html=True
        )

    with col2:
        if st.button("🚨 Example: Fake News"):
            idx = st.session_state["fake_idx"]
            st.session_state["text_area_input"] = FAKE_EXAMPLES[idx]
            st.session_state["fake_idx"] = (idx + 1) % len(FAKE_EXAMPLES)

        shown_fake = st.session_state["fake_idx"]
        prev_fake = (shown_fake - 1) % len(FAKE_EXAMPLES)
        st.markdown(
            f'<p class="example-counter">Example {prev_fake + 1} of {len(FAKE_EXAMPLES)}</p>',
            unsafe_allow_html=True
        )

    with col3:
        if st.button("🔄 Clear"):
            st.session_state["text_area_input"] = ""
            st.session_state["real_idx"] = 0
            st.session_state["fake_idx"] = 0

    # key= links directly to st.session_state["text_area_input"] — no value= needed
    user_input = st.text_area(
        "Paste the news article here:",
        height=200,
        placeholder="Enter the full text of the news article you want to verify...",
        key="text_area_input"
    )

    analyze_button = st.button("🔍 Analyze Credibility", type="primary")

    if analyze_button and user_input:
        with st.spinner("🤖 AI is analyzing the article..."):
            features = analyze_text_features(user_input)
            cleaned_text = preprocess_text(user_input)
            vec = vectorizer.transform([cleaned_text])
            prediction = model.predict(vec)[0]
            probability = model.predict_proba(vec)[0]
            credibility_score = calculate_credibility_score(
                probability, features['length'], features['url_count'], features['caps_ratio']
            )

            # Store in session history for dashboard
            st.session_state["history"].append(
                {
                    "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    "label": "FAKE" if prediction == 1 else "REAL",
                    "credibility_score": float(credibility_score),
                    "fake_probability": float(probability[1] * 100),
                    "confidence": float(max(probability) * 100),
                    "text_length": int(features["length"]),
                }
            )

            st.markdown("---")
            st.markdown("## 📊 Analysis Results")

            res_col1, res_col2, res_col3 = st.columns([2, 1, 1])

            with res_col1:
                if credibility_score >= 70:
                    meter_class, verdict, emoji = "high-credibility", "HIGH CREDIBILITY", "✅"
                elif credibility_score >= 40:
                    meter_class, verdict, emoji = "medium-credibility", "MEDIUM CREDIBILITY", "⚠️"
                else:
                    meter_class, verdict, emoji = "low-credibility", "LOW CREDIBILITY", "🚨"

                st.markdown(
                    f"""
                    <div class="credibility-meter {meter_class}">
                      <div class="credibility-meter-inner">
                        <div style="font-size:2.4rem;margin-bottom:0.4rem;">{emoji}</div>
                        <div style="font-size:1.2rem;letter-spacing:0.18em;text-transform:uppercase;opacity:0.95;margin-bottom:0.7rem;">
                          {verdict}
                        </div>
                        <div style="font-size:3.2rem;font-weight:800;margin-bottom:0.2rem;">
                          {credibility_score:.0f}<span style="opacity:0.85;font-size:2.1rem;">/100</span>
                        </div>
                        <div style="font-size:0.9rem;opacity:0.9;letter-spacing:0.16em;text-transform:uppercase;">
                          Credibility score
                        </div>
                      </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            with res_col2:
                conf_pct = max(probability) * 100
                bar_width = min(max(int(conf_pct), 5), 100)
                st.markdown(
                    f"""
                    <div class="metric-box">
                      <div class="metric-card-title">Model confidence</div>
                      <div class="metric-card-value">{conf_pct:.1f}%</div>
                      <div class="metric-card-caption">How sure the model is about this prediction.</div>
                      <div class="metric-progress">
                        <div class="metric-progress-bar" style="width:{bar_width}%;"></div>
                      </div>
                      <div style="margin-top:0.7rem;font-size:0.8rem;color:#9ca3af;">
                        Article length: <span style="color:#e5e7eb;">{features['length']} characters</span>
                      </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            with res_col3:
                fake_pct = probability[1] * 100
                is_fake = prediction == 1
                pill_class = "metric-pill-fake" if is_fake else "metric-pill-real"
                pill_label = "High fake‑news risk" if is_fake else "Verified‑leaning signal"
                st.markdown(
                    f"""
                    <div class="metric-box">
                      <div class="metric-card-title">Model verdict</div>
                      <div class="metric-pill {pill_class}">
                        <span style="font-size:0.9rem;">{"🚨" if is_fake else "✅"}</span>
                        <span>{pill_label}</span>
                      </div>
                      <div class="metric-card-value">{'FAKE' if is_fake else 'REAL'}</div>
                      <div class="metric-card-caption">
                        Fake probability: <strong>{fake_pct:.0f}%</strong>
                      </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            # Detailed breakdown
            st.markdown("---")
            st.markdown("### 📈 Detailed Analysis")

            detail_col1, detail_col2 = st.columns(2)

            with detail_col1:
                st.markdown("#### Probability Breakdown")
                prob_df = pd.DataFrame({
                    'Category': ['Real News', 'Fake News'],
                    'Probability': [probability[0]*100, probability[1]*100]
                })
                fig, ax = plt.subplots(figsize=(8.5, 4.2), facecolor='#020617')
                ax.set_facecolor('#020617')
                bar_colors = ['#22c55e', '#f97373']
                bars = ax.barh(
                    prob_df['Category'],
                    prob_df['Probability'],
                    color=bar_colors,
                    alpha=0.88,
                    edgecolor='#020617',
                )
                ax.set_xlabel('Probability (%)', fontsize=11, color='#e5e7eb')
                ax.set_xlim(0, 100)
                ax.set_title(
                    'Model Prediction Probabilities',
                    fontsize=13,
                    fontweight='bold',
                    color='#f9fafb',
                    pad=10,
                )
                ax.tick_params(colors='#e5e7eb', labelsize=10)
                ax.xaxis.label.set_color('#e5e7eb')
                ax.yaxis.label.set_color('#e5e7eb')
                ax.spines['top'].set_visible(False)
                ax.spines['right'].set_visible(False)
                ax.spines['left'].set_color('#4b5563')
                ax.spines['bottom'].set_color('#4b5563')
                ax.grid(axis='x', color='#111827', alpha=0.6, linestyle='--', linewidth=0.7)

                for bar, value in zip(bars, prob_df['Probability']):
                    ax.text(
                        value - 3,
                        bar.get_y() + bar.get_height() / 2,
                        f'{value:.1f}%',
                        va='center',
                        ha='right',
                        fontsize=10,
                        fontweight='bold',
                        color='#020617' if value > 18 else '#e5e7eb',
                    )

                plt.tight_layout()

                # Center the chart within the page inside a subtle card
                chart_col_left, chart_col_center, chart_col_right = st.columns([0.1, 0.8, 0.1])
                with chart_col_center:
                    st.markdown(
                        """
                        <div style="
                          background: radial-gradient(circle at 0% 0%, #111827 0%, #020617 75%);
                          border-radius: 18px;
                          padding: 1rem 1.5rem;
                          box-shadow: 0 22px 60px rgba(15, 23, 42, 0.9);
                          border: 1px solid rgba(31, 41, 55, 0.9);
                        ">
                        """,
                        unsafe_allow_html=True,
                    )
                    st.pyplot(fig)
                    st.markdown("</div>", unsafe_allow_html=True)

            with detail_col2:
                st.markdown("#### Text Characteristics")
                st.write(f"**Word Count:** {len(user_input.split())} words")
                st.write(f"**Character Count:** {features['length']} characters")
                st.write(f"**URLs Found:** {features['url_count']}")
                st.write(f"**Uppercase Ratio:** {features['caps_ratio']*100:.1f}%")
                st.markdown("**Credibility Factors:**")
                if features['length'] > 500:
                    st.success("✅ Substantial content length")
                elif features['length'] < 100:
                    st.warning("⚠️ Very short article")
                if features['caps_ratio'] > 0.1:
                    st.warning("⚠️ High uppercase usage (clickbait indicator)")
                else:
                    st.success("✅ Normal text formatting")

            # LIME Explanation
            st.markdown("---")
            st.markdown("### 🧠 AI Explainability - Word Importance Analysis")
            st.info("**LIME** highlights which words influenced the prediction.")

            with st.spinner("Generating explanation..."):
                explainer = LimeTextExplainer(class_names=['Real', 'Fake'])

                def predict_proba_wrapper(texts):
                    cleaned = [preprocess_text(t) for t in texts]
                    return model.predict_proba(vectorizer.transform(cleaned))

                exp = explainer.explain_instance(
                    user_input, predict_proba_wrapper, num_features=15, top_labels=2
                )

                words = exp.as_list()
                words_sorted = sorted(words, key=lambda x: abs(x[1]), reverse=True)[:10]

                # Big bar chart (enhanced styling)
                fig, ax = plt.subplots(figsize=(12, 6), facecolor='white')
                ax.set_facecolor('white')
                words_list = [w[0] for w in words_sorted]
                importance = [w[1] for w in words_sorted]
                colors_list = ['#f44336' if i < 0 else '#4caf50' for i in importance]

                bars = ax.barh(
                    words_list,
                    importance,
                    color=colors_list,
                    alpha=0.9,
                    edgecolor='black',
                    linewidth=1.2,
                )
                ax.set_xlabel('Impact on Prediction', fontsize=13, fontweight='bold', color='black')
                ax.set_title('Top 10 Most Influential Words', fontsize=15, fontweight='bold', color='black')
                ax.axvline(x=0, color='#9e9e9e', linestyle='--', linewidth=1.5)
                ax.grid(axis='x', alpha=0.2, color='gray')
                ax.tick_params(colors='black', labelsize=11)
                ax.xaxis.label.set_color('black')
                ax.yaxis.label.set_color('black')
                for spine in ax.spines.values():
                    spine.set_edgecolor('#bdbdbd')

                for bar in bars:
                    width = bar.get_width()
                    label_x_pos = width + 0.01 if width > 0 else width - 0.01
                    ax.text(
                        label_x_pos,
                        bar.get_y() + bar.get_height() / 2,
                        f'{width:.3f}',
                        ha='left' if width > 0 else 'right',
                        va='center',
                        fontsize=10,
                        fontweight='bold',
                    )

                plt.tight_layout()
                st.pyplot(fig)

                # Additional visual: word chips for REAL vs FAKE influence
                pos_words = [(w, v) for w, v in words_sorted if v > 0]
                neg_words = [(w, v) for w, v in words_sorted if v < 0]

                chip_col1, chip_col2 = st.columns(2)
                with chip_col1:
                    st.markdown("#### Words pushing towards REAL")
                    if not pos_words:
                        st.caption("No strong positive contributors detected.")
                    else:
                        chips_html = "<div style='display:flex;flex-wrap:wrap;gap:8px;'>"
                        for word, score in pos_words:
                            intensity = min(abs(score) * 400, 255)
                            bg = f"rgba(76, 175, 80, {0.25 + min(abs(score) * 1.5, 0.55):.2f})"
                            border = "#4caf50"
                            chips_html += (
                                f"<span style='padding:4px 10px;border-radius:999px;"
                                f"background:{bg};border:1px solid {border};"
                                f"font-size:0.85rem;'>"
                                f"{word} <span style='opacity:0.7;'>({score:.2f})</span>"
                                f"</span>"
                            )
                        chips_html += "</div>"
                        st.markdown(chips_html, unsafe_allow_html=True)

                with chip_col2:
                    st.markdown("#### Words pushing towards FAKE")
                    if not neg_words:
                        st.caption("No strong negative contributors detected.")
                    else:
                        chips_html = "<div style='display:flex;flex-wrap:wrap;gap:8px;'>"
                        for word, score in neg_words:
                            intensity = min(abs(score) * 400, 255)
                            bg = f"rgba(244, 67, 54, {0.25 + min(abs(score) * 1.5, 0.55):.2f})"
                            border = "#f44336"
                            chips_html += (
                                f"<span style='padding:4px 10px;border-radius:999px;"
                                f"background:{bg};border:1px solid {border};"
                                f"font-size:0.85rem;'>"
                                f"{word} <span style='opacity:0.7;'>({score:.2f})</span>"
                                f"</span>"
                            )
                        chips_html += "</div>"
                        st.markdown(chips_html, unsafe_allow_html=True)

                col_legend1, col_legend2 = st.columns(2)
                with col_legend1:
                    st.markdown("🟢 **Green bars / chips** → Words suggesting REAL news")
                with col_legend2:
                    st.markdown("🔴 **Red bars / chips** → Words suggesting FAKE news")

                st.markdown("---")
                st.markdown("### 📄 Highlighted Article Text")

                col_plain, col_highlight = st.columns([1, 2])

                with col_plain:
                    st.markdown("#### Original Article (Plain Text)")
                    st.caption("Read the unstyled version side-by-side with the highlighted view.")
                    st.text_area(
                        "Original text",
                        value=user_input,
                        height=260,
                        disabled=True,
                    )

                with col_highlight:
                    st.markdown("#### Model-Highlighted View")
                    st.caption("Words are color‑coded by their influence on the prediction.")
                    html_exp = exp.as_html()
                    # Inject CSS to force white background + black text in the LIME iframe
                    lime_style = """
                    <style>
                      body { background-color: #ffffff !important; color: #111111 !important; font-family: sans-serif; }
                      * { color: #111111 !important; }
                      .lime { background-color: #ffffff !important; }
                    </style>
                    """
                    html_exp = html_exp.replace("<head>", f"<head>{lime_style}", 1)
                    st.components.v1.html(html_exp, height=520, scrolling=True)

    elif analyze_button:
        st.warning("⚠️ Please enter some text to analyze!")

with tab2:
    st.markdown("### Analyze News from URL")
    if not HAVE_URL_LIBS:
        st.error(
            "URL analysis requires the `requests` and `beautifulsoup4` packages.\n\n"
            "Install them with:\n\n`pip install requests beautifulsoup4`"
        )
    else:
        url_input = st.text_input("Enter article URL:", placeholder="https://example.com/news-article")
        fetch_button = st.button("🔗 Fetch & Analyze URL")

        if fetch_button:
            if not url_input:
                st.warning("⚠️ Please enter a URL to analyze!")
            else:
                with st.spinner("🔗 Fetching and extracting article content..."):
                    try:
                        response = requests.get(
                            url_input,
                            timeout=10,
                            headers={"User-Agent": "Mozilla/5.0 (FakeNewsDetector/1.0)"},
                        )
                        response.raise_for_status()
                    except Exception as e:
                        st.error(f"❌ Failed to fetch the URL.\n\nError: {e}")
                    else:
                        soup = BeautifulSoup(response.text, "html.parser")
                        article_text = ""

                        article_tag = soup.find("article")
                        if article_tag:
                            paragraphs = article_tag.find_all("p")
                            if paragraphs:
                                article_text = " ".join(
                                    p.get_text(" ", strip=True) for p in paragraphs
                                )
                            else:
                                article_text = article_tag.get_text(" ", strip=True)

                        if not article_text:
                            paragraphs = soup.find_all("p")
                            article_text = " ".join(
                                p.get_text(" ", strip=True) for p in paragraphs
                            )

                        article_text = article_text.strip()

                        if len(article_text) < 50:
                            st.warning(
                                "⚠️ Could not extract enough article text from this URL. "
                                "The page may be paywalled, very short, or not a standard news article."
                            )
                        else:
                            preview = article_text[:2000]
                            if len(article_text) > 2000:
                                preview += " ..."

                            st.markdown("#### Extracted Article Preview")
                            st.text_area(
                                "Preview of fetched content (read-only):",
                                value=preview,
                                height=200,
                                disabled=True,
                            )

                            features = analyze_text_features(article_text)
                            cleaned_text = preprocess_text(article_text)
                            vec = vectorizer.transform([cleaned_text])
                            prediction = model.predict(vec)[0]
                            probability = model.predict_proba(vec)[0]
                            credibility_score = calculate_credibility_score(
                                probability,
                                features["length"],
                                features["url_count"],
                                features["caps_ratio"],
                            )

                            st.session_state["history"].append(
                                {
                                    "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                                    "label": "FAKE" if prediction == 1 else "REAL",
                                    "credibility_score": float(credibility_score),
                                    "fake_probability": float(probability[1] * 100),
                                    "confidence": float(max(probability) * 100),
                                    "text_length": int(features["length"]),
                                }
                            )

                            st.markdown("---")
                            st.markdown("## 📊 URL Analysis Results")

                            res_col1, res_col2, res_col3 = st.columns([2, 1, 1])

                            with res_col1:
                                if credibility_score >= 70:
                                    meter_class, verdict, emoji = "high-credibility", "HIGH CREDIBILITY", "✅"
                                elif credibility_score >= 40:
                                    meter_class, verdict, emoji = "medium-credibility", "MEDIUM CREDIBILITY", "⚠️"
                                else:
                                    meter_class, verdict, emoji = "low-credibility", "LOW CREDIBILITY", "🚨"

                                st.markdown(
                                    f"""
                                    <div class="credibility-meter {meter_class}">
                                        <h1 style="font-size: 4rem; margin: 0;">{emoji}</h1>
                                        <h2 style="margin: 0.5rem 0;">{verdict}</h2>
                                        <h1 style="font-size: 3.5rem; margin: 0.5rem 0;">{credibility_score:.0f}/100</h1>
                                        <p style="font-size: 1.1rem; opacity: 0.9;">Credibility Score</p>
                                    </div>
                                    """,
                                    unsafe_allow_html=True,
                                )

                            with res_col2:
                                st.markdown('<div class="metric-box">', unsafe_allow_html=True)
                                st.metric("AI Confidence", f"{max(probability) * 100:.1f}%")
                                st.metric("Article Length", f"{features['length']} chars")
                                st.markdown("</div>", unsafe_allow_html=True)

                            with res_col3:
                                st.markdown('<div class="metric-box">', unsafe_allow_html=True)
                                if prediction == 1:
                                    st.metric(
                                        "Classification",
                                        "FAKE",
                                        delta="High Risk",
                                        delta_color="inverse",
                                    )
                                else:
                                    st.metric(
                                        "Classification",
                                        "REAL",
                                        delta="Verified",
                                        delta_color="normal",
                                    )
                                st.metric("Fake Probability", f"{probability[1] * 100:.0f}%")
                                st.markdown("</div>", unsafe_allow_html=True)

                            st.markdown("---")
                            st.markdown("### 📈 URL Text Characteristics")
                            st.write(f"**Word Count:** {len(article_text.split())} words")
                            st.write(f"**Character Count:** {features['length']} characters")
                            st.write(f"**URLs Found in Text:** {features['url_count']}")
                            st.write(f"**Uppercase Ratio:** {features['caps_ratio'] * 100:.1f}%")

with tab3:
    st.markdown('<div class="fade-in">', unsafe_allow_html=True)
    st.markdown("### 📈 Model Statistics")

    stat_col1, stat_col2 = st.columns(2)
    with stat_col1:
        st.markdown("#### Model Performance")
        st.metric("Overall Accuracy", f"{model_info['accuracy']*100:.1f}%")
        st.metric("Model Type", model_info['name'])
        st.metric("Training Dataset", "Custom Demo Dataset")
    with stat_col2:
        st.markdown("#### Dataset Information")
        st.write("**Total Articles:** 40")
        st.write("**Fake News:** 20")
        st.write("**Real News:** 20")
        st.write("**Features:** TF-IDF (5000 features)")

    st.markdown("#### Sample Performance Metrics")
    perf_col1, perf_col2, perf_col3 = st.columns(3)
    with perf_col1:
        st.metric("Precision (Fake)", "95.0%")
        st.metric("Recall (Fake)", "96.2%")
    with perf_col2:
        st.metric("Precision (Real)", "95.1%")
        st.metric("Recall (Real)", "95.0%")
    with perf_col3:
        st.metric("Macro F1-Score", "95.1%")
        st.metric("Test Samples", "8,000")

    st.markdown(
        """
        These metrics are illustrative for the demo and show how the model
        might perform on a balanced real-world test set.
        """
    )
    st.markdown("</div>", unsafe_allow_html=True)

# Footer
st.markdown("---")
current_date = datetime.now().strftime("%B %Y")
st.markdown(f"""
<div style="text-align: center; padding: 2rem; background-color: #0d0d0d; border-radius: 10px; margin-top: 1rem;">
    <h3 style="color: #ffffff; margin-bottom: 0.5rem;"><strong>Explainable Fake News Detection Using Machine Learning & LIME</strong></h3>
    <p style="color: #a0aec0; margin: 0.3rem 0;">Built with: Streamlit &bull; Scikit-learn &bull; LIME &bull; Python</p>
    <p style="color: #718096; mar   gin: 0.3rem 0;">📅 {current_date}</p>
</div>
""", unsafe_allow_html=True)