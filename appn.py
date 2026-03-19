import os
import pickle
import streamlit as st
from train import clean_text, predict_comment, MODEL_PATH, VECTORIZER_PATH

st.set_page_config(
    page_title="ToxiGuard — Comment Analyser",
    layout="centered",
)

st.markdown(
    """
    <style>
    /* ── Fonts ─────────────────────────────────────── */
    @import url('https://fonts.googleapis.com/css2?family=Syne:wght@400;600;700;800&family=JetBrains+Mono:wght@300;400;500&family=Manrope:wght@300;400;500;600&display=swap');

    /* ── Variables ──────────────────────────────────── */
    :root {
        --bg          : #060810;
        --surface     : #0c0f1a;
        --card        : #101422;
        --border      : #1c2035;
        --border-glow : #2a3560;
        --accent      : #4f7fff;
        --accent2     : #a78bfa;
        --toxic       : #ff4d6d;
        --toxic-glow  : rgba(255,77,109,0.25);
        --safe        : #22d3a0;
        --safe-glow   : rgba(34,211,160,0.25);
        --muted       : #4a5168;
        --muted2      : #6b7694;
        --text        : #dde3f5;
        --text-dim    : #8892a8;
        --radius      : 16px;
        --radius-sm   : 10px;
    }

    /* ── Reset & globals ────────────────────────────── */
    html, body, [class*="css"] {
        background-color : var(--bg) !important;
        color            : var(--text) !important;
        font-family      : 'Manrope', sans-serif !important;
    }
    #MainMenu, footer, header { visibility: hidden; }
    .block-container {
        padding-top  : 0 !important;
        padding-bottom: 4rem !important;
        max-width    : 780px;
    }

    /* ── Animated starfield background ─────────────── */
    .bg-canvas {
        position : fixed;
        inset    : 0;
        z-index  : -1;
        overflow : hidden;
        pointer-events: none;
    }
    /* Gradient mesh blobs */
    .blob {
        position      : absolute;
        border-radius : 50%;
        filter        : blur(90px);
        opacity       : 0.18;
        animation     : drift 18s ease-in-out infinite alternate;
    }
    .blob-1 { width:520px; height:520px; background:#4f7fff; top:-120px; left:-140px; animation-duration:20s; }
    .blob-2 { width:440px; height:440px; background:#a78bfa; top:20%;  right:-160px; animation-duration:25s; animation-delay:-8s; }
    .blob-3 { width:380px; height:380px; background:#ff4d6d; bottom:5%; left:10%;  animation-duration:22s; animation-delay:-4s; }
    .blob-4 { width:300px; height:300px; background:#22d3a0; bottom:20%; right:5%; animation-duration:28s; animation-delay:-12s; }

    @keyframes drift {
        0%   { transform: translate(0,0) scale(1); }
        50%  { transform: translate(30px,40px) scale(1.06); }
        100% { transform: translate(-20px,20px) scale(0.96); }
    }

    /* Fine grid overlay */
    .grid-overlay {
        position         : absolute;
        inset            : 0;
        background-image : linear-gradient(rgba(255,255,255,0.028) 1px, transparent 1px),
                           linear-gradient(90deg, rgba(255,255,255,0.028) 1px, transparent 1px);
        background-size  : 48px 48px;
    }
    /* Noise grain */
    .noise-overlay {
        position  : absolute;
        inset     : 0;
        opacity   : 0.04;
        background-image: url("data:image/svg+xml,%3Csvg viewBox='0 0 256 256' xmlns='http://www.w3.org/2000/svg'%3E%3Cfilter id='n'%3E%3CfeTurbulence type='fractalNoise' baseFrequency='0.9' numOctaves='4' stitchTiles='stitch'/%3E%3C/filter%3E%3Crect width='100%25' height='100%25' filter='url(%23n)'/%3E%3C/svg%3E");
        background-size : 200px 200px;
    }

    /* ── Top glow line ──────────────────────────────── */
    .top-glow {
        width      : 100%;
        height     : 1px;
        background : linear-gradient(90deg, transparent 0%, var(--accent) 40%, var(--accent2) 60%, transparent 100%);
        margin-bottom: 0;
        opacity    : 0.6;
    }

    /* ── Hero section ───────────────────────────────── */
    .hero-wrap {
        padding      : 3.5rem 0 2rem;
        text-align   : center;
        position     : relative;
    }
    .hero-badge {
        display      : inline-flex;
        align-items  : center;
        gap          : 0.4rem;
        background   : rgba(79,127,255,0.10);
        border       : 1px solid rgba(79,127,255,0.25);
        border-radius: 999px;
        padding      : 0.3rem 0.9rem;
        font-family  : 'JetBrains Mono', monospace;
        font-size    : 0.72rem;
        color        : var(--accent);
        letter-spacing: 0.12em;
        text-transform: uppercase;
        margin-bottom: 1.4rem;
        animation    : fadeDown 0.5s ease both;
    }
    .badge-dot {
        width       : 6px;
        height      : 6px;
        border-radius: 50%;
        background  : var(--accent);
        animation   : pulse 1.8s ease-in-out infinite;
    }
    @keyframes pulse {
        0%,100% { opacity:1; transform:scale(1); }
        50%     { opacity:0.4; transform:scale(0.7); }
    }
    .hero-title {
        font-family  : 'Syne', sans-serif;
        font-weight  : 800;
        font-size    : clamp(2.4rem, 6vw, 3.6rem);
        line-height  : 1.05;
        letter-spacing: -0.03em;
        margin-bottom: 0.8rem;
        animation    : fadeDown 0.55s 0.1s ease both;
        background   : linear-gradient(135deg, #dde3f5 0%, #a0aec0 60%, #7a8db8 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
    }
    .hero-title .accent-word {
        background   : linear-gradient(135deg, #4f7fff, #a78bfa);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
    }
    .hero-sub {
        font-size    : 0.92rem;
        color        : var(--muted2);
        font-weight  : 400;
        line-height  : 1.6;
        max-width    : 480px;
        margin       : 0 auto 0;
        animation    : fadeDown 0.6s 0.2s ease both;
    }
    .hero-tags {
        display      : flex;
        gap          : 0.5rem;
        justify-content: center;
        flex-wrap    : wrap;
        margin-top   : 1.2rem;
        animation    : fadeDown 0.65s 0.28s ease both;
    }
    .tech-tag {
        font-family  : 'JetBrains Mono', monospace;
        font-size    : 0.7rem;
        color        : var(--muted2);
        background   : var(--card);
        border       : 1px solid var(--border);
        border-radius: var(--radius-sm);
        padding      : 0.2rem 0.6rem;
        letter-spacing: 0.05em;
    }

    @keyframes fadeDown {
        from { opacity: 0; transform: translateY(-12px); }
        to   { opacity: 1; transform: translateY(0); }
    }

    /* ── Main analysis card ─────────────────────────── */
    .main-card {
        background   : var(--card);
        border       : 1px solid var(--border);
        border-radius: 20px;
        padding      : 2rem 2rem 1.8rem;
        margin-top   : 2rem;
        position     : relative;
        overflow     : hidden;
        animation    : fadeUp 0.5s 0.35s ease both;
        box-shadow   : 0 2px 40px rgba(0,0,0,0.5),
                       inset 0 1px 0 rgba(255,255,255,0.04);
    }
    .main-card::before {
        content  : '';
        position : absolute;
        inset    : 0;
        border-radius: 20px;
        background: linear-gradient(135deg, rgba(79,127,255,0.04) 0%, transparent 60%);
        pointer-events: none;
    }
    .card-label {
        font-family  : 'JetBrains Mono', monospace;
        font-size    : 0.72rem;
        letter-spacing: 0.12em;
        text-transform: uppercase;
        color        : var(--muted);
        margin-bottom: 0.85rem;
    }

    /* Override streamlit textarea */
    textarea {
        background   : #080b14 !important;
        border       : 1.5px solid var(--border) !important;
        border-radius: var(--radius) !important;
        color        : var(--text) !important;
        font-family  : 'JetBrains Mono', monospace !important;
        font-size    : 0.875rem !important;
        line-height  : 1.7 !important;
        resize       : vertical !important;
        transition   : border-color 0.25s, box-shadow 0.25s !important;
        caret-color  : var(--accent) !important;
    }
    textarea:focus {
        border-color : var(--accent) !important;
        box-shadow   : 0 0 0 3px rgba(79,127,255,0.12),
                       0 0 0 1px var(--accent) !important;
        outline      : none !important;
    }
    textarea::placeholder { color: var(--muted) !important; }

    /* ── Analyse button ──────────────────────────────── */
    .stButton > button {
        width           : 100% !important;
        background      : linear-gradient(135deg, #4f7fff 0%, #6d5bf7 100%) !important;
        color           : #fff !important;
        border          : none !important;
        border-radius   : var(--radius) !important;
        font-family     : 'Syne', sans-serif !important;
        font-weight     : 700 !important;
        font-size       : 1rem !important;
        letter-spacing  : 0.02em !important;
        padding         : 0.82rem 1.5rem !important;
        cursor          : pointer !important;
        transition      : all 0.2s !important;
        box-shadow      : 0 4px 24px rgba(79,127,255,0.35) !important;
        margin-top      : 0.5rem !important;
    }
    .stButton > button:hover {
        transform  : translateY(-2px) !important;
        box-shadow : 0 8px 32px rgba(79,127,255,0.5) !important;
    }
    .stButton > button:active {
        transform  : translateY(0) !important;
        box-shadow : 0 2px 10px rgba(79,127,255,0.3) !important;
    }

    /* ── Example pills row ───────────────────────────── */
    .examples-header {
        display         : flex;
        align-items     : center;
        gap             : 0.6rem;
        margin-bottom   : 0.7rem;
        margin-top      : 2.2rem;
    }
    .examples-header-line {
        flex     : 1;
        height   : 1px;
        background: var(--border);
    }
    .examples-label {
        font-family  : 'JetBrains Mono', monospace;
        font-size    : 0.7rem;
        color        : var(--muted);
        letter-spacing: 0.1em;
        text-transform: uppercase;
        white-space  : nowrap;
    }
    /* Make example buttons look like pills */
    div[data-testid="column"] .stButton > button {
        background   : var(--card) !important;
        color        : var(--muted2) !important;
        border       : 1px solid var(--border) !important;
        border-radius: 999px !important;
        font-family  : 'Manrope', sans-serif !important;
        font-weight  : 500 !important;
        font-size    : 0.78rem !important;
        padding      : 0.3rem 0.5rem !important;
        box-shadow   : none !important;
        letter-spacing: 0.02em !important;
        transition   : all 0.2s !important;
    }
    div[data-testid="column"] .stButton > button:hover {
        background   : rgba(79,127,255,0.10) !important;
        border-color : var(--accent) !important;
        color        : var(--text) !important;
        transform    : translateY(-1px) !important;
        box-shadow   : none !important;
    }

    /* ── Result card ─────────────────────────────────── */
    .result-card {
        border-radius : 18px;
        padding       : 2rem 2rem 1.8rem;
        margin-top    : 1.8rem;
        border        : 1.5px solid var(--border);
        position      : relative;
        overflow      : hidden;
        animation     : fadeUp 0.4s ease both;
        box-shadow    : 0 2px 40px rgba(0,0,0,0.5);
    }
    @keyframes fadeUp {
        from { opacity: 0; transform: translateY(18px); }
        to   { opacity: 1; transform: translateY(0); }
    }
    .card-toxic {
        background   : linear-gradient(135deg, rgba(255,77,109,0.06) 0%, rgba(12,10,22,0) 100%);
        border-color : rgba(255,77,109,0.35) !important;
        box-shadow   : 0 0 60px -10px var(--toxic-glow), 0 2px 40px rgba(0,0,0,0.5) !important;
    }
    .card-safe {
        background   : linear-gradient(135deg, rgba(34,211,160,0.06) 0%, rgba(12,10,22,0) 100%);
        border-color : rgba(34,211,160,0.35) !important;
        box-shadow   : 0 0 60px -10px var(--safe-glow), 0 2px 40px rgba(0,0,0,0.5) !important;
    }
    /* Glowing icon blob */
    .result-glow-blob {
        position     : absolute;
        top          : -60px;
        right        : -60px;
        width        : 200px;
        height       : 200px;
        border-radius: 50%;
        filter       : blur(60px);
        opacity      : 0.22;
        pointer-events: none;
    }
    .blob-toxic { background: var(--toxic); }
    .blob-safe  { background: var(--safe); }

    .verdict-row {
        display      : flex;
        align-items  : flex-start;
        gap          : 1rem;
        margin-bottom: 1.4rem;
    }
    .verdict-icon {
        font-size    : 2.4rem;
        line-height  : 1;
        flex-shrink  : 0;
        filter       : drop-shadow(0 0 12px currentColor);
    }
    .verdict-text .verdict {
        font-family  : 'Syne', sans-serif;
        font-weight  : 800;
        font-size    : 1.8rem;
        letter-spacing: -0.02em;
        line-height  : 1.1;
        margin-bottom: 0.2rem;
    }
    .verdict-toxic { color: var(--toxic); }
    .verdict-safe  { color: var(--safe); }
    .verdict-sub {
        font-size    : 0.85rem;
        color        : var(--muted2);
        line-height  : 1.5;
    }

    /* Confidence meter */
    .conf-section {
        background   : rgba(255,255,255,0.03);
        border       : 1px solid var(--border);
        border-radius: var(--radius-sm);
        padding      : 1rem 1.2rem;
    }
    .conf-top {
        display      : flex;
        justify-content: space-between;
        align-items  : center;
        margin-bottom: 0.6rem;
    }
    .conf-label {
        font-family  : 'JetBrains Mono', monospace;
        font-size    : 0.68rem;
        letter-spacing: 0.12em;
        text-transform: uppercase;
        color        : var(--muted);
    }
    .conf-pct {
        font-family  : 'JetBrains Mono', monospace;
        font-size    : 1rem;
        font-weight  : 500;
        color        : var(--text);
    }
    .conf-track {
        background   : var(--border);
        border-radius: 999px;
        height       : 6px;
        overflow     : hidden;
    }
    .conf-fill {
        height       : 100%;
        border-radius: 999px;
        transition   : width 0.8s cubic-bezier(.4,0,.2,1);
        position     : relative;
        overflow     : hidden;
    }
    .conf-fill::after {
        content  : '';
        position : absolute;
        top      : 0; left:-100%; right:0; bottom:0;
        background: linear-gradient(90deg, transparent, rgba(255,255,255,0.3), transparent);
        animation: shimmer 2s infinite;
    }
    @keyframes shimmer {
        0%   { left:-100%; }
        100% { left:200%; }
    }
    .conf-fill-toxic { background: linear-gradient(90deg, #ff4d6d, #ff8fa0); }
    .conf-fill-safe  { background: linear-gradient(90deg, #22d3a0, #6ee7b7); }

    /* ── Expander tweak ──────────────────────────────── */
    .streamlit-expanderHeader {
        background   : var(--card) !important;
        border       : 1px solid var(--border) !important;
        border-radius: var(--radius-sm) !important;
        font-family  : 'Manrope', sans-serif !important;
        font-size    : 0.85rem !important;
        color        : var(--muted2) !important;
        margin-top   : 1rem !important;
    }
    .streamlit-expanderContent {
        background   : #080b14 !important;
        border       : 1px solid var(--border) !important;
        border-top   : none !important;
        border-radius: 0 0 var(--radius-sm) var(--radius-sm) !important;
    }

    /* ── Divider ──────────────────────────────────────── */
    hr {
        border      : none !important;
        border-top  : 1px solid var(--border) !important;
        margin      : 2.5rem 0 !important;
    }

    /* ── Footer ──────────────────────────────────────── */
    .footer {
        text-align   : center;
        font-size    : 0.76rem;
        color        : var(--muted);
        font-family  : 'JetBrains Mono', monospace;
        padding-top  : 2rem;
        border-top   : 1px solid var(--border);
        margin-top   : 3rem;
        letter-spacing: 0.02em;
    }
    .footer .ft-accent { color: var(--accent); }
    .footer .ft-sep    { color: var(--border); margin: 0 0.4rem; }

    /* ── Warning / error ─────────────────────────────── */
    .stWarning, .stError {
        border-radius: var(--radius-sm) !important;
        background   : rgba(255,77,109,0.06) !important;
        border-color : rgba(255,77,109,0.3) !important;
    }
    </style>

    <!-- Background canvas -->
    <div class="bg-canvas">
        <div class="blob blob-1"></div>
        <div class="blob blob-2"></div>
        <div class="blob blob-3"></div>
        <div class="blob blob-4"></div>
        <div class="grid-overlay"></div>
        <div class="noise-overlay"></div>
    </div>
    <!-- Top glow line -->
    <div class="top-glow"></div>
    """,
    unsafe_allow_html=True,
)


# ─────────────────────────────────────────────────────────────────────────────
# Load model
# ─────────────────────────────────────────────────────────────────────────────
@st.cache_resource(show_spinner=False)
def load_model():
    if not os.path.exists(MODEL_PATH) or not os.path.exists(VECTORIZER_PATH):
        return None, None
    with open(MODEL_PATH, "rb") as f:
        model = pickle.load(f)
    with open(VECTORIZER_PATH, "rb") as f:
        vectorizer = pickle.load(f)
    return model, vectorizer


model, vectorizer = load_model()


# ─────────────────────────────────────────────────────────────────────────────
# Hero
# ─────────────────────────────────────────────────────────────────────────────
st.markdown(
    """
    <div class="hero-wrap">
        <div class="hero-badge">
            <span class="badge-dot"></span>
            AI-Powered Safety Analysis
        </div>
        <div class="hero-title">
            Detect <span class="accent-word">Toxic</span><br>Comments Instantly
        </div>
        <div class="hero-sub">
            Powered by Multinomial Naive Bayes and TF-IDF features trained on the Jigsaw dataset.
            Analyse any comment for harmful or abusive content in real-time.
        </div>
        <div class="hero-tags">
            <span class="tech-tag">scikit-learn</span>
            <span class="tech-tag">NLTK</span>
            <span class="tech-tag">TF-IDF</span>
            <span class="tech-tag">Naive Bayes</span>
            <span class="tech-tag">Streamlit</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)


# ─────────────────────────────────────────────────────────────────────────────
# Model guard
# ─────────────────────────────────────────────────────────────────────────────
if model is None:
    st.error(
        "⚠️  Model files not found. "
        "Please run `python train.py --data <path/to/train.csv>` first.",
        icon="🚫",
    )
    st.stop()


# ─────────────────────────────────────────────────────────────────────────────
# Session state
# ─────────────────────────────────────────────────────────────────────────────
if "selected_example" not in st.session_state:
    st.session_state.selected_example = ""


# ─────────────────────────────────────────────────────────────────────────────
# Example prompts
# ─────────────────────────────────────────────────────────────────────────────
EXAMPLES = [
    "You are absolutely terrible at this!",
    "Great post, really enjoyed reading this.",
    "I will find you and make you regret this.",
    "Thanks for sharing — very informative article.",
    "What an idiotic and stupid opinion.",
]

st.markdown(
    """
    <div class="examples-header">
        <div class="examples-header-line"></div>
        <div class="examples-label">✦ Try an example</div>
        <div class="examples-header-line"></div>
    </div>
    """,
    unsafe_allow_html=True,
)

cols = st.columns(len(EXAMPLES))
for i, (col, ex) in enumerate(zip(cols, EXAMPLES)):
    with col:
        if st.button(f"#{i+1}", key=f"ex_{i}", help=ex):
            st.session_state.selected_example = ex


# ─────────────────────────────────────────────────────────────────────────────
# Input card + textarea
# ─────────────────────────────────────────────────────────────────────────────
# st.markdown('<div class="main-card"><div class="card-label">// Comment Input</div>', unsafe_allow_html=True)

default_text = st.session_state.selected_example

user_input = st.text_area(
    label            = "Enter comment",
    value            = default_text,
    height           = 145,
    placeholder      = "Paste or type a comment to analyse for toxicity…",
    label_visibility = "collapsed",
)

analyse_clicked = st.button(" Run Safety Analysis", type="primary")

st.markdown("</div>", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# Prediction
# ─────────────────────────────────────────────────────────────────────────────
if analyse_clicked:
    text = user_input.strip()
    if not text:
        st.warning("Please enter some text before analysing.", icon="✏️")
    else:
        with st.spinner("Analysing comment…"):
            result = predict_comment(text, model, vectorizer)

        is_toxic   = result["toxic"]
        label      = result["label"]
        confidence = result["confidence"]

        card_cls    = "card-toxic"      if is_toxic else "card-safe"
        blob_cls    = "blob-toxic"      if is_toxic else "blob-safe"
        verdict_cls = "verdict-toxic"   if is_toxic else "verdict-safe"
        fill_cls    = "conf-fill-toxic" if is_toxic else "conf-fill-safe"
        icon        = "☠️"              if is_toxic else "✅"
        sub_text    = (
            "This comment contains harmful, abusive, or threatening language and may violate community guidelines."
            if is_toxic
            else "No harmful language detected. This comment appears safe and respectful."
        )

        st.markdown(
            f"""
            <div class="result-card {card_cls}">
                <div class="result-glow-blob {blob_cls}"></div>
                <div class="verdict-row">
                    <div class="verdict-icon">{icon}</div>
                    <div class="verdict-text">
                        <div class="verdict {verdict_cls}">{label}</div>
                        <div class="verdict-sub">{sub_text}</div>
                    </div>
                </div>
                <div class="conf-section">
                    <div class="conf-top">
                        <span class="conf-label">Model Confidence</span>
                        <span class="conf-pct">{confidence}%</span>
                    </div>
                    <div class="conf-track">
                        <div class="{fill_cls} conf-fill" style="width:{confidence}%;"></div>
                    </div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        with st.expander("🔬  Inspect preprocessed tokens"):
            st.code(clean_text(text), language=None)


# ─────────────────────────────────────────────────────────────────────────────
# Footer
# ─────────────────────────────────────────────────────────────────────────────
st.markdown(
    """
    <div class="footer">
        <span class="ft-accent">ToxiGuard</span>
        <span class="ft-sep">·</span>
        Streamlit
        <span class="ft-sep">·</span>
        scikit-learn
        <span class="ft-sep">·</span>
        NLTK
        <span class="ft-sep">·</span>
        Jigsaw Toxic Comment Dataset
    </div>
    """,
    unsafe_allow_html=True,
)