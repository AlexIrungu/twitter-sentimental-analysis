import streamlit as st
import torch
import numpy as np
from transformers import DistilBertTokenizerFast, DistilBertForSequenceClassification

# ── Config ──────────────────────────────────────────────────────────────────
MODEL_PATH  = "alexirungu/sentimentflow-distilbert"  # hosted on HuggingFace Hub
LABELS      = {0: "Negative", 1: "Neutral", 2: "Positive"}
EMOJIS      = {0: "😠", 1: "😐", 2: "😊"}
COLORS      = {0: "#e74c3c", 1: "#95a5a6", 2: "#2ecc71"}
LABEL_HINTS = {
    0: "This tweet expresses dissatisfaction or criticism toward a brand/product.",
    1: "This tweet shows no strong emotion toward a brand/product.",
    2: "This tweet expresses enthusiasm or satisfaction toward a brand/product.",
}

# ── Load model (cached so it only loads once) ────────────────────────────────
@st.cache_resource
def load_model():
    tokenizer = DistilBertTokenizerFast.from_pretrained("distilbert-base-uncased")
    model = DistilBertForSequenceClassification.from_pretrained(MODEL_PATH)
    model.eval()
    return tokenizer, model

def predict(text, tokenizer, model):
    inputs = tokenizer(
        text, return_tensors="pt", truncation=True,
        padding=True, max_length=128
    )
    with torch.no_grad():
        outputs = model(**inputs)
    probs = torch.softmax(outputs.logits, dim=1).numpy()[0]
    pred_label = int(np.argmax(probs))
    return pred_label, probs

# ── Page setup ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="SentimentFlow",
    page_icon="🐦",
    layout="centered"
)

# Header
st.title("🐦 SentimentFlow")
st.markdown("**Twitter Sentiment Analysis · Apple & Google Products**")
st.markdown("Powered by a fine-tuned `distilbert-base-uncased` model")
st.divider()

# Load model
with st.spinner("Loading model..."):
    tokenizer, model = load_model()

# ── Input ────────────────────────────────────────────────────────────────────
st.subheader("Analyze a Tweet")
tweet = st.text_area(
    label="Enter a tweet about Apple or Google products:",
    placeholder="e.g. The new iPhone camera is absolutely incredible! Best upgrade I've made.",
    height=100,
    label_visibility="visible"
)

col1, col2 = st.columns([1, 4])
with col1:
    analyze = st.button("Analyze", type="primary", use_container_width=True)
with col2:
    clear = st.button("Clear", use_container_width=True)

if clear:
    st.rerun()

# ── Prediction ───────────────────────────────────────────────────────────────
if analyze:
    if not tweet.strip():
        st.warning("Please enter a tweet before clicking Analyze.")
    else:
        with st.spinner("Analyzing..."):
            label, probs = predict(tweet, tokenizer, model)

        sentiment = LABELS[label]
        emoji     = EMOJIS[label]
        color     = COLORS[label]

        st.divider()

        # Result badge
        st.markdown(
            f"""
            <div style="
                background-color: {color}22;
                border-left: 6px solid {color};
                border-radius: 6px;
                padding: 16px 20px;
                margin-bottom: 16px;
            ">
                <h2 style="margin:0; color:{color};">{emoji} {sentiment}</h2>
                <p style="margin:6px 0 0 0; color:#555;">{LABEL_HINTS[label]}</p>
            </div>
            """,
            unsafe_allow_html=True
        )

        # Confidence scores
        st.subheader("Confidence Scores")
        for i in range(3):
            name  = LABELS[i]
            prob  = float(probs[i])
            bar_color = COLORS[i]
            is_pred = (i == label)
            weight = "**" if is_pred else ""
            st.markdown(
                f"{EMOJIS[i]} {weight}{name}{weight}",
            )
            st.progress(prob, text=f"{prob:.1%}")

        st.divider()

        # Try more examples
        st.subheader("Try these examples")
        examples = [
            "My iPad keeps crashing every time I open an app. Apple needs to fix this ASAP.",
            "Just upgraded to the latest Android — buttery smooth, loving it!",
            "Apple announced their quarterly results today.",
            "Google Maps saved me again on my road trip — couldn't live without it!",
            "The new MacBook Pro is way overpriced for what you get.",
        ]
        for ex in examples:
            if st.button(ex, key=ex):
                st.session_state["example"] = ex
                st.rerun()

# Handle example button clicks
if "example" in st.session_state:
    ex = st.session_state.pop("example")
    label, probs = predict(ex, tokenizer, model)
    sentiment = LABELS[label]
    emoji     = EMOJIS[label]
    color     = COLORS[label]

    st.divider()
    st.markdown(f"**Tweet:** _{ex}_")
    st.markdown(
        f"""
        <div style="
            background-color: {color}22;
            border-left: 6px solid {color};
            border-radius: 6px;
            padding: 12px 16px;
        ">
            <h3 style="margin:0; color:{color};">{emoji} {sentiment} — {float(probs[label]):.1%} confidence</h3>
        </div>
        """,
        unsafe_allow_html=True
    )

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.header("About")
    st.markdown("""
    **SentimentFlow** classifies tweets about Apple and Google products into:
    - 😠 **Negative** — criticism or dissatisfaction
    - 😐 **Neutral** — no clear emotion
    - 😊 **Positive** — enthusiasm or satisfaction

    ---
    **Model:** DistilBERT (`distilbert-base-uncased`)
    fine-tuned on 7,127 tweets from the
    [CrowdFlower dataset](https://data.world/).

    **Training:** 3 epochs · CPU · class-weighted loss

    | Metric | Score |
    |---|---|
    | Accuracy | 67.9% |
    | Negative recall | 69% |
    | Positive recall | 64% |

    ---
    **Dataset covers:**
    iPad · iPhone · Apple · Google · Android · and more
    """)
