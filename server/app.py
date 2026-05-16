import streamlit as st
import tensorflow as tf
import spacy
import numpy as np
st.title("✅ Streamlit App Loaded")
st.write("If you see this, Streamlit UI is working.")
st.set_page_config(
    page_title="Sentiment Analyser",
    page_icon="📊",
    layout="centered"
)

# -------------------------------------------------
# Load Model (CACHED)
# -------------------------------------------------
@st.cache_resource
def load_model():
    return tf.keras.models.load_model("modelv0.0.h5")

model = load_model()

# -------------------------------------------------
# Load spaCy Model (CACHED)
# -------------------------------------------------
@st.cache_resource
def load_spacy():
    return spacy.load("en_core_web_lg", disable=["parser", "ner"])

nlp = load_spacy()

# -------------------------------------------------
# Vectorization Function
# -------------------------------------------------
def get_review_vector(review: str):
    doc = nlp(review)
    vec = doc.vector

    if vec is None or vec.shape[0] == 0:
        raise ValueError("Could not generate vector for input text.")

    return vec.reshape(1, -1)  # (1, embedding_dim)

# -------------------------------------------------
# Prediction Function
# -------------------------------------------------
def get_sentiment(review: str):
    vec = get_review_vector(review)
    preds = model.predict(vec, verbose=0)
    return int(np.argmax(preds, axis=1)[0])

# -------------------------------------------------
# Custom CSS
# -------------------------------------------------
st.markdown("""
<style>
.stApp {
    background-color: #0a1128;
    color: #e6f1ff;
}
.title-container {
    display: flex;
    justify-content: center;
    margin-bottom: 20px;
}
.title-logo {
    font-size: 3em;
    font-weight: bold;
    color: #4da6ff;
}
.subtitle {
    text-align: center;
    color: #6495ed;
    font-style: italic;
    margin-bottom: 10px;
}
.score-container {
    display: flex;
    justify-content: center;
    align-items: center;
    width: 600px;
    height: 180px;
    margin: 20px auto;
    font-size: 2em;
    font-weight: bold;
    border-radius: 10px;
}
.score-low {
    background-color: rgba(139, 0, 0, 0.25);
    color: #ff6b6b;
    border: 2px solid #8b0000;
}
.score-medium {
    background-color: rgba(30, 144, 255, 0.25);
    color: #4da6ff;
    border: 2px solid #1e90ff;
}
.score-high {
    background-color: rgba(0, 128, 0, 0.25);
    color: #4caf50;
    border: 2px solid #006400;
}
.word-count {
    text-align: right;
    color: #a3a9f1;
    opacity: 0.7;
    margin-top: 5px;
}
</style>
""", unsafe_allow_html=True)

# -------------------------------------------------
# Streamlit UI
# -------------------------------------------------
def main():
    st.markdown("""
    <div class="title-container">
        <div class="title-logo">📊 Sentiment Analyser</div>
    </div>
    <div class="subtitle">Predict Your Sentiment</div>
    """, unsafe_allow_html=True)

    col1, col2, col3 = st.columns([1, 6, 1])

    with col2:
        review = st.text_area(
            "Write your review here:",
            height=200,
            placeholder="Enter your detailed review here..."
        )

        if review:
            st.markdown(
                f"<div class='word-count'>Words: {len(review.split())}</div>",
                unsafe_allow_html=True
            )

        if st.button("Predict Score"):
            if review.strip():
                try:
                    score = get_sentiment(review)

                    if score == 0:
                        score_class = "score-low"
                        label = "Negative 😞"
                        feedback = "This review expresses a negative sentiment."
                    elif score == 1:
                        score_class = "score-medium"
                        label = "Neutral 😐"
                        feedback = "This review is neutral or mixed."
                    else:
                        score_class = "score-high"
                        label = "Positive 😄"
                        feedback = "This review expresses a positive sentiment."

                    st.markdown(f"""
                    <div class="score-container {score_class}">
                        {label}
                    </div>
                    """, unsafe_allow_html=True)

                    st.info(feedback)

                except Exception as e:
                    st.error(f"Error: {e}")
            else:
                st.warning("Please enter a review before predicting.")

# -------------------------------------------------
# Run App
# -------------------------------------------------
if __name__ == "__main__":
    main()
