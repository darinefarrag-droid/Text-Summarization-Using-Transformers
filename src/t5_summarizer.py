from transformers import pipeline
import streamlit as st


@st.cache_resource
def load_model():
    print("Loading T5 model...")

    return pipeline(
        "summarization",
        model="t5-small",
        framework="pt"
    )


def generate_t5_summary(text):

    summarizer = load_model()

    text = "summarize: " + text

    summary = summarizer(
        text,
        max_length=100,
        min_length=30,
        do_sample=False,
        truncation=True
    )

    return summary[0]["summary_text"]