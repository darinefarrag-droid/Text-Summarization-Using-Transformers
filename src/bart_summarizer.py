from transformers import pipeline
import streamlit as st


@st.cache_resource
def load_model():
    print("Loading BART model...")

    return pipeline(
        "summarization",
        model="facebook/bart-large-cnn",
        framework="pt"
    )


def generate_summary(text):

    summarizer = load_model()

    summary = summarizer(
        text,
        max_length=100,
        min_length=30,
        do_sample=False,
        truncation=True
    )

    return summary[0]["summary_text"]