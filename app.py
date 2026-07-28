import streamlit as st

st.title("Text Summarization System")

text = st.text_area(
    "Enter your article",
    height=250
)

model = st.selectbox(
    "Choose Model",
    ["BART", "T5", "TextRank"]
)

if st.button("Generate Summary"):

    if text.strip() == "":
        st.warning("Please enter text.")

    else:

        with st.spinner("Generating summary..."):

            if model == "BART":

                from src.bart_summarizer import generate_summary

                summary = generate_summary(text)

            elif model == "T5":

                from src.t5_summarizer import generate_t5_summary

                summary = generate_t5_summary(text)

            else:

                from src.textrank import generate_textrank_summary

                summary = generate_textrank_summary(text)

        st.subheader("Summary")

        st.write(summary)