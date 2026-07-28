#  Text Summarization Using Transformers

##  Project Overview

This project focuses on **Automatic Text Summarization** using Natural Language Processing (NLP) and Transformer-based models. The system generates concise summaries from long news articles and compares the performance of different summarization approaches.

Three summarization techniques are implemented:

- **BART (Abstractive Summarization)**
- **T5 (Abstractive Summarization)**
- **TextRank (Extractive Summarization)**

The generated summaries are evaluated using **ROUGE metrics** and compared visually.

---

#  Features

- Automatic text summarization
- Compare multiple summarization models
- ROUGE evaluation
- Performance visualization
- Interactive Streamlit demo
- Export results to CSV

---

#  Project Structure

```
Text-Summarization-Using-Transformers/

│
├── src/
│   ├── bart_summarizer.py
│   ├── t5_summarizer.py
│   ├── textrank.py
│   └── evaluation.py
│
├── outputs/
│   ├── comparison_results.csv
│   ├── final_comparison.csv
│   └── model_comparison.png
│
├── app.py
├── main.py
├── visualization.py
├── requirements.txt
└── README.md
```

---

#  Dataset

Dataset:

**CNN / DailyMail**

The dataset contains news articles paired with human-written summaries and is widely used for text summarization research.

---

#  Models Used

## 1. BART

Facebook's BART model is a Transformer-based encoder-decoder architecture specifically designed for text generation tasks such as summarization.

---

## 2. T5

T5 (Text-To-Text Transfer Transformer) converts every NLP task into a text generation problem.

---

## 3. TextRank

TextRank is an extractive summarization algorithm based on graph ranking techniques.

---

#  Evaluation Metric

The generated summaries are evaluated using:

- ROUGE-1
- ROUGE-2
- ROUGE-L

---

#  Results

| Model | ROUGE-1 | ROUGE-2 | ROUGE-L |
|--------|---------|---------|---------|
| **BART** | **0.4467** | **0.2351** | **0.3540** |
| **T5** | 0.4045 | 0.1350 | 0.2694 |
| **TextRank** | 0.2923 | 0.0709 | 0.2117 |

### Best Performing Model

 **BART achieved the best performance across all ROUGE metrics.**

---

#  Visualization

The project generates a comparison chart between all models.

Example:

```
outputs/model_comparison.png
```

---

#  Streamlit Demo

Run the application:

```bash
streamlit run app.py
```

Enter any article, choose the summarization model, and generate a summary instantly.

---

#  Installation

Clone the repository

```bash
git clone https://github.com/your-username/Text-Summarization-Using-Transformers.git
```

Move into the project

```bash
cd Text-Summarization-Using-Transformers
```

Install dependencies

```bash
pip install -r requirements.txt
```

Run the main project

```bash
python main.py
```

Launch the demo

```bash
streamlit run app.py
```

---

#  Technologies Used

- Python
- Transformers (Hugging Face)
- BART
- T5
- TextRank
- Pandas
- Matplotlib
- Streamlit
- ROUGE
- NLTK

---

#  Future Improvements

- Support additional summarization models
- Fine-tune transformer models on custom datasets
- Deploy the application online
- Add multilingual summarization support

---