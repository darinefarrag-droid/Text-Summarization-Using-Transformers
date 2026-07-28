from datasets import load_dataset
from src.bart_summarizer import generate_summary
from src.textrank import generate_textrank_summary
from src.t5_summarizer import generate_t5_summary
from src.evaluation import calculate_rouge
import pandas as pd

print("Loading Dataset...")

dataset = load_dataset(
    "cnn_dailymail",
    "3.0.0",
    split="test",
    streaming=True
)

results = []

# Process first 5 articles
for i, sample in enumerate(dataset):

    if i == 5:
        break

    print(f"\nProcessing Article {i+1}...")

    article = sample["article"]
    human_summary = sample["highlights"]

    # Generate Summaries
    bart_summary = generate_summary(article)
    textrank_summary = generate_textrank_summary(article)
    t5_summary = generate_t5_summary(article)

    results.append({
        "article": article,
        "human_summary": human_summary,
        "bart_summary": bart_summary,
        "textrank_summary": textrank_summary,
        "t5_summary": t5_summary
    })

# Save Results
df = pd.DataFrame(results)

df.to_csv(
    "outputs/comparison_results.csv",
    index=False,
    encoding="utf-8"
)

print("\nResults saved successfully!")

# =========================
# BART Evaluation
# =========================

bart_scores = []

for item in results:

    score = calculate_rouge(
        item["human_summary"],
        item["bart_summary"]
    )

    bart_scores.append(score)

avg_bart_r1 = sum(x["rouge1"] for x in bart_scores) / len(bart_scores)
avg_bart_r2 = sum(x["rouge2"] for x in bart_scores) / len(bart_scores)
avg_bart_rl = sum(x["rougeL"] for x in bart_scores) / len(bart_scores)

# =========================
# TextRank Evaluation
# =========================

textrank_scores = []

for item in results:

    score = calculate_rouge(
        item["human_summary"],
        item["textrank_summary"]
    )

    textrank_scores.append(score)

avg_tr_r1 = sum(x["rouge1"] for x in textrank_scores) / len(textrank_scores)
avg_tr_r2 = sum(x["rouge2"] for x in textrank_scores) / len(textrank_scores)
avg_tr_rl = sum(x["rougeL"] for x in textrank_scores) / len(textrank_scores)

# =========================
# T5 Evaluation
# =========================

t5_scores = []

for item in results:

    score = calculate_rouge(
        item["human_summary"],
        item["t5_summary"]
    )

    t5_scores.append(score)

avg_t5_r1 = sum(x["rouge1"] for x in t5_scores) / len(t5_scores)
avg_t5_r2 = sum(x["rouge2"] for x in t5_scores) / len(t5_scores)
avg_t5_rl = sum(x["rougeL"] for x in t5_scores) / len(t5_scores)

# =========================
# Final Results
# =========================

print("\n========== FINAL COMPARISON ==========\n")

print("BART")
print(f"ROUGE-1: {avg_bart_r1:.4f}")
print(f"ROUGE-2: {avg_bart_r2:.4f}")
print(f"ROUGE-L: {avg_bart_rl:.4f}")

print("\nTextRank")
print(f"ROUGE-1: {avg_tr_r1:.4f}")
print(f"ROUGE-2: {avg_tr_r2:.4f}")
print(f"ROUGE-L: {avg_tr_rl:.4f}")

print("\nT5")
print(f"ROUGE-1: {avg_t5_r1:.4f}")
print(f"ROUGE-2: {avg_t5_r2:.4f}")
print(f"ROUGE-L: {avg_t5_rl:.4f}")

# Save Comparison Table

comparison_df = pd.DataFrame({
    "Model": ["BART", "TextRank", "T5"],
    "ROUGE-1": [avg_bart_r1, avg_tr_r1, avg_t5_r1],
    "ROUGE-2": [avg_bart_r2, avg_tr_r2, avg_t5_r2],
    "ROUGE-L": [avg_bart_rl, avg_tr_rl, avg_t5_rl]
})

comparison_df.to_csv(
    "outputs/final_comparison.csv",
    index=False
)

print("\nFinal comparison saved successfully!")