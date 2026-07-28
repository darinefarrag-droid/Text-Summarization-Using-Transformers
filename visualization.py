import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("outputs/final_comparison.csv")

plt.figure(figsize=(8, 5))

x = range(len(df))

plt.bar(
    [i - 0.25 for i in x],
    df["ROUGE-1"],
    width=0.25,
    label="ROUGE-1"
)

plt.bar(
    x,
    df["ROUGE-2"],
    width=0.25,
    label="ROUGE-2"
)

plt.bar(
    [i + 0.25 for i in x],
    df["ROUGE-L"],
    width=0.25,
    label="ROUGE-L"
)

plt.xticks(x, df["Model"])

plt.title("Summarization Models Comparison")
plt.ylabel("Score")
plt.legend()

plt.tight_layout()

plt.savefig("outputs/model_comparison.png")

plt.show()