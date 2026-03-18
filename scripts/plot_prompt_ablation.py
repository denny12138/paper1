from pathlib import Path
import json
import matplotlib.pyplot as plt


def main():
    project_root = Path(__file__).resolve().parent.parent
    input_path = project_root / "results" / "ablation" / "prompt_ablation_eval200.json"
    output_path = project_root / "figures" / "prompt_ablation_eval200.png"

    rows = json.load(open(input_path, "r", encoding="utf-8"))

    # 固定顺序
    order = ["baseline", "permissive", "evidence"]
    row_map = {r["prompt_mode"]: r for r in rows}
    rows = [row_map[x] for x in order if x in row_map]

    labels = [r["prompt_mode"] for r in rows]
    acc = [r["accuracy"] for r in rows]
    recall = [r["recall_yes"] for r in rows]
    f1 = [r["f1_yes"] for r in rows]

    x = list(range(len(labels)))
    width = 0.24

    plt.figure(figsize=(8, 5))
    plt.bar([i - width for i in x], acc, width=width, label="Accuracy")
    plt.bar(x, recall, width=width, label="Recall_yes")
    plt.bar([i + width for i in x], f1, width=width, label="F1_yes")

    plt.xticks(x, labels)
    plt.ylim(0, 1.0)
    plt.xlabel("Prompt Mode")
    plt.ylabel("Score")
    plt.title("Prompt Ablation on POPE_v2 eval200")
    plt.legend()
    plt.tight_layout()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()

    print(f"图已保存: {output_path}")


if __name__ == "__main__":
    main()