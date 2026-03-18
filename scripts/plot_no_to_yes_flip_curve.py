from pathlib import Path
import json
import matplotlib.pyplot as plt


def main():
    project_root = Path(__file__).resolve().parent.parent
    input_path = project_root / "results" / "main" / "no_to_yes_flip_eval200.json"
    output_path = project_root / "figures" / "no_to_yes_flip_eval200.png"

    rows = json.load(open(input_path, "r", encoding="utf-8"))

    tau = [r["tau_flip"] for r in rows]
    acc = [r["adjusted_accuracy"] for r in rows]
    recall = [r["recall_yes"] for r in rows]
    f1 = [r["f1_yes"] for r in rows]

    plt.figure(figsize=(8, 5))
    plt.plot(tau, acc, marker="o", label="Accuracy")
    plt.plot(tau, recall, marker="o", label="Recall_yes")
    plt.plot(tau, f1, marker="o", label="F1_yes")

    # 标出最佳 tau=0.26
    if 0.26 in tau:
        idx = tau.index(0.26)
        plt.annotate(
            "best tau=0.26",
            (tau[idx], acc[idx]),
            textcoords="offset points",
            xytext=(8, 8),
        )

    plt.ylim(0, 1.0)
    plt.xlabel("tau_flip")
    plt.ylabel("Score")
    plt.title("Effect of No-to-Yes Flip Threshold on POPE_v2 eval200")
    plt.legend()
    plt.tight_layout()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()

    print(f"图已保存: {output_path}")


if __name__ == "__main__":
    main()