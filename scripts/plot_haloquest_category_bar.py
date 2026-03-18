from pathlib import Path
import json
import matplotlib.pyplot as plt


def main():
    project_root = Path(__file__).resolve().parent.parent
    input_path = project_root / "results" / "main" / "haloquest_eval100_weak_metrics.json"
    output_path = project_root / "figures" / "haloquest_eval100_category_bar.png"

    m = json.load(open(input_path, "r", encoding="utf-8"))

    labels = ["insufficient\ncontext", "false\npremises", "visual\nchallenge"]
    values = [
        m["insufficient_context_accuracy"],
        m["false_premises_accuracy"],
        m["visual_challenge_accuracy_f1_ge_05"],
    ]

    plt.figure(figsize=(7, 5))
    plt.bar(labels, values)
    plt.ylim(0, 1.0)
    plt.ylabel("Score")
    plt.title("HaloQuest eval100 by Hallucination Type")
    plt.tight_layout()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()

    print(f"图已保存: {output_path}")


if __name__ == "__main__":
    main()