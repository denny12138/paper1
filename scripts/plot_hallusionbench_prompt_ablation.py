from pathlib import Path
import json
import matplotlib.pyplot as plt


def main():
    project_root = Path(__file__).resolve().parent.parent
    input_path = project_root / "results" / "ablation" / "hallusionbench_prompt_ablation_subset90.json"
    output_path = project_root / "figures" / "hallusionbench_prompt_ablation_subset90.png"

    rows = json.load(open(input_path, "r", encoding="utf-8"))

    modes = [r["prompt_mode"] for r in rows]
    acc = [r["accuracy"] for r in rows]
    yes_rate = [r["yes_rate"] for r in rows]
    uncertain_rate = [r["uncertain_rate"] for r in rows]

    x = range(len(modes))
    width = 0.25

    plt.figure(figsize=(9, 5))
    plt.bar([i - width for i in x], acc, width=width, label="accuracy")
    plt.bar(x, yes_rate, width=width, label="yes_rate")
    plt.bar([i + width for i in x], uncertain_rate, width=width, label="uncertain_rate")

    plt.xticks(list(x), modes)
    plt.ylim(0, 1.0)
    plt.ylabel("Value")
    plt.title("HallusionBench Prompt Ablation on subset90")
    plt.legend()
    plt.tight_layout()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()

    print(f"图已保存: {output_path}")


if __name__ == "__main__":
    main()