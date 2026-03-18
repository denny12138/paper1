from pathlib import Path
import csv
import matplotlib.pyplot as plt
from collections import defaultdict


def main():
    project_root = Path(__file__).resolve().parent.parent
    input_path = project_root / "results" / "main" / "haloquest_answer_pattern_stats.csv"
    output_path = project_root / "figures" / "haloquest_answer_patterns.png"

    data = defaultdict(dict)
    patterns = set()
    hall_types = []

    with open(input_path, "r", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        for row in reader:
            h = row["hallucination_type"]
            p = row["answer_pattern"]
            c = int(row["count"])
            data[h][p] = c
            patterns.add(p)
            if h not in hall_types:
                hall_types.append(h)

    patterns = sorted(patterns)
    x = list(range(len(hall_types)))
    width = 0.15

    plt.figure(figsize=(10, 5))

    for i, p in enumerate(patterns):
        vals = [data[h].get(p, 0) for h in hall_types]
        plt.bar([xi + i * width for xi in x], vals, width=width, label=p)

    plt.xticks([xi + width * (len(patterns) - 1) / 2 for xi in x], hall_types, rotation=15)
    plt.ylabel("Count")
    plt.title("Answer Pattern Distribution on HaloQuest eval100")
    plt.legend()
    plt.tight_layout()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()

    print(f"图已保存: {output_path}")


if __name__ == "__main__":
    main()