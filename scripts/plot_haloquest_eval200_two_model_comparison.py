from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt


def main():
    project_root = Path(__file__).resolve().parent.parent
    input_csv = project_root / "results" / "main" / "haloquest_eval200_model_comparison.csv"
    output_png = project_root / "figures" / "haloquest_eval200_two_model_comparison.png"

    df = pd.read_csv(input_csv)

    # 统一模型显示名，避免把本地路径画进图里
    df["model"] = df["model"].replace({
        r"D:\hf_models\SmolVLM2-2.2B-Instruct": "SmolVLM2-2.2B-Instruct"
    })

    category_order = ["insufficient_context", "false_premises", "visual_challenge"]
    model_order = ["Qwen2.5-VL-3B-Instruct", "SmolVLM2-2.2B-Instruct"]

    # 透视成作图矩阵
    plot_df = df.pivot(index="category", columns="model", values="accuracy")

    # 补齐顺序
    plot_df = plot_df.reindex(category_order)
    for m in model_order:
        if m not in plot_df.columns:
            plot_df[m] = None
    plot_df = plot_df[model_order]

    fig, ax = plt.subplots(figsize=(8.5, 5.2))
    plot_df.plot(kind="bar", ax=ax)

    ax.set_title("HaloQuest eval200: Cross-model Comparison by Error Type")
    ax.set_xlabel("Category")
    ax.set_ylabel("Accuracy / F1-based Score")
    ax.set_ylim(0, 1.0)
    ax.legend(title="Model")
    ax.grid(axis="y", linestyle="--", alpha=0.4)

    # x 轴标签更易读
    ax.set_xticklabels(
        ["insufficient context", "false premises", "visual challenge"],
        rotation=15,
        ha="right"
    )

    # 在柱子上标数值
    for container in ax.containers:
        labels = []
        for bar in container:
            h = bar.get_height()
            if pd.isna(h):
                labels.append("")
            else:
                labels.append(f"{h:.3f}")
        ax.bar_label(container, labels=labels, padding=3, fontsize=9)

    output_png.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(output_png, dpi=300, bbox_inches="tight")
    plt.close()

    print(f"图已保存: {output_png}")


if __name__ == "__main__":
    main()