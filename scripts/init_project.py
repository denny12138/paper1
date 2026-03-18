from pathlib import Path

PROJECT_DIRS = [
    "env",
    "configs",
    "data",
    "data/pope/raw",
    "data/pope/processed",
    "data/pope/outputs",
    "data/haloquest/raw",
    "data/haloquest/images",
    "data/haloquest/processed",
    "data/haloquest/outputs",
    "data/hallusionbench/raw",
    "data/hallusionbench/processed",
    "data/hallusionbench/outputs",
    "data/pre_hal",
    "scripts",
    "notebooks",
    "logs",
    "results/main",
    "results/ablation",
    "results/error_analysis",
    "results/resource",
    "figures",
    "figures/case_studies",
    "figures/failure_cases",
]

def main():
    root = Path(__file__).resolve().parent.parent
    print(f"项目根目录: {root}")
    for rel_dir in PROJECT_DIRS:
        path = root / rel_dir
        path.mkdir(parents=True, exist_ok=True)
        print(f"[OK] {path}")
    print("\n目录初始化完成。")

if __name__ == "__main__":
    main()