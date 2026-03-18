import sys
import importlib
from pathlib import Path

def try_import(pkg_name, display_name=None):
    display_name = display_name or pkg_name
    try:
        module = importlib.import_module(pkg_name)
        version = getattr(module, "__version__", "unknown")
        return True, f"{display_name}: 已安装，版本 {version}"
    except Exception as e:
        return False, f"{display_name}: 未安装或导入失败 -> {e}"

def check_python():
    print("=== Python 环境检查 ===")
    print("Python 可执行文件:", sys.executable)
    print("Python 版本:", sys.version.replace("\n", " "))

def check_torch():
    print("\n=== PyTorch / CUDA 检查 ===")
    try:
        import torch
        print("torch 版本:", torch.__version__)
        print("CUDA 可用:", torch.cuda.is_available())
        if torch.cuda.is_available():
            print("GPU 名称:", torch.cuda.get_device_name(0))
        else:
            print("GPU 名称: CPU")
    except Exception as e:
        print("torch 导入失败:", e)

def check_packages():
    print("\n=== 关键依赖检查 ===")
    packages = [
        ("transformers", "transformers"),
        ("datasets", "datasets"),
        ("pandas", "pandas"),
        ("PIL", "pillow"),
        ("accelerate", "accelerate"),
        ("qwen_vl_utils", "qwen-vl-utils"),
    ]
    for pkg_name, display_name in packages:
        ok, msg = try_import(pkg_name, display_name)
        print(msg)

def check_directories():
    print("\n=== 项目目录检查 ===")
    root = Path(__file__).resolve().parent.parent
    required_dirs = [
        "data",
        "results",
        "figures",
        "logs",
        "env",
        "configs",
        "scripts",
    ]
    for rel_dir in required_dirs:
        path = root / rel_dir
        print(f"{rel_dir}: {'存在' if path.exists() else '不存在'} -> {path}")

def main():
    print("SVVE-VQA 环境自检开始")
    check_python()
    check_torch()
    check_packages()
    check_directories()
    print("\n环境自检结束。")

if __name__ == "__main__":
    main()