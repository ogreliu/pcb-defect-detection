#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
PCB 缺陷检测模型训练程序
========================

用途：
    基于 DeepPCB 数据集（6 类：open / short / mousebite / spur / copper / pin-hole）
    训练一个 YOLO11 目标检测模型。

流程：
    1. 检查数据集是否完整（图片与标注一一对应）
    2. 若尚未划分，则按比例自动划分 train / val
    3. 生成训练用 data.yaml
    4. 调用 ultralytics 训练
    5. 训练结束后在验证集上评估并打印指标

用法：
    python train_pcb_model.py                # 默认参数训练
    python train_pcb_model.py --epochs 100   # 自定义轮数
    python train_pcb_model.py --help         # 查看全部参数
"""

from __future__ import annotations

import argparse
import random
import shutil
import sys
from pathlib import Path

# ----------------------------------------------------------------------------
# 路径配置（相对于本脚本所在目录，保证可在任何位置运行）
# ----------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent

# 原始 YOLO 格式数据集（images/ + labels/）
DATASET_DIR = BASE_DIR / "datasets" / "deeppcb_converted" / "yolo"
IMG_DIR = DATASET_DIR / "images"
LBL_DIR = DATASET_DIR / "labels"

# 划分后的输出目录与配置
SPLIT_DIR = DATASET_DIR / "split"
DATA_YAML = DATASET_DIR / "data_split.yaml"
TRAIN_YAML = DATASET_DIR / "data.yaml"  # 若原始目录已带可用配置则复用它

# 训练输出目录（锁定在项目内，避免落到全局 ultralytics 配置目录）
RUNS_DIR = BASE_DIR / "runs"

CLASS_NAMES = ["open", "short", "mousebite", "spur", "copper", "pin-hole"]

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


def set_dataset_dir(dataset_dir) -> None:
    """覆盖数据集目录（--dataset 参数），并重新绑定相关全局路径。"""
    global DATASET_DIR, IMG_DIR, LBL_DIR, SPLIT_DIR, DATA_YAML, TRAIN_YAML
    DATASET_DIR = Path(dataset_dir).expanduser().resolve()
    IMG_DIR = DATASET_DIR / "images"
    LBL_DIR = DATASET_DIR / "labels"
    SPLIT_DIR = DATASET_DIR / "split"
    DATA_YAML = DATASET_DIR / "data_split.yaml"
    TRAIN_YAML = DATASET_DIR / "data.yaml"


def load_class_names(dataset_dir: Path) -> list[str]:
    """从数据集 data.yaml 读取类别名（读不到则回落到默认 CLASS_NAMES）。"""
    yaml_path = dataset_dir / "data.yaml"
    if not yaml_path.exists():
        return list(CLASS_NAMES)
    try:
        import yaml  # type: ignore

        data = yaml.safe_load(yaml_path.read_text(encoding="utf-8")) or {}
        names = data.get("names", [])
        if isinstance(names, dict):
            names = [names[k] for k in sorted(names)]
        if names:
            return [str(n) for n in names]
    except Exception:
        pass
    return list(CLASS_NAMES)


# ----------------------------------------------------------------------------
# 1. 数据集检查
# ----------------------------------------------------------------------------
def check_dataset(img_dir: Path, lbl_dir: Path) -> tuple[list[str], int]:
    """检查图片与标注是否一一对应，返回 (公共样本名列表, 异常数)。"""
    if not img_dir.exists():
        sys.exit(f"[错误] 图片目录不存在：{img_dir}")
    if not lbl_dir.exists():
        sys.exit(f"[错误] 标注目录不存在：{lbl_dir}")

    image_stems = {p.stem for p in img_dir.iterdir() if p.suffix.lower() in IMG_EXTS}
    label_stems = {p.stem for p in lbl_dir.glob("*.txt")}

    only_img = image_stems - label_stems
    only_lbl = label_stems - image_stems
    common = sorted(image_stems & label_stems)

    print(f"[检查] 图片 {len(image_stems)} 张，标注 {len(label_stems)} 个，可用配对 {len(common)} 组")
    if only_img:
        print(f"[警告] 有 {len(only_img)} 张图片缺少对应标注，将跳过")
    if only_lbl:
        print(f"[警告] 有 {len(only_lbl)} 个标注缺少对应图片，将跳过")

    if len(common) == 0:
        sys.exit("[错误] 没有任何有效的图片-标注配对，请检查数据集目录")
    return common, len(only_img) + len(only_lbl)


# ----------------------------------------------------------------------------
# 2. 划分 train / val
# ----------------------------------------------------------------------------
def split_dataset(stems: list[str], val_ratio: float, seed: int) -> tuple[list[str], list[str]]:
    """按比例随机划分数据集。"""
    pool = list(stems)
    random.seed(seed)
    random.shuffle(pool)

    n_val = max(1, int(len(pool) * val_ratio))
    val = pool[:n_val]
    train = pool[n_val:]
    print(f"[划分] 训练集 {len(train)} 组，验证集 {len(val)} 组（val_ratio={val_ratio}）")
    return train, val


def materialize_split(train: list[str], val: list[str]) -> None:
    """把划分结果复制到 split/train 与 split/val 目录。"""
    if SPLIT_DIR.exists():
        shutil.rmtree(SPLIT_DIR)

    for name, subset in (("train", train), ("val", val)):
        img_out = SPLIT_DIR / name / "images"
        lbl_out = SPLIT_DIR / name / "labels"
        img_out.mkdir(parents=True)
        lbl_out.mkdir(parents=True)
        for stem in subset:
            src_img = next(
                (IMG_DIR / f"{stem}{ext}" for ext in IMG_EXTS if (IMG_DIR / f"{stem}{ext}").exists()),
                None,
            )
            if src_img is not None:
                shutil.copyfile(src_img, img_out / src_img.name)
            shutil.copyfile(LBL_DIR / f"{stem}.txt", lbl_out / f"{stem}.txt")
    print(f"[划分] 结果已写入：{SPLIT_DIR}")


# ----------------------------------------------------------------------------
# 3. 生成 data.yaml
# ----------------------------------------------------------------------------
def write_data_yaml(class_names: list[str] | None = None) -> Path:
    """生成 ultralytics 训练所需的 data.yaml。"""
    names = class_names or CLASS_NAMES
    names_str = "[" + ", ".join(f"'{n}'" for n in names) + "]"
    content = (
        f"path: {SPLIT_DIR.resolve()}\n"
        "train: train/images\n"
        "val: val/images\n"
        f"nc: {len(names)}\n"
        f"names: {names_str}\n"
    )
    DATA_YAML.write_text(content, encoding="utf-8")
    print(f"[配置] 已生成 {DATA_YAML}")
    return DATA_YAML


# ----------------------------------------------------------------------------
# 4. 训练
# ----------------------------------------------------------------------------
def train_model(args, data_yaml: Path):
    """执行训练并返回 ultralytics 结果对象。"""
    from ultralytics import YOLO, settings

    # 锁定 runs 目录，避免输出跑到全局配置指向的位置
    runs_target = str(RUNS_DIR / "detect")
    try:
        if str(settings.get("runs_dir", "")) != runs_target:
            settings.update({"runs_dir": runs_target})
    except Exception as exc:  # pragma: no cover
        print(f"[提示] 设置 runs_dir 失败（不影响训练）：{exc}")

    print(f"[训练] 加载基础模型：{args.model}")
    model = YOLO(args.model)

    print(
        f"[训练] 开始训练 —— epochs={args.epochs}, imgsz={args.imgsz}, "
        f"batch={args.batch}, device={args.device}"
    )
    results = model.train(
        data=str(data_yaml),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        project=str(RUNS_DIR / "detect"),
        name=args.name,
        exist_ok=True,
        seed=args.seed,
        patience=args.patience,
        save_period=args.save_period,
        plots=True,
        verbose=True,
    )
    return model, results


# ----------------------------------------------------------------------------
# 5. 验证与指标输出
# ----------------------------------------------------------------------------
def evaluate(model, data_yaml: Path, device: str) -> None:
    """在验证集上评估，并打印整体与逐类指标。"""
    print("\n" + "=" * 60)
    print("验证集评估")
    print("=" * 60)

    metrics = model.val(data=str(data_yaml), device=device, split="val")
    box = metrics.box

    # ultralytics 新版本用 mp/mr，旧版本用 precision/recall，做兼容
    precision = getattr(box, "mp", None)
    recall = getattr(box, "mr", None)
    if precision is None:
        precision = getattr(box, "precision", float("nan"))
    if recall is None:
        recall = getattr(box, "recall", float("nan"))

    map50 = float(getattr(box, "map50", float("nan")))
    map5095 = float(getattr(box, "map", float("nan")))

    print(f"\n整体指标：")
    print(f"  mAP@0.5      : {map50:.4f}")
    print(f"  mAP@0.5:0.95 : {map5095:.4f}")
    print(f"  精确率 (P)   : {float(precision):.4f}")
    print(f"  召回率 (R)   : {float(recall):.4f}")

    # 逐类指标（如果可用）
    names = getattr(model, "names", {}) or {}
    try:
        per_class_map50 = list(box.maps) if hasattr(box, "maps") else []
    except Exception:
        per_class_map50 = []

    if per_class_map50 and len(per_class_map50) == len(names):
        print(f"\n逐类 mAP@0.5：")
        for idx, name in sorted(names.items()):
            print(f"  {int(idx)}. {name:<12s}: {float(per_class_map50[int(idx)]):.4f}")

    print("\n[说明] 上述指标来自验证集，可作为模型检出能力的参考。")
    print("      若需精确的「检出率 / 误检率」，请使用 evaluate_pcb_model.py 做逐框统计。")


# ----------------------------------------------------------------------------
# 主流程
# ----------------------------------------------------------------------------
def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="PCB 缺陷检测模型训练程序")
    parser.add_argument("--model", default="yolo11s.pt", help="基础模型权重（默认 yolo11s.pt）")
    parser.add_argument("--epochs", type=int, default=60, help="训练轮数（默认 60）")
    parser.add_argument("--imgsz", type=int, default=640, help="输入图像尺寸（默认 640）")
    parser.add_argument("--batch", type=int, default=16, help="批大小（默认 16）")
    parser.add_argument("--device", default="mps", help="计算设备：mps / cpu / 0（默认 mps）")
    parser.add_argument("--name", default="pcb", help="训练运行名称（默认 pcb）")
    parser.add_argument("--seed", type=int, default=42, help="随机种子（默认 42）")
    parser.add_argument("--patience", type=int, default=20, help="早停耐心值（默认 20）")
    parser.add_argument("--val-ratio", type=float, default=0.2, help="验证集占比（默认 0.2）")
    parser.add_argument("--save-period", type=int, default=5, help="每 N 轮保存一次权重（默认 5）")
    parser.add_argument("--skip-split", action="store_true", help="跳过重新划分，直接使用已有 split 目录")
    parser.add_argument("--no-eval", action="store_true", help="训练后不执行验证评估")
    parser.add_argument("--dataset", help="数据集目录（含 images/ 与 labels/）；默认用内置路径")
    return parser.parse_args(argv)


def main(argv=None) -> None:
    args = parse_args(argv)

    # 0. 数据集目录（--dataset 可覆盖）
    if args.dataset:
        set_dataset_dir(args.dataset)

    print("=" * 60)
    print("PCB 缺陷检测模型训练")
    print("=" * 60)
    print(f"项目目录 : {BASE_DIR}")
    print(f"数据集   : {DATASET_DIR}")

    class_names = load_class_names(DATASET_DIR)
    print(f"类别     : {class_names}")

    # 1. 检查数据集
    stems, anomalies = check_dataset(IMG_DIR, LBL_DIR)

    # 2. 划分数据集
    if args.skip_split and (SPLIT_DIR / "train" / "images").exists():
        print(f"[划分] 跳过划分，使用已有目录：{SPLIT_DIR}")
    else:
        train, val = split_dataset(stems, args.val_ratio, args.seed)
        materialize_split(train, val)

    # 3. 生成配置
    data_yaml = write_data_yaml(class_names)

    # 4. 训练
    model, _ = train_model(args, data_yaml)

    # 5. 评估
    if not args.no_eval:
        evaluate(model, data_yaml, args.device)

    print("\n" + "=" * 60)
    print("全部完成")
    print(f"最佳权重：{RUNS_DIR / 'detect' / args.name / 'weights' / 'best.pt'}")
    print("=" * 60)


if __name__ == "__main__":
    main()
