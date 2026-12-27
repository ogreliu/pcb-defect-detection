#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
PCB 缺陷检测模型评估程序（逐框统计检出率 / 误检率）
==================================================

用途：
    用训练好的模型在验证集上做逐框匹配，统计二分类意义上的：

        检出率 (Recall / 检测率) = TP / (TP + FN)
        误检率 (False Positive Rate) = FP / (FP + TN)
        精确率 (Precision) = TP / (TP + FP)
        漏检率 = FN / (TP + FN) = 1 - 检出率

    其中「框」级别的判定：
        TP（正确检出）：预测框与真实框 IoU >= 阈值，且类别一致
        FP（误检）    ：预测框未匹配到任何真实框（或类别不符）
        FN（漏检）    ：真实框没有被任何预测框匹配

用法：
    python evaluate_pcb_model.py
    python evaluate_pcb_model.py --weights runs/detect/pcb/weights/best.pt --conf 0.25 --iou 0.5
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATASET_DIR = BASE_DIR / "datasets" / "deeppcb_converted" / "yolo"
SPLIT_DIR = DATASET_DIR / "split"
CLASS_NAMES = ["open", "short", "mousebite", "spur", "copper", "pin-hole"]


def iou(a, b) -> float:
    """两个 [x1,y1,x2,y2] 框的 IoU。"""
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def load_gt(label_path: Path, w: int, h: int):
    """读取 YOLO 标注并转成像素坐标的 [cls, x1, y1, x2, y2]。"""
    boxes = []
    if not label_path.exists():
        return boxes
    for line in label_path.read_text().splitlines():
        parts = line.split()
        if len(parts) < 5:
            continue
        cls = int(float(parts[0]))
        cx, cy, bw, bh = map(float, parts[1:5])
        x1 = (cx - bw / 2) * w
        y1 = (cy - bh / 2) * h
        x2 = (cx + bw / 2) * w
        y2 = (cy + bh / 2) * h
        boxes.append([cls, x1, y1, x2, y2])
    return boxes


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="PCB 模型逐框评估")
    parser.add_argument(
        "--weights",
        default=str(BASE_DIR / "runs" / "detect" / "pcb" / "weights" / "best.pt"),
        help="模型权重路径",
    )
    parser.add_argument("--conf", type=float, default=0.25, help="置信度阈值（默认 0.25）")
    parser.add_argument("--iou", type=float, default=0.5, help="匹配 IoU 阈值（默认 0.5）")
    parser.add_argument("--device", default="mps", help="设备（默认 mps）")
    parser.add_argument("--split", default="val", help="评估用的子集：val 或 train（默认 val）")
    parser.add_argument("--images-dir", default=None,
                        help="直接指定图片目录（配合 --labels-dir），覆盖 --split；用于全量评估")
    parser.add_argument("--labels-dir", default=None, help="直接指定标注目录（配合 --images-dir）")
    parser.add_argument("--save-json", action="store_true", help="保存详细逐图统计到 JSON")
    args = parser.parse_args(argv)

    import cv2
    from ultralytics import YOLO

    weights = Path(args.weights)
    if not weights.exists():
        raise SystemExit(f"[错误] 权重不存在：{weights}\n请先运行 train_pcb_model.py 训练模型。")

    if args.images_dir:
        img_dir = Path(args.images_dir)
        lbl_dir = Path(args.labels_dir) if args.labels_dir else (DATASET_DIR / "labels")
    else:
        img_dir = SPLIT_DIR / args.split / "images"
        lbl_dir = SPLIT_DIR / args.split / "labels"
    if not img_dir.exists():
        raise SystemExit(f"[错误] 评估图片目录不存在：{img_dir}")
    if not lbl_dir.exists():
        raise SystemExit(f"[错误] 评估标注目录不存在：{lbl_dir}")

    print("=" * 64)
    print("PCB 缺陷检测 —— 逐框评估")
    print("=" * 64)
    print(f"权重     : {weights}")
    print(f"数据集   : {img_dir}")
    print(f"置信度   : {args.conf}   匹配 IoU : {args.iou}")

    model = YOLO(str(weights))
    images = sorted(img_dir.glob("*.jpg")) + sorted(img_dir.glob("*.png"))

    # 全局计数
    TP = FP = FN = 0
    # 逐类计数：cls -> [TP, FP, FN]
    per_class = {i: [0, 0, 0] for i in range(len(CLASS_NAMES))}
    per_image = []

    for img_path in images:
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        h, w = img.shape[:2]
        gts = load_gt(lbl_dir / f"{img_path.stem}.txt", w, h)

        result = model.predict(
            source=str(img_path), conf=args.conf, device=args.device, verbose=False
        )[0]

        preds = []  # [cls, conf, x1, y1, x2, y2]
        if result.boxes is not None and len(result.boxes) > 0:
            xyxy = result.boxes.xyxy.cpu().numpy()
            cls = result.boxes.cls.cpu().numpy().astype(int)
            conf = result.boxes.conf.cpu().numpy()
            for i in range(len(xyxy)):
                preds.append([int(cls[i]), float(conf[i]), *map(float, xyxy[i])])

        # 贪心匹配：每个预测框找 IoU 最大且未占用的同类别真实框
        matched_gt = set()
        img_tp = img_fp = 0
        # 按置信度降序匹配，更稳定
        preds_sorted = sorted(preds, key=lambda p: -p[1])
        for p in preds_sorted:
            pcls, pbox = p[0], p[2:6]
            best_iou, best_j = 0.0, -1
            for j, g in enumerate(gts):
                if j in matched_gt:
                    continue
                if g[0] != pcls:
                    continue
                v = iou(pbox, g[1:5])
                if v > best_iou:
                    best_iou, best_j = v, j
            if best_iou >= args.iou and best_j >= 0:
                matched_gt.add(best_j)
                TP += 1
                per_class[pcls][0] += 1
                img_tp += 1
            else:
                FP += 1
                per_class[pcls][1] += 1
                img_fp += 1

        img_fn = 0
        for j, g in enumerate(gts):
            if j not in matched_gt:
                FN += 1
                per_class[g[0]][2] += 1
                img_fn += 1

        per_image.append(
            {
                "image": img_path.name,
                "gt": len(gts),
                "pred": len(preds),
                "tp": img_tp,
                "fp": img_fp,
                "fn": img_fn,
            }
        )

    total_gt = TP + FN
    total_pred = TP + FP

    def ratio(a, b):
        return a / b if b > 0 else 0.0

    print("\n" + "=" * 64)
    print("整体结果")
    print("=" * 64)
    print(f"真实缺陷框总数 (GT) : {total_gt}")
    print(f"模型预测框总数      : {total_pred}")
    print(f"  ├─ 正确检出 TP    : {TP}")
    print(f"  ├─ 误检     FP    : {FP}")
    print(f"  └─ 漏检     FN    : {FN}")
    print("-" * 64)
    print(f"检出率 (Recall)     : {ratio(TP, total_gt) * 100:.2f}%   = TP/(TP+FN)")
    print(f"精确率 (Precision)  : {ratio(TP, total_pred) * 100:.2f}%   = TP/(TP+FP)")
    print(f"误检率 (FPR)        : {ratio(FP, total_pred) * 100:.2f}%   = FP/(TP+FP)  [误检占所有预测的比例]")
    print(f"漏检率              : {ratio(FN, total_gt) * 100:.2f}%   = FN/(TP+FN)")
    print(f"F1 分数             : {ratio(2 * TP, 2 * TP + FP + FN) * 100:.2f}%")

    print("\n" + "=" * 64)
    print("逐类结果")
    print("=" * 64)
    print(f"{'类别':<14s}{'GT':>6s}{'TP':>6s}{'FP':>6s}{'FN':>6s}{'检出率':>10s}{'误检率':>10s}")
    for idx, name in enumerate(CLASS_NAMES):
        tp, fp, fn = per_class[idx]
        gt_c = tp + fn
        pred_c = tp + fp
        print(
            f"{name:<14s}{gt_c:>6d}{tp:>6d}{fp:>6d}{fn:>6d}"
            f"{ratio(tp, gt_c) * 100:>9.2f}%{ratio(fp, pred_c) * 100:>9.2f}%"
        )

    if args.save_json:
        out = BASE_DIR / "runs" / "eval_detail.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(
            json.dumps(
                {
                    "weights": str(weights),
                    "conf": args.conf,
                    "iou": args.iou,
                    "summary": {
                        "gt": total_gt,
                        "pred": total_pred,
                        "tp": TP,
                        "fp": FP,
                        "fn": FN,
                        "recall": ratio(TP, total_gt),
                        "precision": ratio(TP, total_pred),
                        "fpr": ratio(FP, total_pred),
                    },
                    "per_class": {
                        CLASS_NAMES[i]: {
                            "tp": per_class[i][0],
                            "fp": per_class[i][1],
                            "fn": per_class[i][2],
                        }
                        for i in range(len(CLASS_NAMES))
                    },
                    "per_image": per_image,
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        print(f"\n[输出] 详细结果已保存：{out}")

    print("\n[提示] 调整 --conf 可改变检出率/误检率的平衡：")
    print("       置信度阈值降低 → 检出率↑，误检率↑")
    print("       置信度阈值提高 → 检出率↓，误检率↓")


if __name__ == "__main__":
    main()
