#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
置信度阈值扫参对比
=================

对同一个模型、同一批图片，在不同 conf 阈值下统计检出率/误检率，
输出一张对比表，帮助选择最佳置信度阈值。

做法：模型只加载一次，对每张图跑一次全量预测（conf 设很低，
如 0.01），再把所有预测框按 conf 排序，对所有阈值一次性统计，
避免重复推理。

用法：
    python conf_threshold_sweep.py --images-dir datasets/deeppcb_converted/yolo/images \
                                   --labels-dir datasets/deeppcb_converted/yolo/labels
    python conf_threshold_sweep.py --conf 0.25,0.35,0.45,0.55,0.65
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATASET_DIR = BASE_DIR / "datasets" / "deeppcb_converted" / "yolo"
CLASS_NAMES = ["open", "short", "mousebite", "spur", "copper", "pin-hole"]

DEFAULT_CONFS = [0.25, 0.35, 0.45, 0.55, 0.65]


def iou(a, b) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def load_gt(label_path: Path, w: int, h: int):
    gts = []
    if label_path.exists():
        for line in label_path.read_text().splitlines():
            parts = line.split()
            if len(parts) < 5:
                continue
            c = int(float(parts[0]))
            cx, cy, bw, bh = map(float, parts[1:5])
            gts.append([c, (cx - bw / 2) * w, (cy - bh / 2) * h,
                        (cx + bw / 2) * w, (cy + bh / 2) * h])
    return gts


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="置信度阈值扫参对比")
    ap.add_argument("--weights", default=str(
        BASE_DIR / "runs" / "detect" / "pcb" / "weights" / "best.pt"))
    ap.add_argument("--images-dir", default=str(DATASET_DIR / "images"))
    ap.add_argument("--labels-dir", default=str(DATASET_DIR / "labels"))
    ap.add_argument("--iou", type=float, default=0.5)
    ap.add_argument("--conf", default=",".join(str(c) for c in DEFAULT_CONFS),
                    help="逗号分隔的阈值列表，如 0.25,0.35,0.45")
    ap.add_argument("--device", default="mps")
    ap.add_argument("--target-recall", type=float, default=98.0,
                    help="高检出率目标下限（%%），默认 98.0；在此之上的阈值里选误检最少者")
    args = ap.parse_args(argv)

    confs = sorted(float(x) for x in args.conf.split(","))
    min_conf = min(confs)
    target_recall = float(args.target_recall)

    import cv2
    from ultralytics import YOLO

    weights = Path(args.weights)
    img_dir, lbl_dir = Path(args.images_dir), Path(args.labels_dir)
    if not weights.exists():
        raise SystemExit(f"[错误] 权重不存在：{weights}")
    if not img_dir.exists():
        raise SystemExit(f"[错误] 图片目录不存在：{img_dir}")

    images = sorted(img_dir.glob("*.jpg")) + sorted(img_dir.glob("*.png"))
    print(f"[信息] 权重 {weights}")
    print(f"[信息] 图片 {len(images)} 张，阈值 {confs}，匹配 IoU {args.iou}")

    model = YOLO(str(weights))

    # 每张图：gt 列表；所有预测框（含 conf），一次性收集
    per_image_preds = []  # [(gts, preds)]
    infer_times = []  # 每张图推理耗时（秒）
    t_loop_start = time.perf_counter()
    for idx, ip in enumerate(images, 1):
        img = cv2.imread(str(ip))
        if img is None:
            continue
        h, w = img.shape[:2]
        gts = load_gt(lbl_dir / f"{ip.stem}.txt", w, h)

        t0 = time.perf_counter()
        r = model.predict(source=str(ip), conf=min_conf, device=args.device, verbose=False)[0]
        infer_times.append(time.perf_counter() - t0)
        preds = []
        if r.boxes is not None and len(r.boxes) > 0:
            xyxy = r.boxes.xyxy.cpu().numpy()
            cls = r.boxes.cls.cpu().numpy().astype(int)
            cf = r.boxes.conf.cpu().numpy()
            for i in range(len(xyxy)):
                preds.append([int(cls[i]), float(cf[i]), *map(float, xyxy[i])])
        per_image_preds.append((gts, preds))

        if idx % 200 == 0:
            print(f"  已推理 {idx}/{len(images)} …")
    t_loop_total = time.perf_counter() - t_loop_start

    # 对每个阈值统计
    results = []
    for th in confs:
        TP = FP = FN = 0
        for gts, preds in per_image_preds:
            kept = [p for p in preds if p[1] >= th]
            matched = set()
            for p in sorted(kept, key=lambda z: -z[1]):
                pcls, pbox = p[0], p[2:6]
                bi, bj = 0.0, -1
                for j, g in enumerate(gts):
                    if j in matched or g[0] != pcls:
                        continue
                    v = iou(pbox, g[1:5])
                    if v > bi:
                        bi, bj = v, j
                if bi >= args.iou and bj >= 0:
                    matched.add(bj)
                    TP += 1
                else:
                    FP += 1
            FN += sum(1 for j in range(len(gts)) if j not in matched)
        total_gt = TP + FN
        total_pred = TP + FP
        rec = TP / total_gt * 100 if total_gt else 0
        prec = TP / total_pred * 100 if total_pred else 0
        fpr = FP / total_pred * 100 if total_pred else 0
        f1 = 2 * TP / (2 * TP + FP + FN) * 100 if (2 * TP + FP + FN) else 0
        results.append(dict(conf=th, gt=total_gt, pred=total_pred, tp=TP, fp=FP,
                            fn=FN, recall=rec, precision=prec, fpr=fpr, f1=f1))

    # 输出表格
    print("\n" + "=" * 100)
    print("置信度阈值对比")
    print("=" * 100)
    print(f"{'conf':>6s}{'TP':>7s}{'FP':>7s}{'FN':>7s}{'检出率':>10s}{'精确率':>10s}"
          f"{'误检率':>10s}{'F1':>10s}")
    print("-" * 100)
    for r in results:
        print(f"{r['conf']:>6.2f}{r['tp']:>7d}{r['fp']:>7d}{r['fn']:>7d}"
              f"{r['recall']:>9.2f}%{r['precision']:>9.2f}%{r['fpr']:>9.2f}%{r['f1']:>9.2f}%")
    print("-" * 100)

    best_f1 = max(results, key=lambda r: r["f1"])
    print(f"\n[结论] F1 最高的阈值：conf={best_f1['conf']:.2f} "
          f"(检出率 {best_f1['recall']:.2f}%，精确率 {best_f1['precision']:.2f}%，"
          f"误检率 {best_f1['fpr']:.2f}%，F1 {best_f1['f1']:.2f}%)")

    # 高检出率优先：在检出率 >= 目标下限的阈值里选误检率最低的
    target_recall = args.target_recall
    cands = [r for r in results if r["recall"] >= target_recall]
    if cands:
        rec_pick = max(cands, key=lambda r: r["conf"])
        print(f"[结论] 检出率优先（≥{target_recall:.1f}%）：conf={rec_pick['conf']:.2f} "
              f"(检出率 {rec_pick['recall']:.2f}%，精确率 {rec_pick['precision']:.2f}%，"
              f"误检率 {rec_pick['fpr']:.2f}%，F1 {rec_pick['f1']:.2f}%)")
    else:
        print(f"[提示] 没有阈值能达到检出率 ≥{target_recall:.1f}%，可尝试更低的 conf")

    # 推理耗时统计（在 min_conf 下测的一次全量推理）
    if infer_times:
        import statistics

        avg = statistics.mean(infer_times)
        med = statistics.median(infer_times)
        p95 = sorted(infer_times)[int(len(infer_times) * 0.95) - 1] if len(infer_times) > 1 else med
        print("\n" + "=" * 100)
        print("推理耗时 (conf=%.2f，" % min_conf + str(len(infer_times)) + " 张图)")
        print("=" * 100)
        print(f"  平均每张 : {avg * 1000:.1f} ms")
        print(f"  中位数   : {med * 1000:.1f} ms")
        print(f"  P95      : {p95 * 1000:.1f} ms")
        print(f"  吞吐     : {1.0 / avg:.1f} 张/秒")
        print(f"  总耗时     : {t_loop_total:.1f} 秒（{len(infer_times)} 张）")

    # 保存 JSON
    import json

    out = BASE_DIR / "runs" / "conf_sweep.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "iou": args.iou,
        "device": args.device,
        "target_recall": target_recall,
        "results": results,
        "inference_timing": {
            "mean_ms": round(statistics.mean(infer_times) * 1000, 2) if infer_times else None,
            "median_ms": round(statistics.median(infer_times) * 1000, 2) if infer_times else None,
            "p95_ms": round(
                (sorted(infer_times)[int(len(infer_times) * 0.95) - 1]
                 if len(infer_times) > 1 else 0) * 1000, 2) if infer_times else None,
            "images": len(infer_times),
            "total_s": round(t_loop_total, 1),
        },
    }
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[输出] 对比结果已保存：{out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
