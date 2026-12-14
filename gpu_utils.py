# -*- coding: utf-8 -*-
"""GPU 显存使用上限设置。

将单进程可用显存限制为固定大小（默认 10GB），给系统与其它程序留出余量。
通过 torch.cuda.set_per_process_memory_fraction 实现（按总显存比例限制）。
"""
from __future__ import annotations

# 目标显存使用上限（GB）
GPU_MEMORY_LIMIT_GB = 10.0

_applied = False  # 防止重复设置


def limit_gpu_memory(limit_gb: float = GPU_MEMORY_LIMIT_GB) -> None:
    """限制本进程可用的 CUDA 显存上限为 limit_gb（GB）。

    在首次调用时设置一次；非 CUDA 环境/异常时静默跳过，不影响程序运行。
    """
    global _applied
    if _applied:
        return
    try:
        import torch
        if not torch.cuda.is_available():
            return
        total_bytes = torch.cuda.get_device_properties(0).total_memory
        total_gb = total_bytes / (1024 ** 3)
        # 比例 = 目标上限 / 总显存；若目标大于总量则不限制（1.0）
        fraction = min(1.0, float(limit_gb) / total_gb)
        torch.cuda.set_per_process_memory_fraction(fraction, device=0)
        _applied = True
        print(f"[GPU] 显存上限已设为 {limit_gb:.1f} GB"
              f"（占总显存 {total_gb:.1f} GB 的 {fraction:.0%}）")
    except Exception as exc:  # noqa: BLE001
        # 限制失败不应中断主流程
        print(f"[GPU] 设置显存上限失败（忽略）：{exc}")


if __name__ == "__main__":
    limit_gpu_memory()