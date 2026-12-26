#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
远程 GPU 训练支持
=================

在 Mac 上调用 Windows 服务器的 GPU 算力做训练。

数据流：
    1. 数据集（images/labels）通过 scp 同步到服务器
    2. 远程用服务器 venv 运行 ``train_pcb_model.py``（CUDA 设备）
    3. 训练进程脱离 SSH 会话（Windows 计划任务），断开也不中断
    4. 轮询远程日志，把训练输出实时回传
    5. 训练结束后把 best.pt / results.csv 拉回本地

服务器约定见同目录 ``remote_env.conf``。

用法（命令行）：
    python remote_train.py --check              # 检查服务器连通与 GPU
    python remote_train.py --dataset datasets/deeppcb_converted/yolo --epochs 60
    python remote_train.py --status             # 查看服务器上的训练状态
    python remote_train.py --stop               # 停止服务器上的训练
    python remote_train.py --pull runs/detect/pcb/weights/best.pt

在 GUI 中：
    训练参数区的「算力」下拉框选择「服务器（GPU）」即可。
"""

from __future__ import annotations

import argparse
import os
import posixpath
import re
import subprocess
import sys
import time
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
CONF_FILE = BASE_DIR / "remote_env.conf"

# 服务器上的项目目录 / venv（可用 remote_env.conf 覆盖）
DEFAULT_HOST = "pcb-gpu"
DEFAULT_REMOTE_HOME = "E:/deepseeksoft/pcb-defect-detection"


# ---------------------------------------------------------------------------
# 配置读取
# ---------------------------------------------------------------------------
def load_conf() -> dict:
    """读取 remote_env.conf，返回 dict；缺失时回落到默认值。"""
    conf = {
        "SSH_HOST": DEFAULT_HOST,
        "REMOTE_HOME": DEFAULT_REMOTE_HOME,
        "CUDA_DEVICE": "0",
    }
    if CONF_FILE.exists():
        for line in CONF_FILE.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            conf[k.strip()] = v.strip()
    return conf


# ---------------------------------------------------------------------------
# SSH 基础封装
# ---------------------------------------------------------------------------
def _ssh_base(host: str) -> list[str]:
    return [
        "ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10",
        "-o", "ServerAliveInterval=30", "-o", "ServerAliveCountMax=3",
        host,
    ]


def run_ssh(host: str, command: str, timeout: int = 120) -> tuple[int, str]:
    """在服务器上执行一条命令，返回 (returncode, stdout+stderr)。"""
    try:
        p = subprocess.run(
            _ssh_base(host) + [command],
            capture_output=True, text=True, timeout=timeout, errors="replace",
        )
        return p.returncode, (p.stdout or "") + (p.stderr or "")
    except subprocess.TimeoutExpired:
        return 124, f"[timeout] 命令超时（{timeout}s）"
    except FileNotFoundError:
        return 127, "本机找不到 ssh 命令"


def check_server(host: str | None = None) -> tuple[bool, str]:
    """检查服务器连通性 + GPU 是否可用。"""
    conf = load_conf()
    host = host or conf["SSH_HOST"]
    py = f"{conf['REMOTE_HOME']}/.venv/Scripts/python.exe"

    code, out = run_ssh(host, f'"{py}" -c "import torch;print(torch.__version__);print(torch.cuda.is_available());print(torch.cuda.get_device_name(0))"', timeout=90)
    if code != 0:
        return False, f"SSH 或 Python 调用失败：\n{out.strip()[:400]}"

    lines = [x.strip() for x in out.splitlines() if x.strip()]
    if len(lines) >= 3 and lines[1].lower() == "true":
        return True, f"GPU 可用：{lines[2]}（torch {lines[0]}）"
    return False, f"GPU 不可用：\n{out.strip()[:400]}"


# ---------------------------------------------------------------------------
# 数据集 / 模型同步
# ---------------------------------------------------------------------------
_SCP_COMMON = [
    "-o", "BatchMode=yes", "-o", "ConnectTimeout=10",
    "-o", "ServerAliveInterval=30", "-o", "ServerAliveCountMax=6",
    "-o", "StrictHostKeyChecking=accept-new",
]


def _scp_to(host: str, local: Path, remote: str) -> tuple[int, str]:
    cmd = ["scp", *_SCP_COMMON, "-r", str(local), f"{host}:{remote}"]
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=1800, errors="replace")
        return p.returncode, (p.stdout or "") + (p.stderr or "")
    except subprocess.TimeoutExpired:
        return 124, "[timeout] scp 超时"


def _scp_from(host: str, remote: str, local: Path) -> tuple[int, str]:
    local.parent.mkdir(parents=True, exist_ok=True)
    cmd = ["scp", *_SCP_COMMON, f"{host}:{remote}", str(local)]
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=900, errors="replace")
        return p.returncode, (p.stdout or "") + (p.stderr or "")
    except subprocess.TimeoutExpired:
        return 124, "[timeout] scp 超时"


def _tar_stream_to(host: str, local_dir: Path, remote_root: str, log=print) -> None:
    """用 tar + ssh 管道把目录压缩传输到服务器（比 scp 更省带宽、更抗断）。

    在本地打包 ``local_dir`` 的内容，通过 ssh stdin 传到服务器，
    服务器端用 tar 解包到 ``remote_root``。
    """
    import tarfile

    tar_local = local_dir.parent / f".sync_{local_dir.name}.tar.gz"
    # 1) 本地打包（只含 images / labels / data.yaml）
    log(f"[同步] 打包 {local_dir} …")
    with tarfile.open(tar_local, "w:gz") as tf:
        for sub in ("images", "labels"):
            p = local_dir / sub
            if p.exists():
                tf.add(p, arcname=sub)
        y = local_dir / "data.yaml"
        if y.exists():
            tf.add(y, arcname="data.yaml")
    size_mb = tar_local.stat().st_size / 1e6
    log(f"[同步] 包大小 {size_mb:.1f} MB，开始传输…")

    # 2) 传包（失败重试最多 3 次）
    remote_tar = f"{remote_root}/../_sync.tar.gz"
    code, out = 1, ""
    for attempt in range(1, 4):
        code, out = _scp_to(host, tar_local, remote_tar.replace("\\", "/"))
        if code == 0:
            break
        log(f"[同步] 传输第 {attempt} 次失败，重试…")
        time.sleep(3)
    tar_local.unlink(missing_ok=True)
    if code != 0:
        raise RuntimeError(f"传输失败（已重试3次）：{out[:400]}")

    # 3) 服务器端解包
    extract = (
        f'cmd /c "cd /d "{remote_root}" && tar -xzf "{remote_tar}" && del "{remote_tar}""'
    )
    code, out = run_ssh(host, extract, timeout=900)
    if code != 0:
        # SSH 可能在解包过程中断开，但数据可能已解出。用文件数量兜底验证。
        log(f"[同步] 解包命令返回异常（{out.strip()[:120]}），校验数据…")
        cnt_out = _remote_count(host, remote_root)
        if cnt_out is not None and cnt_out > 0:
            log(f"[同步] 校验通过：服务器端已收到 {cnt_out} 张图片")
            _remote_cleanup(host, remote_tar)
            return
        raise RuntimeError(f"远程解包失败：{out[:400]}")
    log(f"[同步] 已解包到 {remote_root}")


def _remote_count(host: str, remote_root: str) -> int | None:
    """统计服务器端 images 目录下的图片数量；失败返回 None。"""
    cmd = (
        f'powershell -c "(Get-ChildItem \'{remote_root}/images\' '
        f'-ErrorAction SilentlyContinue | Measure-Object).Count"'
    )
    code, out = run_ssh(host, cmd, timeout=120)
    if code != 0:
        return None
    for line in reversed(out.strip().splitlines()):
        line = line.strip()
        if line.isdigit():
            return int(line)
    return None


def _remote_cleanup(host: str, remote_tar: str) -> None:
    run_ssh(host, f'cmd /c del "{remote_tar}" 2>nul', timeout=60)


def sync_dataset(host: str, local_dir: Path, log=print) -> str:
    """把本地 YOLO 数据集同步到服务器项目内的默认数据集位置，返回远程路径。

    服务器端 ``train_pcb_model.py`` 默认读取
    ``<项目>/datasets/deeppcb_converted/yolo``，所以直接同步到那里，
    这样 ``train_bg.ps1`` 无需传 ``--dataset`` 就能用上同步的数据。
    """
    conf = load_conf()
    remote_root = f"{conf['REMOTE_HOME']}/datasets/deeppcb_converted/yolo"

    # 1) 在服务器上清理并建目录
    run_ssh(
        host,
        f'cmd /c if exist "{remote_root}" rmdir /s /q "{remote_root}" && mkdir "{remote_root}"',
        timeout=120,
    )

    # 2) tar 管道传输（比 scp 多文件更抗断）
    _tar_stream_to(host, Path(local_dir), remote_root, log=log)
    return remote_root


# ---------------------------------------------------------------------------
# 远程训练
# ---------------------------------------------------------------------------
def start_remote_training(
    host: str,
    remote_dataset: str = "",
    *,
    model: str = "yolo11s.pt",
    epochs: int = 60,
    imgsz: int = 640,
    batch: int = 16,
    name: str = "pcb",
    seed: int = 42,
    val_ratio: float = 0.2,
    save_period: int = 5,
    device: str | None = None,
    log=print,
) -> tuple[bool, str]:
    """在服务器后台启动训练，返回 (是否成功, 日志路径)。"""
    conf = load_conf()
    device = device or conf.get("CUDA_DEVICE", "0")

    log("[远程] 启动前清理旧进程…")
    code, out = run_ssh(
        host,
        f'powershell -NoProfile -ExecutionPolicy Bypass -File '
        f'"{conf["REMOTE_HOME"]}/train_bg.ps1" -Stop',
        timeout=120,
    )
    log("[远程] " + (out.strip()[:200] or "(无输出)"))

    args = (
        f'-Epochs {epochs} -Imgsz {imgsz} -Batch {batch} '
        f'-Device {device} -Name {name} -Model {model} '
        f'-Seed {seed} -ValRatio {val_ratio} -SavePeriod {save_period}'
    )
    cmd = (f'powershell -NoProfile -ExecutionPolicy Bypass -File '
           f'"{conf["REMOTE_HOME"]}/train_bg.ps1" {args}')
    log(f"[远程] 执行：{cmd}")
    code, out = run_ssh(host, cmd, timeout=180)
    log(out.strip())
    if code != 0:
        return False, out

    # 从输出里抓日志路径（输出是 GBK 中文，直接解析可能乱码，
    # 因此改用固定命名规则 + 目录列举来定位最新日志）。
    log_path = ""
    try:
        log_dir = f"{conf['REMOTE_HOME']}/runs/logs"
        cnt, listing = run_ssh(
            host,
            f'powershell -c "Get-ChildItem \'{log_dir}\' -Filter \'train_{name}_*.log\' '
            f'| Sort-Object LastWriteTime | Select-Object -Last 1 | '
            f'ForEach-Object {{ $_.FullName }}"',
            timeout=60,
        )
        for line in listing.strip().splitlines():
            line = line.strip()
            if line and line.lower().endswith(".log"):
                log_path = line
                break
    except Exception:
        pass
    return True, log_path


def ssh_tail_log(host: str, remote_log: str, lines: int = 10) -> str:
    """读取远程日志尾部。"""
    cmd = (f'powershell -c "[Console]::OutputEncoding=[Text.Encoding]::UTF8; '
           f'Get-Content -LiteralPath \'{remote_log}\' -Encoding UTF8 -Tail {lines}"')
    code, out = run_ssh(host, cmd, timeout=60)
    return out


def remote_status(host: str) -> str:
    conf = load_conf()
    cmd = (f'powershell -NoProfile -ExecutionPolicy Bypass -File '
           f'"{conf["REMOTE_HOME"]}/train_bg.ps1" -Status')
    code, out = run_ssh(host, cmd, timeout=120)
    return out


def stop_remote_training(host: str) -> str:
    conf = load_conf()
    cmd = (f'powershell -NoProfile -ExecutionPolicy Bypass -File '
           f'"{conf["REMOTE_HOME"]}/train_bg.ps1" -Stop')
    code, out = run_ssh(host, cmd, timeout=120)
    return out


def pull_result(host: str, remote_path: str, local_path: Path) -> tuple[int, str]:
    return _scp_from(host, remote_path, local_path)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="PCB 远程 GPU 训练（Windows 服务器）")
    ap.add_argument("--check", action="store_true", help="检查服务器连通与 GPU")
    ap.add_argument("--status", action="store_true", help="查看服务器上的训练状态")
    ap.add_argument("--stop", action="store_true", help="停止服务器上的训练")
    ap.add_argument("--dataset", help="本地 YOLO 数据集目录")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--model", default="yolo11s.pt")
    ap.add_argument("--name", default="pcb")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--val-ratio", type=float, default=0.2)
    ap.add_argument("--pull", help="从服务器拉回某文件（远程路径）")
    ap.add_argument("--to", help="拉回到本地路径")
    args = ap.parse_args(argv)

    conf = load_conf()
    host = conf["SSH_HOST"]

    if args.check:
        ok, msg = check_server(host)
        print(("✅ " if ok else "❌ ") + msg)
        return 0 if ok else 1
    if args.status:
        print(remote_status(host))
        return 0
    if args.stop:
        print(stop_remote_training(host))
        return 0
    if args.pull:
        dst = Path(args.to or Path(args.pull).name)
        code, out = pull_result(host, args.pull, dst)
        print(("✅ 已拉回 " if code == 0 else "❌ 拉回失败 ") + str(dst))
        if out.strip():
            print(out.strip()[:400])
        return code
    if args.dataset:
        ds = Path(args.dataset).expanduser().resolve()
        if not ds.is_dir():
            print("❌ 数据集目录不存在：", ds)
            return 1
        print("=== 同步数据集 ===")
        remote_ds = sync_dataset(host, ds)
        print("远程数据集：", remote_ds)
        print("=== 启动训练 ===")
        ok, logpath = start_remote_training(
            host, remote_ds, model=args.model, epochs=args.epochs,
            imgsz=args.imgsz, batch=args.batch, name=args.name,
            seed=args.seed, val_ratio=args.val_ratio,
        )
        print("✅ 已启动" if ok else "❌ 启动失败")
        if logpath:
            print("日志：", logpath)
        return 0 if ok else 1

    ap.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
