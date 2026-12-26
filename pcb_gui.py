#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
PCB 缺陷检测 —— 图形化训练与评估界面
=====================================

功能：
    1. 图形化选择数据集路径（支持任意 YOLO 格式数据集）
    2. 自动检查数据集完整性并预览
    3. 可视化设置训练参数并启动训练（实时日志）
    4. 训练完成后在验证集上评估，输出检出率 / 误检率
    5. 支持加载已有权重单独评估

启动：
    python3 pcb_gui.py
"""

from __future__ import annotations

import queue
import threading
import time
from pathlib import Path

import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from tkinter.scrolledtext import ScrolledText

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_DATASET = BASE_DIR / "datasets" / "deeppcb_converted" / "yolo"

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


class PCBTrainerGUI:
    """主界面。"""

    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("PCB 缺陷检测 —— 训练与评估")
        self.root.geometry("1080x820")
        self.root.minsize(900, 700)

        # 运行状态
        self.log_queue: queue.Queue[str] = queue.Queue()
        self.worker: threading.Thread | None = None
        self.stop_flag = threading.Event()
        self.current_weights: Path | None = None

        # 数据集信息
        self.dataset_dir = tk.StringVar(value=str(DEFAULT_DATASET) if DEFAULT_DATASET.exists() else "")
        self.class_names: list[str] = []

        # 训练参数
        self.model_var = tk.StringVar(value="yolo11s.pt")
        self.epochs_var = tk.IntVar(value=60)
        self.imgsz_var = tk.IntVar(value=640)
        self.batch_var = tk.IntVar(value=16)
        self.device_var = tk.StringVar(value="mps")
        # 算力来源：本机 / 服务器（GPU）
        self.compute_var = tk.StringVar(value="本机")
        self.remote_status_var = tk.StringVar(value="")
        self.val_ratio_var = tk.DoubleVar(value=0.2)
        self.seed_var = tk.IntVar(value=42)
        self.name_var = tk.StringVar(value="pcb")

        # 评估参数
        self.conf_var = tk.DoubleVar(value=0.25)
        self.iou_var = tk.DoubleVar(value=0.5)

        self._build_ui()
        self._poll_log_queue()
        if self.dataset_dir.get():
            self.root.after(300, self.inspect_dataset)

    # ------------------------------------------------------------------ UI
    def _build_ui(self):
        style = ttk.Style()
        try:
            style.theme_use("clam")
        except tk.TclError:
            pass

        # 顶部：数据集选择
        top = ttk.LabelFrame(self.root, text=" 1. 数据集 ", padding=10)
        top.pack(fill="x", padx=12, pady=(12, 6))

        row = ttk.Frame(top)
        row.pack(fill="x")
        ttk.Label(row, text="数据目录：").pack(side="left")
        ttk.Entry(row, textvariable=self.dataset_dir).pack(
            side="left", fill="x", expand=True, padx=(0, 6)
        )
        ttk.Button(row, text="浏览…", command=self.browse_dataset).pack(side="left")
        ttk.Button(row, text="检查数据集", command=self.inspect_dataset).pack(
            side="left", padx=(6, 0)
        )

        self.dataset_info = ttk.Label(
            top, text="尚未选择数据集", foreground="#666", wraplength=1000, justify="left"
        )
        self.dataset_info.pack(fill="x", pady=(6, 0))

        # 中部：参数区（左右分栏）
        mid = ttk.Frame(self.root)
        mid.pack(fill="x", padx=12, pady=6)

        train_box = ttk.LabelFrame(mid, text=" 2. 训练参数 ", padding=10)
        train_box.pack(side="left", fill="both", expand=True, padx=(0, 6))

        self._param_row(train_box, 0, "基础模型：", ttk.Combobox(
            train_box, textvariable=self.model_var, width=16,
            values=["yolo11n.pt", "yolo11s.pt", "yolo11m.pt", "yolov8n.pt", "yolov8s.pt"]))
        self._param_row(train_box, 1, "训练轮数：", ttk.Spinbox(
            train_box, from_=1, to=1000, textvariable=self.epochs_var, width=16))
        self._param_row(train_box, 2, "图像尺寸：", ttk.Combobox(
            train_box, textvariable=self.imgsz_var, width=16, values=[320, 416, 512, 640, 800, 1024]))
        self._param_row(train_box, 3, "批大小：", ttk.Spinbox(
            train_box, from_=1, to=128, textvariable=self.batch_var, width=16))
        self._param_row(train_box, 4, "设备：", ttk.Combobox(
            train_box, textvariable=self.device_var, width=16, values=["mps", "cpu", "0"]))

        # 算力来源：本机（MPS/CPU） 或 服务器（GPU）
        ttk.Label(train_box, text="算力来源：", anchor="w").grid(row=5, column=0, sticky="w", pady=3)
        comp_frame = ttk.Frame(train_box)
        comp_frame.grid(row=5, column=1, sticky="ew", pady=3)
        ttk.Combobox(comp_frame, textvariable=self.compute_var, width=14, state="readonly",
                     values=["本机", "服务器（GPU）"]).pack(side="left")
        ttk.Button(comp_frame, text="检查服务器", command=self.check_remote,
                   width=10).pack(side="left", padx=(6, 0))
        ttk.Label(comp_frame, textvariable=self.remote_status_var,
                  foreground="#1a6").pack(side="left", padx=(8, 0))

        self._param_row(train_box, 6, "验证集占比：", ttk.Spinbox(
            train_box, from_=0.05, to=0.5, increment=0.05, textvariable=self.val_ratio_var, width=16))
        self._param_row(train_box, 7, "随机种子：", ttk.Spinbox(
            train_box, from_=0, to=99999, textvariable=self.seed_var, width=16))
        self._param_row(train_box, 8, "运行名称：", ttk.Entry(
            train_box, textvariable=self.name_var, width=18))

        eval_box = ttk.LabelFrame(mid, text=" 3. 评估参数 ", padding=10)
        eval_box.pack(side="left", fill="both", expand=True, padx=(6, 0))

        self._param_row(eval_box, 0, "置信度阈值：", ttk.Spinbox(
            eval_box, from_=0.01, to=0.99, increment=0.05, textvariable=self.conf_var, width=16))
        self._param_row(eval_box, 1, "匹配 IoU：", ttk.Spinbox(
            eval_box, from_=0.1, to=0.95, increment=0.05, textvariable=self.iou_var, width=16))

        ttk.Label(eval_box, text="权重文件：", anchor="w").grid(row=2, column=0, sticky="w", pady=3)
        wf = ttk.Frame(eval_box)
        wf.grid(row=2, column=1, sticky="ew", pady=3)
        self.weights_var = tk.StringVar(value="自动使用最佳权重")
        ttk.Entry(wf, textvariable=self.weights_var, width=22, state="readonly").pack(side="left")
        ttk.Button(wf, text="选择", width=6, command=self.browse_weights).pack(side="left", padx=(4, 0))
        eval_box.columnconfigure(1, weight=1)

        # 按钮区
        btns = ttk.Frame(self.root)
        btns.pack(fill="x", padx=12, pady=(4, 6))

        self.btn_train = ttk.Button(btns, text="▶ 开始训练", command=self.start_training)
        self.btn_train.pack(side="left", ipadx=10, ipady=4)
        self.btn_eval = ttk.Button(btns, text="✔ 开始评估", command=self.start_evaluation)
        self.btn_eval.pack(side="left", ipadx=10, ipady=4, padx=(8, 0))
        self.btn_stop = ttk.Button(btns, text="■ 停止", command=self.stop_task, state="disabled")
        self.btn_stop.pack(side="left", ipadx=10, ipady=4, padx=(8, 0))
        ttk.Button(btns, text="清空日志", command=self.clear_log).pack(side="right", ipadx=6)

        self.status_var = tk.StringVar(value="就绪")
        ttk.Label(btns, textvariable=self.status_var, foreground="#1a6").pack(side="right", padx=12)

        # 底部：日志
        log_box = ttk.LabelFrame(self.root, text=" 4. 运行日志 ", padding=6)
        log_box.pack(fill="both", expand=True, padx=12, pady=(0, 12))
        self.log_text = ScrolledText(log_box, height=20, wrap="word", font=("Menlo", 10))
        self.log_text.pack(fill="both", expand=True)
        self.log_text.configure(state="disabled")

    def _param_row(self, parent, row, label, widget):
        ttk.Label(parent, text=label, anchor="w").grid(row=row, column=0, sticky="w", pady=3)
        widget.grid(row=row, column=1, sticky="ew", pady=3)
        parent.columnconfigure(1, weight=1)
        return widget

    # ------------------------------------------------------------- 日志系统
    def log(self, msg: str):
        self.log_queue.put(msg)

    def _poll_log_queue(self):
        try:
            while True:
                msg = self.log_queue.get_nowait()
                self.log_text.configure(state="normal")
                self.log_text.insert("end", msg + "\n")
                self.log_text.see("end")
                self.log_text.configure(state="disabled")
        except queue.Empty:
            pass
        self.root.after(100, self._poll_log_queue)

    def clear_log(self):
        self.log_text.configure(state="normal")
        self.log_text.delete("1.0", "end")
        self.log_text.configure(state="disabled")

    def set_status(self, text: str):
        self.status_var.set(text)

    # ------------------------------------------------------------- 数据集
    def browse_dataset(self):
        path = filedialog.askdirectory(title="选择 YOLO 数据集目录（需包含 images/ 与 labels/）")
        if path:
            self.dataset_dir.set(path)
            self.inspect_dataset()

    def _find_subdirs(self, root: Path) -> tuple[Path, Path] | None:
        """在给定目录下定位 images 与 labels 子目录。"""
        candidates = [root]
        # 兼容 yolo/ 子目录结构
        for sub in ("yolo",):
            if (root / sub).is_dir():
                candidates.append(root / sub)
        for base in candidates:
            img = lbl = None
            for name in ("images", "train/images", "dataset/images"):
                if (base / name).is_dir():
                    img = base / name
                    break
            for name in ("labels", "train/labels", "dataset/labels"):
                if (base / name).is_dir():
                    lbl = base / name
                    break
            if img and lbl:
                return img, lbl
        return None

    def inspect_dataset(self):
        path = Path(self.dataset_dir.get().strip())
        if not path.exists():
            self.dataset_info.configure(text="目录不存在：" + str(path), foreground="#c00")
            return
        found = self._find_subdirs(path)
        if not found:
            self.dataset_info.configure(
                text="未找到 images/ 与 labels/ 子目录，请检查数据集结构", foreground="#c00")
            return
        img_dir, lbl_dir = found
        images = {p.stem for p in img_dir.iterdir() if p.suffix.lower() in IMG_EXTS}
        labels = {p.stem for p in lbl_dir.glob("*.txt")}
        common = images & labels

        names = self._read_class_names(path)
        self.class_names = names

        info = (
            f"图片 {len(images)} 张，标注 {len(labels)} 个，有效配对 {len(common)} 组"
            f"（缺标注 {len(images - labels)}，缺图片 {len(labels - images)}）"
        )
        if names:
            info += f"\n类别数 {len(names)}：{', '.join(names)}"
        else:
            info += "\n未找到 data.yaml，类别名将从标注推断"

        color = "#1a6" if common else "#c00"
        if not common:
            info = "没有任何有效配对！\n" + info
        self.dataset_info.configure(text=info, foreground=color)
        self.log(f"[数据集] {img_dir.parent}")
        self.log(f"[数据集] {info}")

    def _read_class_names(self, root: Path) -> list[str]:
        """从 data.yaml 读取类别名，找不到则从标注推断编号。"""
        try:
            import yaml  # 可能未安装，回退到简单解析
        except ImportError:
            yaml = None

        for cand in (root / "data.yaml", root / "yolo" / "data.yaml"):
            if cand.exists():
                try:
                    if yaml:
                        data = yaml.safe_load(cand.read_text(encoding="utf-8"))
                    else:
                        data = self._minimal_yaml(cand)
                    names = data.get("names", [])
                    if isinstance(names, dict):
                        names = [names[k] for k in sorted(names)]
                    if names:
                        return [str(n) for n in names]
                except Exception:
                    pass

        # 从标注文件推断最大类别号
        found = self._find_subdirs(root)
        if found:
            _, lbl_dir = found
            max_id = -1
            for f in list(lbl_dir.glob("*.txt"))[:200]:
                for line in f.read_text(errors="ignore").splitlines():
                    parts = line.split()
                    if parts:
                        try:
                            max_id = max(max_id, int(float(parts[0])))
                        except ValueError:
                            pass
            if max_id >= 0:
                return [f"class{i}" for i in range(max_id + 1)]
        return []

    @staticmethod
    def _minimal_yaml(path: Path) -> dict:
        """无 PyYAML 时的极简解析：仅提取 names 列表。"""
        text = path.read_text(encoding="utf-8", errors="ignore")
        out: dict = {}
        for line in text.splitlines():
            line = line.strip()
            if line.startswith("names:"):
                content = line.split(":", 1)[1].strip()
                if content.startswith("["):
                    items = [x.strip().strip("'\"") for x in content.strip("[]").split(",")]
                    out["names"] = [x for x in items if x]
                elif not content:
                    # 后续缩进列表
                    pass
        # 处理多行 names 列表
        if "names" not in out:
            in_names = False
            items = []
            for line in text.splitlines():
                s = line.rstrip()
                if s.strip().startswith("names:"):
                    in_names = True
                    rest = s.split(":", 1)[1].strip()
                    if rest.startswith("["):
                        vals = [x.strip().strip("'\"") for x in rest.strip("[]").split(",")]
                        items.extend([x for x in vals if x])
                    continue
                if in_names:
                    if s.startswith((" ", "\t", "-")) and s.strip():
                        it = s.strip().lstrip("-").strip().strip("'\"")
                        if it:
                            items.append(it)
                    else:
                        break
            if items:
                out["names"] = items
        return out

    # ------------------------------------------------------------- 权重
    def browse_weights(self):
        path = filedialog.askopenfilename(
            title="选择权重文件", filetypes=[("PyTorch 权重", "*.pt"), ("所有文件", "*.*")])
        if path:
            self.weights_var.set(path)
            self.current_weights = Path(path)
            self.log(f"[权重] 已选择：{path}")

    def _resolve_weights(self) -> Path | None:
        if self.current_weights and self.current_weights.exists():
            return self.current_weights
        candidate = BASE_DIR / "runs" / "detect" / self.name_var.get().strip() / "weights" / "best.pt"
        return candidate if candidate.exists() else None

    # ------------------------------------------------------------- 训练
    def start_training(self):
        if not self._guard_idle():
            return
        path = Path(self.dataset_dir.get().strip())
        if not path.exists():
            messagebox.showerror("错误", "数据集目录不存在")
            return
        found = self._find_subdirs(path)
        if not found:
            messagebox.showerror("错误", "未找到 images/ 与 labels/ 子目录")
            return
        if not self.class_names:
            messagebox.showerror("错误", "无法读取类别信息，请检查 data.yaml")
            return

        self.stop_flag.clear()
        self._set_running(True)
        self.set_status("训练中…")

        params = dict(
            dataset=path,
            img_dir=found[0],
            lbl_dir=found[1],
            class_names=self.class_names,
            model=self.model_var.get().strip(),
            epochs=int(self.epochs_var.get()),
            imgsz=int(self.imgsz_var.get()),
            batch=int(self.batch_var.get()),
            device=self.device_var.get().strip(),
            val_ratio=float(self.val_ratio_var.get()),
            seed=int(self.seed_var.get()),
            name=self.name_var.get().strip() or "pcb",
            # 评估参数一并在此处（主线程）读取，供训练后自动评估使用
            conf=float(self.conf_var.get()),
            iou=float(self.iou_var.get()),
        )

        use_remote = self.compute_var.get().startswith("服务器")
        self.log("\n" + "=" * 60)
        self.log("开始训练 —— 算力来源：%s" % ("服务器（GPU）" if use_remote else "本机"))
        self.log("=" * 60)

        target = self._remote_train_worker if use_remote else self._train_worker
        self.worker = threading.Thread(target=target, args=(params,), daemon=True)
        self.worker.start()

    # --------------------------------------------------------- 远程算力
    def check_remote(self):
        """检查服务器连通性与 GPU 可用性（不阻塞 UI）。"""
        self.remote_status_var.set("检查中…")
        threading.Thread(target=self._check_remote_worker, daemon=True).start()

    def _check_remote_worker(self):
        try:
            import remote_train

            ok, msg = remote_train.check_server()
            self.log(f"[服务器] {'✅ ' if ok else '❌ '}{msg}")
            self._ui(lambda: self.remote_status_var.set(
                ("✅ " + msg.split("（")[0]) if ok else "❌ 不可用"))
        except Exception as exc:  # noqa: BLE001
            self.log(f"[服务器] 检查失败：{exc}")
            self._ui(lambda: self.remote_status_var.set("❌ 检查失败"))

    def _remote_train_worker(self, p: dict):
        """在服务器 GPU 上训练：同步数据 → 远程训练 → 轮询日志 → 拉回权重。"""
        try:
            import remote_train

            # 1) 检查服务器
            self.log("[远程] 检查服务器与 GPU…")
            ok, msg = remote_train.check_server()
            self.log(f"[远程] {msg}")
            if not ok:
                raise RuntimeError("服务器 GPU 不可用，请检查连接后重试")

            # 2) 同步数据集
            self.log(f"[远程] 同步数据集 {p['dataset']} → 服务器…")
            remote_ds = remote_train.sync_dataset(
                remote_train.load_conf()["SSH_HOST"], p["dataset"], log=self.log)
            self.log(f"[远程] 数据集已同步至：{remote_ds}")

            if self.stop_flag.is_set():
                raise RuntimeError("用户已停止")

            # 3) 启动远程训练（后台，脱离 SSH 会话）
            self.log("[远程] 在服务器后台启动训练…")
            ok, log_path = remote_train.start_remote_training(
                remote_train.load_conf()["SSH_HOST"], remote_ds,
                model=p["model"], epochs=p["epochs"], imgsz=p["imgsz"],
                batch=p["batch"], name=p["name"], seed=p["seed"],
                val_ratio=p["val_ratio"], log=self.log,
            )
            if not ok:
                raise RuntimeError("远程训练启动失败，详见日志")

            self.log(f"[远程] 训练已启动，日志：{log_path or '(未知)'}")
            self.log("[远程] 正在跟踪训练进度…")

            # 4) 轮询远程日志
            host = remote_train.load_conf()["SSH_HOST"]
            seen = 0
            idle = 0
            while True:
                if self.stop_flag.is_set():
                    self.log("[远程] 收到停止请求，正在停止服务器训练…")
                    remote_train.stop_remote_training(host)
                    return
                tail = remote_train.ssh_tail_log(host, log_path, lines=20) if log_path else ""
                if tail:
                    lines = tail.splitlines()
                    # 只输出新的行（粗略以行数增长判断）
                    if len(lines) > seen:
                        for line in lines[seen:]:
                            self.log(line)
                        seen = len(lines)
                        idle = 0
                    else:
                        idle += 1
                # 检查是否已结束
                code, out = remote_train.run_ssh(
                    host, f'powershell -c "Get-Process python* -ErrorAction SilentlyContinue '
                          f'| Where-Object {{$_.Path -like \'*pcb-defect-detection*\'}} '
                          f'| Measure-Object | Select-Object -ExpandProperty Count"', timeout=60)
                running = out.strip().splitlines()[-1].strip() if out.strip() else "0"
                if running in ("0", ""):
                    self.log("[远程] 训练进程已结束")
                    break
                time.sleep(10)

            # 5) 拉回权重
            self.log("[远程] 拉回训练结果…")
            local_best = BASE_DIR / "runs" / "detect" / p["name"] / "weights" / "best.pt"
            remote_best = f"{remote_train.load_conf()['REMOTE_HOME']}/runs/detect/{p['name']}/weights/best.pt"
            code, out = remote_train.pull_result(host, remote_best, local_best)
            if code == 0:
                self.current_weights = local_best
                self.log(f"[远程] 已拉回最佳权重：{local_best}")
            else:
                self.log(f"[远程] 拉回权重失败：{out[:200]}")

            self._ui(lambda: self.set_status("远程训练完成"))
        except Exception as exc:  # noqa: BLE001
            self.log(f"[错误] 远程训练失败：{exc}")
        finally:
            self._ui(self._finish_task)

    def _train_worker(self, p: dict):
        try:
            import random
            import shutil

            import torch
            from ultralytics import YOLO, settings

            runs_dir = BASE_DIR / "runs"
            try:
                settings.update({"runs_dir": str(runs_dir)})
            except Exception:
                pass

            # 1) 划分
            self.log("[步骤] 生成 train/val 划分…")
            img_dir, lbl_dir = p["img_dir"], p["lbl_dir"]
            stems = sorted(
                {q.stem for q in img_dir.iterdir() if q.suffix.lower() in IMG_EXTS}
                & {q.stem for q in lbl_dir.glob("*.txt")}
            )
            if not stems:
                raise RuntimeError("没有有效的图片-标注配对")

            random.seed(p["seed"])
            random.shuffle(stems)
            n_val = max(1, int(len(stems) * p["val_ratio"]))
            val, train = stems[:n_val], stems[n_val:]

            split_dir = p["dataset"] / "gui_split"
            if split_dir.exists():
                shutil.rmtree(split_dir)
            for name, subset in (("train", train), ("val", val)):
                (split_dir / name / "images").mkdir(parents=True)
                (split_dir / name / "labels").mkdir(parents=True)
                for s in subset:
                    src_img = next(
                        (img_dir / f"{s}{e}" for e in IMG_EXTS if (img_dir / f"{s}{e}").exists()), None)
                    if src_img:
                        shutil.copyfile(src_img, split_dir / name / "images" / src_img.name)
                    shutil.copyfile(lbl_dir / f"{s}.txt", split_dir / name / "labels" / f"{s}.txt")
            self.log(f"[划分] 训练 {len(train)} 组 / 验证 {len(val)} 组 → {split_dir}")

            # 2) data.yaml
            names_str = "[" + ", ".join(f"'{n}'" for n in p["class_names"]) + "]"
            yaml_path = split_dir / "data.yaml"
            yaml_path.write_text(
                f"path: {split_dir.resolve()}\n"
                "train: train/images\nval: val/images\n"
                f"nc: {len(p['class_names'])}\nnames: {names_str}\n",
                encoding="utf-8",
            )
            self.log(f"[配置] 已生成 {yaml_path}")

            if self.stop_flag.is_set():
                raise RuntimeError("用户已停止")

            # 3) 训练
            self.log(f"[训练] 基础模型 {p['model']}，epochs={p['epochs']}，imgsz={p['imgsz']}，"
                     f"batch={p['batch']}，device={p['device']}")
            model = YOLO(p["model"])
            model.train(
                data=str(yaml_path),
                epochs=p["epochs"],
                imgsz=p["imgsz"],
                batch=p["batch"],
                device=p["device"],
                project=str(runs_dir / "detect"),
                name=p["name"],
                exist_ok=True,
                seed=p["seed"],
                patience=max(10, p["epochs"] // 3),
                save_period=5,
                plots=True,
                verbose=True,
            )

            best = runs_dir / "detect" / p["name"] / "weights" / "best.pt"
            self.current_weights = best if best.exists() else None
            self.log(f"[训练] 完成，最佳权重：{best}")

            if self.stop_flag.is_set():
                raise RuntimeError("用户已停止")

            # 4) 自动评估（合并评估参数，避免 worker 触碰 tkinter 变量）
            self.log("\n[评估] 开始在验证集上评估…")
            self._evaluate_worker(best, yaml_path, split_dir, p, auto=True)

        except Exception as exc:  # noqa: BLE001
            self.log(f"[错误] {exc}")
            self.log("[提示] 训练中断。若为显存/内存不足，可减小 batch 或 imgsz 后重试。")
        finally:
            # UI 更新必须回到主线程
            self._ui(self._finish_task)

    # ------------------------------------------------------------- 评估
    def start_evaluation(self):
        if not self._guard_idle():
            return
        weights = self._resolve_weights()
        if not weights or not weights.exists():
            messagebox.showerror("错误", "未找到权重文件，请先训练或手动选择")
            return
        path = Path(self.dataset_dir.get().strip())
        found = self._find_subdirs(path)
        if not found:
            messagebox.showerror("错误", "未找到数据集 images/ 与 labels/")
            return

        self.stop_flag.clear()
        self._set_running(True)
        self.set_status("评估中…")
        self.log("\n" + "=" * 60)
        self.log(f"开始评估：{weights}")
        self.log("=" * 60)

        # 优先用已有的 gui_split/val，否则退回到全部图片评估
        split_val_img = path / "gui_split" / "val" / "images"
        split_val_lbl = path / "gui_split" / "val" / "labels"
        if split_val_img.exists():
            img_dir, lbl_dir = split_val_img, split_val_lbl
        else:
            img_dir, lbl_dir = found
            self.log("[提示] 未找到 train/val 划分，将在全部图片上评估（含训练集，指标偏乐观）")

        p = dict(conf=float(self.conf_var.get()), iou=float(self.iou_var.get()),
                 device=self.device_var.get().strip())
        self.worker = threading.Thread(
            target=self._evaluate_worker, args=(weights, None, None, p, False, img_dir, lbl_dir),
            daemon=True)
        self.worker.start()

    def _evaluate_worker(self, weights: Path, yaml_path, split_dir, p, auto,
                         img_dir=None, lbl_dir=None):
        try:
            import cv2
            from ultralytics import YOLO

            if img_dir is None:
                img_dir = split_dir / "val" / "images"
                lbl_dir = split_dir / "val" / "labels"

            # 注意：worker 运行在子线程，绝不能访问 tkinter 变量。
            # 所有参数必须在主线程取好后通过 p 传入。
            conf = float(p["conf"])
            iou_thr = float(p["iou"])
            device = str(p["device"])

            model = YOLO(str(weights))
            names = model.names if isinstance(model.names, dict) else \
                {i: n for i, n in enumerate(model.names)}

            images = sorted(img_dir.glob("*.jpg")) + sorted(img_dir.glob("*.png"))
            self.log(f"[评估] 共 {len(images)} 张，conf={conf}，iou={iou_thr}")

            TP = FP = FN = 0
            per_class = {i: [0, 0, 0] for i in names}

            for idx, ip in enumerate(images, 1):
                if self.stop_flag.is_set():
                    self.log("[评估] 已停止")
                    return
                img = cv2.imread(str(ip))
                if img is None:
                    continue
                h, w = img.shape[:2]

                # 真值
                gts = []
                lf = lbl_dir / f"{ip.stem}.txt"
                if lf.exists():
                    for line in lf.read_text().splitlines():
                        parts = line.split()
                        if len(parts) < 5:
                            continue
                        c = int(float(parts[0]))
                        cx, cy, bw, bh = map(float, parts[1:5])
                        gts.append([c, (cx - bw / 2) * w, (cy - bh / 2) * h,
                                    (cx + bw / 2) * w, (cy + bh / 2) * h])

                res = model.predict(source=str(ip), conf=conf, device=device, verbose=False)[0]
                preds = []
                if res.boxes is not None and len(res.boxes) > 0:
                    xyxy = res.boxes.xyxy.cpu().numpy()
                    cls = res.boxes.cls.cpu().numpy().astype(int)
                    cf = res.boxes.conf.cpu().numpy()
                    for i in range(len(xyxy)):
                        preds.append([int(cls[i]), float(cf[i]), *map(float, xyxy[i])])

                matched = set()
                for pr in sorted(preds, key=lambda z: -z[1]):
                    pc, pb = pr[0], pr[2:6]
                    bi, bj = 0.0, -1
                    for j, g in enumerate(gts):
                        if j in matched or g[0] != pc:
                            continue
                        v = self._iou(pb, g[1:5])
                        if v > bi:
                            bi, bj = v, j
                    if bi >= iou_thr and bj >= 0:
                        matched.add(bj)
                        TP += 1
                        per_class.setdefault(pc, [0, 0, 0])[0] += 1
                    else:
                        FP += 1
                        per_class.setdefault(pc, [0, 0, 0])[1] += 1
                for j, g in enumerate(gts):
                    if j not in matched:
                        FN += 1
                        per_class.setdefault(g[0], [0, 0, 0])[2] += 1

                if idx % 50 == 0:
                    self.log(f"  已处理 {idx}/{len(images)} …")

            gt_total = TP + FN
            pred_total = TP + FP

            def r(a, b):
                return (a / b * 100) if b else 0.0

            self.log("\n" + "-" * 60)
            self.log("评估结果")
            self.log("-" * 60)
            self.log(f"真实缺陷框 {gt_total}，预测框 {pred_total}")
            self.log(f"  TP 正确检出 {TP}   FP 误检 {FP}   FN 漏检 {FN}")
            self.log(f"检出率 (Recall)   : {r(TP, gt_total):.2f}%")
            self.log(f"误检率 (FPR)      : {r(FP, pred_total):.2f}%")
            self.log(f"精确率 (Precision): {r(TP, pred_total):.2f}%")
            self.log(f"漏检率            : {r(FN, gt_total):.2f}%")
            self.log(f"F1                : {r(2 * TP, 2 * TP + FP + FN):.2f}%")
            self.log("\n逐类：")
            self.log(f"  {'类别':<14}{'GT':>6}{'TP':>6}{'FP':>6}{'FN':>6}{'检出率':>9}{'误检率':>9}")
            for i in sorted(names):
                tp, fp, fn = per_class.get(i, [0, 0, 0])
                self.log(f"  {str(names[i]):<14}{tp + fn:>6}{tp:>6}{fp:>6}{fn:>6}"
                         f"{r(tp, tp + fn):>8.2f}%{r(fp, tp + fp):>8.2f}%")
            self.log("-" * 60)
            self._ui(lambda: self.set_status("评估完成"))

        except Exception as exc:  # noqa: BLE001
            self.log(f"[错误] 评估失败：{exc}")
        finally:
            self._ui(self._finish_task)

    @staticmethod
    def _iou(a, b) -> float:
        ax1, ay1, ax2, ay2 = a
        bx1, by1, bx2, by2 = b
        ix1, iy1 = max(ax1, bx1), max(ay1, by1)
        ix2, iy2 = min(ax2, bx2), min(ay2, by2)
        iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
        inter = iw * ih
        aa = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
        ab = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
        u = aa + ab - inter
        return inter / u if u > 0 else 0.0

    # ------------------------------------------------------------- 状态控制
    def _ui(self, fn):
        """把 UI 操作调度回主线程执行（worker 线程安全）。"""
        try:
            self.root.after(0, fn)
        except Exception:
            pass

    def _finish_task(self):
        """任务结束后恢复按钮状态与状态栏（必须在主线程调用）。"""
        self._set_running(False)
        self.set_status("就绪")

    def _guard_idle(self) -> bool:
        if self.worker and self.worker.is_alive():
            messagebox.showwarning("提示", "当前有任务正在运行，请等待完成或点击停止")
            return False
        return True

    def _set_running(self, running: bool):
        state = "disabled" if running else "normal"
        self.btn_train.configure(state=state)
        self.btn_eval.configure(state=state)
        self.btn_stop.configure(state="normal" if running else "disabled")

    def stop_task(self):
        self.stop_flag.set()
        self.log("[停止] 已发出停止请求，将在当前步骤结束后退出…")
        self.set_status("正在停止…")


def main():
    root = tk.Tk()
    app = PCBTrainerGUI(root)
    app.log("欢迎使用 PCB 缺陷检测训练与评估界面")
    app.log("提示：先选择数据集目录，检查无误后点击「开始训练」。")
    root.mainloop()


if __name__ == "__main__":
    main()
