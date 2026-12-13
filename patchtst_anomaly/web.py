"""本地 Web Dashboard：在浏览器里调参、跑 demo、看指标/图/报警/报告。

设计要点
--------
* **服务本身不依赖 torch**：它只负责准备配置、拉起一个子进程
  （``python -m patchtst_anomaly.cli demo ...``）并流式展示日志；
* 因此可以让「没有 torch 的 Python」跑这个服务，再在页面上选择「有 torch 的 Python」；
* 训练产物复用 CLI 的 ``runs/<name>/`` 目录，网页只是读取并展示；
* 启动：``python -m patchtst_anomaly web``（或 ``python -m patchtst_anomaly.web``）。
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import traceback
import webbrowser
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import parse_qs, unquote, urlparse

from .config import load_config, save_config
from .markdown_lite import render_markdown

ROOT = Path(__file__).resolve().parents[1]
WEBUI = Path(__file__).resolve().parent / "webui"
RUNS_DIR = ROOT / "runs"
HOST = "127.0.0.1"
PORT = 8765

PLOT_INFO: List[Tuple[str, str, str]] = [
    ("overview", "总览", "原始序列 + 逐通道分数热力图 + 聚合分数/阈值"),
    ("anomaly_cases", "异常样本", "按异常时长挑出的样例，左边信号、右边分数"),
    ("score_distribution", "分数分布", "正常点 vs 异常点，以及阈值切在哪里"),
    ("training_curves", "训练曲线", "训练/验证重构损失、学习率、耗时"),
    ("embeddings_pca", "Embedding", "patch embedding 的 PCA 投影"),
]
PLOT_NAMES = [p[0] for p in PLOT_INFO]

ALLOWED_FILES = {
    "report.md",
    "predictions.csv",
    "summary.json",
    "metrics.json",
    "alerts.json",
    "analysis.json",
    "config.yaml",
    "config.json",
    "scores.npz",
    "checkpoints/final.pt",
    "checkpoints/best.pt",
    "checkpoints/model_scripted.pt",
}

PRESETS: Dict[str, Dict[str, Any]] = {
    "quick": {
        "label": "快速预览",
        "desc": "5 通道 · 小模型 · 8 epochs",
        "eta": "约 40 秒（CPU）",
        "overrides": {
            "data.n_channels": 5,
            "data.length_train": 4320,
            "data.length_val": 1440,
            "data.length_test": 7200,
            "data.context_len": 192,
            "data.seasonal_periods": [1440],
            "data.seasonal_harmonics": [3],
            "data.anomaly_rate": 0.04,
            "data.min_anomalies": 6,
            "data.max_anomalies": 10,
            "model.patch_len": 16,
            "model.patch_stride": 8,
            "model.d_model": 64,
            "model.n_heads": 4,
            "model.n_layers": 2,
            "model.d_ff": 128,
            "model.dropout": 0.05,
            "train.epochs": 8,
            "train.batch_size": 64,
            "train.lr": 2e-3,
            "train.early_stopping_patience": 4,
            "score.stride": 32,
            "score.smooth_window": 3,
            "score.threshold_quantile": 0.99,
            "output.save_embeddings": False,
        },
    },
    "standard": {
        "label": "标准 demo",
        "desc": "8 通道 · 默认模型 · 18 epochs",
        "eta": "约 2 分钟（CPU）",
        "overrides": {
            "train.epochs": 18,
            "train.early_stopping_patience": 6,
        },
    },
    "deep": {
        "label": "更高精度",
        "desc": "8 通道 · 更大模型 · 40 epochs",
        "eta": "约 6~12 分钟（CPU）",
        "overrides": {
            "model.d_model": 192,
            "model.n_heads": 8,
            "model.n_layers": 4,
            "model.d_ff": 384,
            "train.epochs": 40,
            "train.early_stopping_patience": 8,
        },
    },
}


# --------------------------------------------------------------------------- #
# 小工具
# --------------------------------------------------------------------------- #
def _read_json(path: Path) -> Any:
    try:
        with path.open("r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:  # noqa: BLE001
        return None


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)


def _safe_name(name: str) -> bool:
    return bool(re.fullmatch(r"[A-Za-z0-9_.\-]{1,80}", name or ""))


def _now_tag() -> str:
    return time.strftime("web_%Y%m%d_%H%M%S")


def _fmt_secs(seconds: float) -> str:
    if seconds < 60:
        return f"{seconds:.0f}s"
    return f"{seconds / 60:.1f}min"


# --------------------------------------------------------------------------- #
# Python 解释器探测
# --------------------------------------------------------------------------- #
@dataclass
class PyInfo:
    path: str
    version: str = ""
    torch: Optional[str] = None
    cuda: Optional[bool] = None
    ok: bool = False
    error: str = ""
    checked_at: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "path": self.path,
            "version": self.version,
            "torch": self.torch,
            "cuda": bool(self.cuda) if self.cuda is not None else None,
            "ok": bool(self.ok and self.torch),
            "error": self.error,
        }


_PY_CACHE: Dict[str, PyInfo] = {}
_PY_LOCK = threading.Lock()
_PY_TTL = 600.0

_PROBE_CODE = (
    "import json, sys\n"
    "info = {'version': sys.version.split()[0]}\n"
    "try:\n"
    "    import torch\n"
    "    info['torch'] = torch.__version__\n"
    "    try:\n"
    "        info['cuda'] = bool(torch.cuda.is_available())\n"
    "    except Exception:\n"
    "        info['cuda'] = None\n"
    "except Exception as exc:\n"
    "    info['torch'] = None\n"
    "    info['error'] = f'{type(exc).__name__}: {exc}'\n"
    "print(json.dumps(info))\n"
)


def discover_pythons() -> List[str]:
    cands: List[str] = []
    env = os.environ.get("PATCHTST_PYTHON")
    if env:
        cands.append(env)
    cands.append(sys.executable)
    for name in ("python", "python3", "python.exe"):
        found = shutil.which(name)
        if found:
            cands.append(found)
    if os.name == "nt":
        patterns = [
            os.path.expanduser("~/AppData/Local/Programs/Python/Python3*/python.exe"),
            r"C:\ProgramData\miniconda3\python.exe",
            r"C:\ProgramData\anaconda3\python.exe",
            r"D:\Softwares\miniconda3\python.exe",
            r"D:\Softwares\anaconda3\python.exe",
        ]
        for pattern in patterns:
            cands.extend(glob.glob(pattern))
    out: List[str] = []
    seen = set()
    for path in cands:
        try:
            norm = os.path.normcase(os.path.abspath(path))
        except Exception:  # noqa: BLE001
            continue
        if norm in seen or not os.path.isfile(path):
            continue
        seen.add(norm)
        out.append(os.path.abspath(path))
    return out


def probe_python(path: str, refresh: bool = False, timeout: float = 90.0) -> PyInfo:
    key = os.path.normcase(os.path.abspath(path))
    with _PY_LOCK:
        cached = _PY_CACHE.get(key)
        if cached and not refresh and time.time() - cached.checked_at < _PY_TTL:
            return cached
    info = PyInfo(path=path, checked_at=time.time())
    if not os.path.isfile(path):
        info.error = "文件不存在"
        with _PY_LOCK:
            _PY_CACHE[key] = info
        return info
    try:
        proc = subprocess.run(
            [path, "-c", _PROBE_CODE],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
            creationflags=_NO_WINDOW,
        )
        payload = json.loads((proc.stdout or "").strip().splitlines()[-1])
        info.version = str(payload.get("version", ""))
        info.torch = payload.get("torch")
        info.cuda = payload.get("cuda")
        info.error = str(payload.get("error", "") or "")
        info.ok = bool(info.torch)
    except subprocess.TimeoutExpired:
        info.error = "探测超时（torch 太慢或环境异常）"
    except Exception as exc:  # noqa: BLE001
        info.error = f"{type(exc).__name__}: {exc}"
    with _PY_LOCK:
        _PY_CACHE[key] = info
    return info


_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0


def probe_many(paths: List[str], refresh: bool = False) -> List[PyInfo]:
    """并行探测多个解释器（torch 导入较慢，串行会让页面等太久）。"""
    paths = list(dict.fromkeys(paths))
    if not paths:
        return []
    with ThreadPoolExecutor(max_workers=min(4, len(paths))) as pool:
        return list(pool.map(lambda p: probe_python(p, refresh=refresh), paths))


# --------------------------------------------------------------------------- #
# 任务
# --------------------------------------------------------------------------- #
@dataclass
class Job:
    id: str
    run_name: str
    python: str
    preset: str
    params: Dict[str, Any]
    status: str = "running"          # running / done / error / cancelled
    stage: str = "准备中"
    progress: float = 0.0
    lines: List[str] = field(default_factory=list)
    error: str = ""
    result: Optional[Dict[str, Any]] = None
    created: float = field(default_factory=time.time)
    finished: Optional[float] = None
    cancelled: bool = False
    process: Optional[subprocess.Popen] = field(default=None, repr=False)
    lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def add_line(self, line: str) -> None:
        line = line.replace("\r", "").rstrip()
        if not line:
            return
        if len(line) > 600:
            line = line[:600] + " …"
        with self.lock:
            self.lines.append(line)
            if len(self.lines) > 20000:
                self.lines = self.lines[-20000:]
            self._advance(line)

    def _advance(self, line: str) -> None:
        if "[data]" in line:
            self.stage, self.progress = "生成数据", 0.05
        elif "[model]" in line:
            self.stage, self.progress = "构建模型", 0.10
        else:
            match = re.search(r"\[train\] epoch\s+(\d+)/(\d+)", line)
            if match:
                epoch, total = int(match.group(1)), max(1, int(match.group(2)))
                self.stage = f"训练 {epoch}/{total}"
                self.progress = 0.12 + 0.70 * min(1.0, epoch / total)
            elif "[train] done" in line:
                self.stage, self.progress = "加载最优权重", 0.84
            elif "calibrating" in line:
                self.stage, self.progress = "校准误差分布", 0.86
            elif "scoring test" in line:
                self.stage, self.progress = "给测试集打分", 0.89
            elif "[score] calib=" in line:
                self.stage, self.progress = "阈值选择", 0.93
            elif "[threshold]" in line:
                self.stage, self.progress = "阈值选择", 0.95
            elif "[done]" in line:
                self.stage, self.progress = "完成", 1.0
            if self.progress > 0.99:
                self.progress = 1.0

    def snapshot(self, since: int = 0) -> Dict[str, Any]:
        with self.lock:
            total = len(self.lines)
            start = max(0, min(int(since), total))
            lines = self.lines[start : start + 2000]
            payload = {
                "id": self.id,
                "run_name": self.run_name,
                "status": self.status,
                "stage": self.stage,
                "progress": round(float(self.progress), 4),
                "lines": lines,
                "next": start + len(lines),
                "total_lines": total,
                "error": self.error,
                "elapsed": round((self.finished or time.time()) - self.created, 1),
                "result": self.result if self.status in {"done", "cancelled"} else None,
            }
        return payload


class JobManager:
    def __init__(self, runs_dir: Path) -> None:
        self.runs_dir = runs_dir
        self.jobs: Dict[str, Job] = {}
        self.lock = threading.Lock()
        self._counter = 0

    # ------------------------------------------------------------------ #
    def running(self) -> Optional[Job]:
        with self.lock:
            for job in self.jobs.values():
                if job.status == "running":
                    return job
        return None

    def get(self, job_id: str) -> Optional[Job]:
        with self.lock:
            return self.jobs.get(job_id)

    # ------------------------------------------------------------------ #
    def start(self, python: str, preset: str, params: Dict[str, Any]) -> Job:
        if self.running() is not None:
            raise RuntimeError("已有任务在运行，请等它结束或先停止")
        if preset not in PRESETS:
            raise ValueError(f"未知预设: {preset}")
        info = probe_python(python)
        if not info.ok:
            raise RuntimeError(
                f"这个 Python 没有可用的 torch：{python}\n{info.error or '请先 pip install torch'}"
            )

        with self.lock:
            self._counter += 1
            run_name = params.get("run_name") or _now_tag()
            if (self.runs_dir / run_name).exists():
                run_name = f"{run_name}_{self._counter:02d}"
            job = Job(
                id=run_name,
                run_name=run_name,
                python=python,
                preset=preset,
                params=params,
            )
            self.jobs[job.id] = job

        thread = threading.Thread(target=self._run, args=(job,), name=f"job-{job.id}", daemon=True)
        thread.start()
        return job

    # ------------------------------------------------------------------ #
    def _config_path(self, job: Job) -> Path:
        return self.runs_dir / job.run_name / "web_config.json"

    def _build_config(self, job: Job) -> Path:
        overrides: Dict[str, Any] = dict(PRESETS[job.preset]["overrides"])
        params = job.params
        if params.get("epochs") is not None:
            overrides["train.epochs"] = int(params["epochs"])
            overrides["train.early_stopping_patience"] = max(4, min(12, int(params["epochs"]) // 3))
        if params.get("channels") is not None:
            overrides["data.n_channels"] = int(params["channels"])
        if params.get("threshold"):
            overrides["score.threshold_method"] = str(params["threshold"])
        if params.get("quantile") is not None:
            overrides["score.threshold_quantile"] = float(params["quantile"])
        if params.get("anomaly_rate") is not None:
            overrides["data.anomaly_rate"] = float(params["anomaly_rate"])
        if params.get("aggregation"):
            overrides["score.aggregation"] = str(params["aggregation"])
        if params.get("smooth") is not None:
            overrides["score.smooth_window"] = int(params["smooth"])
        if params.get("seed") is not None:
            overrides["train.seed"] = int(params["seed"])
        overrides.update(
            {
                "output.out_dir": str(self.runs_dir),
                "output.run_name": job.run_name,
                "output.save_plots": True,
                "output.save_predictions": True,
                "output.export_torchscript": False,
                "output.dpi": 120,
            }
        )
        cfg = load_config(None, overrides)
        path = self._config_path(job)
        path.parent.mkdir(parents=True, exist_ok=True)
        save_config(cfg, path)
        _write_json(
            self.runs_dir / job.run_name / "web_job.json",
            {
                "run_name": job.run_name,
                "preset": job.preset,
                "params": job.params,
                "python": job.python,
                "python_version": probe_python(job.python).version,
                "created": job.created,
            },
        )
        return path

    def _run(self, job: Job) -> None:
        try:
            cfg_path = self._build_config(job)
            cmd = [
                job.python,
                "-m",
                "patchtst_anomaly.cli",
                "demo",
                "--config",
                str(cfg_path),
                "--out",
                str(self.runs_dir),
                "--run-name",
                job.run_name,
            ]
            env = dict(os.environ)
            env.update(
                {
                    "PYTHONUNBUFFERED": "1",
                    "PYTHONIOENCODING": "utf-8",
                    "PYTHONUTF8": "1",
                    "MPLBACKEND": "Agg",
                    "PYTHONPATH": os.pathsep.join(filter(None, [str(ROOT), env.get("PYTHONPATH", "")])),
                }
            )
            job.add_line(f"$ {' '.join(cmd)}")
            proc = subprocess.Popen(
                cmd,
                cwd=str(ROOT),
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
                env=env,
                creationflags=_NO_WINDOW,
            )
            job.process = proc
            assert proc.stdout is not None
            for line in proc.stdout:
                job.add_line(line)
                if job.cancelled:
                    break
            code = proc.wait(timeout=600)
            job.finished = time.time()

            if job.cancelled:
                job.status = "cancelled"
                job.stage = "已停止"
                return
            if code != 0:
                job.status = "error"
                job.stage = "失败"
                tail = "\n".join(job.lines[-25:])
                job.error = f"子进程退出码 {code}\n{tail}"
                return
            result = build_result(self.runs_dir, job.run_name)
            job.result = result
            job.status = "done"
            job.stage = "完成"
            job.progress = 1.0
        except Exception as exc:  # noqa: BLE001
            job.finished = time.time()
            job.status = "error"
            job.stage = "失败"
            job.error = f"{type(exc).__name__}: {exc}\n{traceback.format_exc()[-2000:]}"
            job.add_line(f"[error] {job.error}")

    # ------------------------------------------------------------------ #
    def cancel(self, job_id: str) -> bool:
        job = self.get(job_id)
        if job is None or job.status != "running":
            return False
        job.cancelled = True
        proc = job.process
        if proc is not None:
            try:
                proc.terminate()
            except Exception:  # noqa: BLE001
                pass
            try:
                proc.wait(timeout=10)
            except Exception:  # noqa: BLE001
                try:
                    proc.kill()
                except Exception:  # noqa: BLE001
                    pass
        job.status = "cancelled"
        job.stage = "已停止"
        job.finished = time.time()
        return True

    # ------------------------------------------------------------------ #
    def view(self, run_name: str) -> Job:
        if not _safe_name(run_name):
            raise ValueError("非法的运行名")
        run_dir = self.runs_dir / run_name
        if not (run_dir / "summary.json").is_file():
            raise FileNotFoundError(f"找不到运行结果: {run_name}")
        with self.lock:
            existing = self.jobs.get(f"view::{run_name}")
            if existing is not None:
                return existing
        result = build_result(self.runs_dir, run_name)
        job = Job(
            id=f"view::{run_name}",
            run_name=run_name,
            python="",
            preset="view",
            params={},
            status="done",
            stage="已加载",
            progress=1.0,
            result=result,
            finished=time.time(),
        )
        with self.lock:
            self.jobs[job.id] = job
        return job


# --------------------------------------------------------------------------- #
# 读取一次运行的结果
# --------------------------------------------------------------------------- #
def _read_predictions(path: Path) -> Tuple[List[str], List[int]]:
    times: List[str] = []
    labels: List[int] = []
    try:
        with path.open("r", encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                times.append(str(row.get("time", "")))
                try:
                    labels.append(int(float(row.get("label", 0) or 0)))
                except Exception:  # noqa: BLE001
                    labels.append(0)
    except Exception:  # noqa: BLE001
        return [], []
    return times, labels


def _enrich_alerts(alerts: List[Dict[str, Any]], times: List[str], labels: List[int]) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for alert in alerts:
        try:
            start = int(alert.get("start", 0))
            end = int(alert.get("end", start + 1))
        except Exception:  # noqa: BLE001
            continue
        item = dict(alert)
        if times and 0 <= start < len(times) and 0 <= end - 1 < len(times):
            item["start_time"] = times[start]
            item["end_time"] = times[end - 1]
        else:
            item["start_time"] = str(start)
            item["end_time"] = str(end - 1)
        if labels and 0 <= start < len(labels):
            seg = labels[start : min(end, len(labels))]
            item["hit"] = bool(any(seg))
            item["label_ratio"] = round(sum(seg) / max(1, len(seg)), 3)
        else:
            item["hit"] = None
            item["label_ratio"] = None
        out.append(item)
    return out


def build_result(runs_dir: Path, run_name: str) -> Dict[str, Any]:
    run_dir = runs_dir / run_name
    summary = _read_json(run_dir / "summary.json") or {}
    metrics = _read_json(run_dir / "metrics.json") or summary.get("metrics", {})
    alerts = _read_json(run_dir / "alerts.json") or []
    times, labels = _read_predictions(run_dir / "predictions.csv")
    report_path = run_dir / "report.md"
    report_html = render_markdown(report_path.read_text(encoding="utf-8")) if report_path.is_file() else ""

    plots = []
    for name, title, desc in PLOT_INFO:
        plots.append(
            {
                "name": name,
                "title": title,
                "desc": desc,
                "exists": (run_dir / "plots" / f"{name}.png").is_file(),
            }
        )
    files = []
    for rel, label in [
        ("report.md", "Markdown 报告"),
        ("predictions.csv", "逐点预测 CSV"),
        ("summary.json", "运行摘要 JSON"),
        ("config.yaml", "运行配置"),
        ("checkpoints/final.pt", "模型 checkpoint"),
    ]:
        path = run_dir / rel
        if path.is_file():
            files.append({"name": rel, "label": label, "size": path.stat().st_size})

    try:
        created = (run_dir / "summary.json").stat().st_mtime
    except Exception:  # noqa: BLE001
        created = time.time()

    return {
        "run_name": run_name,
        "created": created,
        "elapsed_s": summary.get("elapsed_s"),
        "data": summary.get("data"),
        "model": summary.get("model"),
        "training": {k: v for k, v in (summary.get("training") or {}).items() if k != "history"},
        "history": (summary.get("training") or {}).get("history"),
        "threshold": summary.get("threshold"),
        "threshold_note": summary.get("threshold_note"),
        "metrics": metrics,
        "reference": summary.get("reference"),
        "score_summary": summary.get("score_summary"),
        "alerts": _enrich_alerts(alerts, times, labels),
        "plots": plots,
        "files": files,
        "report_html": report_html,
        "has_labels": bool(metrics.get("labeled", True)),
    }


def list_runs(runs_dir: Path, limit: int = 30) -> List[Dict[str, Any]]:
    items: List[Dict[str, Any]] = []
    if not runs_dir.is_dir():
        return items
    for child in runs_dir.iterdir():
        summary_path = child / "summary.json"
        if not child.is_dir() or not summary_path.is_file():
            continue
        summary = _read_json(summary_path) or {}
        metrics = summary.get("metrics") or {}
        point = metrics.get("point") or {}
        try:
            mtime = summary_path.stat().st_mtime
        except Exception:  # noqa: BLE001
            mtime = 0.0
        items.append(
            {
                "name": child.name,
                "created": mtime,
                "f1": point.get("f1"),
                "auc": metrics.get("auc_roc"),
                "elapsed_s": summary.get("elapsed_s"),
                "labeled": metrics.get("labeled", True),
            }
        )
    items.sort(key=lambda x: x["created"], reverse=True)
    return items[:limit]


# --------------------------------------------------------------------------- #
# HTTP
# --------------------------------------------------------------------------- #
_MANAGER: Optional[JobManager] = None
_RUNS: Path = RUNS_DIR


class Handler(BaseHTTPRequestHandler):
    server_version = "PatchTSTLab/1.0"

    # ---------------- 基础响应 ---------------- #
    def log_message(self, fmt: str, *args: Any) -> None:  # noqa: D401
        if args and str(args[0]).startswith(("4", "5")):
            sys.stderr.write("[web] %s - %s\n" % (self.address_string(), fmt % args))

    def _send(self, data: bytes, ctype: str, status: int = 200, extra: Optional[Dict[str, str]] = None) -> None:
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        for key, value in (extra or {}).items():
            self.send_header(key, value)
        self.end_headers()
        try:
            self.wfile.write(data)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def _json(self, payload: Any, status: int = 200) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self._send(body, "application/json; charset=utf-8", status)

    def _error(self, message: str, status: int = 400, **extra: Any) -> None:
        self._json({"ok": False, "error": message, **extra}, status)

    def _body(self) -> Dict[str, Any]:
        try:
            length = int(self.headers.get("Content-Length", "0") or 0)
        except ValueError:
            length = 0
        if length <= 0:
            return {}
        if length > 2_000_000:
            raise ValueError("请求体过大")
        raw = self.rfile.read(length)
        try:
            payload = json.loads(raw.decode("utf-8"))
        except Exception as exc:  # noqa: BLE001
            raise ValueError(f"JSON 解析失败: {exc}") from exc
        if not isinstance(payload, dict):
            raise ValueError("请求体必须是对象")
        return payload

    # ---------------- 路由 ---------------- #
    def do_GET(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        path = parsed.path
        query = parse_qs(parsed.query)
        try:
            if path in {"/", "/index.html"}:
                return self._serve_static("index.html")
            if path.startswith("/static/"):
                return self._serve_static(path[len("/static/") :])
            if path == "/favicon.ico":
                return self._send(b"", "image/x-icon", 204)
            if path == "/api/health":
                return self._json({"ok": True, "time": time.time()})
            if path == "/api/meta":
                return self._api_meta()
            if path == "/api/interpreters":
                return self._api_interpreters(bool(query.get("refresh", ["0"])[0] in {"1", "true"}))
            if path == "/api/runs":
                return self._json({"ok": True, "runs": list_runs(_RUNS)})
            match = re.fullmatch(r"/api/job/([^/]+)", path)
            if match:
                since = int(query.get("since", ["0"])[0] or 0)
                return self._api_job(unquote(match.group(1)), since)
            match = re.fullmatch(r"/api/job/([^/]+)/file", path)
            if match:
                return self._api_file(unquote(match.group(1)), query)
            return self._error("not found", 404)
        except Exception as exc:  # noqa: BLE001
            traceback.print_exc()
            return self._error(f"服务器错误: {exc}", 500)

    def do_POST(self) -> None:  # noqa: N802
        path = urlparse(self.path).path
        try:
            if path == "/api/run":
                return self._api_run(self._body())
            if path == "/api/view":
                return self._api_view(self._body())
            if path == "/api/cancel":
                body = self._body()
                job_id = str(body.get("job_id", ""))
                if _MANAGER is None:
                    return self._error("服务未初始化", 500)
                ok = _MANAGER.cancel(job_id)
                return self._json({"ok": ok})
            if path == "/api/probe":
                body = self._body()
                path_value = str(body.get("python", ""))
                if not path_value:
                    return self._error("缺少 python 路径")
                return self._json({"ok": True, "info": probe_python(path_value, refresh=True).to_dict()})
            return self._error("not found", 404)
        except ValueError as exc:
            return self._error(str(exc), 400)
        except Exception as exc:  # noqa: BLE001
            traceback.print_exc()
            return self._error(f"服务器错误: {exc}", 500)

    # ---------------- 静态文件 ---------------- #
    def _serve_static(self, name: str) -> None:
        name = name.split("?", 1)[0].lstrip("/")
        allowed = {"index.html": "text/html; charset=utf-8", "style.css": "text/css; charset=utf-8", "app.js": "application/javascript; charset=utf-8"}
        if name not in allowed:
            return self._error("not found", 404)
        path = WEBUI / name
        if not path.is_file():
            return self._error(f"缺少前端文件 {name}", 500)
        return self._send(path.read_bytes(), allowed[name])

    # ---------------- API ---------------- #
    def _api_meta(self) -> None:
        assert _MANAGER is not None
        pythons = [info.to_dict() for info in probe_many(discover_pythons())]
        default = next((p for p in pythons if p["ok"]), pythons[0] if pythons else None)
        running = _MANAGER.running()
        runs = list_runs(_RUNS)
        self._json(
            {
                "ok": True,
                "pythons": pythons,
                "default_python": default,
                "presets": [
                    {"id": key, "label": value["label"], "desc": value["desc"], "eta": value["eta"]}
                    for key, value in PRESETS.items()
                ],
                "runs": runs,
                "latest": runs[0]["name"] if runs else None,
                "running": running.id if running else None,
                "runs_dir": str(_RUNS),
            }
        )

    def _api_interpreters(self, refresh: bool) -> None:
        infos = [info.to_dict() for info in probe_many(discover_pythons(), refresh=refresh)]
        self._json({"ok": True, "pythons": infos})

    def _api_job(self, job_id: str, since: int) -> None:
        assert _MANAGER is not None
        job = _MANAGER.get(job_id)
        if job is None:
            return self._error("任务不存在", 404)
        self._json({"ok": True, **job.snapshot(since)})

    def _api_file(self, job_id: str, query: Dict[str, List[str]]) -> None:
        assert _MANAGER is not None
        job = _MANAGER.get(job_id)
        if job is None:
            return self._error("任务不存在", 404)
        name = unquote(query.get("name", [""])[0])
        download = query.get("download", ["0"])[0] in {"1", "true"}
        path = _resolve_artifact(_RUNS / job.run_name, name)
        if path is None:
            return self._error(f"不允许或找不到文件: {name}", 404)
        suffix = path.suffix.lower()
        ctype = {
            ".png": "image/png",
            ".csv": "text/csv; charset=utf-8",
            ".json": "application/json; charset=utf-8",
            ".md": "text/markdown; charset=utf-8",
            ".yaml": "text/yaml; charset=utf-8",
            ".pt": "application/octet-stream",
            ".npz": "application/octet-stream",
        }.get(suffix, "application/octet-stream")
        extra = {}
        if download:
            extra["Content-Disposition"] = f'attachment; filename="{path.name}"'
        return self._send(path.read_bytes(), ctype, extra=extra)

    def _api_run(self, body: Dict[str, Any]) -> None:
        assert _MANAGER is not None
        python = str(body.get("python") or "")
        if not python:
            return self._error("请选择 Python 解释器", 400)
        if not os.path.isfile(python):
            return self._error(f"Python 解释器不存在: {python}", 400)
        preset = str(body.get("preset") or "standard")
        params = {
            "epochs": _clamp_int(body.get("epochs"), 1, 80),
            "channels": _clamp_int(body.get("channels"), 1, 32),
            "threshold": body.get("threshold") if body.get("threshold") in {"quantile", "pot", "best_f1", "none"} else "quantile",
            "quantile": _clamp_float(body.get("quantile"), 0.9, 0.9999),
            "anomaly_rate": _clamp_float(body.get("anomaly_rate"), 0.0, 0.2),
            "aggregation": body.get("aggregation") if body.get("aggregation") in {"max", "mean", "topk"} else "max",
            "smooth": _clamp_int(body.get("smooth"), 1, 31),
            "seed": _clamp_int(body.get("seed"), 0, 2**31 - 1),
            "run_name": str(body.get("run_name") or _now_tag()),
        }
        if not _safe_name(params["run_name"]):
            return self._error("运行名只能包含字母、数字、下划线、点和短横线", 400)
        try:
            job = _MANAGER.start(python, preset, params)
        except RuntimeError as exc:
            status = 409 if "已有任务" in str(exc) else 503
            return self._error(str(exc), status, hint=_install_hint())
        return self._json({"ok": True, "job_id": job.id})

    def _api_view(self, body: Dict[str, Any]) -> None:
        assert _MANAGER is not None
        run_name = str(body.get("run_name") or "")
        try:
            job = _MANAGER.view(run_name)
        except FileNotFoundError as exc:
            return self._error(str(exc), 404)
        except ValueError as exc:
            return self._error(str(exc), 400)
        return self._json({"ok": True, "job_id": job.id})


def _clamp_int(value: Any, lo: int, hi: int) -> Optional[int]:
    if value is None or value == "":
        return None
    try:
        return max(lo, min(hi, int(float(value))))
    except Exception:  # noqa: BLE001
        return None


def _clamp_float(value: Any, lo: float, hi: float) -> Optional[float]:
    if value is None or value == "":
        return None
    try:
        return max(lo, min(hi, float(value)))
    except Exception:  # noqa: BLE001
        return None


def _install_hint() -> str:
    return "在项目目录执行：pip install -r requirements.txt（或先 pip install torch）"


def _resolve_artifact(run_dir: Path, name: str) -> Optional[Path]:
    if not name:
        return None
    name = name.replace("\\", "/").lstrip("/")
    if name.startswith("plots/"):
        base = name.split("/", 1)[1]
        if base not in {f"{p}.png" for p in PLOT_NAMES}:
            return None
    elif name not in ALLOWED_FILES:
        return None
    try:
        path = (run_dir / name).resolve()
        path.relative_to(run_dir.resolve())
    except (ValueError, OSError):
        return None
    return path if path.is_file() else None


# --------------------------------------------------------------------------- #
# 启动
# --------------------------------------------------------------------------- #
def make_server(host: str, port: int, runs_dir: Path) -> ThreadingHTTPServer:
    global _MANAGER, _RUNS
    _RUNS = runs_dir.resolve()
    _MANAGER = JobManager(_RUNS)
    _RUNS.mkdir(parents=True, exist_ok=True)

    class Server(ThreadingHTTPServer):
        daemon_threads = True
        allow_reuse_address = True

        def handle_error(self, request: Any, client_address: Any) -> None:
            """浏览器/工具提前断开连接是常态，不要把 ConnectionReset 当成服务器错误。"""
            exc = sys.exc_info()[1]
            if isinstance(exc, (ConnectionResetError, ConnectionAbortedError, BrokenPipeError)):
                return
            super().handle_error(request, client_address)

    last_error: Optional[Exception] = None
    for offset in range(0, 25):
        candidate = port + offset
        try:
            return Server((host, candidate), Handler)
        except OSError as exc:  # 端口被占
            last_error = exc
    raise RuntimeError(f"端口 {port}~{port + 24} 都被占用: {last_error}")


def _banner(url: str, runs_dir: Path) -> None:
    lines = [
        "",
        "  PatchTST 异常检测 Lab",
        "  " + "-" * 58,
        f"  打开浏览器: {url}",
        f"  运行目录  : {runs_dir}",
        f"  当前 Python: {sys.executable}",
    ]
    print("\n".join(lines), flush=True)

    def _report_env() -> None:
        info = probe_python(sys.executable)
        if info.ok:
            print(f"  torch      : {info.torch}  (cuda={info.cuda})", flush=True)
        else:
            print("  torch      : 当前 Python 未安装 —— 页面会提示，也可在页面上切换其它 Python", flush=True)
        print("  Ctrl+C 停止服务\n", flush=True)

    threading.Thread(target=_report_env, name="env-probe", daemon=True).start()


def serve(host: str = HOST, port: int = PORT, open_browser: bool = True, runs_dir: Optional[Path] = None) -> int:
    runs = (runs_dir or RUNS_DIR).resolve()
    httpd = make_server(host, port, runs)
    actual_port = httpd.server_address[1]
    url = f"http://{host}:{actual_port}"
    _banner(url, runs)
    if open_browser:
        threading.Timer(0.8, lambda: webbrowser.open(url)).start()
    try:
        httpd.serve_forever(poll_interval=0.4)
    except KeyboardInterrupt:
        print("\n[web] 已停止")
    finally:
        httpd.server_close()
    return 0


def main(argv: Optional[List[str]] = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
        except Exception:  # noqa: BLE001
            pass
    parser = argparse.ArgumentParser(
        prog="python -m patchtst_anomaly web",
        description="PatchTST 异常检测的本地 Web Dashboard",
    )
    parser.add_argument("--host", default=HOST, help="监听地址（默认只监听本机）")
    parser.add_argument("--port", type=int, default=PORT, help="端口（被占用时自动+1）")
    parser.add_argument("--runs-dir", default=None, help="运行结果目录（默认项目下 runs/）")
    parser.add_argument("--no-browser", action="store_true", help="不自动打开浏览器")
    args = parser.parse_args(argv)
    runs_dir = Path(args.runs_dir) if args.runs_dir else None
    return serve(args.host, args.port, not args.no_browser, runs_dir)


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
