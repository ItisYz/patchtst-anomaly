"""Web Dashboard 测试：Markdown 渲染、路径防护、进度解析、HTTP 接口（不需要 torch）。"""
from __future__ import annotations

import base64
import json
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

import pytest

from patchtst_anomaly import web
from patchtst_anomaly.markdown_lite import render_markdown

# 1x1 透明 PNG
PNG_1PX = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNkYPhfDwAChwGA60e6kgAAAABJRU5ErkJggg=="
)


# --------------------------------------------------------------------------- #
# Markdown
# --------------------------------------------------------------------------- #
def test_markdown_heading_and_inline():
    html = render_markdown("# 标题\n\n这是 **粗体** 和 `code`。")
    assert "<h1>标题</h1>" in html
    assert "<strong>粗体</strong>" in html
    assert "<code>code</code>" in html


def test_markdown_table_alignment():
    md = "| 指标 | 数值 |\n| --- | ---: |\n| F1 | **0.91** |\n"
    html = render_markdown(md)
    assert '<table class="md-table">' in html
    assert "text-align:right" in html
    assert "<strong>0.91</strong>" in html


def test_markdown_code_fence_escapes():
    html = render_markdown("```\n<script>alert(1)</script>\n```")
    assert "<pre" in html and "&lt;script&gt;" in html
    assert "<script>" not in html


def test_markdown_escapes_raw_html():
    html = render_markdown("hi <img src=x onerror=alert(1)>")
    assert "&lt;img" in html
    assert "<img" not in html


def test_markdown_blockquote_and_lists():
    html = render_markdown("> 引用\n\n- a\n- b\n\n1. one\n2. two\n")
    assert "<blockquote>引用</blockquote>" in html
    assert html.count("<li>a</li>") == 1
    assert "<ol><li>one</li>" in html


def test_markdown_links_and_hr():
    html = render_markdown("见 [文档](https://example.com)\n\n---\n")
    assert 'href="https://example.com"' in html
    assert "<hr>" in html


# --------------------------------------------------------------------------- #
# 路径防护
# --------------------------------------------------------------------------- #
def test_artifact_allowed(tmp_path):
    run_dir = tmp_path / "run"
    (run_dir / "plots").mkdir(parents=True)
    (run_dir / "plots" / "overview.png").write_bytes(PNG_1PX)
    (run_dir / "report.md").write_text("hi", encoding="utf-8")
    assert web._resolve_artifact(run_dir, "plots/overview.png") is not None
    assert web._resolve_artifact(run_dir, "report.md") is not None


def test_artifact_blocks_traversal(tmp_path):
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    (tmp_path / "secret.txt").write_text("x", encoding="utf-8")
    for name in ["../secret.txt", "..\\secret.txt", "/etc/passwd", "plots/../report.md", "unknown.txt"]:
        assert web._resolve_artifact(run_dir, name) is None, name


# --------------------------------------------------------------------------- #
# 进度解析
# --------------------------------------------------------------------------- #
def test_job_progress_parser():
    job = web.Job(id="j", run_name="j", python="", preset="quick", params={})
    job.add_line("[data] train=100x8")
    assert job.progress == pytest.approx(0.05)
    job.add_line("[train] epoch 5/10 train_mse=0.1 val_mse=0.2 lr=1e-3 1.0s")
    assert job.stage.startswith("训练 5/10")
    assert job.progress == pytest.approx(0.12 + 0.70 * 0.5)
    job.add_line("[threshold] quantile: 1.234 (alerts=3)")
    assert job.progress == pytest.approx(0.95)
    job.add_line("[done] 12.3s -> runs/x")
    assert job.progress == pytest.approx(1.0)


def test_job_snapshot_incremental():
    job = web.Job(id="j", run_name="j", python="", preset="quick", params={})
    job.add_line("a")
    job.add_line("b")
    snap = job.snapshot(1)
    assert snap["lines"] == ["b"]
    assert snap["next"] == 2


# --------------------------------------------------------------------------- #
# 结果读取
# --------------------------------------------------------------------------- #
def _make_fake_run(runs: Path, name: str = "fake_run") -> Path:
    run = runs / name
    (run / "plots").mkdir(parents=True)
    summary = {
        "run_dir": str(run),
        "data": {
            "train": {"length": 1008, "channels": 3},
            "calib": {"length": 288, "channels": 3},
            "test": {"length": 2000, "channels": 3, "n_anomalies": 2, "anomaly_ratio": 0.05},
        },
        "model": {"n_parameters": 12345, "n_patches": 12, "context_len": 96},
        "training": {"device": "cpu", "train_seconds": 3.2, "best_epoch": 2, "history": {"epoch": [1, 2]}},
        "threshold": {"threshold": 2.5, "method": "quantile"},
        "threshold_note": "分位数阈值说明",
        "metrics": {
            "labeled": True,
            "threshold": 2.5,
            "auc_roc": 0.99,
            "auc_pr": 0.9,
            "point": {"precision": 0.9, "recall": 0.8, "f1": 0.85},
            "point_adjusted": {"f1": 0.9},
            "range": {"range_precision": 0.8, "range_recall": 0.7, "range_f1": 0.75, "hit_ranges": 2, "n_true_ranges": 2},
            "alert_ratio": 0.04,
            "n_alerts": 80,
            "test_points": 2000,
        },
        "reference": {"threshold": 2.2, "metrics": {"point": {"f1": 0.88}}},
        "score_summary": {"score_min": 0.1, "score_max": 8.0, "score_mean": 1.2, "score_p99": 5.0},
        "elapsed_s": 12.5,
    }
    (run / "summary.json").write_text(json.dumps(summary, ensure_ascii=False), encoding="utf-8")
    (run / "metrics.json").write_text(json.dumps(summary["metrics"], ensure_ascii=False), encoding="utf-8")
    (run / "alerts.json").write_text(
        json.dumps(
            [
                {"id": 0, "start": 100, "end": 140, "length": 40, "peak_score": 7.1, "mean_score": 4.2},
                {"id": 2, "start": 1500, "end": 1520, "length": 20, "peak_score": 3.3, "mean_score": 2.9},
            ],
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    rows = ["time,score,prediction,label"]
    for i in range(2000):
        label = 1 if 100 <= i < 140 or 1500 <= i < 1520 else 0
        rows.append(f"2024-01-01 00:00:{i % 60:02d},{1.0 + i * 0.001:.4f},{1 if label else 0},{label}")
    (run / "predictions.csv").write_text("\n".join(rows), encoding="utf-8")
    (run / "report.md").write_text("# 报告\n\n| a | b |\n| --- | --- |\n| 1 | 2 |\n", encoding="utf-8")
    (run / "plots" / "overview.png").write_bytes(PNG_1PX)
    return run


def test_build_result_and_list_runs(tmp_path):
    run = _make_fake_run(tmp_path)
    result = web.build_result(tmp_path, "fake_run")
    assert result["run_name"] == "fake_run"
    assert result["has_labels"] is True
    assert result["alerts"][0]["start_time"].startswith("2024-01-01")
    assert result["alerts"][0]["hit"] is True
    assert any(p["name"] == "overview" and p["exists"] for p in result["plots"])
    assert "<table" in result["report_html"]
    assert {f["name"] for f in result["files"]} >= {"report.md", "summary.json"}

    runs = web.list_runs(tmp_path)
    assert runs and runs[0]["name"] == "fake_run" and runs[0]["f1"] == pytest.approx(0.85)


# --------------------------------------------------------------------------- #
# HTTP 接口
# --------------------------------------------------------------------------- #
def _request(method: str, url: str, payload=None, timeout: float = 120.0):
    data = None
    headers = {}
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        headers["Content-Type"] = "application/json"
    request = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            body = response.read()
            return response.status, response.headers.get("Content-Type", ""), body
    except urllib.error.HTTPError as exc:
        return exc.code, exc.headers.get("Content-Type", ""), exc.read()


@pytest.fixture(scope="module")
def server(tmp_path_factory):
    runs = tmp_path_factory.mktemp("web_runs")
    _make_fake_run(runs)
    httpd = web.make_server("127.0.0.1", 0, runs)
    thread = threading.Thread(target=httpd.serve_forever, kwargs={"poll_interval": 0.1}, daemon=True)
    thread.start()
    time.sleep(0.2)
    base = f"http://127.0.0.1:{httpd.server_address[1]}"
    yield base
    httpd.shutdown()
    httpd.server_close()


def test_index_page(server):
    status, ctype, body = _request("GET", f"{server}/")
    assert status == 200 and "text/html" in ctype
    text = body.decode("utf-8")
    assert "PatchTST" in text and "app.js" in text


def test_static_assets(server):
    for name, ctype in [("style.css", "text/css"), ("app.js", "application/javascript")]:
        status, actual, _ = _request("GET", f"{server}/static/{name}")
        assert status == 200 and ctype in actual


def test_meta_and_runs(server):
    status, _, body = _request("GET", f"{server}/api/meta")
    assert status == 200
    meta = json.loads(body)
    assert meta["ok"] is True
    assert any(p["path"] for p in meta["pythons"])
    assert any(r["name"] == "fake_run" for r in meta["runs"])
    assert {p["id"] for p in meta["presets"]} == {"quick", "standard", "deep"}


def test_view_and_job_endpoints(server):
    status, _, body = _request("POST", f"{server}/api/view", {"run_name": "fake_run"})
    assert status == 200, body
    job_id = json.loads(body)["job_id"]
    status, _, body = _request("GET", f"{server}/api/job/{job_id}?since=0")
    assert status == 200
    payload = json.loads(body)
    assert payload["status"] == "done"
    assert payload["result"]["metrics"]["point"]["f1"] == pytest.approx(0.85)

    status, ctype, body = _request("GET", f"{server}/api/job/{job_id}/file?name=plots/overview.png")
    assert status == 200 and ctype == "image/png" and len(body) > 10

    status, ctype, body = _request("GET", f"{server}/api/job/{job_id}/file?name=report.md")
    assert status == 200 and b"# " in body

    status, _, _ = _request("GET", f"{server}/api/job/{job_id}/file?name=../secret.txt")
    assert status == 404


def test_run_rejects_broken_interpreter(server, tmp_path):
    """解释器存在但跑不起来（不是 Python）时，应返回 503 而不是真的拉起训练。"""
    fake = tmp_path / "not_python.exe"
    fake.write_text("this is not a python interpreter", encoding="utf-8")
    status, _, body = _request(
        "POST",
        f"{server}/api/run",
        {"python": str(fake), "preset": "quick", "epochs": 1, "channels": 2},
    )
    payload = json.loads(body)
    assert status == 503
    assert "torch" in (payload.get("error", "") + payload.get("hint", "")).lower()


def test_bad_payload(server):
    status, _, body = _request("POST", f"{server}/api/view", {"run_name": "../etc"})
    assert status == 400
    status, _, body = _request("POST", f"{server}/api/run", {})
    assert status == 400


# --------------------------------------------------------------------------- #
# 任务编排（用假的子进程，不需要 torch）
# --------------------------------------------------------------------------- #
def test_job_manager_runs_subprocess(tmp_path, monkeypatch):
    import sys

    runs = tmp_path / "runs"
    runs.mkdir()
    manager = web.JobManager(runs)

    monkeypatch.setattr(
        web,
        "probe_python",
        lambda path, refresh=False, timeout=90.0: web.PyInfo(
            path=path, version="3.12.0", torch="2.15.0", cuda=False, ok=True
        ),
    )

    def fake_popen(cmd, **kwargs):
        assert kwargs.get("cwd")
        # 模拟子进程：真正把产物写到 runs/<run_name>/
        _make_fake_run(runs, "job1")

        class FakeProc:
            def __init__(self):
                self.stdout = iter(
                    [
                        "[data] train=1008x3\n",
                        "[train] epoch 1/2 train_mse=0.3 val_mse=0.2\n",
                        "[train] epoch 2/2 train_mse=0.2 val_mse=0.1\n",
                        "[threshold] quantile: 2.5 (alerts=80)\n",
                        "[done] 1.2s\n",
                    ]
                )
                self.returncode = 0

            def wait(self, timeout=None):
                return 0

            def terminate(self):
                pass

        return FakeProc()

    monkeypatch.setattr(web.subprocess, "Popen", fake_popen)

    job = manager.start(sys.executable, "quick", {"epochs": 2, "channels": 3, "run_name": "job1"})
    deadline = time.time() + 10
    while job.status == "running" and time.time() < deadline:
        time.sleep(0.05)

    assert job.status == "done", job.error
    assert job.progress == pytest.approx(1.0)
    assert any("[train] epoch 2/2" in line for line in job.lines)
    assert job.result["run_name"] == "job1"
    assert job.result["metrics"]["point"]["f1"] == pytest.approx(0.85)
    # 配置文件与任务元信息已经落盘
    assert (runs / "job1" / "web_config.json").is_file()
    assert (runs / "job1" / "web_job.json").is_file()
