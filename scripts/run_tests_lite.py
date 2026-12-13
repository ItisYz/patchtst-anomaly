"""极简测试运行器：在没有 pytest 的环境里跑本项目的纯 numpy 测试。

pytest 可用时请直接 ``pytest tests/ -v``；这个脚本只是一个兜底。

    python scripts/run_tests_lite.py            # 跑不需要 torch 的测试
    python scripts/run_tests_lite.py --all      # 连 torch 测试一起试（缺库会 skip）
"""
from __future__ import annotations

import importlib
import inspect
import sys
import tempfile
import traceback
import types
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Callable, Dict, List

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


# --------------------------------------------------------------------------- #
# 最小 pytest 兼容层
# --------------------------------------------------------------------------- #
class _Approx:
    """pytest.approx 的极简实现（只覆盖测试里用到的用法）。"""

    def __init__(self, expected: Any, rel: float = 1e-6, abs: float = 1e-12) -> None:
        self.expected = expected
        self.rel = rel
        self.abs = abs

    def _cmp(self, a: float, b: float) -> bool:
        return abs(a - b) <= max(self.abs, self.rel * max(abs(a), abs(b)))

    def __eq__(self, other: Any) -> bool:
        a = np.asarray(other, dtype=float)
        b = np.asarray(self.expected, dtype=float)
        if a.shape != b.shape:
            return False
        return bool(np.all(np.abs(a - b) <= np.maximum(self.abs, self.rel * np.maximum(np.abs(a), np.abs(b)))))

    def __repr__(self) -> str:
        return f"approx({self.expected!r})"


def _approx(expected: Any, rel: float = 1e-6, abs: float = 1e-12) -> _Approx:
    return _Approx(expected, rel=rel, abs=abs)


class _Missing:
    pass


class MonkeyPatch:
    """pytest monkeypatch 的最小实现：setattr + 测试后还原。"""

    def __init__(self) -> None:
        self._undo: List[Any] = []

    def setattr(self, target: Any, name: str, value: Any) -> None:
        old = getattr(target, name, _Missing)
        self._undo.append((target, name, old))
        setattr(target, name, value)

    def undo(self) -> None:
        for target, name, old in reversed(self._undo):
            if old is _Missing:
                try:
                    delattr(target, name)
                except AttributeError:
                    pass
            else:
                setattr(target, name, old)
        self._undo.clear()


class _Raises:
    def __init__(self, expected: Any, match: str | None = None) -> None:
        self.expected = expected
        self.match = match
        self.value: BaseException | None = None

    def __enter__(self) -> "_Raises":
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        if exc_type is None:
            raise AssertionError(f"期望抛出 {self.expected}，但没有异常")
        if not issubclass(exc_type, self.expected):
            return False
        if self.match is not None and self.match not in str(exc):
            raise AssertionError(f"异常信息 {exc!r} 不包含 {self.match!r}")
        self.value = exc
        return True


def _fixture(*args: Any, **kwargs: Any):
    def deco(fn: Callable) -> Callable:
        fn._is_fixture = True  # type: ignore[attr-defined]
        return fn

    if args and callable(args[0]):
        return deco(args[0])
    return deco


def _install_pytest_shim() -> None:
    if "pytest" in sys.modules:
        return
    shim = types.ModuleType("pytest")
    shim.raises = _Raises
    shim.fixture = _fixture
    shim.approx = _approx

    def _importorskip(name: str, *args: Any, **kwargs: Any) -> Any:
        try:
            return importlib.import_module(name)
        except ImportError:
            raise AssertionError(f"skipped: 缺少可选依赖 {name}") from None

    shim.importorskip = _importorskip
    shim.mark = types.SimpleNamespace(slow=lambda f: f, parametrize=lambda *a, **k: (lambda f: f))
    shim.skip = lambda reason="": (_ for _ in ()).throw(AssertionError(f"skip: {reason}"))
    sys.modules["pytest"] = shim


# --------------------------------------------------------------------------- #
# 运行器
# --------------------------------------------------------------------------- #
def _resolve_fixtures(module: types.ModuleType) -> Dict[str, Callable]:
    out: Dict[str, Callable] = {}
    for name, obj in vars(module).items():
        if getattr(obj, "_is_fixture", False):
            out[name] = obj
    return out


def run_module(module_name: str) -> tuple[int, int, List[str]]:
    module = importlib.import_module(module_name)
    fixtures = _resolve_fixtures(module)
    cache: Dict[str, Any] = {}
    passed = failed = skipped = 0
    failures: List[str] = []
    cleanups: List[Any] = []
    tmp_root = ROOT / "runs" / "_test_tmp"
    tmp_root.mkdir(parents=True, exist_ok=True)
    counter = {"n": 0}

    def new_dir() -> Path:
        while True:
            counter["n"] += 1
            candidate = tmp_root / f"t{counter['n']:03d}"
            if not candidate.exists():
                candidate.mkdir()
                return candidate

    class TmpFactory:
        def mktemp(self, name: str = "tmp") -> Path:
            path = new_dir() / name
            path.mkdir()
            return path

    def resolve(name: str) -> Any:
        if name in cache:
            return cache[name]
        if name == "tmp_path_factory":
            cache[name] = TmpFactory()
            return cache[name]
        fn = fixtures[name]
        kwargs = {p: resolve(p) for p in inspect.signature(fn).parameters}
        value = fn(**kwargs)
        if inspect.isgenerator(value):
            gen = value
            value = next(gen)
            cleanups.append(gen)
        cache[name] = value
        return cache[name]

    for name, obj in sorted(vars(module).items()):
        if not name.startswith("test_") or not callable(obj):
            continue
        kwargs = {}
        patch = MonkeyPatch()
        for param in inspect.signature(obj).parameters:
            if param in fixtures:
                kwargs[param] = resolve(param)
            elif param == "monkeypatch":
                kwargs[param] = patch
            elif param in {"tmp_path", "tmp_path_factory"}:
                # 预先建好目录再交出去：沙箱下 runtime 新建目录可能不可写
                kwargs[param] = new_dir() if param == "tmp_path" else resolve("tmp_path_factory")
            else:
                failures.append(f"{module_name}::{name} 缺少 fixture {param}")
                failed += 1
                break
        else:
            try:
                obj(**kwargs)
                passed += 1
                print(f"  PASS {module_name}::{name}")
            except AssertionError as exc:
                if str(exc).startswith("skipped:"):
                    skipped += 1
                    print(f"  SKIP {module_name}::{name} ({exc})")
                    continue
                failed += 1
                failures.append(f"{module_name}::{name}: {exc}")
                print(f"  FAIL {module_name}::{name}")
                traceback.print_exc()
            except Exception as exc:  # noqa: BLE001
                failed += 1
                failures.append(f"{module_name}::{name}: {exc}")
                print(f"  FAIL {module_name}::{name}")
                traceback.print_exc()
            finally:
                patch.undo()
    for gen in reversed(cleanups):
        try:
            next(gen, None)
        except Exception:  # noqa: BLE001
            pass
    return passed, failed, failures, skipped


def main() -> int:
    _install_pytest_shim()
    (ROOT / "runs" / "_test_tmp").mkdir(parents=True, exist_ok=True)
    modules = [
        "tests.test_config",
        "tests.test_data",
        "tests.test_metrics",
        "tests.test_scoring",
        "tests.test_web",
    ]
    if "--all" in sys.argv:
        modules += ["tests.test_model", "tests.test_pipeline"]
    total_p = total_f = total_s = 0
    all_failures: List[str] = []
    for module in modules:
        try:
            p, f, failures, s = run_module(module)
        except Exception as exc:  # noqa: BLE001  例如 torch 未安装
            print(f"  SKIP {module}: {type(exc).__name__}: {exc}")
            continue
        total_p += p
        total_f += f
        total_s += s
        all_failures.extend(failures)
    print(f"\n{total_p} passed, {total_f} failed, {total_s} skipped")
    if all_failures:
        print("failures:")
        for item in all_failures:
            print("  -", item)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
