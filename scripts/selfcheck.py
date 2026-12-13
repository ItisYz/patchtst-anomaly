"""Static self-check that does not need torch / matplotlib.

* compile every module;
* resolve every relative import and verify the imported name exists in the source module;
* flag ``self.xxx`` accesses that no class (or base class) ever defines.

Run with::

    python scripts/selfcheck.py
"""
from __future__ import annotations

import ast
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Set, Tuple

ROOT = Path(__file__).resolve().parents[1]
PKG = ROOT / "patchtst_anomaly"


def module_files() -> List[Path]:
    return sorted(PKG.glob("*.py"))


def defined_names(tree: ast.Module) -> Set[str]:
    names: Set[str] = set()
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.add(node.name)
        elif isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name):
                    names.add(target.id)
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            names.add(node.target.id)
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            for alias in node.names:
                names.add(alias.asname or alias.name.split(".")[0])
        elif isinstance(node, ast.If):
            names |= defined_names(ast.Module(body=node.body, type_ignores=[]))
            names |= defined_names(ast.Module(body=node.orelse, type_ignores=[]))
        elif isinstance(node, ast.Try):
            names |= defined_names(ast.Module(body=node.body, type_ignores=[]))
            for handler in node.handlers:
                names |= defined_names(ast.Module(body=handler.body, type_ignores=[]))
    return names


def imported_names(tree: ast.Module) -> List[Tuple[str, str, int]]:
    out: List[Tuple[str, str, int]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.level >= 1:
            module = "." * node.level + (node.module or "")
            for alias in node.names:
                if alias.name != "*":
                    out.append((module, alias.name, node.lineno))
    return out


def resolve_relative(importer: Path, module: str) -> Path:
    level = len(module) - len(module.lstrip("."))
    rest = module.lstrip(".")
    base = importer.parent
    for _ in range(level - 1):
        base = base.parent
    parts = [p for p in rest.split(".") if p]
    if not parts:
        return base / "__init__.py"
    return base.joinpath(*parts).with_suffix(".py")


def _class_attribute_names(node: ast.ClassDef) -> Set[str]:
    """类里定义/赋值的名字：方法、self.x = ...、以及 dataclass 的字段注解。"""
    attrs: Set[str] = set()
    for child in ast.walk(node):
        if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
            attrs.add(child.name)
        if isinstance(child, ast.AnnAssign) and isinstance(child.target, ast.Name):
            attrs.add(child.target.id)
        targets: List[ast.expr] = []
        if isinstance(child, ast.Assign):
            targets = list(child.targets)
        elif isinstance(child, (ast.AugAssign, ast.AnnAssign)):
            targets = [child.target]
        for target in targets:
            for sub in ast.walk(target):
                if (
                    isinstance(sub, ast.Attribute)
                    and isinstance(sub.value, ast.Name)
                    and sub.value.id == "self"
                ):
                    attrs.add(sub.attr)
    return attrs


def check_self_attrs(tree: ast.Module, rel: str) -> List[str]:
    problems: List[str] = []
    class_bases: Dict[str, List[str]] = {}
    class_attrs: Dict[str, Set[str]] = {}
    external_bases = {"Module", "Dataset", "object"}  # 基类来自 torch / 内置，属性无法静态推断
    for node in ast.walk(tree):
        if not isinstance(node, ast.ClassDef):
            continue
        class_attrs[node.name] = _class_attribute_names(node)
        bases: List[str] = []
        for base in node.bases:
            if isinstance(base, ast.Name):
                bases.append(base.id)
            elif isinstance(base, ast.Attribute):
                bases.append(base.attr)  # nn.Module -> Module
        class_bases[node.name] = bases

    for node in ast.walk(tree):
        if not isinstance(node, ast.ClassDef):
            continue
        allowed: Set[str] = set()
        queue = [node.name]
        seen: Set[str] = set()
        while queue:
            current = queue.pop()
            if current in seen:
                continue
            seen.add(current)
            allowed |= class_attrs.get(current, set())
            queue.extend(b for b in class_bases.get(current, []) if b in class_attrs)
        # 基类来自 torch / 标准库时，属性无法静态推断，直接跳过这个类
        if any(b in external_bases for b in class_bases.get(node.name, [])):
            continue
        if any(b not in class_attrs for b in class_bases.get(node.name, [])):
            continue
        for child in ast.walk(node):
            if (
                isinstance(child, ast.Attribute)
                and isinstance(child.value, ast.Name)
                and child.value.id == "self"
                and child.attr not in allowed
            ):
                problems.append(f"{rel}:{child.lineno}: self.{child.attr} not defined in {node.name}")
    return problems


@dataclass
class Sig:
    """函数签名摘要（用于调用点检查）。"""

    name: str
    module: str
    params: List[str]
    defaults: Dict[str, bool]
    varargs: bool
    kwargs: bool

    @property
    def required(self) -> List[str]:
        return [p for p in self.params if not self.defaults.get(p, False)]


def _signature(node: ast.FunctionDef | ast.AsyncFunctionDef, module: str) -> Sig:
    a = node.args
    names = [p.arg for p in a.posonlyargs] + [p.arg for p in a.args] + [p.arg for p in a.kwonlyargs]
    defaults: Dict[str, bool] = {}
    positional = [p.arg for p in a.posonlyargs] + [p.arg for p in a.args]
    for name in positional[len(positional) - len(a.defaults) :]:
        defaults[name] = True
    for arg, default in zip(a.kwonlyargs, a.kw_defaults):
        defaults[arg.arg] = default is not None
    return Sig(
        name=node.name,
        module=module,
        params=names,
        defaults=defaults,
        varargs=a.vararg is not None,
        kwargs=a.kwarg is not None,
    )


def _build_registry(files: List[Path], trees: Dict[Path, ast.Module]) -> Tuple[Dict[str, List[Sig]], Dict[str, Dict[str, Tuple[str, str]]]]:
    """name -> [Sig]（模态内），以及 module -> {local_name: (module_key, func_name)}。"""
    by_name: Dict[str, List[Sig]] = {}
    by_module: Dict[str, Dict[str, Tuple[str, str]]] = {}
    module_key = {p: p.stem for p in files}
    # 先收集所有顶层函数
    for path in files:
        tree = trees[path]
        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                sig = _signature(node, module_key[path])
                by_name.setdefault(node.name, []).append(sig)
    # 再收集每个模块的导入映射（只针对包内定义的函数）
    for path in files:
        tree = trees[path]
        mapping: Dict[str, Tuple[str, str]] = {}
        out: Dict[str, Tuple[str, str]] = {}
        for node in ast.walk(tree):
            if not isinstance(node, ast.ImportFrom) or node.level < 1:
                continue
            target = resolve_relative(path, "." * node.level + (node.module or "")).with_suffix("")
            target_key = target.name
            for alias in node.names:
                local = alias.asname or alias.name
                if alias.name in by_name:
                    out[local] = (target_key, alias.name)
        by_module[module_key[path]] = out
    return by_name, by_module


def check_call_sites(rel: str, module_key: str, tree: ast.Module, registry: Dict[str, List[Sig]], imports: Dict[str, Dict[str, Tuple[str, str]]]) -> List[str]:
    problems: List[str] = []
    local_imports = imports.get(module_key, {})
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Name):
            continue
        func_name = node.func.id
        candidates: List[Sig] = []
        if func_name in local_imports:
            src_module, src_name = local_imports[func_name]
            candidates = [s for s in registry.get(src_name, []) if s.module == src_module]
        elif func_name in registry:
            candidates = [s for s in registry[func_name] if s.module == module_key]
        if not candidates:
            continue
        sig = candidates[0]
        n_pos = sum(1 for a in node.args if not isinstance(a, ast.Starred))
        has_star = any(isinstance(a, ast.Starred) for a in node.args)
        kw_names = {k.arg for k in node.keywords if k.arg is not None}
        has_dstar = any(k.arg is None for k in node.keywords)
        if not sig.varargs and not has_star and n_pos > len(sig.params):
            problems.append(
                f"{rel}:{node.lineno}: {func_name}() got {n_pos} positional args, signature has {len(sig.params)}"
            )
            continue
        if not sig.kwargs and not has_dstar:
            unknown = kw_names - set(sig.params)
            if unknown:
                problems.append(f"{rel}:{node.lineno}: {func_name}() unexpected kwargs {sorted(unknown)}")
        provided = set(sig.params[:n_pos]) | kw_names
        missing = [p for p in sig.required if p not in provided]
        if missing and not has_dstar:
            problems.append(f"{rel}:{node.lineno}: {func_name}() missing required args {missing}")
    return problems


def main() -> int:
    problems: List[str] = []
    cache: Dict[Path, Set[str]] = {}
    trees: Dict[Path, ast.Module] = {}
    for path in module_files():
        try:
            tree = ast.parse(path.read_text(encoding="utf-8"))
        except SyntaxError as exc:
            problems.append(f"{path.name}: syntax error {exc}")
            continue
        cache[path] = defined_names(tree)
        trees[path] = tree

    files = [p for p in module_files() if p in cache]
    registry, imports = _build_registry(files, trees)

    for path in files:
        tree = trees[path]
        rel = f"patchtst_anomaly/{path.name}"
        for module, name, lineno in imported_names(tree):
            target = resolve_relative(path, module).resolve()
            if not target.exists():
                problems.append(f"{rel}:{lineno}: cannot resolve import target {module}")
                continue
            if target in cache and name not in cache[target]:
                problems.append(f"{rel}:{lineno}: from {module} import {name} -- missing in source module")
        problems.extend(check_self_attrs(tree, rel))
        problems.extend(
            check_call_sites(rel, path.stem, tree, registry, imports)
        )

    if problems:
        print("selfcheck failed:")
        for p in problems:
            print("  -", p)
        return 1
    print(f"OK: {len(files)} modules, imports / self-attributes / call signatures all check out")
    return 0


if __name__ == "__main__":
    sys.exit(main())
