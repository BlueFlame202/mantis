"""The core library (src/fgsd) must not depend on experiments; experiments must stay runnable.

Core = methods and abstractions anyone can reuse. Experiments = choices of data and analyses
that use the core to test hypotheses. Keeping the dependency one-way is what lets the
experiments be rewritten freely.
"""
import ast
import importlib
import py_compile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
CORE = sorted((ROOT / "src" / "fgsd").rglob("*.py"))
EXPERIMENTS = sorted((ROOT / "experiments").rglob("*.py"))

# Every experiment module must be importable without side effects: work belongs under
# `if __name__ == "__main__":`, because fgsd's process pools re-import the main module in each
# worker (forkserver), and an unguarded script would re-run itself there and crash the pool.
IMPORTABLE = sorted(".".join(p.relative_to(ROOT).with_suffix("").parts).removesuffix(".__init__")
                    for p in EXPERIMENTS)


def _imports(path: Path) -> set[str]:
    mods = set()
    for n in ast.walk(ast.parse(path.read_text())):
        if isinstance(n, ast.Import):
            mods |= {a.name for a in n.names}
        elif isinstance(n, ast.ImportFrom) and n.module and not n.level:
            mods.add(n.module)
    return mods


@pytest.mark.parametrize("path", CORE, ids=lambda p: str(p.relative_to(ROOT)))
def test_core_never_imports_experiments(path):
    bad = {m for m in _imports(path) if m == "experiments" or m.startswith("experiments.")}
    assert not bad, f"{path.name} imports {bad}"


@pytest.mark.parametrize("path", EXPERIMENTS, ids=lambda p: str(p.relative_to(ROOT)))
def test_experiment_files_compile(path):
    py_compile.compile(str(path), doraise=True)


@pytest.mark.parametrize("module", IMPORTABLE)
def test_experiment_modules_import(module, monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT))
    importlib.import_module(module)
