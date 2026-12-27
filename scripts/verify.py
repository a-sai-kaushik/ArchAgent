"""Single-command ArchAgent verification gate (ruff + pytest + offline audit + optional KB check)."""

from __future__ import annotations

import argparse
import ast
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

_FORBIDDEN_CLOUD_PATTERNS = (
    r"\bimport\s+openai\b",
    r"\bfrom\s+openai\b",
    r"\bimport\s+anthropic\b",
    r"\bfrom\s+anthropic\b",
    r"\bimport\s+groq\b",
    r"\bfrom\s+groq\b",
    r"unpkg\.com",
    r"jsdelivr\.net",
    r"cdnjs\.cloudflare\.com",
    r"fonts\.googleapis\.com",
    r"fonts\.gstatic\.com",
    r"cdn\.skypack\.dev",
    r"esm\.sh",
)
_NETWORK_RUNTIME_PATTERNS = (
    r"\bfetch\s*\(",
    r"\bXMLHttpRequest\b",
    r"\bWebSocket\b",
    r"\bEventSource\b",
    r"\bnavigator\.sendBeacon\b",
    r"\bimportScripts\s*\(",
    r"@import\s+url\(\s*['\"]?https?://",
)
_URL_RE = re.compile(r"https?://[^\s'\"`)]+")
_PATH_CALL_NAMES = frozenset({"open", "Path", "read_text", "write_text", "read_bytes", "write_bytes"})
_TRAVERSAL_LITERAL_RE = re.compile(r"(?:^|[\\/])\.\.(?:[\\/]|$)")
_ALLOWED_URL_PREFIXES = (
    "http://localhost:11434",
    "http://127.0.0.1:11434",
    "http://localhost:8501",
    "http://127.0.0.1:8501",
    "http://www.w3.org/2000/svg",
    "http://www.w3.org/1999/xhtml",
    "http://www.w3.org/1999/xlink",
)
# Exact vendored library exceptions (never broadened to domains or other files)
_VENDORED_THREE_REL = Path("src/archagent/viz/assets/three.min.js")
_VENDORED_THREE_EXACT_URLS = frozenset({"https://github.com/mrdoob/three.js/pull/23228"})
_WEB_AND_PY_SUFFIXES = frozenset({".py", ".html", ".htm", ".js", ".mjs", ".css"})


def _run(label: str, cmd: list[str]) -> bool:
    print(f"\n=== {label} ===")
    res = subprocess.run(cmd, cwd=ROOT)
    ok = res.returncode == 0
    print(f"[{'PASS' if ok else 'FAIL'}] {label}")
    return ok


def _offline_audit() -> bool:
    print("\n=== Offline & Asset Audit ===")
    ok = True
    assets_dir = ROOT / "src" / "archagent" / "viz" / "assets"
    for fname in ("three.min.js", "OrbitControls.js"):
        fpath = assets_dir / fname
        if not fpath.exists() or fpath.stat().st_size < 1000:
            print(f"[FAIL] Missing vendored Three.js asset: {fpath}")
            ok = False

    self_path = Path(__file__).resolve()
    scan_roots = [ROOT / "src", ROOT / "scripts"]
    scanned_count = 0
    for scan_root in scan_roots:
        if not scan_root.exists():
            continue
        for asset_file in sorted(scan_root.rglob("*")):
            if not asset_file.is_file() or asset_file.suffix.lower() not in _WEB_AND_PY_SUFFIXES:
                continue
            if asset_file.resolve() == self_path:
                continue
            rel = asset_file.relative_to(ROOT)
            is_vendored_three = rel == _VENDORED_THREE_REL
            scanned_count += 1
            text = asset_file.read_text(encoding="utf-8", errors="ignore")

            for pat in _FORBIDDEN_CLOUD_PATTERNS:
                if re.search(pat, text):
                    print(f"[FAIL] Forbidden cloud/CDN pattern '{pat}' in {rel}")
                    ok = False

            for url in _URL_RE.findall(text):
                if any(url.startswith(prefix) for prefix in _ALLOWED_URL_PREFIXES):
                    continue
                if is_vendored_three and url in _VENDORED_THREE_EXACT_URLS:
                    continue
                print(f"[FAIL] Disallowed external URL '{url}' in {rel}")
                ok = False

            for pat in _NETWORK_RUNTIME_PATTERNS:
                if is_vendored_three and pat == r"\bfetch\s*\(":
                    # Vendored Three.js r147 defines FileLoader/ImageBitmapLoader using fetch()
                    continue
                if re.search(pat, text):
                    print(f"[FAIL] Network-capable runtime pattern '{pat}' in {rel}")
                    ok = False

    print(f"Scanned {scanned_count} source/web asset files.")
    print(f"[{'PASS' if ok else 'FAIL'}] Offline & Asset Audit")
    return ok


def _security_scan() -> bool:
    print("\n=== Security Scan ===")
    ok = True
    self_path = Path(__file__).resolve()
    scanned_count = 0
    for scan_root in (ROOT / "src", ROOT / "scripts"):
        if not scan_root.exists():
            continue
        for py_file in sorted(scan_root.rglob("*.py")):
            if py_file.resolve() == self_path:
                continue
            scanned_count += 1
            rel = py_file.relative_to(ROOT)
            text = py_file.read_text(encoding="utf-8", errors="ignore")
            try:
                tree = ast.parse(text, filename=str(rel))
            except SyntaxError as exc:
                print(f"[FAIL] SyntaxError parsing {rel}: {exc}")
                ok = False
                continue

            for node in ast.walk(tree):
                if not isinstance(node, ast.Call):
                    continue
                line_no = getattr(node, "lineno", 0)
                func = node.func

                if isinstance(func, ast.Name) and func.id in {"eval", "exec"}:
                    print(f"[FAIL] Unsafe call ({func.id}()) at {rel}:{line_no}")
                    ok = False
                elif isinstance(func, ast.Attribute):
                    if func.attr == "system" and isinstance(func.value, ast.Name) and func.value.id == "os":
                        print(f"[FAIL] Unsafe call (os.system()) at {rel}:{line_no}")
                        ok = False
                    elif (
                        func.attr in {"load", "loads"}
                        and isinstance(func.value, ast.Name)
                        and func.value.id == "pickle"
                    ):
                        print(f"[FAIL] Unsafe call (pickle.{func.attr}()) at {rel}:{line_no}")
                        ok = False
                    elif func.attr == "extractall":
                        print(f"[FAIL] Unsafe call (unvalidated extractall()) at {rel}:{line_no}")
                        ok = False

                for kw in node.keywords:
                    if kw.arg == "shell" and isinstance(kw.value, ast.Constant) and kw.value.value is True:
                        print(f"[FAIL] Unsafe subprocess shell=True at {rel}:{line_no}")
                        ok = False

                func_name = func.id if isinstance(func, ast.Name) else (func.attr if isinstance(func, ast.Attribute) else "")
                if func_name in _PATH_CALL_NAMES:
                    for arg in node.args:
                        if (
                            isinstance(arg, ast.Constant)
                            and isinstance(arg.value, str)
                            and _TRAVERSAL_LITERAL_RE.search(arg.value)
                        ):
                            print(f"[FAIL] Literal path traversal in {func_name}() at {rel}:{line_no}")
                            ok = False

    print(f"Scanned {scanned_count} Python files.")
    print(f"[{'PASS' if ok else 'FAIL'}] Security Scan")
    return ok


def _check_kb_manifest() -> bool:
    print("\n=== KB Manifest Freshness Check ===")
    from archagent.config import get_settings
    from archagent.rag.store import LocalKnowledgeStore

    store = LocalKnowledgeStore(get_settings())
    if store.is_index_stale():
        print("[FAIL] ChromaDB index manifest is missing or stale vs knowledge_base/.")
        print("       Run: .venv\\Scripts\\python.exe scripts/ingest_kb.py --rebuild")
        return False
    manifest = store.read_manifest() or {}
    print(f"[PASS] KB manifest current (fingerprint={str(manifest.get('fingerprint', ''))[:12]}, chunks={manifest.get('total_chunks', 0)})")
    return True


def main() -> int:
    parser = argparse.ArgumentParser(description="Run ArchAgent quality gates.")
    parser.add_argument("--check-kb", action="store_true", help="Also verify ChromaDB KB manifest freshness.")
    args = parser.parse_args()

    py = sys.executable
    checks = [
        _run("Ruff Lint", [py, "-m", "ruff", "check", "src", "tests", "scripts"]),
        _run("Pytest Suite", [py, "-m", "pytest", "-q"]),
        _offline_audit(),
        _security_scan(),
    ]
    if args.check_kb:
        checks.append(_check_kb_manifest())

    if all(checks):
        print("\nALL VERIFICATION GATES PASSED.")
        return 0
    print("\nONE OR MORE VERIFICATION GATES FAILED.")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
