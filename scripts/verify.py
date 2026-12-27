"""Single-command ArchAgent verification gate (ruff + pytest + offline audit + optional KB check)."""

from __future__ import annotations

import argparse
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
)
_URL_RE = re.compile(r"https?://[^\s'\"`)]+")
_ALLOWED_URLS = ("http://localhost:11434", "http://127.0.0.1:11434", "http://localhost:8501", "http://www.w3.org/2000/svg")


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

    for py_file in sorted((ROOT / "src").rglob("*.py")):
        text = py_file.read_text(encoding="utf-8", errors="ignore")
        for pat in _FORBIDDEN_CLOUD_PATTERNS:
            if re.search(pat, text):
                print(f"[FAIL] Forbidden cloud/CDN pattern '{pat}' in {py_file.relative_to(ROOT)}")
                ok = False
        for url in _URL_RE.findall(text):
            if not any(url.startswith(prefix) for prefix in _ALLOWED_URLS):
                print(f"[FAIL] Disallowed external URL '{url}' in {py_file.relative_to(ROOT)}")
                ok = False

    print(f"[{'PASS' if ok else 'FAIL'}] Offline & Asset Audit")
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
