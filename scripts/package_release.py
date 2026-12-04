"""Create a source-only ZIP, including an independently verifiable SHA-256 manifest."""
import argparse
import hashlib
from pathlib import Path
import re
import zipfile

ROOT = Path(__file__).resolve().parents[1]
TOP = {"README.md", "README.zh-CN.md", "LICENSE", "NOTICE", "VENDORED_SOURCES.json",
       "requirements.txt", "requirements.lock", "pyproject.toml", ".gitignore"}
FOLDERS = {"src", "vendor", "scripts", "configs", "docs", "tests", "licenses"}


def release_files():
    paths = []
    for path in ROOT.rglob("*"):
        relative = path.relative_to(ROOT)
        if not (str(relative) in TOP or relative.parts[0] in FOLDERS): continue
        if any(x in {"__pycache__", ".pytest_cache", ".ruff_cache"} for x in relative.parts): continue
        if path.is_dir(): continue
        if path.is_symlink(): raise ValueError(f"Symlinks are not release artifacts: {relative}")
        if path.suffix in {".pyc", ".pyo", ".log"}: continue
        if path.suffix in {".safetensors", ".pt", ".distcp", ".parquet", ".npz", ".npy", ".bin"}:
            raise ValueError(f"Model/data payload in source release: {relative}")
        if path.stat().st_size > 2 * 1024**2: raise ValueError(f"Unexpected large file: {relative}")
        content = path.read_text(encoding="utf-8")
        if re.search(r"/mgData[14]/fhb/|/home/gpu[0-9]+/", content):
            raise ValueError(f"Private workstation path in release: {relative}")
        if re.search(r"(?:sk-proj-|AKIA)[A-Za-z0-9_-]{16,}", content):
            raise ValueError(f"Possible credential in release: {relative}")
        if path.suffix == ".py": compile(content, str(relative), "exec")
        paths.append(path)
    return sorted(paths)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.exists(): raise FileExistsError(args.output)
    paths = release_files()
    manifest = "".join(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(ROOT)}\n" for p in paths)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(args.output, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
        for path in paths:
            info = zipfile.ZipInfo("ReAnchor/" + str(path.relative_to(ROOT)), date_time=(2026, 12, 4, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = (0o100755 if path.suffix == ".sh" else 0o100644) << 16
            archive.writestr(info, path.read_bytes())
        info = zipfile.ZipInfo("ReAnchor/SOURCE_MANIFEST.sha256", date_time=(2026, 12, 4, 0, 0, 0))
        info.compress_type = zipfile.ZIP_DEFLATED
        archive.writestr(info, manifest)
    digest = hashlib.sha256(args.output.read_bytes()).hexdigest()
    args.output.with_name(args.output.name + ".sha256").write_text(f"{digest}  {args.output.name}\n")
    print(f"Packaged {len(paths)} source files: {args.output} ({args.output.stat().st_size} bytes)")
    print(f"SHA-256 {digest}")


if __name__ == "__main__": main()
