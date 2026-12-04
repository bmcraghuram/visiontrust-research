"""Check staged files (or all tracked files with --tracked) before committing."""
import re
import subprocess
import sys
from pathlib import Path


def main():
    args = ["git", "ls-files", "-z"] if "--tracked" in sys.argv else [
        "git", "diff", "--cached", "--name-only", "--diff-filter=ACM", "-z"]
    files = subprocess.check_output(args).decode().split("\0")
    issues = []
    forbidden = {"data", "datasets", "runs", "checkpoints", "outputs", "artifacts", ".aws", ".venv", "__pycache__", ".ssh", ".credentials"}
    suffixes = {".pt", ".pth", ".ckpt", ".safetensors", ".onnx", ".tar", ".gz", ".zip", ".jpg", ".jpeg", ".png", ".pem", ".key", ".bin", ".pkl", ".pickle", ".npy", ".npz", ".parquet", ".h5", ".hdf5", ".tfrecord"}
    for name in filter(None, files):
        path = Path(name)
        credential_name = (path.name.startswith((".env", "client_secret", "credentials", "token"))
                           or "service_account" in path.name or path.name in (".netrc", ".git-credentials"))
        if forbidden.intersection(path.parts) or path.suffix.lower() in suffixes or credential_name:
            issues.append(f"Forbidden artifact/credential path: {name}")
            continue
        raw = subprocess.check_output(["git", "show", f":{name}"])
        if len(raw) > 1024 * 1024:
            issues.append(f"File larger than 1 MiB: {name}")
        if re.search(rb"(?:gh[pousr]_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{30,}|AKIA[A-Z0-9]{16}|-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----)", raw):
            issues.append(f"Possible credential: {name}")
        if path.suffix == ".ipynb":
            import json
            notebook = json.loads(raw)
            if any(c.get("outputs") or c.get("execution_count") is not None for c in notebook["cells"]):
                issues.append(f"Notebook has saved outputs: {name}")
    if issues:
        raise SystemExit("\n".join(issues))
    print(f"Artifact check passed ({len([f for f in files if f])} files); manual review still required.")


if __name__ == "__main__":
    main()
