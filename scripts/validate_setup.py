"""Record actual local software execution; never substitutes for Colab testing."""
import compileall
import datetime
import io
import subprocess
import sys
import unittest
from pathlib import Path

from visiontrust.io import write_json


def main():
    root = Path(__file__).resolve().parents[1]
    evidence = root / "research/evidence"
    evidence.mkdir(parents=True, exist_ok=True)
    output = io.StringIO()
    suite = unittest.defaultTestLoader.discover(str(root / "tests"))
    result = unittest.TextTestRunner(stream=output, verbosity=2).run(suite)
    text = output.getvalue()
    (evidence / "software-tests.txt").write_text(text, encoding="utf-8")
    print(text)
    check = subprocess.run([sys.executable, "-m", "pip", "check"], capture_output=True, text=True)
    compiled = all(compileall.compile_dir(str(root / path), quiet=1) for path in ("src", "scripts", "tests"))
    report = {"recorded_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
              "tests_run": result.testsRun, "passed": result.testsRun - len(result.skipped) - len(result.failures) - len(result.errors),
              "skipped": [{"test": str(case), "reason": reason} for case, reason in result.skipped],
              "failures": len(result.failures), "errors": len(result.errors), "compileall_passed": compiled,
              "pip_check": {"returncode": check.returncode, "output": check.stdout.strip(), "stderr": check.stderr.strip()},
              "scope": "Local Windows CPU; mocked CUDA detection is not GPU execution"}
    write_json(evidence / "software-tests.json", report)
    print(check.stdout)
    raise SystemExit(0 if result.wasSuccessful() and compiled and check.returncode == 0 else 1)


if __name__ == "__main__":
    main()
