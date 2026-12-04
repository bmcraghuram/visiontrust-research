# Repository privacy and artifact policy

GitHub repository metadata was verified private during initialization. Do not change visibility. Verify GitHub Settings before future releases and periodically recheck; `.gitignore` cannot enforce visibility.

Never commit datasets, restricted inputs, weights, credentials, token-bearing URLs, large caches, notebook outputs, personal Drive exports or machine-specific secrets. Artifacts belong under ignored `data/`, `runs/`, `checkpoints/`, `outputs/`, or the project's Drive root. Small manually reviewed JSON/text summaries in `research/evidence/` may be tracked.

Run `python scripts/check_artifacts.py` after staging, and review `git diff --cached`. It reads staged content rather than relying only on the working tree. Use `--tracked` for tracked files. Pattern checks are limited; never treat them as proof of absence of secrets. No credentials are needed in project configuration.

Use the local Git credential manager for pushes. Colab prompts for a short-lived read-only token and passes a transient HTTP authorization header to the clone process; it does not save the token to disk or command arguments. Revoke the token when finished. The remote remains a plain HTTPS URL.
