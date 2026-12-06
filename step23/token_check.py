#!/usr/bin/env python3
"""Step 23: read-only check that the model-hub tokens are usable.

Both platforms issue *artifact* tokens (download/upload), not GPU control, so a
token can only be proven by touching one of your own repositories. This script
therefore does two things:

1. always: checks that the env var exists and looks like the right format
   (never prints the secret);
2. optionally, if you pass your own repo id: performs an authenticated read
   against that repo, which is the real proof the token works.

Examples
--------
    python token_check.py
    python token_check.py --modelscope-repo me/capstone-results
    python token_check.py --aistudio-repo me/capstone-results

Requires ``aistudio-sdk`` only for the AI Studio check::

    pip install aistudio-sdk
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys

MS_VAR = "MODELSCOPE_API_TOKEN"
AS_VAR = "AISTUDIO_ACCESS_TOKEN"
MS_GIT = "https://www.modelscope.cn"


def mask(value: str) -> str:
    return f"{value[:4]}…{'*' * 6}" if value else "-"


def report(name: str) -> str:
    value = os.environ.get(name, "").strip()
    if not value:
        print(f"[missing] {name}: not set in this process env")
        return ""
    print(f"[ok] {name}: len={len(value)} prefix={mask(value)}")
    return value


def check_modelscope(token: str, repo: str) -> bool:
    # Public repos answer anonymous clones, so we hit *your* repo where the
    # server enforces credentials.
    url = MS_GIT.replace("://", f"://oauth2:{token}@") + f"/{repo}.git"
    env = {**os.environ, "GIT_TERMINAL_PROMPT": "0", "GIT_ASKPASS": "true"}
    try:
        proc = subprocess.run(["git", "ls-remote", url], env=env,
                              capture_output=True, text=True, timeout=45)
    except (OSError, subprocess.TimeoutExpired) as exc:
        print(f"[fail] ModelScope: {type(exc).__name__}: {exc}")
        return False
    if proc.returncode == 0:
        print(f"[ok] ModelScope: authenticated read of {repo} succeeded")
        return True
    detail = (proc.stderr or "").strip().splitlines()
    line = detail[-1] if detail else "git ls-remote failed"
    print(f"[fail] ModelScope: {line.replace(token, '***')}")
    return False


def check_aistudio(token: str, repo: str) -> bool:
    try:
        from aistudio_sdk.requests.hub import request_aistudio_repo_visible
    except ImportError:
        print("[skip] AI Studio: pip install aistudio-sdk to enable this check")
        return False
    try:
        resp = request_aistudio_repo_visible(token=token, repoId=repo)
    except Exception as exc:  # noqa: BLE001
        print(f"[fail] AI Studio: {type(exc).__name__}: {str(exc)[:160]}")
        return False
    code = (resp or {}).get("errorCode")
    if code in (0, "0", None):
        print(f"[ok] AI Studio: authenticated read of {repo} succeeded")
        return True
    print(f"[fail] AI Studio: {resp.get('errorMsg')} (errorCode={code})")
    return False


def main() -> int:
    parser = argparse.ArgumentParser(description="check ModelScope / AI Studio tokens")
    parser.add_argument("--modelscope-repo", help="your own repo id, e.g. me/results")
    parser.add_argument("--aistudio-repo", help="your own repo id, e.g. me/results")
    args = parser.parse_args()

    ms = report(MS_VAR)
    aist = report(AS_VAR)
    print()

    ok = bool(ms) or bool(aist)
    if ms and args.modelscope_repo:
        ok &= check_modelscope(ms, args.modelscope_repo)
    if aist and args.aistudio_repo:
        ok &= check_aistudio(aist, args.aistudio_repo)
    if not (args.modelscope_repo or args.aistudio_repo):
        print("note: presence-only. Pass --modelscope-repo / --aistudio-repo "
              "(a repo you own) for a real authentication test.")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
