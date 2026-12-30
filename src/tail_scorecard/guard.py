"""What every application's commands share: the error of a command that cannot run, and the reading-rules guard.

It is its own module so that an application's commands and the command line can both import it.
"""

import subprocess


class UsageError(Exception):
    """The command cannot run as asked. The message is one line."""


def _git(*args: str, cwd: str | None = None) -> subprocess.CompletedProcess:
    return subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True, check=False)


def require_reading_rules(path: str) -> None:
    """Refuse unless the reading rules at path are in HEAD, and unchanged, in the working directory's repository."""
    refusal = f"{path} must be committed and unmodified before a backtest"
    try:
        top = _git("rev-parse", "--show-toplevel")
        if top.returncode != 0:
            raise UsageError(f"{refusal}: the working directory is not in a git repository")
        root = top.stdout.strip()
        if _git("cat-file", "-e", f"HEAD:{path}", cwd=root).returncode != 0:
            raise UsageError(f"{refusal}: it is not committed")
        if _git("diff", "--quiet", "HEAD", "--", path, cwd=root).returncode != 0:
            raise UsageError(f"{refusal}: it differs from the committed file")
    except OSError:
        raise UsageError(f"{refusal}: git could not be run") from None
