"""Refresh or check the tracked-file inventory in docs/FORK-DIFFERENCES.md."""
import argparse
from collections import defaultdict
from pathlib import Path
import re
import subprocess

ROOT = Path(__file__).resolve().parents[1]
PAGE = ROOT / "docs" / "FORK-DIFFERENCES.md"
START = "<!-- fork-inventory "
END = "<!-- /fork-inventory -->"
UPSTREAM = "https://github.com/AlienTekOrigin/Pyroclast"


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True).rstrip("\n")


def is_ancestor(ancestor, revision):
    return subprocess.run(["git", "merge-base", "--is-ancestor", ancestor, revision], cwd=ROOT).returncode == 0


def merged_upstream():
    # A clone of the fork alone need not have an upstream remote. Consult
    # its local ref if present, without fetching or advancing the branch.
    ref = "refs/remotes/upstream/main"
    if subprocess.run(["git", "show-ref", "--verify", "--quiet", ref], cwd=ROOT).returncode == 0:
        return git("merge-base", "HEAD", ref)


def inventory(base, staged):
    # The full diff includes every benchmark artifact. Keep their row compact.
    target = ["--cached"] if staged else []
    entries = git("diff", *target, "--no-renames", "--name-status", "-z", base, "--").split("\0")
    folders = defaultdict(lambda: defaultdict(list))
    for status, path in zip(entries[::2], entries[1::2]):
        folder, _, name = path.rpartition("/")
        if path.startswith("docs/bench-results/"):
            folder, name = "docs/bench-results", "report"
        folders[folder or "."][status].append(name)
    labels = {"A": "new", "M": "changed", "D": "removed", "T": "type changed"}
    lines = [f"{START}{base} -->",
             f"Compared with [AlienTekOrigin at `{base[:7]}`]({UPSTREAM}/commit/{base}). "
             f"[View the complete fork diff](https://github.com/tuukka-miettinen/Pyroclast/compare/{base}...perf/deepseek-mainframe).",
             "", "| Directory | Change | Files |", "| --- | --- | --- |"]
    for folder, kinds in sorted(folders.items()):
        for status, names in sorted(kinds.items()):
            if folder == "docs/bench-results":
                summary = f"{len(names)} benchmark and report files"
            else:
                summary = ", ".join(f"`{name}`" for name in names)
            lines.append(f"| `{folder}` | {labels.get(status, status)} | {summary} |")
    return "\n".join(lines + [END])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", help="Upstream revision already merged into HEAD. Defaults to the recorded commit.")
    parser.add_argument("--staged", action="store_true", help="Compare the index with upstream, excluding unfinished edits.")
    parser.add_argument("--check", action="store_true", help="Report a stale inventory without editing the page.")
    args = parser.parse_args()
    page = (git("show", ":docs/FORK-DIFFERENCES.md") + "\n" if args.staged and args.check
            else PAGE.read_text(encoding="utf-8"))
    before, _, rest = page.partition(START)
    old, marker, after = rest.partition(END)
    match = re.match(r"([0-9a-f]{40}) -->", old)
    if not marker or not match or START in after:
        parser.error("Expected one fork inventory on the page")
    base = git("rev-parse", "--verify", "--end-of-options", (args.base or match[1]) + "^{commit}")
    if not is_ancestor(base, "HEAD"):
        parser.error("Use an upstream commit already merged into this branch")
    if not args.base:
        latest = merged_upstream()
        if latest and latest != base and is_ancestor(base, latest):
            raise SystemExit(f"Review the upstream merge and run tools/fork_diff.py --base {latest}.")
    updated = before + inventory(base, args.staged) + after
    if updated != page:
        if args.check:
            raise SystemExit("Fork inventory is stale. Review the summary and run tools/fork_diff.py.")
        PAGE.write_text(updated, encoding="utf-8")
    print(f"Compared tracked files with {base[:7]}. Review behavior changes in the summary separately.")


if __name__ == "__main__":
    main()
