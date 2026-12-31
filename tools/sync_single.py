"""Refresh the standalone single-lens kernel from a local lcbinint repository."""
import argparse
from pathlib import Path
import subprocess

sources = (
    "include/lcbinint/single.hpp",
    "src/lcbinint/magnification/single.cpp",
    "src/lcbinint/magnification/single_series.hpp",
    "src/lcbinint/magnification/single_photometry.inc",
)
dest = Path(__file__).resolve().parents[1] / "vendor" / "lcbinint"

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repository", type=Path)
    parser.add_argument("--revision", default=(dest / "REVISION").read_text().strip())
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    def git(*cmd):
        return subprocess.check_output(["git", *cmd], cwd=args.repository)
    rev = git("rev-parse", "--verify", args.revision + "^{commit}").decode().strip()
    files = {dest / Path(path).name: git("show", f"{rev}:{path}") for path in sources}
    files[dest / "REVISION"] = (rev + "\n").encode()
    for path, data in files.items():
        if args.check:
            if path.read_bytes() != data:
                raise SystemExit(f"Out of sync: {path.name}")
        else:
            path.write_bytes(data)

if __name__ == "__main__":
    main()
