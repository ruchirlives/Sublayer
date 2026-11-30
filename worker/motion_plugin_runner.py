"""Process entry point for a locally installed, explicitly enabled motion plugin."""
import contextlib
import json
import runpy
import sys


def main():
    request = json.load(sys.stdin)
    with contextlib.redirect_stdout(sys.stderr):
        exports = runpy.run_path(sys.argv[1])
        result = exports["evaluate"](request)
    json.dump(result, sys.stdout, allow_nan=False)


if __name__ == "__main__":
    main()
