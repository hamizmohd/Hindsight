"""Entry point. A crash while loading must exit 3: Python's own 1 would read as "block"."""

import sys


def main() -> int:
    if sys.argv[1:2] == ["serve"] and not {"-h", "--help"} & set(sys.argv):
        print("Starting Hindsight...", file=sys.stderr, flush=True)  # loading takes seconds
    try:
        from .cli import main as run
    except Exception as exc:
        print(f"internal error: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 3
    return run()


if __name__ == "__main__":
    sys.exit(main())
