"""Entry point. A crash while loading must exit 3: Python's own 1 would read as "block"."""

import os
import sys


def configure_threads() -> None:
    """Keep native worker pools bounded unless the operator set a thread count."""
    for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"):
        os.environ.setdefault(variable, "1")


def main() -> int:
    # NumPy reads these at import time. Library users manage their own environment.
    configure_threads()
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
