"""Runnable module entrypoint for ``python -m rl_memory_forager``."""

import sys

from .cli import main

if __name__ == "__main__":
    sys.exit(main())
