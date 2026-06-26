#!/usr/bin/env python3
from vibecaptioner.cli import main


if __name__ == "__main__":
    main(["prune-motion-filter", *(__import__("sys").argv[1:])])
