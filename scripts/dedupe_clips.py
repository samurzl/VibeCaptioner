#!/usr/bin/env python3
from vibecaptioner.cli import main


if __name__ == "__main__":
    main(["dedupe-clips", *(__import__("sys").argv[1:])])
