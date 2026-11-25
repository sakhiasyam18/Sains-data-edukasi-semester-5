"""Backward-compatible entrypoint delegating to the refactored application in app.py."""

from app import main

if __name__ == "__main__":
    main()
