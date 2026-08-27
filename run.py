"""StatementParse launcher (PyInstaller entry point).

Frozen executables have no package context for `app/main.py`'s relative
imports, so the spec targets this top-level launcher instead.
"""

from app.main import main

if __name__ == "__main__":
    raise SystemExit(main())
