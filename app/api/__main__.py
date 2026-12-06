"""Development server entry point with auto-reload: ``python -m app.api``."""

from __future__ import annotations

import uvicorn


def main() -> None:
    uvicorn.run(
        "app.api.main:app",
        host="127.0.0.1",
        port=8000,
        reload=True,
        reload_dirs=["app"],
    )


if __name__ == "__main__":
    main()
