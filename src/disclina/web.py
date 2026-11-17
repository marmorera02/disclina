"""The browser page: input forms when served locally, or a self-contained report page."""

from __future__ import annotations

import json
from html import escape
from pathlib import Path

_APP = Path(__file__).parent / "webui" / "app.html"


def app_page() -> str:
    return _APP.read_text(encoding="utf-8")


def report_page(data: dict) -> str:
    """One .html file with the report and 3D view embedded; works offline and can be e-mailed."""
    payload = json.dumps(data).replace("</", "<\\/")
    page = app_page().replace("/*__REPORT__*/null", payload, 1)
    return page.replace(
        "<title>Disclina</title>", f"<title>Disclina: {escape(data['name'])}</title>", 1
    )
