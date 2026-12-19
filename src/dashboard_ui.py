"""Single-page Obsidian Broadcast Studio UI for Khmer AutoDub Dashboard."""

from pathlib import Path

_UI_DIR = Path(__file__).resolve().parent / "ui"


def render_dashboard_html() -> str:
    """Assemble studio HTML with embedded CSS and JS assets."""
    template = (_UI_DIR / "studio.html").read_text(encoding="utf-8")
    css = (_UI_DIR / "studio.css").read_text(encoding="utf-8")
    js = (_UI_DIR / "studio.js").read_text(encoding="utf-8")
    return template.replace("/*__STUDIO_CSS__*/", css, 1).replace("/*__STUDIO_JS__*/", js, 1)


DASHBOARD_HTML = render_dashboard_html()
