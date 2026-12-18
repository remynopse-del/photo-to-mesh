from html.parser import HTMLParser
from pathlib import Path


class StudioMarkup(HTMLParser):
    def __init__(self):
        super().__init__()
        self.ids = set()
        self.pages = set()
        self.data_page_values = set()
        self.inputs = []

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if attrs.get("id"):
            self.ids.add(attrs["id"])
        if tag == "section" and "page" in attrs.get("class", "").split():
            self.pages.add(attrs.get("id"))
        if attrs.get("data-page"):
            self.data_page_values.add(attrs["data-page"])
        if tag == "input":
            self.inputs.append((attrs.get("id"), attrs.get("type"), attrs.get("accept")))


def test_mobile_studio_has_all_primary_sections_and_navigation():
    source = Path("web/studio/index.html").read_text(encoding="utf-8")
    parser = StudioMarkup()
    parser.feed(source)
    expected = {"home", "capture", "projects", "models", "exports", "settings"}
    assert expected <= parser.pages
    assert expected <= parser.data_page_values
    assert {"mediaInput", "projectName", "subject", "prepareBtn", "clearBtn"} <= parser.ids


def test_mobile_studio_supports_media_intake_and_local_glb_preview():
    source = Path("web/studio/index.html").read_text(encoding="utf-8")
    parser = StudioMarkup()
    parser.feed(source)
    assert any(i == "mediaInput" and t == "file" and "image/*" in (a or "") for i, t, a in parser.inputs)
    assert any(i == "modelInput" and t == "file" and ".glb" in (a or "") for i, t, a in parser.inputs)
    assert "model-viewer" in source
    assert "touch-action" in source or "camera-controls" in source


def test_preview_does_not_claim_reconstruction_is_connected():
    source = Path("web/studio/index.html").read_text(encoding="utf-8").lower()
    assert "configure form3d_api_base to connect the backend" in source.lower()
    assert "draft saved locally" in source.lower()


def test_capture_ui_has_opt_in_persistent_api_upload():
    source = Path("web/studio/index.html").read_text(encoding="utf-8")
    assert "window.FORM3D_API_BASE" in source
    assert "/api/v1/projects" in source
    assert "FormData()" in source
    assert "Start a reconstruction from its project card" in source
    assert "startReconstruction" in source
    assert "/reconstruction-jobs" in source


def test_reconstruction_ui_offers_mapanything():
    source = Path("web/studio/index.html").read_text(encoding="utf-8")
    assert 'value="mapanything"' in source
    assert "MapAnything" in source


def test_reconstruction_ui_offers_triposr_single_view_option():
    source = Path("web/studio/index.html").read_text(encoding="utf-8")
    assert 'value="triposr"' in source
    assert "TripoSR" in source
