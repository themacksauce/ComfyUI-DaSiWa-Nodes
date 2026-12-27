"""H3 Forge falls back to browser-supplied pictures when hashed files are absent."""
import base64
import io
import sys
from pathlib import Path

import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from nodes import h3_forge as forge
from nodes import h3_people as people
from nodes.llm_backends import ForgeError

HASH = "a" * 64


def _png_bytes(color=(255, 0, 0), size=(64, 32)):
    buf = io.BytesIO()
    Image.new("RGB", size, color).save(buf, format="PNG")
    return buf.getvalue()


def _b64(raw=None, **kwargs):
    return base64.b64encode(raw if raw is not None else _png_bytes(**kwargs)).decode()


I2VA_RAW = "\n".join([
    "===SEGMENT: Detailed description ===",
    "integrated_multimodal_description: The person from <Picture 1> waves at the camera.",
    "===SEGMENT: Soundscape ===",
    "Room tone.",
    "===SEGMENT: Music ===",
    "N/A",
])


class Seeing:
    def __init__(self, raw="A person with red hair."):
        self.raw, self.calls, self.unloads, self.base = raw, [], [], "http://127.0.0.1:8099"

    def models(self):
        return [{"id": "openai:fixture"}, {"id": "openai:r4"}, {"id": "openai:qwen-vl"}, {"id": "openai:test"}]

    def can_see(self, name):
        return True

    def unload(self, name):
        self.unloads.append(name)
        return True

    def chat(self, *args, **kwargs):
        self.calls.append(args)
        return self.raw, {}


def test_decode_inline_image_accepts_data_urls_and_rejects_junk():
    raw = _png_bytes()
    assert forge.decode_inline_image(_b64(raw)) == raw
    assert forge.decode_inline_image("data:image/png;base64," + _b64(raw)) == raw
    with pytest.raises(ValueError, match="not valid base64"):
        forge.decode_inline_image("%%%")
    with pytest.raises(ValueError, match="not a valid picture"):
        forge.decode_inline_image(_b64(b"not-an-image"))
    with pytest.raises(ValueError, match="too large"):
        forge.decode_inline_image("A" * (forge.INLINE_B64_MAX_CHARS + 4))


def test_local_file_still_wins_over_inline_bytes(tmp_path):
    Image.new("RGB", (16, 16), "blue").save(tmp_path / "local.png")
    encoded = forge._forge_image_b64("local.png", str(tmp_path), _b64(color=(255, 0, 0)))
    decoded = Image.open(io.BytesIO(base64.b64decode(encoded)))
    assert decoded.getpixel((0, 0))[2] > 200


def test_missing_hash_uses_inline_image_crop_and_size(tmp_path):
    raw = _png_bytes(size=(400, 200), color=(0, 0, 255))
    payload = _b64(raw)
    path = f"{HASH}.png"
    encoded = forge._forge_image_b64(path, str(tmp_path), payload)
    image = Image.open(io.BytesIO(base64.b64decode(encoded)))
    assert image.size[0] <= 1024 and image.getpixel((0, 0))[2] > 200
    cropped = forge._forge_image_b64(path, str(tmp_path), payload, crop=[0.25, 0.0, 0.5, 1.0])
    cut = Image.open(io.BytesIO(base64.b64decode(cropped)))
    assert cut.size == (116, 200)
    assert forge._forge_picture_size(path, str(tmp_path), payload) == (400, 200)
    assert people.crop_image_b64(raw, [0.25, 0.0, 0.5, 1.0])
    assert people.picture_size(raw) == (400, 200)


def test_generate_reads_inline_pictures_when_hash_is_absent(tmp_path, monkeypatch):
    model = Seeing(I2VA_RAW)
    monkeypatch.setattr(forge, "backends", lambda settings: {"openai": model})
    body = {
        "mode": "I2VA", "model": "openai:fixture", "brief": "The person waves.", "duration": 5,
        "references": [{"kind": "image", "role": "keyframe", "path": f"{HASH}.jpg", "image_b64": _b64()}],
    }
    result = forge._generate(body, str(tmp_path), None, None)
    assert result["saw_images"] == 1
    assert model.calls and model.calls[0][3]


def test_cast_crops_inline_picture_when_hash_is_absent(tmp_path, monkeypatch):
    model = Seeing("Red hair, blue coat.\nKept: red hair, blue coat")
    monkeypatch.setattr(forge, "backends", lambda settings: {"openai": model})
    boxes = [{"n": 1, "box": [0.1, 0.1, 0.6, 0.9]}]
    body = {
        "model": "openai:r4", "mode": "REF2VA", "brief": "", "character": 1,
        "references": [{
            "kind": "image", "role": "subject", "easy_role": "character-1",
            "path": f"{HASH}.png", "image_b64": _b64(size=(200, 200)),
            "picture_kinds": ["character"], "who": [1], "boxes": boxes,
        }],
    }
    result = forge.read_cast(body, str(tmp_path))
    assert "Red hair" in result["text"]
    assert model.calls and model.calls[0][3]


def test_find_people_uses_inline_picture_and_dimensions(tmp_path, monkeypatch):
    model = Seeing('[{"label": "a", "bbox_2d": [100, 0, 400, 1000]}]')
    monkeypatch.setattr(forge, "backends", lambda settings: {"openai": model})
    result = forge.find_people({
        "model": "openai:qwen-vl", "path": f"{HASH}.png",
        "image_b64": _b64(size=(2048, 1024), color=(255, 255, 255)),
        "picture_size": [2048, 1024],
    }, str(tmp_path))
    assert result["people"]
    assert model.calls and model.calls[0][3]


def test_continuity_reads_inline_reference_when_hash_is_absent(tmp_path, monkeypatch):
    from nodes.h3_continuity import media
    tail = tmp_path / "tail"
    tail.mkdir()
    Image.new("RGB", (8, 8), "red").save(tail / "tail.jpg")
    monkeypatch.setattr(media, "ensure_tail_thumbnails", lambda *a: ["tail.jpg"])
    model = Seeing("\n".join([
        "===SEGMENT: Detailed description ===",
        "[Shot 1] The dancer from <Picture 1> steps forward.",
        "===SEGMENT: Soundscape ===",
        "Footsteps.",
        "===SEGMENT: Music ===",
        "N/A",
    ]))
    monkeypatch.setattr(forge, "backends", lambda settings: {"openai": model})
    result = forge.generate_continuity_draft(
        {"prompt": "Previous", "clip_id": "source"}, "Step forward", str(tail), "openai:test", {},
        input_directory=str(tmp_path),
        references=[{"kind": "image", "role": "pose", "path": f"{HASH}.png",
                     "instructions": "Only arms", "image_b64": _b64()}],
        existing_definitions="", structured=False, options={"mode": "REF2VA"})
    assert result["saw_images"] >= 1
    assert model.calls and model.calls[0][3]


def test_missing_hash_without_inline_still_errors(tmp_path, monkeypatch):
    model = Seeing()
    monkeypatch.setattr(forge, "backends", lambda settings: {"openai": model})
    with pytest.raises(ForgeError, match="Invalid reference image"):
        forge.find_people({"model": "openai:qwen-vl", "path": f"{HASH}.png"}, str(tmp_path))
