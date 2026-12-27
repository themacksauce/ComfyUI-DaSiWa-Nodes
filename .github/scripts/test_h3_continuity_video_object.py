"""Continuity import from a ComfyUI VIDEO object when input/ is missing."""
import importlib
import json
import sys
from fractions import Fraction
from pathlib import Path
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT.parent / "ComfyUI"))
import comfy.cli_args
comfy.cli_args.args.cpu = True

package = ModuleType("dasiwa_continuity_video_ci")
package.__path__ = [str(ROOT)]
sys.modules[package.__name__] = package
video_source = importlib.import_module(package.__name__ + ".nodes.h3_continuity.video_source")
core = importlib.import_module(package.__name__ + ".nodes.h3_continuity.core")
inspection = importlib.import_module(package.__name__ + ".nodes.h3_continuity.inspection")


class FakeVideo:
    def __init__(self, frames, audio=None, frame_rate=24):
        self._frames = frames
        self._audio = audio
        self._frame_rate = Fraction(frame_rate)

    def get_components(self):
        return SimpleNamespace(images=self._frames, audio=self._audio, frame_rate=self._frame_rate)

    def get_frame_count(self):
        return int(self._frames.shape[0])

    def get_duration(self):
        return float(self._frames.shape[0]) / float(self._frame_rate)

    def get_dimensions(self):
        return int(self._frames.shape[2]), int(self._frames.shape[1])


class FakeVae:
    def encode(self, pixels):
        frames = int(pixels.shape[0])
        tokens = 2 if frames <= 5 else ((frames - 5) // 17) * 5 + 2
        return torch.zeros(1, 24, tokens, 2, 2)


class FakeAudioVae:
    audio_sample_rate = 32000

    def encode(self, waveform):
        samples = int(waveform.shape[1])
        tokens = samples // 800
        return torch.zeros(1, 32, 2, tokens)


def _frames(count=24, value=0.4, height=32, width=48):
    return torch.full((count, height, width, 3), float(value))


def _audio(seconds=1.0, sample_rate=16000):
    samples = int(seconds * sample_rate)
    return {"waveform": torch.full((1, 1, samples), 0.1), "sample_rate": sample_rate}


@pytest.fixture
def store(tmp_path, monkeypatch):
    folder = tmp_path / "input"
    folder.mkdir()
    fake = ModuleType("folder_paths")
    fake.get_input_directory = lambda: str(folder)
    fake.get_output_directory = lambda: str(tmp_path / "output")
    monkeypatch.setitem(sys.modules, "folder_paths", fake)
    return core.ClipStore(tmp_path / "store"), folder


def test_missing_local_file_still_errors_without_video_object(store):
    clip_store, _ = store
    with pytest.raises(ValueError, match="missing"):
        video_source.prepare_video("missing.mp4", clip_store, clip_store.root)
    with pytest.raises(ValueError, match="missing"):
        video_source.ensure_video_manifest(
            {"source_video_id": "abc123", "source_video": {"filename": "missing.mp4"}},
            clip_store, clip_store.root)


def test_cloud_fallback_manifest_and_preflight_without_local_file(store):
    clip_store, folder = store
    body = {"filename": "a" * 64 + ".mp4", "cloud_fallback": True, "seconds": 2.0,
            "width": 64, "height": 64, "fps": 24, "has_audio": False, "sha256": "b" * 64}
    manifest = video_source.prepare_cloud_fallback(body, clip_store)
    assert manifest["cloud_fallback"] is True
    settings = {"session": "cloudsession", "source_kind": "video",
                "source_video_id": manifest["clip_id"],
                "source_video": {"filename": body["filename"]}}
    metadata, exact, needs_import = inspection.inspect_source(
        settings, "T2VA", 64, 64, clip_store)
    assert needs_import is True and exact is False
    assert metadata["filename"] == body["filename"]
    assert not (folder / body["filename"]).exists()


def test_encode_from_video_object_when_input_file_is_missing(store):
    clip_store, folder = store
    frames = _frames(24, 0.35)
    video = FakeVideo(frames, audio=_audio(1.0))
    filename = "c" * 64 + ".mp4"
    digest = video_source.video_content_digest(video)
    source_id = video_source._source_id(filename, digest)
    video_source.prepare_cloud_fallback({
        "filename": filename, "seconds": 1.0, "width": 48, "height": 32,
        "fps": 24, "sha256": "d" * 64, "clip_id": source_id,
    }, clip_store)
    settings = {"session": "cloudsession", "source_kind": "video", "source_video_id": source_id,
                "source_video": {"filename": filename}}
    guide = {"mode": "T2VA", "width": 64, "height": 64, "continuity_start_video": video}
    latent, metadata, clip_id = video_source.import_checkpoint(
        settings, guide, FakeVae(), FakeAudioVae(), clip_store, folder)
    assert clip_id
    assert metadata["provenance"]["kind"] == "imported_video"
    assert metadata["provenance"]["normalization"]["source"] == "video_object"
    video_latent, audio_latent = latent["samples"].tensors
    assert video_latent.shape[1] == 24
    assert audio_latent.shape[1] == 32
    reused = video_source.import_checkpoint(
        settings, guide, FakeVae(), FakeAudioVae(), clip_store, folder)
    assert reused[2] == clip_id


def test_local_file_import_path_is_unchanged_when_the_upload_exists(store, monkeypatch):
    clip_store, folder = store
    path = folder / "clip.mp4"
    path.write_bytes(b"local-bytes")
    digest = video_source.file_digest(path)
    source_id = video_source._source_id("clip.mp4", digest)
    manifest = {"clip_id": source_id, "filename": "clip.mp4", "sha256": digest, "kind": "video",
                "seconds": 1.0, "width": 48, "height": 32, "fps": 24, "has_audio": False,
                "thumbnails": [], "video_stream": 0, "rotation": 0.0, "prompt": "", "preview_warning": ""}
    directory = video_source.manifest_dir(clip_store, source_id)
    directory.mkdir(parents=True)
    (directory / "source.json").write_text(json.dumps(manifest), encoding="utf-8")
    called = {}

    def fake_encode(local_path, info, width, height, vae, audio_vae):
        called["path"] = Path(local_path)
        latent = {"samples": __import__("comfy.nested_tensor", fromlist=["NestedTensor"]).NestedTensor(
            (torch.zeros(1, 24, 7, 2, 2), torch.zeros(1, 32, 2, 37)))}
        return latent, {"decoded_frames": 22, "leading_pad_frames": 0, "fit": "contain", "audio": "encoded silence"}

    monkeypatch.setattr(video_source, "encode_source", fake_encode)
    monkeypatch.setattr(video_source, "encode_source_from_video",
                        lambda *a, **k: pytest.fail("local files must keep the disk importer"))
    settings = {"session": "localsession", "source_kind": "video", "source_video_id": source_id}
    guide = {"mode": "T2VA", "width": 64, "height": 64,
             "continuity_start_video": FakeVideo(_frames())}
    video_source.import_checkpoint(settings, guide, FakeVae(), FakeAudioVae(), clip_store, folder)
    assert called["path"] == path
