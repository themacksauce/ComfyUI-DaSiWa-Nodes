"""Director optional IMAGE/VIDEO/AUDIO sockets and timeline fallback."""
import importlib
import json
import sys
import types
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT.parent / "ComfyUI"))
package = types.ModuleType("dasiwa_director_media_ci")
package.__path__ = [str(ROOT / "nodes")]
sys.modules[package.__name__] = package
helper = importlib.import_module(package.__name__ + ".helper_minimax_h3_director")
director = importlib.import_module(package.__name__ + ".nodes_minimax_h3_director")


HASH = "a" * 64
EMPTY = json.dumps({"version": 1, "items": [], "prompt_blocks": []})


class FakeVideo:
    def __init__(self, frames, audio=None, frame_rate=24):
        self._frames = frames
        self._audio = audio
        self._frame_rate = Fraction(frame_rate)

    def get_components(self):
        return types.SimpleNamespace(images=self._frames, audio=self._audio, frame_rate=self._frame_rate)

    def get_frame_count(self):
        return int(self._frames.shape[0])

    def get_duration(self):
        return float(self._frames.shape[0]) / float(self._frame_rate)

    def get_dimensions(self):
        return int(self._frames.shape[2]), int(self._frames.shape[1])


def _image(value, height=32, width=48):
    return torch.full((1, height, width, 3), float(value))


def _frames(count=48, value=0.25, height=32, width=48):
    return torch.full((count, height, width, 3), float(value))


def _audio(seconds=2.0, sample_rate=16000, value=0.1):
    samples = int(seconds * sample_rate)
    return {"waveform": torch.full((1, 1, samples), float(value)), "sample_rate": sample_rate}


def _timeline(items):
    return json.dumps({"version": 1, "items": items, "prompt_blocks": [],
                       "resolution": {"input_scaling": "Off"}})


def _build(mode, timeline=EMPTY, **kwargs):
    return director.MiniMaxH3Director().build_guide(
        mode, kwargs.pop("prompt", "prompt"), 64, 64, kwargs.pop("duration", 5),
        "match", timeline, builder_state="", **kwargs)[0]


def _write_png(path, color=(255, 0, 0)):
    Image.new("RGB", (48, 32), color).save(path)


def _write_wav(path, seconds=2.0, sample_rate=16000):
    import av
    container = av.open(str(path), mode="w")
    stream = container.add_stream("pcm_s16le", rate=sample_rate)
    stream.layout = "mono"
    samples = int(seconds * sample_rate)
    frame = av.AudioFrame.from_ndarray(np.zeros((1, samples), dtype=np.int16), format="s16", layout="mono")
    frame.sample_rate = sample_rate
    for packet in stream.encode(frame):
        container.mux(packet)
    for packet in stream.encode(None):
        container.mux(packet)
    container.close()


def _write_mp4(path, seconds=2.0, fps=24, with_audio=True):
    import av
    container = av.open(str(path), mode="w")
    video = container.add_stream("mpeg4", rate=fps)
    video.width, video.height, video.pix_fmt = 48, 32, "yuv420p"
    audio = None
    if with_audio:
        audio = container.add_stream("aac", rate=16000)
        audio.layout = "mono"
    frames = int(seconds * fps)
    for index in range(frames):
        array = np.zeros((32, 48, 3), dtype=np.uint8)
        array[..., 0] = index % 255
        frame = av.VideoFrame.from_ndarray(array, format="rgb24")
        for packet in video.encode(frame):
            container.mux(packet)
    for packet in video.encode(None):
        container.mux(packet)
    if audio is not None:
        samples = int(seconds * 16000)
        frame = av.AudioFrame.from_ndarray(np.zeros((1, samples), dtype=np.int16), format="s16", layout="mono")
        frame.sample_rate = 16000
        for packet in audio.encode(frame):
            container.mux(packet)
        for packet in audio.encode(None):
            container.mux(packet)
    container.close()


@pytest.fixture
def input_dir(tmp_path, monkeypatch):
    folder = tmp_path / "input"
    folder.mkdir()
    fake = types.ModuleType("folder_paths")
    fake.get_input_directory = lambda: str(folder)
    monkeypatch.setitem(sys.modules, "folder_paths", fake)
    return folder


def test_optional_sockets_are_declared():
    optional = director.MiniMaxH3Director.INPUT_TYPES()["optional"]
    for name in helper.EXTERNAL_MEDIA_SOCKETS:
        assert name in optional
    assert optional["first_frame_image"][0] == "IMAGE"
    assert optional["ref_video_1"][0] == "VIDEO"
    assert optional["ref_audio_1"][0] == "AUDIO"
    assert optional["continuity_start_video"][0] == "VIDEO"
    assert "continuity_start_video" in helper.STAMPED_MEDIA_SOCKETS
    assert "continuity_start_video" not in helper.EXTERNAL_VIDEO_SOCKETS


def test_local_file_loading_still_works_without_external_sockets(input_dir):
    _write_png(input_dir / "first.png", (255, 0, 0))
    _write_png(input_dir / "last.png", (0, 255, 0))
    timeline = _timeline([
        {"type": "image", "slot": 0, "order": 0, "value": "first.png"},
        {"type": "image", "slot": 1, "order": 1, "value": "last.png"},
    ])
    guide = _build("FL2VA", timeline)
    assert guide["first_frame"].shape[-2] == 48
    assert float(guide["first_frame"][0, 0, 0, 0]) == pytest.approx(1.0)
    assert float(guide["last_frame"][0, 0, 0, 1]) == pytest.approx(1.0)


def test_ref2va_local_files_keep_timeline_order(input_dir):
    _write_png(input_dir / "a.png", (255, 0, 0))
    _write_png(input_dir / "b.png", (0, 0, 255))
    _write_wav(input_dir / "clip.wav")
    _write_mp4(input_dir / "clip.mp4")
    timeline = _timeline([
        {"type": "image", "slot": 0, "order": 0, "value": "a.png"},
        {"type": "image", "slot": 1, "order": 1, "value": "b.png"},
        {"type": "video", "slot": 0, "order": 2, "value": "clip.mp4", "trim_start": 0, "trim_end": 2, "media_mode": "video"},
        {"type": "audio", "slot": 0, "order": 3, "value": "clip.wav", "trim_start": 0, "trim_end": 2},
    ])
    guide = _build("REF2VA", timeline)
    assert list(guide["ref_images"]) == ["ref_image_1", "ref_image_2"]
    assert list(guide["ref_videos"]) == ["ref_video_1"]
    assert list(guide["ref_audios"]) == ["ref_audio_1"]
    assert float(guide["ref_images"]["ref_image_1"][0, 0, 0, 0]) == pytest.approx(1.0)
    assert float(guide["ref_images"]["ref_image_2"][0, 0, 0, 2]) == pytest.approx(1.0)


def test_missing_local_file_without_external_input_still_errors(input_dir):
    timeline = _timeline([{"type": "image", "slot": 0, "order": 0, "value": f"{HASH}.jpg"}])
    with pytest.raises(ValueError, match="media file does not exist"):
        _build("I2VA", timeline)


def test_external_endpoint_images_cover_i2va_fl2va_l2va_and_inpaint():
    first, last = _image(0.2), _image(0.8)
    i2va = _build("I2VA", first_frame_image=first)
    assert torch.equal(i2va["first_frame"], first) and i2va["last_frame"] is None
    fl2va = _build("FL2VA", first_frame_image=first, last_frame_image=last)
    assert torch.equal(fl2va["first_frame"], first) and torch.equal(fl2va["last_frame"], last)
    l2va = _build("L2VA", last_frame_image=last)
    assert l2va["first_frame"] is None and torch.equal(l2va["last_frame"], last)
    inpaint = _build("Image Inpaint", first_frame_image=first)
    assert torch.equal(inpaint["first_frame"], first) and inpaint["last_frame"] is None
    assert inpaint["length"] == 5


def test_external_refs_map_to_compact_tags_and_guide_dicts():
    image1, image2 = _image(0.1), _image(0.3)
    video = FakeVideo(_frames(48, 0.4), audio=_audio(2.0, value=0.2))
    audio = _audio(2.5, value=0.5)
    guide = _build(
        "REF2VA",
        ref_image_1=image1, ref_image_2=image2,
        ref_video_1=video, ref_audio_1=audio,
    )
    assert list(guide["ref_images"]) == ["ref_image_1", "ref_image_2"]
    assert torch.equal(guide["ref_images"]["ref_image_1"], image1)
    assert list(guide["ref_videos"]) == ["ref_video_1"]
    assert guide["ref_videos"]["ref_video_1"].shape[0] == 48
    assert list(guide["ref_video_audios"]) == ["ref_video_audio_1"]
    assert list(guide["ref_audios"]) == ["ref_audio_1"]
    helper.normalize_guide(guide)


def test_sparse_switched_off_slots_are_ignored_and_compacted():
    image1, image3 = _image(0.11), _image(0.33)
    video2 = _frames(48, 0.44)
    audio3 = _audio(2.0, value=0.7)
    kwargs = {name: None for name in helper.EXTERNAL_MEDIA_SOCKETS}
    kwargs.update({
        "ref_image_1": image1, "ref_image_3": image3,
        "ref_video_2": video2, "ref_audio_3": audio3,
        "ref_image_2": None, "ref_video_1": None, "ref_audio_1": None,
    })
    guide = _build("REF2VA", **kwargs)
    assert list(guide["ref_images"]) == ["ref_image_1", "ref_image_2"]
    assert torch.equal(guide["ref_images"]["ref_image_1"], image1)
    assert torch.equal(guide["ref_images"]["ref_image_2"], image3)
    assert list(guide["ref_videos"]) == ["ref_video_1"]
    assert torch.equal(guide["ref_videos"]["ref_video_1"], video2)
    assert list(guide["ref_audios"]) == ["ref_audio_1"]
    assert guide["ref_audios"]["ref_audio_1"]["sample_rate"] == 16000


def test_empty_tensors_and_none_endpoints_do_not_override_timeline(input_dir):
    _write_png(input_dir / "first.png", (0, 255, 0))
    timeline = _timeline([{"type": "image", "slot": 0, "order": 0, "value": "first.png"}])
    guide = _build("I2VA", timeline, first_frame_image=None, last_frame_image=torch.zeros(0, 32, 48, 3))
    assert float(guide["first_frame"][0, 0, 0, 1]) == pytest.approx(1.0)


def test_stale_hashed_timeline_is_ignored_when_external_media_is_wired():
    stale_frames = _timeline([
        {"type": "image", "slot": 0, "order": 0, "value": f"{HASH}.jpg"},
        {"type": "image", "slot": 1, "order": 1, "value": f"{HASH}.png"},
    ])
    stale_refs = _timeline([
        {"type": "image", "slot": 0, "order": 0, "value": f"{HASH}.jpg"},
        {"type": "video", "slot": 0, "order": 1, "value": f"{HASH}.mp4", "media_mode": "video_audio"},
        {"type": "audio", "slot": 0, "order": 2, "value": f"{HASH}.wav"},
    ])
    first, last = _image(0.2), _image(0.9)
    fl2va = _build("FL2VA", stale_frames, first_frame_image=first, last_frame_image=last)
    assert torch.equal(fl2va["first_frame"], first) and torch.equal(fl2va["last_frame"], last)
    inpaint = _build("Image Inpaint", stale_frames, first_frame_image=first)
    assert torch.equal(inpaint["first_frame"], first)
    refs = _build(
        "REF2VA", stale_refs,
        ref_image_1=_image(0.15),
        ref_video_1=FakeVideo(_frames(), audio=_audio()),
        ref_audio_1=_audio(),
    )
    assert list(refs["ref_images"]) == ["ref_image_1"]
    assert list(refs["ref_videos"]) == ["ref_video_1"]
    assert list(refs["ref_audios"]) == ["ref_audio_1"]


def test_hashed_timeline_and_populated_sockets_do_not_resolve_missing_files(input_dir):
    stale_frames = _timeline([
        {"type": "image", "slot": 0, "order": 0, "value": f"{HASH}.jpg"},
        {"type": "image", "slot": 1, "order": 1, "value": f"{'b' * 64}.png"},
    ])
    stale_refs = _timeline([
        {"type": "image", "slot": 0, "order": 0, "value": f"{HASH}.jpg"},
        {"type": "video", "slot": 0, "order": 1, "value": f"{HASH}.mp4", "media_mode": "video_audio",
         "trim_start": 0, "trim_end": 2},
        {"type": "audio", "slot": 0, "order": 2, "value": f"{HASH}.wav", "trim_start": 0, "trim_end": 2},
    ])
    first, last = _image(0.2), _image(0.9)
    i2va = _build("I2VA", stale_frames, first_frame_image=first)
    assert torch.equal(i2va["first_frame"], first)
    fl2va = _build("FL2VA", stale_frames, first_frame_image=first, last_frame_image=last)
    assert torch.equal(fl2va["first_frame"], first) and torch.equal(fl2va["last_frame"], last)
    l2va = _build("L2VA", stale_frames, last_frame_image=last)
    assert l2va["first_frame"] is None and torch.equal(l2va["last_frame"], last)
    inpaint = _build("Image Inpaint", stale_frames, first_frame_image=first)
    assert torch.equal(inpaint["first_frame"], first)
    refs = _build(
        "REF2VA", stale_refs,
        ref_image_1=_image(0.15),
        ref_video_1=FakeVideo(_frames(), audio=_audio()),
        ref_audio_1=_audio(),
    )
    assert list(refs["ref_images"]) == ["ref_image_1"]
    assert list(refs["ref_videos"]) == ["ref_video_1"]
    assert list(refs["ref_audios"]) == ["ref_audio_1"]
    helper.normalize_guide(refs)


def test_continuity_start_video_is_ignored_when_empty_or_not_continuing():
    video = FakeVideo(_frames(24, 0.55), audio=_audio())
    idle = _build("T2VA", continuity_start_video=video)
    assert "continuity_start_video" not in idle
    switched = _build("REF2VA", ref_video_1=FakeVideo(_frames(48, 0.4)), continuity_start_video=None)
    assert list(switched["ref_videos"]) == ["ref_video_1"]
    assert "continuity_start_video" not in switched


def test_continuity_start_video_is_passed_only_for_video_continuation(monkeypatch):
    video = FakeVideo(_frames(24, 0.61), audio=_audio())
    timeline = json.dumps({
        "version": 1, "items": [], "prompt_blocks": [],
        "continuity": {
            "version": 3, "session": "cloudsession", "source_kind": "video",
            "source_video_id": "abc123", "source_video": {"filename": f"{HASH}.mp4"},
            "continuation_prompt": "Keep walking.", "overlap_frames": 22,
        },
    })
    monkeypatch.setattr(
        "dasiwa_director_media_ci.h3_continuity.inspection.resolve_runtime_source",
        lambda settings, *args, **kwargs: settings,
    )
    guide = _build("T2VA", timeline, duration=5, continuity_start_video=video)
    assert guide["continuity"]["source_kind"] == "video"
    assert guide["continuity_start_video"] is video
    cleared = _build("T2VA", timeline, duration=5, continuity_start_video=None)
    assert "continuity_start_video" not in cleared
    refs = _build("REF2VA", timeline, duration=5, continuity_start_video=video,
                  ref_video_1=FakeVideo(_frames(48, 0.2)))
    assert refs["continuity_start_video"] is video
    # Continuation without Use REF2VA references still ignores timeline/ref sockets.
    assert refs["ref_videos"] == {}


def test_empty_timeline_works_with_external_media_only():
    guide = _build("REF2VA", EMPTY, ref_image_1=_image(0.5), ref_audio_1=_audio())
    assert list(guide["ref_images"]) == ["ref_image_1"]
    assert list(guide["ref_audios"]) == ["ref_audio_1"]


def test_video_tensor_and_audio_channel_shapes_are_normalized():
    frames = _frames(48, 0.6)
    audio = {"waveform": torch.ones(16000 * 2), "sample_rate": 16000}
    guide = _build("REF2VA", ref_image_1=_image(0.2), ref_video_1=frames, ref_audio_1=audio)
    assert guide["ref_videos"]["ref_video_1"].shape == (48, 32, 48, 3)
    waveform = guide["ref_audios"]["ref_audio_1"]["waveform"]
    assert waveform.ndim == 3 and waveform.shape[0] == 1


def test_is_changed_and_lazy_status_accept_external_sockets():
    image = _image(0.4)
    changed = director.MiniMaxH3Director.IS_CHANGED(
        "I2VA", "", 64, 64, 5, "match", EMPTY, first_frame_image=image)
    unchanged = director.MiniMaxH3Director.IS_CHANGED(
        "I2VA", "", 64, 64, 5, "match", EMPTY, first_frame_image=image.clone())
    other = director.MiniMaxH3Director.IS_CHANGED(
        "I2VA", "", 64, 64, 5, "match", EMPTY, first_frame_image=_image(0.9))
    assert changed == unchanged
    assert changed != other
    pending = director.MiniMaxH3Director().check_lazy_status(
        "REF2VA", "", 64, 64, 5, "match", EMPTY, "",
        ref_image_1=None, ref_video_1=None, ref_audio_1=None)
    assert pending == ["ref2va_model"]
    ready = director.MiniMaxH3Director().check_lazy_status(
        "FL2VA", "", 64, 64, 5, "match", EMPTY, "",
        fl2va_model=object(), first_frame_image=image)
    assert ready == []
    start = FakeVideo(_frames(24, 0.3))
    stamped = director.MiniMaxH3Director.IS_CHANGED(
        "T2VA", "", 64, 64, 5, "match", EMPTY, continuity_start_video=start)
    same = director.MiniMaxH3Director.IS_CHANGED(
        "T2VA", "", 64, 64, 5, "match", EMPTY, continuity_start_video=FakeVideo(_frames(24, 0.3)))
    switched = director.MiniMaxH3Director.IS_CHANGED(
        "T2VA", "", 64, 64, 5, "match", EMPTY, continuity_start_video=None)
    other = director.MiniMaxH3Director.IS_CHANGED(
        "T2VA", "", 64, 64, 5, "match", EMPTY, continuity_start_video=FakeVideo(_frames(48, 0.8)))
    assert stamped == same
    assert stamped != switched
    assert stamped != other
