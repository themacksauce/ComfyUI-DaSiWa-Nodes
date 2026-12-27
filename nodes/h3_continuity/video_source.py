"""Import ordinary videos through the connected H3 VAEs during queue execution.

HTTP preparation only probes and hashes media. No model is loaded there.
The source is content-addressed; replacing an uploaded file cannot change a queued
take. Native VAE calls preserve ComfyUI's model loading/offloading behaviour.
"""
from __future__ import annotations

import hashlib
import json
import shutil
import tempfile
from pathlib import Path

import numpy as np
import torch
from comfy.nested_tensor import NestedTensor

from .core import ClipStore, atomic_json, mode_family, safe_id
from .vendor.continuation_nodes import validate_h3_av_latent

IMPORT_VERSION = 2  # New media normalization backend; keep old checkpoints immutable.


def input_video(filename, input_root=None):
    if input_root is None:
        import folder_paths
        input_root = folder_paths.get_input_directory()
    root = Path(input_root).resolve()
    if not isinstance(filename, str) or not filename or "\x00" in filename:
        raise ValueError("Select a video uploaded to ComfyUI input.")
    relative = Path(filename.replace("\\", "/"))
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError("Video must be inside ComfyUI input.")
    path = (root / relative).resolve()
    if not path.is_relative_to(root) or not path.is_file():
        raise ValueError("Source video is missing. Select it again in the Director.")
    return path


def local_video_path(filename, input_root=None):
    """Return the local input path, or None when the upload is not on this disk."""
    try:
        return input_video(filename, input_root)
    except ValueError as exc:
        if "missing" in str(exc).lower():
            return None
        raise


def _helper():
    from ..helper_minimax_h3_director import media_is_missing, normalize_video_input
    return media_is_missing, normalize_video_input


def start_video_missing(value):
    media_is_missing, _ = _helper()
    return media_is_missing(value)


def _filename_from_settings(settings):
    source = settings.get("source_video") if isinstance(settings, dict) else None
    if isinstance(source, dict) and isinstance(source.get("filename"), str) and source["filename"]:
        return source["filename"]
    filename = settings.get("filename") if isinstance(settings, dict) else None
    return filename if isinstance(filename, str) and filename else ""


def video_content_digest(video):
    _, normalize_video_input = _helper()
    frames, audio = normalize_video_input(video, target_fps=24)
    if frames is None:
        raise ValueError("Continuity start video contains no frames.")
    digest = hashlib.sha256()
    array = frames.detach().cpu().contiguous().numpy()
    digest.update(str(tuple(array.shape)).encode())
    digest.update(array.tobytes())
    if audio is not None:
        waveform = audio["waveform"].detach().cpu().contiguous().numpy()
        digest.update(str(int(audio["sample_rate"])).encode())
        digest.update(str(tuple(waveform.shape)).encode())
        digest.update(waveform.tobytes())
    return digest.hexdigest()


def probe_video_object(video):
    _, normalize_video_input = _helper()
    frames, audio = normalize_video_input(video, target_fps=24)
    if frames is None:
        raise ValueError("Continuity start video contains no frames.")
    height, width = int(frames.shape[1]), int(frames.shape[2])
    seconds = float(frames.shape[0]) / 24.0
    return {"width": width, "height": height, "fps": 24.0, "seconds": seconds,
            "video_stream": 0, "has_audio": audio is not None, "rotation": 0.0}


def _source_id(filename, digest):
    return hashlib.sha256((filename + "\0" + digest).encode()).hexdigest()


def _write_manifest(store, source_id, data):
    directory = manifest_dir(store, source_id)
    directory.mkdir(parents=True, exist_ok=True)
    atomic_json(directory / "source.json", data)
    return data


def prepare_cloud_fallback(body, store=None):
    """Write a probe-only manifest when the hashed Cloud asset is not on this disk."""
    store = store or ClipStore()
    if not isinstance(body, dict):
        raise ValueError("Video request must be an object.")
    filename = body.get("filename")
    if not isinstance(filename, str) or not filename or "\x00" in filename:
        raise ValueError("Select a video uploaded to ComfyUI input.")
    relative = Path(filename.replace("\\", "/"))
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError("Video must be inside ComfyUI input.")
    try:
        seconds = float(body.get("seconds"))
        width, height = int(body.get("width")), int(body.get("height"))
        fps = float(body.get("fps") or 24)
    except (TypeError, ValueError) as exc:
        raise ValueError("Cloud video fallback needs duration, width and height.") from exc
    if not (seconds > 0) or width <= 0 or height <= 0 or fps <= 0:
        raise ValueError("Cloud video fallback needs duration, width and height.")
    digest = str(body.get("sha256") or "")
    if len(digest) != 64 or any(char not in "0123456789abcdef" for char in digest):
        digest = hashlib.sha256(f"{filename}\0{seconds}\0{width}\0{height}\0{fps}".encode()).hexdigest()
    source_id = str(body.get("clip_id") or "") or _source_id(filename, digest)
    safe_id(source_id)
    directory = manifest_dir(store, source_id)
    if (directory / "source.json").exists():
        return read_manifest(store, source_id)
    data = {"width": width, "height": height, "fps": fps, "seconds": seconds,
            "video_stream": 0, "has_audio": bool(body.get("has_audio")), "rotation": 0.0,
            "clip_id": source_id, "filename": filename, "sha256": digest, "kind": "video",
            "prompt": "", "thumbnails": [], "preview_warning": "", "cloud_fallback": True}
    return _write_manifest(store, source_id, data)


def prepare_video_from_object(video, filename, store=None, source_id=None):
    store = store or ClipStore()
    digest = video_content_digest(video)
    info = probe_video_object(video)
    clip_id = source_id or _source_id(filename or digest, digest)
    safe_id(clip_id)
    directory = manifest_dir(store, clip_id)
    if (directory / "source.json").exists():
        existing = read_manifest(store, clip_id)
        if existing.get("sha256") == digest or existing.get("cloud_fallback"):
            return existing
    data = {**info, "clip_id": clip_id, "filename": filename or clip_id, "sha256": digest,
            "kind": "video", "prompt": "", "thumbnails": [], "preview_warning": "",
            "from_video": True}
    return _write_manifest(store, clip_id, data)


def ensure_video_manifest(settings, store=None, input_root=None, start_video=None):
    """Load the import manifest, creating it from a local file or VIDEO when needed."""
    store = store or ClipStore()
    source_id = safe_id(settings["source_video_id"])
    try:
        return read_manifest(store, source_id)
    except (OSError, ValueError, TypeError, json.JSONDecodeError):
        pass
    filename = _filename_from_settings(settings)
    if filename:
        path = local_video_path(filename, input_root)
        if path is not None:
            data = prepare_video(filename, store, input_root)
            if data["clip_id"] == source_id:
                return data
            aliased = {**data, "clip_id": source_id}
            return _write_manifest(store, source_id, aliased)
    if start_video is not None and not start_video_missing(start_video):
        return prepare_video_from_object(start_video, filename, store, source_id)
    if filename:
        input_video(filename, input_root)
    raise ValueError("Source video is missing. Select it again in the Director.")


def file_digest(path, interrupt=False):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            if interrupt:
                from comfy.model_management import throw_exception_if_processing_interrupted
                throw_exception_if_processing_interrupted()
            digest.update(block)
    return digest.hexdigest()


def probe_video(path):
    from .pyav_media import probe
    return probe(path)


def manifest_dir(store, source_id):
    return store.clip_dir("_imports", safe_id(source_id))


def read_manifest(store, source_id):
    data = json.loads(store.member("_imports", source_id, "source.json").read_text(encoding="utf-8"))
    if not isinstance(data, dict) or data.get("clip_id") != source_id:
        raise ValueError("Imported video identity does not match its manifest.")
    return data


def prepare_video(filename, store=None, input_root=None):
    store = store or ClipStore()
    path = input_video(filename, input_root)
    digest = file_digest(path)
    # Include the upload name so two identical uploads never share a mutable path.
    source_id = hashlib.sha256((filename + "\0" + digest).encode()).hexdigest()
    directory = manifest_dir(store, source_id)
    if (directory / "source.json").exists():
        return read_manifest(store, source_id)
    info = probe_video(path)
    directory.mkdir(parents=True, exist_ok=True)
    # Tail images are only needed on an explicit vision Forge request.
    if file_digest(path) != digest:
        raise ValueError("The source changed during preparation. Select it again.")
    data = {**info, "clip_id": source_id, "filename": filename, "sha256": digest,
            "kind": "video", "prompt": "", "thumbnails": [], "preview_warning": ""}
    atomic_json(directory / "source.json", data)
    return data


def encode_video_chunks(frames, leading, total, vae):
    """124-frame public VAE calls, advancing by 119 frames (7 native chunks).

    Native H3 encodes independent 17-frame chunks, then drops three tokens only
    at the global end. Five look-ahead frames make each call valid (17k+5);
    remove their two tokens from every nonfinal call. This avoids loading the
    entire decoded movie as a floating point tensor.
    """
    pieces = []
    for start in range(0, total, 119):
        from comfy.model_management import throw_exception_if_processing_interrupted
        throw_exception_if_processing_interrupted()
        stop = min(start + 124, total)
        indices = np.clip(np.arange(start, stop) - leading, 0, len(frames) - 1)
        pixels = torch.from_numpy(np.array(frames[indices], copy=True)).float().div_(255)
        latent = vae.encode(pixels)
        final = stop == total
        expected = ((stop - start - 5) // 17) * 5 + 2
        if latent.ndim != 5 or latent.shape[:2] != (1, 24) or latent.shape[2] != expected:
            raise ValueError("Connect the native MiniMax H3 video VAE: unexpected encoded shape.")
        pieces.append((latent if final else latent[:, :, :-2]).detach().cpu().clone())
        if final:
            break
    return torch.cat(pieces, dim=2)


def encode_source(path, info, width, height, vae, audio_vae):
    if width < 32 or height < 32 or width % 32 or height % 32:
        raise ValueError("H3 source canvas must have both edges divisible by 32.")
    if audio_vae is None:
        raise ValueError("Connect the MiniMax H3 audio VAE to import video, including silent video.")
    if int(getattr(audio_vae, "audio_sample_rate", 32000)) != 32000:
        raise ValueError("Source import requires the MiniMax H3 audio VAE (32000 Hz).")
    from .pyav_media import guard, write_video, write_audio
    check = guard(interrupt=True)
    with tempfile.TemporaryDirectory(prefix="dasiwa-h3-import-") as work:
        work = Path(work)
        from .inspection import check_import_space
        check_import_space(info["seconds"], width, height, work)
        raw_video = work / "video.rgb"
        write_video(path, info, width, height, raw_video, check)
        size = raw_video.stat().st_size
        frame_bytes = width * height * 3
        if not size or size % frame_bytes:
            raise ValueError("The source video did not decode to complete RGB frames.")
        actual = size // frame_bytes
        total = max(5, actual)
        total += (5 - total) % 17
        leading = total - actual
        # Preserve the real ending. Grid padding is at the beginning, never the tail.
        frames = np.memmap(raw_video, dtype=np.uint8, mode="r", shape=(actual, height, width, 3))
        try:
            video = encode_video_chunks(frames, leading, total, vae)
        finally:
            frames._mmap.close()
        audio_tokens = round(total / 24 * 40)
        audio_samples = audio_tokens * 800
        audio_path = work / "audio.f32"
        if info["has_audio"]:
            leading_samples = round(leading / 24 * 32000)
            write_audio(path, leading_samples, audio_samples, audio_path, check)
            waveform = np.fromfile(audio_path, dtype="<f4")
            if waveform.size != audio_samples * 2:
                raise ValueError("Could not align source audio with its video.")
            waveform = torch.from_numpy(waveform.reshape(1, audio_samples, 2))
        else:
            # A zero latent is not encoded silence. Use the actual audio encoder.
            waveform = torch.zeros((1, audio_samples, 2), dtype=torch.float32)
        from comfy.model_management import throw_exception_if_processing_interrupted
        throw_exception_if_processing_interrupted()
        audio = audio_vae.encode(waveform).detach().cpu()
        latent = {"samples": NestedTensor((video, audio))}
        _, _, verified_frames = validate_h3_av_latent(latent, name="imported video")
        if verified_frames != total:
            raise ValueError("The connected H3 VAEs returned an incompatible AV duration.")
        return latent, {"decoded_frames": actual, "leading_pad_frames": leading,
                        "fit": "contain", "audio": "encoded" if info["has_audio"] else "encoded silence"}


def _contain_frames(frames, width, height):
    """Match the local importer: keep aspect, pad to the H3 canvas."""
    tensor = frames.detach().float()
    if tensor.ndim != 4:
        raise ValueError("Continuity start video frames must be shaped [T, H, W, C].")
    source_h, source_w = int(tensor.shape[1]), int(tensor.shape[2])
    if source_h <= 0 or source_w <= 0:
        raise ValueError("Continuity start video has invalid frame dimensions.")
    scale = min(width / source_w, height / source_h)
    fitted_h = max(1, min(height, int(round(source_h * scale))))
    fitted_w = max(1, min(width, int(round(source_w * scale))))
    nchw = tensor.permute(0, 3, 1, 2)
    if (fitted_h, fitted_w) != (source_h, source_w):
        nchw = torch.nn.functional.interpolate(nchw, size=(fitted_h, fitted_w), mode="bilinear", align_corners=False)
    canvas = nchw.new_zeros((nchw.shape[0], 3, height, width))
    top, left = (height - fitted_h) // 2, (width - fitted_w) // 2
    canvas[:, :, top:top + fitted_h, left:left + fitted_w] = nchw[:, :3]
    return canvas.permute(0, 2, 3, 1).clamp(0, 1)


def _stereo_waveform(audio, leading_samples, samples):
    if audio is None:
        return torch.zeros((1, samples, 2), dtype=torch.float32)
    waveform = audio["waveform"].detach().float()
    if waveform.ndim == 1:
        waveform = waveform.view(1, 1, -1)
    elif waveform.ndim == 2:
        waveform = waveform.unsqueeze(0)
    if waveform.shape[1] == 1:
        waveform = waveform.repeat(1, 2, 1)
    elif waveform.shape[1] > 2:
        waveform = waveform[:, :2]
    rate = int(audio["sample_rate"])
    if rate != 32000:
        target = max(1, round(waveform.shape[-1] * 32000 / rate))
        waveform = torch.nn.functional.interpolate(waveform, size=target, mode="linear", align_corners=False)
    mono = waveform[0].transpose(0, 1).contiguous()  # [T, 2]
    if leading_samples:
        mono = torch.cat((mono.new_zeros((leading_samples, 2)), mono), dim=0)
    if mono.shape[0] < samples:
        mono = torch.cat((mono, mono.new_zeros((samples - mono.shape[0], 2))), dim=0)
    return mono[:samples].unsqueeze(0)


def encode_source_from_video(video, info, width, height, vae, audio_vae):
    if width < 32 or height < 32 or width % 32 or height % 32:
        raise ValueError("H3 source canvas must have both edges divisible by 32.")
    if audio_vae is None:
        raise ValueError("Connect the MiniMax H3 audio VAE to import video, including silent video.")
    if int(getattr(audio_vae, "audio_sample_rate", 32000)) != 32000:
        raise ValueError("Source import requires the MiniMax H3 audio VAE (32000 Hz).")
    _, normalize_video_input = _helper()
    frames, audio = normalize_video_input(video, target_fps=24)
    if frames is None:
        raise ValueError("Continuity start video contains no frames.")
    from .inspection import check_import_space
    seconds = float(info.get("seconds") or (frames.shape[0] / 24.0))
    check_import_space(seconds, width, height)
    fitted = _contain_frames(frames, width, height)
    rgb = (fitted * 255.0).round().clamp(0, 255).to(torch.uint8).cpu().numpy()
    actual = int(rgb.shape[0])
    total = max(5, actual)
    total += (5 - total) % 17
    leading = total - actual
    latent_video = encode_video_chunks(rgb, leading, total, vae)
    audio_tokens = round(total / 24 * 40)
    audio_samples = audio_tokens * 800
    leading_samples = round(leading / 24 * 32000)
    waveform = _stereo_waveform(audio if info.get("has_audio", audio is not None) else None,
                                leading_samples, audio_samples)
    from comfy.model_management import throw_exception_if_processing_interrupted
    throw_exception_if_processing_interrupted()
    latent_audio = audio_vae.encode(waveform).detach().cpu()
    latent = {"samples": NestedTensor((latent_video, latent_audio))}
    _, _, verified_frames = validate_h3_av_latent(latent, name="imported video")
    if verified_frames != total:
        raise ValueError("The connected H3 VAEs returned an incompatible AV duration.")
    return latent, {"decoded_frames": actual, "leading_pad_frames": leading,
                    "fit": "contain", "audio": "encoded" if audio is not None else "encoded silence",
                    "source": "video_object"}


def import_cache_id(manifest, guide):
    key = [IMPORT_VERSION, manifest["clip_id"], guide["width"], guide["height"], mode_family(guide["mode"])]
    return "import_" + hashlib.sha256(json.dumps(key).encode()).hexdigest()[:48]


def _verify_local_source(manifest, input_root=None):
    path = input_video(manifest["filename"], input_root)
    if file_digest(path, interrupt=True) != manifest["sha256"]:
        raise ValueError("The selected source video changed. Select it again before continuing.")
    return path


def _verify_video_source(manifest, start_video):
    digest = video_content_digest(start_video)
    if manifest.get("from_video") and digest != manifest["sha256"]:
        raise ValueError("The selected source video changed. Select it again before continuing.")
    return digest


def import_checkpoint(settings, guide, vae, audio_vae, store=None, input_root=None):
    store = store or ClipStore()
    start_video = guide.get("continuity_start_video") if isinstance(guide, dict) else None
    manifest = ensure_video_manifest(settings, store, input_root, start_video)
    path = local_video_path(manifest["filename"], input_root)
    clip_id = import_cache_id(manifest, guide)
    directory = store.clip_dir(settings["session"], clip_id)
    if (directory / "clip.json").exists():
        # An immutable source checkpoint is reused on rerolls of the same upload/canvas.
        if path is not None and not manifest.get("cloud_fallback") and not manifest.get("from_video"):
            _verify_local_source(manifest, input_root)
        elif path is None and start_video is not None and not start_video_missing(start_video):
            _verify_video_source(manifest, start_video)
        else:
            input_video(manifest["filename"], input_root)
        return (*store.load(settings["session"], clip_id), clip_id)
    if path is not None:
        if manifest.get("cloud_fallback"):
            info = probe_video(path)
            digest = file_digest(path, interrupt=True)
            manifest = {**manifest, **info, "sha256": digest, "cloud_fallback": False}
            _write_manifest(store, manifest["clip_id"], manifest)
        elif file_digest(path, interrupt=True) != manifest["sha256"]:
            raise ValueError("The selected source video changed. Select it again before continuing.")
        latent, normalization = encode_source(path, manifest, guide["width"], guide["height"], vae, audio_vae)
        if file_digest(path, interrupt=True) != manifest["sha256"]:
            raise ValueError("Source video changed during encoding. Select it again.")
        output_path = str(path)
    elif start_video is not None and not start_video_missing(start_video):
        if manifest.get("cloud_fallback") or not manifest.get("from_video"):
            manifest = prepare_video_from_object(
                start_video, manifest.get("filename", ""), store, manifest["clip_id"])
        else:
            _verify_video_source(manifest, start_video)
        latent, normalization = encode_source_from_video(
            start_video, manifest, guide["width"], guide["height"], vae, audio_vae)
        output_path = ""
    else:
        raise ValueError("Source video is missing. Select it again in the Director.")
    context = {"session": settings["session"], "run_id": clip_id, "mode": guide["mode"],
               "resolved_prompt": "", "provenance": {"kind": "imported_video",
               "source_video_id": manifest["clip_id"], "filename": manifest["filename"],
               "sha256": manifest["sha256"], "normalization": normalization}}
    # Stage under an execution-owned temporary ID, publish, then atomically expose
    # the deterministic directory. A failed encode never poisons the cache key.
    import uuid
    staging_id = "importing_" + uuid.uuid4().hex
    context["run_id"] = staging_id
    ticket = store.stage(latent, context)
    staged = store.clip_dir(settings["session"], staging_id)
    try:
        for name in manifest["thumbnails"]:
            shutil.copyfile(manifest_dir(store, manifest["clip_id"]) / name, staged / name)
        data = store.metadata(settings["session"], staging_id, ready=False)
        data.update(clip_id=clip_id, status="ready", output_path=output_path,
                    completed_ns=data["created_ns"], thumbnails=manifest["thumbnails"])
        atomic_json(staged / "clip.json", data)
        staged.rename(directory)
    finally:
        if staged.exists():
            shutil.rmtree(staged)
    return latent, data, clip_id
