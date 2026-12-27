"""MiniMax H3 Director guide node."""
import json
import math
import re

from .helper_refmod_format import load_refmods, refmod_fingerprint

from .helper_logging import log_dasiwa
from .helper_minimax_h3_director import (
    CONTINUITY_START_VIDEO_SOCKET, EXTERNAL_AUDIO_SOCKETS, EXTERNAL_IMAGE_SOCKETS,
    EXTERNAL_MEDIA_SOCKETS, EXTERNAL_VIDEO_SOCKETS, align_frame_count, assemble_prompt,
    audio_duration, collect_external_slots, external_media_stamp, load_audio,
    load_embedded_video_audio, load_image, load_video, media_is_missing,
    normalize_audio_dict, normalize_guide, normalize_image_tensor,
    normalize_video_input, resolve_input_path, scale_input_media, validate_reference_limits,
)
from .helper_minimax_h3_prompt_builder import (
    build_prompt, build_ref_prompt, default_builder_state, has_builder_content, migrate_legacy_prompt, normalize_ref_schema,
    parse_ref_prompt, validate_builder_state,
)

BASE_MODES = {"T2VA", "I2VA", "FL2VA", "L2VA"}
REFMOD_ALIAS = re.compile(r"<\s*refmod\s*_?\s*(\d+)(?:\s*:[^>]+)?\s*>", re.I)


def _load_refmod_rows(rows):
    if not isinstance(rows, list) or len(rows) > 8:
        raise ValueError("Director supports up to 8 RefMod slots.")
    loaded, slots = [], set()
    for row in rows:
        try:
            slot = int(row.get("slot"))
        except (TypeError, ValueError, AttributeError) as exc:
            raise ValueError("RefMod slots must be unique numbers from 1 to 8.") from exc
        if slot < 1 or slot > 8 or slot in slots:
            raise ValueError("RefMod slots must be unique numbers from 1 to 8.")
        slots.add(slot)
        if row.get("enabled", True) is False:
            continue
        if not row.get("name"):
            raise ValueError(f"RefMod {slot}: name is required.")
        try:
            strength = float(row.get("strength", 1))
        except (TypeError, ValueError) as exc:
            raise ValueError(f"RefMod {slot}: strength must be between 0 and 1.") from exc
        if not math.isfinite(strength) or not 0 <= strength <= 1:
            raise ValueError(f"RefMod {slot}: strength must be between 0 and 1.")
        if strength == 0:
            continue
        try:
            refs = load_refmods(row["name"])
        except (OSError, ValueError, KeyError) as exc:
            log_dasiwa("MiniMax H3 Director", f"RefMod {slot} '{row['name']}' skipped: {exc}")
            continue
        for latent, meta in refs:
            loaded.append({**meta, "slot": slot, "name": row["name"],
                           "description": str(row.get("description", "")).strip(),
                           "strength": strength, "kind": meta["kind"], "latent": latent * strength})
    return sorted(loaded, key=lambda item: item["slot"])


def _refmod_tag_map(loaded, ref_images, ref_videos, ref_video_audios, ref_audios):
    counts = {"image": len(ref_images), "video": len(ref_videos),
              "audio": len(ref_video_audios) + len(ref_audios)}
    tags = {}
    for item in loaded:
        counts[item["kind"]] += 1
        label = {"image": "Picture", "video": "Video", "audio": "Audio"}[item["kind"]]
        tags.setdefault(item["slot"], []).append(f"<{label} {counts[item['kind']]}>")
    return {slot: " ".join(labels) for slot, labels in tags.items()}


def _translate_refmods(value, tags):
    if isinstance(value, list):
        return [_translate_refmods(item, tags) for item in value]
    if isinstance(value, dict):
        return {key: _translate_refmods(item, tags) for key, item in value.items()}
    if not isinstance(value, str):
        return value
    def replace(match):
        slot = int(match.group(1))
        if slot not in tags:
            raise ValueError(f"<RefMod {slot}> has no active reference. Select it or remove the tag.")
        return tags[slot]
    return REFMOD_ALIAS.sub(replace, value)


def _describe_model(model) -> str:
    if model is None:
        return "none"
    model_type = type(model)
    return f"{model_type.__module__}.{model_type.__name__}"


class MiniMaxH3Director:
    @classmethod
    def IS_CHANGED(cls, mode, prompt, width, height, duration, ref_image_size, timeline_data,
                   builder_state="", **kwargs):
        media = external_media_stamp(kwargs)
        if mode != "REF2VA":
            return timeline_data, media
        try:
            rows = json.loads(timeline_data or "{}").get("refmods", [])
        except (AttributeError, TypeError, json.JSONDecodeError):
            return timeline_data, media
        selected = []
        for row in rows:
            if row.get("enabled", True) is not False and row.get("name") and float(row.get("strength", 1)) != 0:
                selected.append((row["name"], refmod_fingerprint(row["name"])))
        return timeline_data, tuple(selected), media

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "mode": (["T2VA", "I2VA", "FL2VA", "L2VA", "REF2VA", "Image Inpaint"], {"default": "FL2VA"}),
                "prompt": ("STRING", {"default": "", "multiline": True}),
                "width": ("INT", {"default": 1344, "min": 16, "max": 8192, "step": 16}),
                "height": ("INT", {"default": 768, "min": 16, "max": 8192, "step": 16}),
                "duration": ("FLOAT", {"default": 5.0, "min": 0.1, "max": 1000, "step": 0.01,
                    "tooltip": "Seconds for a new take, or newly added seconds when Continuity is active (up to 15). Native H3 timing is rounded to its frame grid."}),
                "ref_image_size": (["match", "max"], {"default": "match"}),
                "timeline_data": ("STRING", {"default": "{\"version\":1,\"items\":[],\"prompt_blocks\":[]}", "multiline": False, "hidden": True}),
                "builder_state": ("STRING", {"default": "", "multiline": False, "hidden": True}),
                "frame_rate": ("FLOAT", {"default": 24.0, "min": 0.1, "max": 240.0, "step": 0.01}),
            },
            "optional": {
                "fl2va_model": ("MODEL", {"lazy": True}),
                "ref2va_model": ("MODEL", {"lazy": True}),
                "external_width_overwrite": ("INT", {"min": 1, "max": 8192, "step": 1, "forceInput": True}),
                "external_height_overwrite": ("INT", {"min": 1, "max": 8192, "step": 1, "forceInput": True}),
                "external_prompt_overwrite": ("STRING", {"default": "", "multiline": True, "forceInput": True}),
                "first_frame_image": ("IMAGE", {"tooltip": "Optional opening frame from LoadImage. Used by I2VA, FL2VA and Image Inpaint; L2VA uses it only when last_frame_image is empty."}),
                "last_frame_image": ("IMAGE", {"tooltip": "Optional closing frame from LoadImage. Used by FL2VA and L2VA; Image Inpaint and I2VA use it only when first_frame_image is empty."}),
                "ref_image_1": ("IMAGE", {"tooltip": "Optional REF2VA image 1 from LoadImage. Empty or switched-off slots are ignored."}),
                "ref_image_2": ("IMAGE", {"tooltip": "Optional REF2VA image 2 from LoadImage. Empty or switched-off slots are ignored."}),
                "ref_image_3": ("IMAGE", {"tooltip": "Optional REF2VA image 3 from LoadImage. Empty or switched-off slots are ignored."}),
                "ref_image_4": ("IMAGE", {"tooltip": "Optional REF2VA image 4 from LoadImage. Empty or switched-off slots are ignored."}),
                "ref_image_5": ("IMAGE", {"tooltip": "Optional REF2VA image 5 from LoadImage. Empty or switched-off slots are ignored."}),
                "ref_image_6": ("IMAGE", {"tooltip": "Optional REF2VA image 6 from LoadImage. Empty or switched-off slots are ignored."}),
                "ref_image_7": ("IMAGE", {"tooltip": "Optional REF2VA image 7 from LoadImage. Empty or switched-off slots are ignored."}),
                "ref_image_8": ("IMAGE", {"tooltip": "Optional REF2VA image 8 from LoadImage. Empty or switched-off slots are ignored."}),
                "ref_image_9": ("IMAGE", {"tooltip": "Optional REF2VA image 9 from LoadImage. Empty or switched-off slots are ignored."}),
                "ref_video_1": ("VIDEO", {"tooltip": "Optional REF2VA video 1 from LoadVideo. Embedded audio is kept when present."}),
                "ref_video_2": ("VIDEO", {"tooltip": "Optional REF2VA video 2 from LoadVideo. Embedded audio is kept when present."}),
                "ref_video_3": ("VIDEO", {"tooltip": "Optional REF2VA video 3 from LoadVideo. Embedded audio is kept when present."}),
                "ref_audio_1": ("AUDIO", {"tooltip": "Optional REF2VA audio 1 from LoadAudio. Empty or switched-off slots are ignored."}),
                "ref_audio_2": ("AUDIO", {"tooltip": "Optional REF2VA audio 2 from LoadAudio. Empty or switched-off slots are ignored."}),
                "ref_audio_3": ("AUDIO", {"tooltip": "Optional REF2VA audio 3 from LoadAudio. Empty or switched-off slots are ignored."}),
                "continuity_start_video": ("VIDEO", {"tooltip": "Optional Continuity start video from LoadVideo. Used only while Continuity is continuing from a video source. Empty or switched-off sockets are ignored and do not replace REF2VA ref_video slots."}),
            },
        }

    RETURN_TYPES = ("MINIMAX_H3_DIRECTOR_GUIDE", "INT", "STRING", "INT", "INT", "MODEL", "BOOLEAN", "BOOLEAN", "FLOAT")
    RETURN_NAMES = ("guide", "duration", "positive_prompt", "width", "height", "model", "fl2va_requested", "inpaint_requested", "frame_rate")
    FUNCTION = "build_guide"
    CATEGORY = "DaSiWa/MiniMax H3"

    def check_lazy_status(self, mode, prompt, width, height, duration, ref_image_size, timeline_data, builder_state,
                          fl2va_model=None, ref2va_model=None, external_width_overwrite=None,
                          external_height_overwrite=None, external_prompt_overwrite=None, frame_rate=24.0,
                          **_media):
        selected_name = "ref2va_model" if mode == "REF2VA" else "fl2va_model"
        selected_model = ref2va_model if mode == "REF2VA" else fl2va_model
        return [selected_name] if selected_model is None else []

    def build_guide(self, mode, prompt, width, height, duration, ref_image_size, timeline_data, builder_state="",
                    fl2va_model=None, ref2va_model=None, external_width_overwrite=None,
                    external_height_overwrite=None, external_prompt_overwrite=None, frame_rate=24.0,
                    first_frame_image=None, last_frame_image=None, **external_media):
        # Preserve direct Python callers that used the pre-builder positional model argument.
        if builder_state is not None and not isinstance(builder_state, str):
            if fl2va_model is None:
                fl2va_model = builder_state
                builder_state = ""
            else:
                raise ValueError("builder_state must be JSON text")
        if mode not in BASE_MODES | {"REF2VA", "Image Inpaint"}:
            raise ValueError(f"unsupported MiniMax Director mode: {mode}")
        # H3 Forge unloads its LLM after every request; this is the backstop for
        # one that was cut off, so it never shares VRAM with the video model.
        try:
            from .h3_forge import unload_forge_models
            unload_forge_models()
        except Exception as exc:
            log_dasiwa("H3 Forge", f"backstop unload skipped: {exc}")
        # A non-numeric frame_rate (e.g. a stale 9th widgets_value shifted in by an
        # older save, or an empty string) falls back to the default instead of crashing
        # the queue; genuinely out-of-range numbers still raise.
        try:
            frame_rate = float(frame_rate)
        except (TypeError, ValueError):
            frame_rate = 24.0
        if not 0.1 <= frame_rate <= 240.0:
            raise ValueError("MiniMax Director frame_rate must be between 0.1 and 240")
        external_canvas = external_width_overwrite is not None or external_height_overwrite is not None
        if external_canvas:
            if external_width_overwrite is None or external_height_overwrite is None:
                raise ValueError("both external width overwrite and external height overwrite are required")
            width, height = int(external_width_overwrite), int(external_height_overwrite)
            if width < 1 or height < 1:
                raise ValueError("external width overwrite and external height overwrite must be positive")
        length = align_frame_count(max(5, math.floor(float(duration) * 24 + 0.5)))
        try:
            state = json.loads(timeline_data or "{}")
        except (TypeError, json.JSONDecodeError) as exc:
            raise ValueError(f"MiniMax Director timeline_data is invalid JSON: {exc}") from exc
        if not isinstance(state, dict):
            raise ValueError("MiniMax Director timeline_data must contain an object")
        continuity = None
        continuing = False
        if "continuity" in state:
            from .h3_continuity.core import parse_settings, compose_prompt, compose_ref_fields
            continuity = parse_settings(state["continuity"], duration_seconds=duration)
            continuing = continuity["operation"] == "continue"
        start_video = None if media_is_missing(external_media.get(CONTINUITY_START_VIDEO_SOCKET)) else external_media.get(CONTINUITY_START_VIDEO_SOCKET)
        if continuing and continuity.get("version", 2) >= 3:
            from .h3_continuity.inspection import resolve_runtime_source
            continuity = resolve_runtime_source(
                continuity, mode, width, height, frame_rate, start_video=start_video)
        use_references = not continuing or continuity["use_references"]
        refmod_items = _load_refmod_rows(state.get("refmods", [])) if mode == "REF2VA" and use_references else []
        input_scaling = "Off" if external_canvas else (state.get("resolution") or {}).get("input_scaling", "Auto")
        try:
            builder = json.loads(builder_state) if builder_state else state.get("builder_state", {})
        except (TypeError, json.JSONDecodeError) as exc:
            raise ValueError(f"MiniMax Director builder_state is invalid JSON: {exc}") from exc
        if not isinstance(builder, dict):
            builder = {}
        merged = default_builder_state(mode)
        merged.update(builder)
        merged["ref"] = {**default_builder_state(mode)["ref"], **(builder.get("ref") or {})}
        normalize_ref_schema(merged["ref"])
        merged["mode"] = mode
        merged["duration"] = duration
        migrated_legacy_prompt = migrate_legacy_prompt(merged, state, prompt)
        if "simple_prompt" not in merged and not has_builder_content(merged):
            # New empty nodes execute with an empty prompt; the old builder
            # format continues to render its original style in API workflows.
            merged["prompt_mode"] = "simple"
            merged["simple_prompt"] = ""

        items = sorted(enumerate(state.get("items", [])), key=lambda pair: (int(pair[1].get("order", pair[0])), pair[0]))
        items = [pair for pair in items if pair[1].get("enabled", True)]
        if continuing and (mode in BASE_MODES or not use_references):
            # Endpoint images cannot compete with the AV tail, and stale timeline
            # files must not block continuation from a separate video/checkpoint.
            items = []
        first_frame = last_frame = None
        ref_images, ref_videos, ref_video_audios, ref_audios = {}, {}, {}, {}
        images, videos, audios = [], [], []
        try:
            import folder_paths
            input_directory = folder_paths.get_input_directory()
        except (ImportError, AttributeError):
            input_directory = None

        ignore_external_media = continuing and (mode in BASE_MODES or not use_references)
        sockets = {name: None for name in EXTERNAL_MEDIA_SOCKETS}
        sockets.update(external_media)
        sockets["first_frame_image"] = first_frame_image
        sockets["last_frame_image"] = last_frame_image
        if ignore_external_media:
            sockets = {name: None for name in EXTERNAL_MEDIA_SOCKETS}
        external_first = None if media_is_missing(sockets["first_frame_image"]) else normalize_image_tensor(sockets["first_frame_image"])
        external_last = None if media_is_missing(sockets["last_frame_image"]) else normalize_image_tensor(sockets["last_frame_image"])
        external_images = collect_external_slots(sockets, EXTERNAL_IMAGE_SOCKETS)
        external_videos = collect_external_slots(sockets, EXTERNAL_VIDEO_SOCKETS)
        external_audios = collect_external_slots(sockets, EXTERNAL_AUDIO_SOCKETS)

        def scaled_image(value):
            image = normalize_image_tensor(value) if not media_is_missing(value) else value
            if image is not None and hasattr(image, "shape") and len(image.shape) == 4:
                image = image[:1]
            return scale_input_media(image, input_scaling, width, height)

        def timeline_file_missing(value):
            if not isinstance(value, str) or not input_directory:
                return False
            try:
                resolve_input_path(value, input_directory)
            except (ValueError, OSError):
                return True
            return False

        def load_timeline_image(item):
            value = item.get("value", item.get("tensor"))
            if isinstance(value, str) and input_directory:
                value = load_image(value, input_directory)
            return scaled_image(value)

        if mode == "Image Inpaint":
            image_items = [pair for pair in items if pair[1].get("type") == "image" and pair[1].get("slot", pair[0]) == 0]
            incompatible_items = [pair[1].get("type") for pair in items if pair[1].get("type") != "image"]
            if incompatible_items:
                raise ValueError("Image Inpaint accepts image references only; video and audio references are not supported")
            inpaint_image = external_first if external_first is not None else external_last
            if inpaint_image is not None:
                first_frame = scaled_image(inpaint_image)
            else:
                if len(image_items) != 1:
                    raise ValueError("Image Inpaint requires exactly one enabled image reference")
                first_frame = load_timeline_image(image_items[0][1])
            # Native H3 stretches the first frame to the canvas ("geometry anchor,
            # plain stretch"). Auto/Off scaling keeps the source aspect, so a
            # mismatch silently distorts the output — name it in the log.
            if input_scaling in ("Off", "Auto") and first_frame is not None:
                frame_aspect = first_frame.shape[2] / first_frame.shape[1]
                if abs(frame_aspect - width / height) > 0.02 * (width / height):
                    log_dasiwa("MiniMax H3 Director",
                               f"Image Inpaint: keyframe {first_frame.shape[2]}x{first_frame.shape[1]} does not "
                               f"match the {width}x{height} canvas; H3 stretches the keyframe to the canvas and "
                               "the output will look distorted. Use Auto aspect, or Input scaling "
                               "'Fill and crop' / 'Fit and pad'.")
            last_frame = None
            length = 5

        if mode in BASE_MODES:
            image_items = sorted((pair for pair in items if pair[1].get("type") == "image"), key=lambda pair: (pair[1].get("slot", pair[0]), pair[0]))
            if mode == "T2VA":
                image_items = []
            elif mode == "I2VA":
                # Bound to slot 0 specifically, not "whichever is lowest" -- a
                # REF2VA-era image at slot 2+ must never get pulled in just
                # because slot 0's image was deleted.
                image_items = [pair for pair in image_items if pair[1].get("slot", pair[0]) == 0]
            elif mode == "L2VA":
                # New timelines reserve slot 0 as the FL2VA holdover and use slot 1
                # as the closing frame. Older saved L2VA workflows used slot 0 as
                # their only frame, so preserve that established state when no slot
                # 1 item exists. Never fall through to unrelated REF2VA slots.
                slot_one_items = [pair for pair in image_items if pair[1].get("slot", pair[0]) == 1]
                image_items = slot_one_items or [pair for pair in image_items if pair[1].get("slot", pair[0]) == 0]
            else:
                # FL2VA: bound to exactly {0, 1}, not "lowest 2 remaining" -- same
                # reasoning as I2VA/L2VA above, and it also means the two items
                # here (if both present) are always genuinely slot 0 and slot 1,
                # so the "slot == 1" check below can no longer miss both.
                image_items = [pair for pair in image_items if pair[1].get("slot", pair[0]) in (0, 1)]
            if mode == "I2VA" and external_first is None and external_last is not None:
                external_first = external_last
            wants_first = mode in {"I2VA", "FL2VA"} and external_first is not None
            wants_last = mode == "FL2VA" and external_last is not None
            if mode == "L2VA" and (external_last is not None or external_first is not None):
                wants_last = True
            for index, (_, item) in enumerate(image_items):
                slot = item.get("slot", index)
                skip_first = wants_first and mode != "L2VA" and not (mode == "FL2VA" and slot == 1)
                skip_last = wants_last and (mode == "L2VA" or slot == 1)
                covered_by_external = (
                    (external_first is not None and mode != "L2VA" and not (mode == "FL2VA" and slot == 1))
                    or (external_last is not None and (mode == "L2VA" or slot == 1))
                    or (mode == "L2VA" and external_first is not None)
                    or (mode == "I2VA" and external_last is not None)
                )
                if skip_first or skip_last or (covered_by_external and timeline_file_missing(item.get("value", item.get("tensor")))):
                    continue
                value = load_timeline_image(item)
                if mode == "I2VA":
                    first_frame = value
                elif mode == "L2VA" or (mode == "FL2VA" and slot == 1):
                    last_frame = value
                else:
                    first_frame = value
            if wants_first:
                first_frame = scaled_image(external_first)
            if wants_last:
                last_frame = scaled_image(external_last if external_last is not None else external_first)
        elif mode != "Image Inpaint":
            type_order = {"image": 0, "video": 1, "audio": 2}
            skip_timeline_images = bool(external_images)
            skip_timeline_videos = bool(external_videos)
            skip_timeline_audios = bool(external_audios)
            for _, item in sorted(items, key=lambda pair: (type_order.get(pair[1].get("type"), 3), pair[1].get("slot", pair[0]), pair[0])):
                kind, value = item.get("type"), item.get("value", item.get("tensor"))
                if value is None:
                    continue
                if kind == "image" and skip_timeline_images:
                    continue
                if kind == "video" and skip_timeline_videos:
                    continue
                if kind == "audio" and skip_timeline_audios:
                    continue
                if isinstance(value, str) and timeline_file_missing(value) and (
                        (kind == "image" and skip_timeline_images)
                        or (kind == "video" and skip_timeline_videos)
                        or (kind == "audio" and skip_timeline_audios)):
                    continue
                trim_start = float(item.get("trim_start", 0))
                trim_end = item.get("trim_end")
                trim_end = float(trim_end) if trim_end is not None else None
                video_mode = item.get("media_mode", "video")
                if kind == "image":
                    value = load_image(value, input_directory) if isinstance(value, str) and input_directory else value
                    value = scale_input_media(value, input_scaling, width, height)
                    ref_images[f"ref_image_{len(ref_images) + 1}"] = value
                    images.append(item)
                elif kind == "audio":
                    value = load_audio(value, input_directory, trim_start=trim_start, trim_end=trim_end) if isinstance(value, str) and input_directory else value
                    ref_audios[f"ref_audio_{len(ref_audios) + 1}"] = value
                    audios.append({**item, "duration": audio_duration(value) if isinstance(value, dict) else item.get("duration")})
                elif kind == "video":
                    if video_mode not in {"video", "audio", "video_audio"}:
                        raise ValueError(f"unsupported video media mode: {video_mode}")
                    if video_mode in {"video", "video_audio"}:
                        video = load_video(value, input_directory, trim_start=trim_start, trim_end=trim_end, target_fps=frame_rate) if isinstance(value, str) and input_directory else value
                        video = scale_input_media(video, input_scaling, width, height)
                        ref_videos[f"ref_video_{len(ref_videos) + 1}"] = video
                        video_duration = float(video.shape[0]) / frame_rate if hasattr(video, "shape") else item.get("duration")
                        videos.append({**item, "duration": video_duration})
                    if video_mode in {"audio", "video_audio"}:
                        audio = load_embedded_video_audio(value, input_directory, trim_start=trim_start, trim_end=trim_end) if isinstance(value, str) and input_directory else item.get("audio")
                        if video_mode == "video_audio":
                            ref_video_audios[f"ref_video_audio_{len(ref_videos)}"] = audio
                        else:
                            ref_audios[f"ref_audio_{len(ref_audios) + 1}"] = audio
                        audios.append({**item, "duration": audio_duration(audio) if isinstance(audio, dict) else item.get("duration")})
                    attached_audio = item.get("audio")
                    if attached_audio is not None and video_mode not in {"audio", "video_audio"}:
                        if isinstance(attached_audio, str) and input_directory:
                            attached_audio = load_audio(attached_audio, input_directory, trim_start=trim_start, trim_end=trim_end)
                        if video_mode == "video" and ref_videos:
                            ref_video_audios[f"ref_video_audio_{len(ref_videos)}"] = attached_audio
                        else:
                            ref_audios[f"ref_audio_{len(ref_audios) + 1}"] = attached_audio
                        audios.append({**item, "duration": audio_duration(attached_audio) if isinstance(attached_audio, dict) else item.get("duration")})
            for _, image in external_images:
                value = scaled_image(image)
                ref_images[f"ref_image_{len(ref_images) + 1}"] = value
                images.append({"type": "image"})
            for _, video in external_videos:
                frames, embedded_audio = normalize_video_input(video, target_fps=frame_rate)
                if frames is None:
                    continue
                frames = scale_input_media(frames, input_scaling, width, height)
                ref_videos[f"ref_video_{len(ref_videos) + 1}"] = frames
                videos.append({"type": "video", "duration": float(frames.shape[0]) / frame_rate})
                if embedded_audio is not None:
                    ref_video_audios[f"ref_video_audio_{len(ref_videos)}"] = embedded_audio
                    audios.append({"type": "audio", "duration": audio_duration(embedded_audio)})
            for _, audio in external_audios:
                value = normalize_audio_dict(audio)
                if value is None:
                    continue
                ref_audios[f"ref_audio_{len(ref_audios) + 1}"] = value
                audios.append({"type": "audio", "duration": audio_duration(value)})
            validate_reference_limits(images=images, videos=videos, audios=audios,
                                      audio_has_visual=bool(images or videos or refmod_items))

        tag_map = _refmod_tag_map(refmod_items, ref_images, ref_videos, ref_video_audios, ref_audios)
        descriptions = [f"{tag_map[item['slot']]}: {_translate_refmods(item['description'], tag_map)}"
                        for item in refmod_items if item["description"]]
        continuation_fields = None
        if continuing:
            continuity["continuation_prompt"] = _translate_refmods(continuity["continuation_prompt"], tag_map)
            continuity["idea"] = _translate_refmods(continuity["idea"], tag_map)
            if descriptions and mode == "REF2VA":
                authored_fields = parse_ref_prompt(continuity["continuation_prompt"])
                if authored_fields is not None:
                    # Store reference annotations inside the authored description,
                    # not after the music section, so preparation recomposes them.
                    authored_fields["detailed_description"] += (
                        "\n\nReference descriptions:\n" + "\n".join(descriptions))
                    continuity["continuation_prompt"] = build_ref_prompt(
                        {"ref": authored_fields}, preserve_empty=True)
            prompt = compose_prompt(continuity)
            merged = default_builder_state(mode)
            continuation_fields = compose_ref_fields(continuity) if mode == "REF2VA" else None
            if continuation_fields is not None:
                merged["ref"].update(continuation_fields)
                merged["prompt_mode"] = "structured"
            else:
                merged["prompt_mode"] = "simple"
                merged["simple_prompt"] = prompt
            normalize_ref_schema(merged["ref"])
            merged["mode"] = mode
            length = continuity["overlap_frames"] + continuity["extension_frames"]
        prompt = _translate_refmods(prompt, tag_map)
        for key in ("simple_prompt", "imd", "soundscape", "music"):
            if isinstance(merged.get(key), str):
                merged[key] = _translate_refmods(merged[key], tag_map)
        for key in ("subject_definitions", "summary", "retention_analysis", "detailed_description",
                    "subject_defs", "summary_text", "retention", "style_line", "detail", "soundscape", "music"):
            if key in merged.get("ref", {}):
                merged["ref"][key] = _translate_refmods(merged["ref"][key], tag_map)

        blocks = [] if continuing else state.get("prompt_blocks", [])
        if continuing:
            resolved = prompt
        elif isinstance(external_prompt_overwrite, str) and external_prompt_overwrite.strip():
            resolved = _translate_refmods(external_prompt_overwrite, tag_map)
        else:
            resolved = build_prompt(merged)
            if (not migrated_legacy_prompt and
                    not any(str(merged.get(key) or "").strip() for key in ("imd", "soundscape")) and
                    mode != "REF2VA"):
                resolved = assemble_prompt(prompt, blocks)
            resolved = _translate_refmods(resolved, tag_map)
        if descriptions and continuation_fields is None:
            resolved += "\n\nReference descriptions:\n" + "\n".join(descriptions)
        for issue in validate_builder_state(merged):
            log_dasiwa("MiniMax H3 Director", f"[{issue['level'].upper()}] {issue['msg']}")
        guide = {
            "version": 2, "mode": mode, "prompt": prompt, "prompt_blocks": blocks, "resolved_prompt": resolved,
            "width": width, "height": height, "length": length, "ref_image_size": ref_image_size, "input_scaling": input_scaling,
            "first_frame": first_frame, "last_frame": last_frame, "ref_images": ref_images, "ref_videos": ref_videos,
            "ref_video_audios": ref_video_audios, "ref_audios": ref_audios, "builder_state": merged,
            "timeline": [{key: item.get(key) for key in ("id", "type", "start", "duration", "order", "trim_start", "trim_end") if key in item} for _, item in items],
            "prompt_payload": {"mode": mode, "full_prompt": resolved, "is_ref_mode": mode == "REF2VA", "subject_definitions": merged["ref"]["subject_defs"], "summary": merged["ref"]["summary_text"], "retention_analysis": merged["ref"]["retention"], "detailed_description": {"style_line": merged["ref"]["style_line"], "detail": merged["ref"]["detail"]}, "overall_soundscape": merged["ref"]["soundscape"] if mode == "REF2VA" else merged["soundscape"], "non_diegetic_music": merged["ref"]["music"] if mode == "REF2VA" else merged["music"], "imd": merged.get("imd", ""), "p2_shot": merged.get("p2_shot", ""), "last_shot": merged.get("last_shot", "")},
        }
        if continuation_fields is not None:
            # Canonical strings are lossless; legacy normalization can discard
            # task prefixes and retention prose. Keep the old payload for plain
            # workflows, and expose all six authored fields for structured ones.
            guide["prompt_payload"].update({
                "subject_definitions": continuation_fields["subject_definitions"],
                "summary": continuation_fields["summary"],
                "retention_analysis": continuation_fields["retention_analysis"],
                "detailed_description": continuation_fields["detailed_description"],
                "overall_soundscape": continuation_fields["soundscape"],
                "non_diegetic_music": continuation_fields["music"],
            })
        if refmod_items:
            guide["minimax_ref_items"] = refmod_items
            guide["selection_stamp"] = max(refmod_fingerprint(item["name"])[0] for item in refmod_items)
        if continuity is not None:
            guide["continuity"] = continuity
        if (start_video is not None and continuing and continuity is not None
                and continuity.get("source_kind") == "video"):
            guide["continuity_start_video"] = start_video
        guide["frame_rate"] = frame_rate
        normalize_guide(guide)
        selected_model = ref2va_model if mode == "REF2VA" else fl2va_model
        log_dasiwa(
            "MiniMax H3 Director",
            f"mode={mode}; "
            f"requested_model={'ref2va_model' if mode == 'REF2VA' else 'fl2va_model'}; "
            f"passed_model={_describe_model(selected_model)}; "
            f"canvas={width}x{height}; frames={length}; fps={frame_rate}; "
            f"refs=images:{len(ref_images)},videos:{len(ref_videos)},"
            f"video_audio:{len(ref_video_audios)},audio:{len(ref_audios)}; "
            f"timeline_items={len(items)}",
        )
        return guide, length, resolved, int(width), int(height), selected_model, mode in BASE_MODES or mode == "Image Inpaint", mode == "Image Inpaint", frame_rate


NODE_CLASS_MAPPINGS = {"MiniMaxH3Director": MiniMaxH3Director}
NODE_DISPLAY_NAME_MAPPINGS = {"MiniMaxH3Director": "MiniMaxH3 Director"}
