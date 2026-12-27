// Browser-side Continuity start-video helpers for Comfy Cloud, where hashed
// uploads are not visible to /df_h3_continuity HTTP routes.

export const CLOUD_VIDEO_FPS = 24;

export function isMissingSourceVideoError(message) {
  return /source video is missing/i.test(String(message || ""));
}

function hexFromBuffer(buffer) {
  return Array.from(new Uint8Array(buffer), byte => byte.toString(16).padStart(2, "0")).join("");
}

export async function sha256Hex(bytes, cryptoImpl = globalThis.crypto) {
  if (!cryptoImpl?.subtle?.digest) throw new Error("SHA-256 is unavailable in this browser.");
  const digest = await cryptoImpl.subtle.digest("SHA-256", bytes);
  return hexFromBuffer(digest);
}

export async function hashBlobSha256(blob, cryptoImpl = globalThis.crypto) {
  if (!blob || typeof blob.arrayBuffer !== "function") return "";
  return sha256Hex(await blob.arrayBuffer(), cryptoImpl);
}

export async function continuitySourceId(filename, digest, cryptoImpl = globalThis.crypto) {
  const payload = new TextEncoder().encode(`${filename}\0${digest}`);
  return sha256Hex(payload, cryptoImpl);
}

function videoSourceUrl(file, viewUrl) {
  if (file && typeof URL !== "undefined" && typeof URL.createObjectURL === "function" && (file instanceof Blob || file?.arrayBuffer)) {
    return { url: URL.createObjectURL(file), revoke: true };
  }
  if (typeof viewUrl === "string" && viewUrl) return { url: viewUrl, revoke: false };
  return null;
}

export function probeHtmlVideo(source, { fps = CLOUD_VIDEO_FPS, timeoutMs = 15000, videoFactory } = {}) {
  return new Promise((resolve, reject) => {
    const created = typeof source === "string" ? { url: source, revoke: false } : source;
    if (!created?.url) {
      reject(new Error("Could not probe this video in the browser."));
      return;
    }
    const video = videoFactory ? videoFactory() : document.createElement("video");
    video.preload = "metadata";
    video.muted = true;
    video.playsInline = true;
    let settled = false;
    const finish = (error, value) => {
      if (settled) return;
      settled = true;
      clearTimeout(timer);
      video.removeAttribute?.("src");
      video.load?.();
      if (created.revoke) URL.revokeObjectURL(created.url);
      if (error) reject(error);
      else resolve(value);
    };
    const timer = setTimeout(() => finish(new Error("Timed out while reading this video.")), timeoutMs);
    video.onloadedmetadata = () => {
      const seconds = Number(video.duration);
      const width = Number(video.videoWidth);
      const height = Number(video.videoHeight);
      if (!Number.isFinite(seconds) || seconds <= 0 || width <= 0 || height <= 0) {
        finish(new Error("Could not read this video's duration or size."));
        return;
      }
      finish(null, {
        seconds, width, height, fps: Number(fps) > 0 ? Number(fps) : CLOUD_VIDEO_FPS,
        has_audio: Boolean(video.mozHasAudio || video.webkitAudioDecodedByteCount || video.audioTracks?.length),
      });
    };
    video.onerror = () => finish(new Error("Could not decode this video in the browser."));
    video.src = created.url;
  });
}

export async function probeContinuityVideo(file, viewUrl, options = {}) {
  const source = videoSourceUrl(file, viewUrl);
  if (!source) throw new Error("Could not probe this video in the browser.");
  return probeHtmlVideo(source, options);
}

export async function captureTailJpeg(file, viewUrl, { maxEdge = 640 } = {}) {
  const source = videoSourceUrl(file, viewUrl);
  if (!source || typeof document === "undefined") return null;
  const video = document.createElement("video");
  video.preload = "auto";
  video.muted = true;
  video.playsInline = true;
  try {
    await new Promise((resolve, reject) => {
      video.onloadeddata = resolve;
      video.onerror = () => reject(new Error("tail preview unavailable"));
      video.src = source.url;
    });
    const seconds = Number(video.duration);
    if (Number.isFinite(seconds) && seconds > 0) {
      video.currentTime = Math.max(0, seconds - 0.05);
      await new Promise(resolve => { video.onseeked = resolve; setTimeout(resolve, 800); });
    }
    const width = Number(video.videoWidth), height = Number(video.videoHeight);
    if (width <= 0 || height <= 0) return null;
    const scale = Math.min(1, maxEdge / Math.max(width, height));
    const canvas = document.createElement("canvas");
    canvas.width = Math.max(1, Math.round(width * scale));
    canvas.height = Math.max(1, Math.round(height * scale));
    const context = canvas.getContext("2d");
    if (!context) return null;
    context.drawImage(video, 0, 0, canvas.width, canvas.height);
    return canvas.toDataURL("image/jpeg", 0.85);
  } catch {
    return null;
  } finally {
    video.removeAttribute("src");
    video.load?.();
    if (source.revoke) URL.revokeObjectURL(source.url);
  }
}

export async function cloudFallbackVideoSource(file, filename, viewUrl, cryptoImpl = globalThis.crypto) {
  const probe = await probeContinuityVideo(file, viewUrl);
  let sha256 = "";
  try { sha256 = await hashBlobSha256(file, cryptoImpl); } catch { sha256 = ""; }
  if (!sha256) {
    sha256 = await sha256Hex(new TextEncoder().encode(`${filename}\0${probe.seconds}\0${probe.width}\0${probe.height}\0${probe.fps}`), cryptoImpl);
  }
  const clip_id = await continuitySourceId(filename, sha256, cryptoImpl);
  const tail = await captureTailJpeg(file, viewUrl);
  return {
    clip_id, filename, sha256, kind: "video", prompt: "", thumbnails: [],
    preview_warning: "", cloud_fallback: true, ...probe,
    tail_preview: tail || "",
  };
}

export function cloudFallbackPreflight(source, body) {
  const seconds = Number(source?.seconds);
  const frames = Math.max(5, Math.floor(seconds * 24 + 0.5));
  const aligned = frames + ((5 - frames) % 17 + 17) % 17;
  return {
    ok: true,
    issues: [],
    notes: ["Cloud Assets video is not on this worker disk; Continuity will encode the wired LoadVideo socket."],
    source: { ...source, frames: aligned, seconds: aligned / 24, original_seconds: seconds },
    source_frames_exact: false,
    needs_import: true,
    timing: null,
    cloud_fallback: true,
    request: body || null,
  };
}
