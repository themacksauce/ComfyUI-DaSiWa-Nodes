// Load Director reference pictures through ComfyUI's /view route and attach a
// compact JPEG so H3 Forge can run on Comfy Cloud, where hashed uploads are not
// on the worker disk during out-of-band HTTP requests.

export const FORGE_IMAGE_MAX_EDGE = 1024;

function viewUrl(api, path) {
  return api.apiURL(`/view?filename=${encodeURIComponent(path)}&type=input`);
}

function bytesToBase64(bytes) {
  let binary = "";
  const chunk = 0x8000;
  for (let index = 0; index < bytes.length; index += chunk) {
    binary += String.fromCharCode(...bytes.subarray(index, index + chunk));
  }
  return btoa(binary);
}

export async function encodeInlineImage(api, path, fetchImpl = fetch) {
  if (!path || !api?.apiURL) return null;
  try {
    const response = await fetchImpl(viewUrl(api, path));
    if (!response?.ok) return null;
    const blob = await response.blob();
    if (!blob || typeof createImageBitmap !== "function") return null;
    const bitmap = await createImageBitmap(blob);
    const picture_size = [bitmap.width, bitmap.height];
    const scale = Math.min(1, FORGE_IMAGE_MAX_EDGE / Math.max(bitmap.width, bitmap.height, 1));
    const width = Math.max(1, Math.round(bitmap.width * scale));
    const height = Math.max(1, Math.round(bitmap.height * scale));
    const canvas = document.createElement("canvas");
    canvas.width = width;
    canvas.height = height;
    const context = canvas.getContext("2d");
    if (!context) {
      bitmap.close?.();
      return { picture_size };
    }
    context.drawImage(bitmap, 0, 0, width, height);
    bitmap.close?.();
    const jpeg = await new Promise(resolve => canvas.toBlob(resolve, "image/jpeg", 0.9));
    if (!jpeg) return { picture_size };
    const bytes = new Uint8Array(await jpeg.arrayBuffer());
    return { image_b64: bytesToBase64(bytes), picture_size };
  } catch {
    return null;
  }
}

export async function withInlineReferenceImages(api, refs, fetchImpl = fetch) {
  const list = Array.isArray(refs) ? refs : [];
  const encoded = [];
  for (const ref of list) {
    if (ref?.kind === "image" && typeof ref.path === "string" && ref.path) {
      const inline = await encodeInlineImage(api, ref.path, fetchImpl);
      encoded.push(inline?.image_b64 ? { ...ref, image_b64: inline.image_b64 } : ref);
    } else {
      encoded.push(ref);
    }
  }
  return encoded;
}

export async function inlinePeoplePayload(api, path, fetchImpl = fetch) {
  const inline = await encodeInlineImage(api, path, fetchImpl);
  if (!inline) return {};
  const payload = {};
  if (inline.image_b64) payload.image_b64 = inline.image_b64;
  if (inline.picture_size) payload.picture_size = inline.picture_size;
  return payload;
}
