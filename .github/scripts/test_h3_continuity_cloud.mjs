import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import {
  cloudFallbackPreflight,
  cloudFallbackVideoSource,
  isMissingSourceVideoError,
  probeHtmlVideo,
} from '../../js/minimax_h3_continuity_cloud.js';

const HASH = 'a'.repeat(64);

test('missing-file errors are recognized for the Cloud fallback', () => {
  assert.equal(isMissingSourceVideoError('Source video is missing. Select it again in the Director.'), true);
  assert.equal(isMissingSourceVideoError('Could not prepare this video.'), false);
});

test('HTML5 probe uses duration and dimensions with a 24 fps default', async () => {
  const video = {
    preload: '', muted: false, playsInline: false, duration: 2.5, videoWidth: 640, videoHeight: 360,
    onloadedmetadata: null, onerror: null,
    removeAttribute() {}, load() {},
    set src(_value) { queueMicrotask(() => this.onloadedmetadata?.()); },
  };
  const probe = await probeHtmlVideo('blob:clip', { videoFactory: () => video, timeoutMs: 1000 });
  assert.deepEqual(probe, { seconds: 2.5, width: 640, height: 360, fps: 24, has_audio: false });
});

test('Cloud fallback source hashes the upload and keeps Continuity configurable', async () => {
  const bytes = new TextEncoder().encode('fake-video');
  const file = {
    arrayBuffer: async () => bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength),
  };
  const originalCreate = globalThis.URL?.createObjectURL;
  const video = {
    preload: '', muted: false, playsInline: false, duration: 4, videoWidth: 320, videoHeight: 240,
    onloadedmetadata: null, onerror: null, onloadeddata: null,
    removeAttribute() {}, load() {},
    set src(_value) {
      queueMicrotask(() => { this.onloadedmetadata?.(); this.onloadeddata?.(); });
    },
  };
  globalThis.document = {
    createElement(tag) {
      if (tag === 'video') return video;
      return { width: 0, height: 0, getContext: () => null, toDataURL: () => '' };
    },
  };
  if (!globalThis.URL) globalThis.URL = {};
  globalThis.URL.createObjectURL = () => 'blob:cloud-clip';
  globalThis.URL.revokeObjectURL = () => {};
  try {
    const data = await cloudFallbackVideoSource(file, `${HASH}.mp4`, `/view?filename=${HASH}.mp4`);
    assert.equal(data.filename, `${HASH}.mp4`);
    assert.equal(data.cloud_fallback, true);
    assert.equal(data.width, 320);
    assert.equal(data.height, 240);
    assert.equal(data.seconds, 4);
    assert.equal(data.fps, 24);
    assert.equal(data.clip_id.length, 64);
    assert.equal(data.sha256.length, 64);
    const check = cloudFallbackPreflight(data, { duration: 5 });
    assert.equal(check.ok, true);
    assert.equal(check.cloud_fallback, true);
  } finally {
    if (originalCreate) globalThis.URL.createObjectURL = originalCreate;
  }
});

test('Director Continuity UI falls back when prepare reports a missing source', () => {
  const source = readFileSync(new URL('../../js/minimax_h3_director.js', import.meta.url), 'utf8');
  assert.match(source, /cloudFallbackVideoSource/);
  assert.match(source, /isMissingSourceVideoError/);
  assert.match(source, /cloud_fallback: true/);
  assert.match(source, /cloudFallbackPreflight/);
});
