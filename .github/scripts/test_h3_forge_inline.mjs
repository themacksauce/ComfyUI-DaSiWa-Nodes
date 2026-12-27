import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { withInlineReferenceImages, inlinePeoplePayload } from '../../js/minimax_h3_forge_inline.js';

test('Forge requests attach inline pictures from /view', () => {
  const source = readFileSync(new URL('../../js/minimax_h3_forge.js', import.meta.url), 'utf8');
  assert.match(source, /withInlineReferenceImages/);
  assert.match(source, /inlinePeoplePayload/);
  assert.match(source, /\/dasiwa\/h3\/forge\/people/);
  assert.match(source, /\/dasiwa\/h3\/forge\/cast/);
});

test('inline helpers leave non-image references unchanged when /view fails', async () => {
  const api = { apiURL: path => path };
  const refs = await withInlineReferenceImages(api, [
    { kind: 'video', path: 'clip.mp4' },
    { kind: 'image', path: 'missing.png' },
  ], async () => ({ ok: false }));
  assert.deepEqual(refs[0], { kind: 'video', path: 'clip.mp4' });
  assert.deepEqual(refs[1], { kind: 'image', path: 'missing.png' });
  assert.deepEqual(await inlinePeoplePayload(api, 'missing.png', async () => ({ ok: false })), {});
});
