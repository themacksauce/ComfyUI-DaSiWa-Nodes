import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import {
  socketFilenames,
  syncDirectorExternalLoaders,
} from '../../js/minimax_h3_director_loader_sync.js';

const HASH = 'a'.repeat(64);

function widget(name, value) {
  return { name, value, options: { values: [] }, callback(next) { this.value = next; } };
}

function node(id, type, widgets, inputs = []) {
  return { id, type, comfyClass: type, widgets, inputs };
}

function graphOf(nodes, links) {
  const byId = Object.fromEntries(nodes.map(item => [item.id, item]));
  return {
    _nodes: nodes,
    links,
    getNodeById: id => byId[id] || null,
  };
}

test('socket filenames follow Director modes and ignore disabled items', () => {
  const items = [
    { type: 'image', slot: 0, value: `${HASH}.jpg` },
    { type: 'image', slot: 1, value: 'last.png' },
    { type: 'image', slot: 2, value: 'hidden.png', enabled: false },
    { type: 'video', slot: 0, value: 'clip.mp4' },
    { type: 'audio', slot: 0, value: 'voice.wav' },
  ];
  assert.equal(socketFilenames('I2VA', items).first_frame_image, `${HASH}.jpg`);
  assert.equal(socketFilenames('FL2VA', items).last_frame_image, 'last.png');
  assert.equal(socketFilenames('L2VA', items).last_frame_image, 'last.png');
  assert.equal(socketFilenames('T2VA', items).first_frame_image, null);
  const refs = socketFilenames('REF2VA', items);
  assert.equal(refs.ref_image_1, `${HASH}.jpg`);
  assert.equal(refs.ref_image_2, 'last.png');
  assert.equal(refs.ref_image_3, null);
  assert.equal(refs.ref_video_1, 'clip.mp4');
  assert.equal(refs.ref_audio_1, 'voice.wav');
  assert.equal(socketFilenames('T2VA', items, {
    source_kind: 'video', source_video_id: 'src', source_video: { filename: `${HASH}.mp4` },
  }).continuity_start_video, `${HASH}.mp4`);
  assert.equal(socketFilenames('T2VA', items, { source_kind: 'checkpoint', source_id: 'clip' }).continuity_start_video, null);
});

test('gated LoadImage updates filename and PrimitiveBoolean; empty slots switch off', () => {
  const load = node(2, 'LoadImage', [widget('image', 'old.png')]);
  const flag = node(3, 'PrimitiveBoolean', [widget('value', false)]);
  const gate = node(4, 'ComfySwitchNode', [], [
    { name: 'on_false', link: null },
    { name: 'on_true', link: 10 },
    { name: 'switch', link: 11 },
  ]);
  const director = node(1, 'MiniMaxH3Director', [], [{ name: 'first_frame_image', link: 12 }]);
  const graph = graphOf([director, load, flag, gate], {
    10: { origin_id: 2 },
    11: { origin_id: 3 },
    12: { origin_id: 4 },
  });
  syncDirectorExternalLoaders(director, graph, 'I2VA', [{ type: 'image', slot: 0, value: `${HASH}.jpg` }]);
  assert.equal(load.widgets[0].value, `${HASH}.jpg`);
  assert.equal(flag.widgets[0].value, true);
  syncDirectorExternalLoaders(director, graph, 'T2VA', [{ type: 'image', slot: 0, value: `${HASH}.jpg` }]);
  assert.equal(flag.widgets[0].value, false);
});

test('on_false gated loaders invert the boolean and direct loaders still update', () => {
  const load = node(2, 'LoadVideo', [widget('file', 'old.mp4')]);
  const flag = node(3, 'PrimitiveBoolean', [widget('value', true)]);
  const gate = node(4, 'ComfySwitchNode', [], [
    { name: 'on_false', link: 10 },
    { name: 'on_true', link: null },
    { name: 'switch', link: 11 },
  ]);
  const audio = node(5, 'LoadAudio', [widget('audio', 'old.wav')]);
  const director = node(1, 'MiniMaxH3Director', [], [
    { name: 'ref_video_1', link: 12 },
    { name: 'ref_audio_1', link: 13 },
    { name: 'ref_image_1', link: null },
  ]);
  const graph = graphOf([director, load, flag, gate, audio], {
    10: { origin_id: 2 },
    11: { origin_id: 3 },
    12: { origin_id: 4 },
    13: { origin_id: 5 },
  });
  syncDirectorExternalLoaders(director, graph, 'REF2VA', [
    { type: 'video', slot: 0, value: 'clip.mp4' },
    { type: 'audio', slot: 0, value: 'voice.wav' },
  ]);
  assert.equal(load.widgets[0].value, 'clip.mp4');
  assert.equal(flag.widgets[0].value, false);
  assert.equal(audio.widgets[0].value, 'voice.wav');
});

test('unwired sockets and unknown origins do not throw or change loaders', () => {
  const scale = node(2, 'ImageScale', [widget('width', 64)]);
  const director = node(1, 'MiniMaxH3Director', [], [
    { name: 'first_frame_image', link: 10 },
    { name: 'last_frame_image', link: null },
  ]);
  const graph = graphOf([director, scale], { 10: { origin_id: 2 } });
  assert.doesNotThrow(() => syncDirectorExternalLoaders(director, graph, 'I2VA', [
    { type: 'image', slot: 0, value: 'face.png' },
  ]));
  assert.equal(scale.widgets[0].value, 64);
  assert.doesNotThrow(() => syncDirectorExternalLoaders(null, null, 'I2VA', []));
});

test('Director frontend calls the loader sync before serialize and queue', () => {
  const source = readFileSync(new URL('../../js/minimax_h3_director.js', import.meta.url), 'utf8');
  assert.match(source, /syncDirectorExternalLoaders/);
  assert.match(source, /syncAllDirectorExternalLoaders/);
  assert.match(source, /graphToPrompt/);
  assert.match(source, /syncExternalLoaders\(\)/);
  assert.match(source, /state\.continuity/);
});

test('continuity start video syncs LoadVideo and switches off when cleared', () => {
  const load = node(2, 'LoadVideo', [widget('file', 'old.mp4')]);
  const flag = node(3, 'PrimitiveBoolean', [widget('value', false)]);
  const gate = node(4, 'ComfySwitchNode', [], [
    { name: 'on_false', link: null },
    { name: 'on_true', link: 10 },
    { name: 'switch', link: 11 },
  ]);
  const director = node(1, 'MiniMaxH3Director', [], [{ name: 'continuity_start_video', link: 12 }]);
  const graph = graphOf([director, load, flag, gate], {
    10: { origin_id: 2 },
    11: { origin_id: 3 },
    12: { origin_id: 4 },
  });
  syncDirectorExternalLoaders(director, graph, 'T2VA', [], {
    source_kind: 'video', source_video_id: 'src1', source_video: { filename: `${HASH}.mp4` },
  });
  assert.equal(load.widgets[0].value, `${HASH}.mp4`);
  assert.equal(flag.widgets[0].value, true);
  syncDirectorExternalLoaders(director, graph, 'T2VA', [], {
    source_kind: 'video', source_video_id: 'src2', source_video: { filename: 'replaced.mp4' },
  });
  assert.equal(load.widgets[0].value, 'replaced.mp4');
  assert.equal(flag.widgets[0].value, true);
  syncDirectorExternalLoaders(director, graph, 'T2VA', [], {
    source_kind: 'checkpoint', source_id: '', source_video_id: '', source_video: null,
  });
  assert.equal(flag.widgets[0].value, false);
});
