import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';

const source = readFileSync(new URL('../../js/advanced_lora_loader_ui.js', import.meta.url), 'utf8');

test('LoRA picker refreshes through api.fetchApi and merges LoraLoader uploads', () => {
  assert.match(source, /import \{ api \} from "\.\.\/\.\.\/scripts\/api\.js"/);
  assert.match(source, /api\.fetchApi\(`\/object_info\/\$\{nodeClass\}`/);
  assert.match(source, /objectInfo\("DaSiWa_LTX2LoraLoader"\)/);
  assert.match(source, /objectInfo\("LoraLoader"\)/);
  assert.match(source, /lora_name/);
  assert.match(source, /mergeLoraLists/);
  assert.doesNotMatch(source, /fetch\("\/object_info\/DaSiWa_LTX2LoraLoader"/);
});

test('merged LoRA lists keep None first and drop duplicates', () => {
  const match = source.match(/export function mergeLoraLists\([\s\S]*?\n\}/);
  assert.ok(match, 'mergeLoraLists must stay exported for the picker');
  const merge = new Function(`${match[0].replace('export ', '')}; return mergeLoraLists;`)();
  assert.deepEqual(
    merge(['None', 'local.safetensors'], ['uploaded.safetensors', 'local.safetensors', 'None']),
    ['None', 'local.safetensors', 'uploaded.safetensors'],
  );
});
