import assert from 'node:assert/strict';

import { cleanDraft, displayPoints, pointInShape, polygonArea } from '../static/js/geometry.js';

let assertions = 0;
function check(value, message) { assert.ok(value, message); assertions++; }

check(JSON.stringify(displayPoints({ type: 'rect', points: [[0, 0], [10, 20]] })) ===
  JSON.stringify([[0, 0], [10, 0], [10, 20], [0, 20]]), 'rect expands to four corners');
check(JSON.stringify(displayPoints({ type: 'polygon', points: [[0, 0], [1, 1], [2, 2]] })) ===
  JSON.stringify([[0, 0], [1, 1], [2, 2]]), 'polygon points unchanged');

check(pointInShape(5, 5, { type: 'rect', points: [[0, 0], [10, 10]] }), 'point inside rect');
check(!pointInShape(15, 5, { type: 'rect', points: [[0, 0], [10, 10]] }), 'point outside rect');
check(pointInShape(2, 2, { type: 'polygon', points: [[0, 0], [10, 0], [0, 10]] }), 'point inside triangle');
check(!pointInShape(8, 8, { type: 'polygon', points: [[0, 0], [10, 0], [0, 10]] }), 'point outside triangle');

check(polygonArea([[0, 0], [10, 0], [10, 10], [0, 10]]) === 100, 'square area');
check(polygonArea([[0, 0], [1, 1]]) === 0, 'degenerate area');

check(JSON.stringify(cleanDraft([[0, 0], [1, 1], [10, 10], [0, 0]], 5)) ===
  JSON.stringify([[0, 0], [10, 10]]), 'nearby and closing duplicates removed');
check(JSON.stringify(cleanDraft([[0, 0], [20, 0], [20, 20], [0, 20]], 1)) ===
  JSON.stringify([[0, 0], [20, 0], [20, 20], [0, 20]]), 'valid polygon untouched');

console.log(`${assertions} geometry assertions passed`);
