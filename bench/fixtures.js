'use strict';

// Deterministic fixture generation so benchmark runs are comparable.

function mulberry32(seed) {
  let a = seed >>> 0;
  return function () {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

const WORDS =
  'alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu nu xi omicron pi rho sigma tau'.split(' ');

function richValue(rand, depth) {
  const pick = rand();
  if (depth <= 0 || pick < 0.38) {
    const w = Math.floor(rand() * WORDS.length);
    return `${WORDS[w]}-${WORDS[Math.floor(rand() * WORDS.length)]}-${Math.floor(rand() * 1e6)}`;
  }
  if (pick < 0.6) return Math.floor(rand() * 1e9) / 97;
  if (pick < 0.7) return rand() < 0.5;
  if (pick < 0.85) {
    const n = 2 + Math.floor(rand() * 5);
    const arr = new Array(n);
    for (let i = 0; i < n; i++) arr[i] = richValue(rand, depth - 1);
    return arr;
  }
  const obj = {};
  const n = 2 + Math.floor(rand() * 5);
  for (let i = 0; i < n; i++) {
    obj[`${WORDS[Math.floor(rand() * WORDS.length)]}_${i}`] = richValue(rand, depth - 1);
  }
  return obj;
}

// "rich-adds": a patch dominated by add ops carrying nested values, plus a
// sprinkling of replace/remove/test/copy/move so the applier does real work.
function makeRichAdds(opCount, seed) {
  const rand = mulberry32(seed);
  const target = { items: [], meta: { rev: 0, tags: ['seed'] } };
  const ops = [];
  let live = 0; // live entries in target.items
  for (let i = 0; i < opCount; i++) {
    const roll = rand();
    if (roll < 0.75 || live === 0) {
      // Mostly appends (building a collection); some random-index inserts.
      const idx = live === 0 || rand() < 0.75 ? '-' : String(Math.floor(rand() * (live + 1)));
      ops.push({ op: 'add', path: `/items/${idx}`, value: richValue(rand, 5) });
      live++;
    } else if (roll < 0.83) {
      ops.push({ op: 'replace', path: `/items/${Math.floor(rand() * live)}`, value: richValue(rand, 2) });
    } else if (roll < 0.88 && live > 1) {
      ops.push({ op: 'remove', path: `/items/${Math.floor(rand() * live)}` });
      live--;
    } else if (roll < 0.93) {
      ops.push({ op: 'test', path: '/meta/rev', value: 0 });
    } else if (roll < 0.97) {
      ops.push({ op: 'copy', from: `/items/${Math.floor(rand() * live)}`, path: '/items/-' });
      live++;
    } else if (live > 1) {
      const from = Math.floor(rand() * live);
      ops.push({ op: 'move', from: `/items/${from}`, path: `/items/${live - 1}` });
    } else {
      ops.push({ op: 'add', path: '/items/-', value: richValue(rand, 2) });
      live++;
    }
  }
  return { target, ops };
}

const FIXTURES = {
  'rich-adds': () => makeRichAdds(2000, 0x5eed),
};

function loadFixture(name) {
  const make = FIXTURES[name];
  if (!make) throw new Error(`unknown fixture ${JSON.stringify(name)}`);
  const { target, ops } = make();
  return { target, patchText: JSON.stringify(ops), ops };
}

module.exports = { loadFixture, FIXTURES };
