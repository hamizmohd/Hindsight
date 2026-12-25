import { ContractError, number, text } from "./common.js";

// BLAKE2b (RFC 7693) with 8 bytes of output and the personalisation "hs-assign". Node's own
// crypto offers neither option.
const MASK = (1n << 64n) - 1n;
const IV = [0x6a09e667f3bcc908n, 0xbb67ae8584caa73bn, 0x3c6ef372fe94f82bn, 0xa54ff53a5f1d36f1n,
  0x510e527fade682d1n, 0x9b05688c2b3e6c1fn, 0x1f83d9abfb41bd6bn, 0x5be0cd19137e2179n];
const SIGMA = [
  [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15], [14, 10, 4, 8, 9, 15, 13, 6, 1, 12, 0, 2, 11, 7, 5, 3],
  [11, 8, 12, 0, 5, 2, 15, 13, 10, 14, 3, 6, 7, 1, 9, 4], [7, 9, 3, 1, 13, 12, 11, 14, 2, 6, 5, 10, 4, 0, 15, 8],
  [9, 0, 5, 7, 2, 4, 10, 15, 14, 1, 11, 12, 6, 8, 3, 13], [2, 12, 6, 10, 0, 11, 8, 3, 4, 13, 7, 5, 15, 14, 1, 9],
  [12, 5, 1, 15, 14, 13, 4, 10, 0, 7, 6, 3, 9, 2, 8, 11], [13, 11, 7, 14, 12, 1, 3, 9, 5, 0, 15, 4, 8, 6, 2, 10],
  [6, 15, 14, 9, 11, 3, 0, 8, 12, 2, 13, 7, 1, 4, 10, 5], [10, 2, 8, 4, 7, 6, 1, 5, 15, 11, 9, 14, 3, 12, 13, 0]];
const MIX = [[0, 4, 8, 12], [1, 5, 9, 13], [2, 6, 10, 14], [3, 7, 11, 15], [0, 5, 10, 15], [1, 6, 11, 12], [2, 7, 8, 13], [3, 4, 9, 14]];
const START = (() => {
  const person = new DataView(new ArrayBuffer(16));
  [..."hs-assign"].forEach((c, i) => person.setUint8(i, c.charCodeAt(0)));
  const h = [...IV];
  h[0] ^= 0x01010008n; // 8 bytes of output, no key, one leaf
  h[6] ^= person.getBigUint64(0, true);
  h[7] ^= person.getBigUint64(8, true);
  return h;
})();
const turn = (x, n) => ((x >> n) | (x << (64n - n))) & MASK;

/** The first 53 bits of the hash, as a number from 0 up to but not including 1. */
function position(bytes) {
  const h = [...START], blocks = Math.max(1, Math.ceil(bytes.length / 128));
  const padded = new DataView(new ArrayBuffer(blocks * 128));
  new Uint8Array(padded.buffer).set(bytes);
  for (let b = 0; b < blocks; b++) {
    const last = b === blocks - 1, m = Array.from({ length: 16 }, (_, i) => padded.getBigUint64(b * 128 + i * 8, true));
    const v = [...h, ...IV];
    v[12] ^= BigInt(last ? bytes.length : (b + 1) * 128);
    if (last) v[14] ^= MASK;
    for (let round = 0; round < 12; round++) {
      const s = SIGMA[round % 10];
      MIX.forEach(([i, j, k, l], n) => {
        v[i] = (v[i] + v[j] + m[s[2 * n]]) & MASK;
        v[l] = turn(v[l] ^ v[i], 32n);
        v[k] = (v[k] + v[l]) & MASK;
        v[j] = turn(v[j] ^ v[k], 24n);
        v[i] = (v[i] + v[j] + m[s[2 * n + 1]]) & MASK;
        v[l] = turn(v[l] ^ v[i], 16n);
        v[k] = (v[k] + v[l]) & MASK;
        v[j] = turn(v[j] ^ v[k], 63n);
      });
    }
    for (let i = 0; i < 8; i++) h[i] ^= v[i] ^ v[i + 8];
  }
  // The hash is read as a big-endian number, but its words are little-endian.
  const word = new DataView(new ArrayBuffer(8));
  word.setBigUint64(0, h[0], true);
  return Number(word.getBigUint64(0) >> 11n) / 2 ** 53;
}

/** The text that Python's json.dumps writes, because every kit must hash the same bytes. */
const ascii = (s) => JSON.stringify(s).replace(/[\u007f-\uffff]/g, (c) => `\\u${c.charCodeAt(0).toString(16).padStart(4, "0")}`);

export function assign(unitId, salt, share) {
  number(share, "share");
  if (share < 0 || share > 1) throw new ContractError("share must be between 0 and 1");
  const key = `[${ascii(text(salt, "salt"))}, ${ascii(text(unitId, "unitId"))}]`;
  return position(new TextEncoder().encode(key)) < share ? "candidate" : "control";
}
