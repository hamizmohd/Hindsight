package io.github.hamizmohd.hindsight;

import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.charset.StandardCharsets;
import java.util.List;

/** Which model a unit meets: the same answer in every kit, for as long as the rollout lasts. */
public final class Assignment {
    // BLAKE2b (RFC 7693) with 8 bytes of output and the personalisation "hs-assign". Java itself
    // does not have it.
    private static final long[] IV = {
        0x6a09e667f3bcc908L, 0xbb67ae8584caa73bL, 0x3c6ef372fe94f82bL, 0xa54ff53a5f1d36f1L,
        0x510e527fade682d1L, 0x9b05688c2b3e6c1fL, 0x1f83d9abfb41bd6bL, 0x5be0cd19137e2179L
    };
    private static final byte[][] SIGMA = {
        {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15},
        {14, 10, 4, 8, 9, 15, 13, 6, 1, 12, 0, 2, 11, 7, 5, 3},
        {11, 8, 12, 0, 5, 2, 15, 13, 10, 14, 3, 6, 7, 1, 9, 4},
        {7, 9, 3, 1, 13, 12, 11, 14, 2, 6, 5, 10, 4, 0, 15, 8},
        {9, 0, 5, 7, 2, 4, 10, 15, 14, 1, 11, 12, 6, 8, 3, 13},
        {2, 12, 6, 10, 0, 11, 8, 3, 4, 13, 7, 5, 15, 14, 1, 9},
        {12, 5, 1, 15, 14, 13, 4, 10, 0, 7, 6, 3, 9, 2, 8, 11},
        {13, 11, 7, 14, 12, 1, 3, 9, 5, 0, 15, 4, 8, 6, 2, 10},
        {6, 15, 14, 9, 11, 3, 0, 8, 12, 2, 13, 7, 1, 4, 10, 5},
        {10, 2, 8, 4, 7, 6, 1, 5, 15, 11, 9, 14, 3, 12, 13, 0}
    };
    private static final int BLOCK = 128;
    private static final long[] START = start();

    private Assignment() {}

    /**
     * The model for this unit. A larger share only ever moves units from control to candidate.
     *
     * @param salt the rollout's id
     * @param share the share of units that meet the new model, from 0 to 1
     */
    public static Arm assign(String unitId, String salt, double share) {
        if (!(share >= 0 && share <= 1)) {
            throw new ContractError("share must be between 0 and 1");
        }
        String key = Json.write(List.of(Check.text(salt, "salt"), Check.text(unitId, "unitId")));
        return position(key.getBytes(StandardCharsets.US_ASCII)) < share ? Arm.CANDIDATE : Arm.CONTROL;
    }

    private static long[] start() {
        ByteBuffer person = ByteBuffer.allocate(16).order(ByteOrder.LITTLE_ENDIAN);
        person.put("hs-assign".getBytes(StandardCharsets.US_ASCII));
        long[] h = IV.clone();
        h[0] ^= 0x01010008L; // 8 bytes of output, no key, one leaf
        h[6] ^= person.getLong(0);
        h[7] ^= person.getLong(8);
        return h;
    }

    /** The first 53 bits of the hash, as a number from 0 up to but not including 1. */
    private static double position(byte[] bytes) {
        long[] h = START.clone();
        int blocks = Math.max(1, (bytes.length + BLOCK - 1) / BLOCK);
        ByteBuffer padded = ByteBuffer.allocate(blocks * BLOCK).order(ByteOrder.LITTLE_ENDIAN);
        padded.put(0, bytes);
        long[] m = new long[16];
        long[] v = new long[16];
        for (int b = 0; b < blocks; b++) {
            boolean last = b == blocks - 1;
            for (int i = 0; i < 16; i++) {
                m[i] = padded.getLong(b * BLOCK + i * 8);
            }
            System.arraycopy(h, 0, v, 0, 8);
            System.arraycopy(IV, 0, v, 8, 8);
            v[12] ^= last ? bytes.length : (b + 1L) * BLOCK;
            if (last) {
                v[14] = ~v[14];
            }
            for (int round = 0; round < 12; round++) {
                byte[] s = SIGMA[round % 10];
                for (int n = 0; n < 4; n++) {
                    mix(v, n, 4 + n, 8 + n, 12 + n, m[s[2 * n]], m[s[2 * n + 1]]);
                }
                for (int n = 0; n < 4; n++) {
                    mix(v, n, 4 + (n + 1) % 4, 8 + (n + 2) % 4, 12 + (n + 3) % 4, m[s[8 + 2 * n]], m[s[9 + 2 * n]]);
                }
            }
            for (int i = 0; i < 8; i++) {
                h[i] ^= v[i] ^ v[i + 8];
            }
        }
        // The hash is read as a big-endian number, but its words are little-endian.
        return (Long.reverseBytes(h[0]) >>> 11) * 0x1p-53;
    }

    private static void mix(long[] v, int a, int b, int c, int d, long x, long y) {
        v[a] += v[b] + x;
        v[d] = Long.rotateRight(v[d] ^ v[a], 32);
        v[c] += v[d];
        v[b] = Long.rotateRight(v[b] ^ v[c], 24);
        v[a] += v[b] + y;
        v[d] = Long.rotateRight(v[d] ^ v[a], 16);
        v[c] += v[d];
        v[b] = Long.rotateRight(v[b] ^ v[c], 63);
    }
}
