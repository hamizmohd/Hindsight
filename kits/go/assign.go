package hindsight

import (
	"encoding/binary"
	"math/bits"
	"unicode/utf16"
)

// BLAKE2b (RFC 7693) with 8 bytes of output and the personalisation "hs-assign". The standard
// library does not have it.
var iv = [8]uint64{
	0x6a09e667f3bcc908, 0xbb67ae8584caa73b, 0x3c6ef372fe94f82b, 0xa54ff53a5f1d36f1,
	0x510e527fade682d1, 0x9b05688c2b3e6c1f, 0x1f83d9abfb41bd6b, 0x5be0cd19137e2179,
}

var sigma = [10][16]byte{
	{0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15},
	{14, 10, 4, 8, 9, 15, 13, 6, 1, 12, 0, 2, 11, 7, 5, 3},
	{11, 8, 12, 0, 5, 2, 15, 13, 10, 14, 3, 6, 7, 1, 9, 4},
	{7, 9, 3, 1, 13, 12, 11, 14, 2, 6, 5, 10, 4, 0, 15, 8},
	{9, 0, 5, 7, 2, 4, 10, 15, 14, 1, 11, 12, 6, 8, 3, 13},
	{2, 12, 6, 10, 0, 11, 8, 3, 4, 13, 7, 5, 15, 14, 1, 9},
	{12, 5, 1, 15, 14, 13, 4, 10, 0, 7, 6, 3, 9, 2, 8, 11},
	{13, 11, 7, 14, 12, 1, 3, 9, 5, 0, 15, 4, 8, 6, 2, 10},
	{6, 15, 14, 9, 11, 3, 0, 8, 12, 2, 13, 7, 1, 4, 10, 5},
	{10, 2, 8, 4, 7, 6, 1, 5, 15, 11, 9, 14, 3, 12, 13, 0},
}

const block = 128

var start = func() [8]uint64 {
	var person [16]byte
	copy(person[:], "hs-assign")
	h := iv
	h[0] ^= 0x01010008 // 8 bytes of output, no key, one leaf
	h[6] ^= binary.LittleEndian.Uint64(person[:])
	h[7] ^= binary.LittleEndian.Uint64(person[8:])
	return h
}()

func mix(v *[16]uint64, a, b, c, d int, x, y uint64) {
	v[a] += v[b] + x
	v[d] = bits.RotateLeft64(v[d]^v[a], -32)
	v[c] += v[d]
	v[b] = bits.RotateLeft64(v[b]^v[c], -24)
	v[a] += v[b] + y
	v[d] = bits.RotateLeft64(v[d]^v[a], -16)
	v[c] += v[d]
	v[b] = bits.RotateLeft64(v[b]^v[c], -63)
}

// position is the first 53 bits of the hash, as a number from 0 up to but not including 1.
func position(data []byte) float64 {
	h, length := start, uint64(len(data))
	for done, last := uint64(0), false; !last; {
		var padded [block]byte
		n := copy(padded[:], data)
		data = data[n:]
		done += uint64(n)
		last = done == length
		var m, v [16]uint64
		for i := range m {
			m[i] = binary.LittleEndian.Uint64(padded[i*8:])
		}
		copy(v[:8], h[:])
		copy(v[8:], iv[:])
		v[12] ^= done
		if last {
			v[14] = ^v[14]
		}
		for round := 0; round < 12; round++ {
			s := &sigma[round%10]
			for n := 0; n < 4; n++ {
				mix(&v, n, 4+n, 8+n, 12+n, m[s[2*n]], m[s[2*n+1]])
			}
			for n := 0; n < 4; n++ {
				mix(&v, n, 4+(n+1)%4, 8+(n+2)%4, 12+(n+3)%4, m[s[8+2*n]], m[s[9+2*n]])
			}
		}
		for i := range h {
			h[i] ^= v[i] ^ v[i+8]
		}
	}
	// The hash is read as a big-endian number, but its words are little-endian.
	return float64(bits.ReverseBytes64(h[0])>>11) / (1 << 53)
}

// quote appends what Python's json.dumps writes, because every kit must hash the same bytes.
func quote(out []byte, s string) []byte {
	const digits = "0123456789abcdef"
	escape := func(c uint16) {
		out = append(out, '\\', 'u', digits[c>>12], digits[c>>8&15], digits[c>>4&15], digits[c&15])
	}
	out = append(out, '"')
	for _, c := range s {
		switch {
		case c == '"' || c == '\\':
			out = append(out, '\\', byte(c))
		case c == '\n':
			out = append(out, `\n`...)
		case c == '\r':
			out = append(out, `\r`...)
		case c == '\t':
			out = append(out, `\t`...)
		case c == '\b':
			out = append(out, `\b`...)
		case c == '\f':
			out = append(out, `\f`...)
		case c >= ' ' && c <= '~':
			out = append(out, byte(c))
		case c > 0xffff:
			high, low := utf16.EncodeRune(c)
			escape(uint16(high))
			escape(uint16(low))
		default:
			escape(uint16(c))
		}
	}
	return append(out, '"')
}

// Assign says which model a unit meets: the same answer in every kit, for as long as the rollout
// lasts. The salt is the rollout's id. A larger share only ever moves units from Control to Candidate.
func Assign(unitID, salt string, share float64) (Arm, error) {
	if !(share >= 0 && share <= 1) {
		return Control, wrong("share must be between 0 and 1")
	}
	if err := text(salt, "salt"); err != nil {
		return Control, err
	}
	if err := text(unitID, "unitID"); err != nil {
		return Control, err
	}
	key := quote(append(make([]byte, 0, 96), '['), salt)
	key = append(quote(append(key, ", "...), unitID), ']')
	if position(key) < share {
		return Candidate, nil
	}
	return Control, nil
}
