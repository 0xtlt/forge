// Small realistic programs: hashing, compression, parsing, matrices, hash table.
#include <ctype.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static const uint32_t K[64] = {
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74,
    0x80deb1fe, 0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d,
    0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e,
    0x92722c85, 0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5,
    0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3, 0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
};
#define ROR(x, n) (((x) >> (n)) | ((x) << (32 - (n))))
static void sha256(const uint8_t *msg, size_t len, uint8_t out[32]) {
    uint32_t h[8] = { 0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19 };
    size_t total = ((len + 8) / 64 + 1) * 64;
    uint8_t *m = calloc(total, 1);
    memcpy(m, msg, len);
    m[len] = 0x80;
    for (int i = 0; i < 8; i++) m[total - 1 - i] = (uint8_t)((uint64_t)len * 8 >> (8 * i));
    for (size_t off = 0; off < total; off += 64) {
        uint32_t w[64], s[8];
        for (int i = 0; i < 16; i++) w[i] = (uint32_t)m[off + i * 4] << 24 | m[off + i * 4 + 1] << 16 | m[off + i * 4 + 2] << 8 | m[off + i * 4 + 3];
        for (int i = 16; i < 64; i++)
            w[i] = w[i - 16] + (ROR(w[i - 15], 7) ^ ROR(w[i - 15], 18) ^ w[i - 15] >> 3) + w[i - 7] + (ROR(w[i - 2], 17) ^ ROR(w[i - 2], 19) ^ w[i - 2] >> 10);
        memcpy(s, h, sizeof s);
        for (int i = 0; i < 64; i++) {
            uint32_t t1 = s[7] + (ROR(s[4], 6) ^ ROR(s[4], 11) ^ ROR(s[4], 25)) + ((s[4] & s[5]) ^ (~s[4] & s[6])) + K[i] + w[i];
            uint32_t t2 = (ROR(s[0], 2) ^ ROR(s[0], 13) ^ ROR(s[0], 22)) + ((s[0] & s[1]) ^ (s[0] & s[2]) ^ (s[1] & s[2]));
            memmove(s + 1, s, 7 * sizeof *s);
            s[4] += t1;
            s[0] = t1 + t2;
        }
        for (int i = 0; i < 8; i++) h[i] += s[i];
    }
    free(m);
    for (int i = 0; i < 32; i++) out[i] = (uint8_t)(h[i / 4] >> (24 - 8 * (i % 4)));
}

static size_t lz_pack(const uint8_t *in, size_t n, uint8_t *out) {
    size_t o = 0, i = 0;
    while (i < n) {
        size_t best = 0, dist = 0, start = i > 255 ? i - 255 : 0;
        for (size_t j = start; j < i; j++) {
            size_t k = 0;
            while (k < 255 && i + k < n && in[j + k] == in[i + k]) k++;
            if (k > best) { best = k; dist = i - j; }
        }
        if (best >= 4) { out[o++] = 1; out[o++] = (uint8_t)dist; out[o++] = (uint8_t)best; i += best; }
        else { out[o++] = 0; out[o++] = in[i++]; }
    }
    return o;
}
static size_t lz_unpack(const uint8_t *in, size_t n, uint8_t *out) {
    size_t o = 0;
    for (size_t i = 0; i < n;) {
        if (in[i]) { for (int k = 0; k < in[i + 2]; k++, o++) out[o] = out[o - in[i + 1]]; i += 3; }
        else { out[o++] = in[i + 1]; i += 2; }
    }
    return o;
}

static const char *cur;
static double expr(void);
static double atom(void) {
    while (isspace((unsigned char)*cur)) cur++;
    if (*cur == '(') { cur++; double v = expr(); cur++; return v; }
    if (*cur == '-') { cur++; return -atom(); }
    char *end;
    double v = strtod(cur, &end);
    cur = end;
    while (isspace((unsigned char)*cur)) cur++;
    return v;
}
static double term(void) {
    double v = atom();
    for (;;) {
        if (*cur == '*') { cur++; v *= atom(); }
        else if (*cur == '/') { cur++; v /= atom(); }
        else return v;
    }
}
static double expr(void) {
    double v = term();
    for (;;) {
        if (*cur == '+') { cur++; v += term(); }
        else if (*cur == '-') { cur++; v -= term(); }
        else return v;
    }
}

struct entry { struct entry *next; unsigned hash; int count; char word[]; };
static struct entry *table[64];
static int count(const char *w, size_t n) {
    unsigned h = 5381;
    for (size_t i = 0; i < n; i++) h = h * 33 ^ (unsigned char)tolower((unsigned char)w[i]);
    for (struct entry *e = table[h & 63]; e; e = e->next)
        if (e->hash == h && strlen(e->word) == n) return ++e->count;
    struct entry *e = malloc(sizeof *e + n + 1);
    *e = (struct entry){ .next = table[h & 63], .hash = h, .count = 1 };
    for (size_t i = 0; i < n; i++) e->word[i] = (char)tolower((unsigned char)w[i]);
    e->word[n] = 0;
    table[h & 63] = e;
    return 1;
}

static void matmul(int n, const double (*restrict a)[8], const double (*restrict b)[8], double (*restrict c)[8]) {
    for (int i = 0; i < n; i++)
        for (int j = 0; j < n; j++) {
            double t = 0;
            for (int k = 0; k < n; k++) t += a[i][k] * b[k][j];
            c[i][j] = t;
        }
}

int main(void) {
    static const char text[] = "the quick brown fox jumps over the lazy dog; The dog sleeps, the fox runs. A dog is a dog is a dog.";
    uint8_t digest[32];
    sha256((const uint8_t *)text, sizeof text - 1, digest);
    for (int i = 0; i < 32; i++) printf("%02x", digest[i]);
    printf("\n");
    uint8_t in[2000], packed[4100], back[2300];
    for (int i = 0; i < 2000; i++) in[i] = (uint8_t)text[(i * i / 37) % (sizeof text - 1)];
    size_t p = lz_pack(in, sizeof in, packed), u = lz_unpack(packed, p, back);
    printf("%zu %zu %d\n", p, u, memcmp(in, back, sizeof in));
    static const char *exprs[] = { "1 + 2 * 3", "(1 + 2) * -3 / 4", "2 * (3 + 4) * (5 - 1.5) - 1e2", "-(-(2))" };
    for (int i = 0; i < 4; i++) { cur = exprs[i]; printf("%g ", expr()); }
    printf("\n");
    for (const char *s = text; *s;) {
        size_t n = strcspn(s, " ;,.");
        if (n) count(s, n);
        s += n;
        s += strspn(s, " ;,.");
    }
    for (int i = 0; i < 64; i++) for (struct entry *e = table[i]; e; e = e->next) if (e->count > 1) printf("%s=%d ", e->word, e->count);
    printf("\n");
    double a[8][8], b[8][8], c[8][8], tr = 0;
    for (int i = 0; i < 8; i++) for (int j = 0; j < 8; j++) { a[i][j] = i + j * 0.5; b[i][j] = i == j ? 2 : (i - j) * 0.25; }
    matmul(8, a, b, c);
    for (int i = 0; i < 8; i++) tr += c[i][i] * (i + 1);
    printf("%a\n", tr);
    return 42;
}
