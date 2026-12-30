/* Uninitialized automatic objects, computed gotos, rotations and constants. */
#include <stdio.h>

typedef unsigned char u8;
typedef unsigned short u16;
typedef unsigned u32;
typedef unsigned long u64;

static void set(int *p, int v) { *p = v; }
static int get(const int *p) { return *p; }

/* The declaration is reached once, the label after it many times. */
static int backward(int n) {
    int r = 0;
    {
        int x, m[3];
        x = n;
        m[0] = m[1] = 1;
        m[2] = n;
    again:
        r += x + m[2];
        x++;
        m[2] += m[0];
        set(&m[1], r);
        if (get(&m[1]) < 200)
            goto again;
        r += m[1];
    }
    return r;
}

/* The first iteration enters after the declarations. */
static int skipped(int n) {
    int i = 0, r = 0;
    goto in;
    for (; i < n; i++) {
        int x, y[2];
        double d;
        x = i;
        r += x;
    in:
        x = r + 3;
        y[0] = x;
        set(&y[1], i);
        d = y[0] * 0.5;
        r += y[0] + get(&y[1]) + (int)d;
    }
    return r;
}

/* No path reaches the declaration. */
static int cases(int n) {
    int r = 0;
    for (int i = 0; i < 6; i++) {
        switch ((n + i) % 5) {
            int v, w[2];
        case 0:
            v = 3;
            w[1] = 4;
            set(&w[0], v);
            goto sum;
        case 1:
            v = 10;
            w[0] = i;
            w[1] = n;
            /* fall through */
        case 2:
            if ((n + i) % 5 == 2)
                v = w[0] = w[1] = 7;
            v += w[0];
        sum:
            r = r * 3 + v + w[0] * w[1];
            break;
        default: {
            int q, z[2];
            set(&q, i);
            z[1] = q;
            z[0] = r;
            r += z[1] - (z[0] & 1);
        }
        }
    }
    return r;
}

/* A switch below a declaration does not enter its scope. */
static int below(const u8 *code) {
    int acc = 1;
    for (;;) {
        int a, b, t[2];
        switch (*code++) {
        case 0:
            return acc;
        case 1:
            a = *code++;
            b = a + 1;
            acc = acc * a + b;
            break;
        case 2:
            t[0] = acc;
            set(&t[1], *code++);
            acc = t[1] - t[0];
            break;
        case 3:
            a = acc;
            if (a & 1)
                b = 2;
            else
                b = 5;
            acc ^= b << 3;
            break;
        default:
            acc++;
        }
    }
}

typedef struct { int a; double d; char s[24]; } Record;
typedef union { int i; float f; } Bits;
static Record record(int i) {
    Record r;
    r.a = i;
    r.d = i * 0.5;
    r.s[0] = 'r';
    r.s[1] = (char)('0' + i);
    return r;
}
static int aggregates(int n) {
    int s = 0;
    for (int k = 1; k < n; k++) {
        int a[k], b[k + 1][3];
        _Bool odd;
        _Atomic int at;
        Bits u;
        Record r;
        volatile int v;
        for (int i = 0; i < k; i++) {
            a[i] = i * k;
            b[i][1] = a[i];
        }
        b[k][2] = 3;
        odd = k & 1;
        at = k;
        at++;
        u.i = 0;
        u.f = (float)k;
        r = record(k);
        v = k;
        v += 2;
        s += a[k - 1] + b[k - 1][1] + b[k][2] + (int)sizeof a + odd + at;
        s += (u.i >> 20) + r.a + (int)r.d + r.s[1] + v;
    }
    return s;
}

#define NEXT goto *table[*code++]
/* The table has no const but nothing can change it. */
static int threaded(const u8 *code) {
    static void *table[] = {&&end, &&add, &&dbl, &&neg, &&skip};
    int acc = 5;
    NEXT;
    {
        int k;
    add:
        k = *code++;
        acc += k;
        NEXT;
    dbl:
        k = acc;
        acc += k;
        NEXT;
    }
neg:
    acc = -acc;
    NEXT;
skip:
    code++;
    NEXT;
end:
    return acc;
}

/* These tables change, or their address escapes. */
static int rewritten(int n) {
    static void *table[] = {&&a, &&b, &&c};
    goto *table[n];
a:
    table[1] = &&c;
    goto *table[1];
b:
    return 20 + n;
c:
    return 30 + n;
}
static void replace(void **slot, void *with) { *slot = with; }
static int escaped(int n) {
    static void *table[] = {&&a, &&b, &&c};
    void **alias = table;
    if (n > 1)
        replace(&alias[0], table[2]);
    goto *table[n & 1];
a:
    return 1;
b:
    return 2;
c:
    return 3;
}

static u32 rol32(u32 x, unsigned n) { return (x << (n & 31)) | (x >> (-n & 31)); }
static u32 ror32(u32 x, unsigned n) { return (x >> n) | (x << (32 - n)); }
static u64 rol64(u64 x, unsigned n) { return (x << (n & 63)) | (x >> ((64 - n) & 63)); }
static u64 ror64(u64 x, int n) { return (x >> (n & 63)) | (x << (-n & 63)); }
/* Not rotations: another value, another count, or an overlap at zero. */
static u32 funnel(u32 x, u32 y, unsigned n) { return (x << (n & 31)) | (y >> (-n & 31)); }
static u32 crooked(u32 x, unsigned n) { return (x << (n & 31)) | (x >> (31 - n & 31)); }
static u32 overlap(u32 x, unsigned n) { return (x << (n & 31)) ^ (x >> (-n & 31)); }
static u32 carried(u32 x, unsigned n) { return (x << (n & 31)) + (x >> (-n & 31)); }

static u64 rotations(u64 x) {
    u64 h = 0;
#define MIX(v) (h = h * 1099511628211ul + (v))
    u32 w = (u32)x;
    MIX(w << 7 | w >> 25);
    MIX((w << 13) ^ (w >> 19));
    MIX((w >> 5) + (w << 27));
    MIX(w << 7 | w >> 24);
    MIX(x << 45 | x >> 19);
    MIX((x >> 1) ^ (x << 63));
    MIX((u16)((u16)x << 3 | (u16)x >> 13));
    MIX((u8)((u8)x << 6 | (u8)x >> 2));
    MIX((u32)((int)w >> 5 | w << 27));
    for (unsigned n = 0; n < 64; n++) {
        MIX(rol32(w, n));
        if (n % 32)
            MIX(ror32(w, n % 32));
        MIX(rol64(x, n));
        MIX(ror64(x, (int)n));
        MIX(funnel(w, (u32)(x >> 32), n));
        MIX(crooked(w, n));
        MIX(overlap(w, n));
        MIX(carried(w, n));
    }
    return h;
}

extern const int later;
static const int primes[] = {2, 3, 5, 7, 11};
static const char *const names[] = {"two", "three", "five"};
static const struct { int n; const char *s; const int *p; } rows[] = {
    {1, "one", primes}, {2, "two", primes + 2}, {3, "two", &later}};
const int zeros[40];
const volatile int polled = 9;
static const char *mutable[] = {"x", "y"};
const int later = 77;
static const char *where(void) { return __func__; }

int main(void) {
    static const u8 one[] = {1, 6, 2, 9, 3, 1, 4, 3, 9, 2, 200, 0};
    static const u8 two[] = {1, 6, 2, 3, 4, 1, 1, 9, 2, 0};
    for (int i = 0; i < 9; i++)
        printf("%d %d %d %d\n", backward(i), skipped(i), cases(i), aggregates(i));
    printf("%d %d\n", below(one), threaded(two));
    /* The write is seen by the later calls. */
    for (int i = 0; i < 5; i++)
        printf("%d %d\n", rewritten((2 * i + 1) % 3), escaped(i % 4));
    for (u64 x = 1; x; x *= 0x9e3779b97f4a7c16ul)
        printf("%lx\n", rotations(x));
    printf("%lx %lx\n", rotations(0), rotations(~0ul));
    mutable[1] = names[2];
    for (int i = 0; i < 3; i++)
        printf("%s %d %s %d %d\n", names[i], rows[i].n, rows[i].s, rows[i].p[0], zeros[i * 13]);
    printf("%s %s %d %d %s\n", mutable[0], mutable[1], polled, later, where());
    return 0;
}
