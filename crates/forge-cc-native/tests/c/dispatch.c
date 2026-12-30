/* A computed goto behind a test whose other side goes back to that test. */
typedef unsigned char u8;
int printf(const char *, ...);
#define NI __attribute__((noinline))

NI unsigned f3(const u8 *p, const u8 *q, unsigned n) {
    unsigned a = 1;
    static const void *const t[] = {&&L0, &&L1, &&L2, &&L3, &&L4, &&L5, &&L6, &&L7};
top:
    if (*q++) {
        goto *t[*p++ & 7];
    } else {
        a++;
        goto top;
    }
L0: return a;
L1: a += 3; goto top;
L2: a *= 5; goto top;
L3: a ^= p[0]; goto top;
L4: a -= 7; goto top;
L5: a = a << 1 | 1; goto top;
L6: a += p[0] * 3; goto top;
L7: a = ~a; goto top;
}

/* The same with the sides exchanged, and with a second way back. */
NI unsigned exchanged(const u8 *p, const u8 *q, unsigned n) {
    unsigned a = 1;
    for (;;) {
        if (!*q++) {
            a++;
            if (a & n) a += 2;
        } else {
            switch (*p++ & 7) {
            case 0: return a;
            case 1: a += 3; break;
            case 2: a *= 5; break;
            case 3: a ^= p[0]; break;
            case 4: a -= 7; break;
            case 5: a = a << 1 | 1; break;
            case 6: a += p[0] * 3; break;
            case 7: a = ~a; break;
            default: __builtin_unreachable();
            }
        }
    }
}

int main(void) {
    static u8 p[400], q[4000];
    unsigned s = 7;
    for (int round = 0; round < 20; round++) {
        for (int i = 0; i < 399; i++) {
            s = s * 1103515245u + 12345;
            p[i] = 1 + (s >> 16) % 7;
        }
        p[round * 19] = 0;
        for (int i = 0; i < 4000; i++) {
            s = s * 1103515245u + 12345;
            q[i] = i >= 3000 || (s >> 16) % (round % 4 + 1) == 0;
        }
        printf("%u %u\n", f3(p, q, 0), exchanged(p, q, round));
    }
}
