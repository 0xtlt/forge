// Switches, loops, gotos, recursion, ternaries, short-circuit logic.
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#define NOINLINE __attribute__((noinline))
NOINLINE int dense(int x) {
    switch (x) {
    case 0: return 10;
    case 1: return 21;
    case 2: x += 5; /* fall through */
    case 3: return x * 2;
    case 4: case 5: case 6: return -x;
    case 7: return 70;
    default: return 999;
    }
}
NOINLINE const char *sparse(int x) {
    switch (x) {
    case -100000: return "neg";
    case -1: return "minus one";
    case 17: return "seventeen";
    case 65536: return "64k";
    case 2147483647: return "max";
    }
    return "none";
}
NOINLINE int wide(long long x) {
    switch (x) {
    case 0x100000000LL: return 1;
    case -0x100000000LL: return 2;
    case 5: return 3;
    default: return 0;
    }
}
NOINLINE int chars(signed char c) {
    switch (c) {
    case 'a' ... 'f': return c - 'a' + 10;
    case 'A' ... 'F': return c - 'A' + 10;
    case '0' ... '9': return c - '0';
    case -1: return -1;
    case -128: return -128;
    }
    return -2;
}
NOINLINE int huge(__int128 x) {
    switch ((unsigned char)(x >> 100)) {
    case 1: return 5;
    case 2: return 6;
    }
    return x > 0 ? 1 : x < 0 ? -1 : 0;
}
NOINLINE unsigned collatz(unsigned n) {
    unsigned steps = 0;
again:
    if (n == 1) goto done;
    n = n & 1 ? 3 * n + 1 : n / 2;
    steps++;
    goto again;
done:
    return steps;
}
NOINLINE int ack(int m, int n) { return m == 0 ? n + 1 : n == 0 ? ack(m - 1, 1) : ack(m - 1, ack(m, n - 1)); }
static int calls;
static int touch(int v) { calls++; return v; }
NOINLINE int logic(int a, int b, int c) {
    int r = 0;
    if (touch(a) && (touch(b) || touch(c))) r |= 1;
    if ((!touch(a) || touch(c)) && touch(b)) r |= 2;
    return r;
}
NOINLINE int duff(char *to, const char *from, int count) {
    int n = (count + 7) / 8;
    switch (count % 8) {
    case 0: do { *to++ = *from++; /* fall through */
    case 7: *to++ = *from++; /* fall through */
    case 6: *to++ = *from++; /* fall through */
    case 5: *to++ = *from++; /* fall through */
    case 4: *to++ = *from++; /* fall through */
    case 3: *to++ = *from++; /* fall through */
    case 2: *to++ = *from++; /* fall through */
    case 1: *to++ = *from++;
            } while (--n > 0);
    }
    return count;
}
NOINLINE long swaps(long a, long b, int n) {
    for (int i = 0; i < n; i++) {
        long t = a;
        a = b;
        b = t + (i & 3);
    }
    return a * 1000 + b;
}
// Jumps into the middle of loops: cycles with several ways in.
NOINLINE unsigned into_loop(const char *s, int from) {
    unsigned h = 7, turns = 0;
    if (from == 1) goto middle;
    if (from == 2) { h = 3; goto last; }
    for (;;) {
        h = h * 31 + (unsigned char)*s;
        if (!*s) break;
middle:
        s++;
        if (turns++ > 40) break;
last:
        h ^= h >> 5;
    }
    return h * 100 + turns;
}
NOINLINE long into_nest(const int *v, int n, int from) {
    long sum = from, i = 0, j = 0;
    if (from & 1) goto inner;
    for (i = 0; i < n; i++) {
        for (j = i; j < n; j++) {
            sum += v[j] * (i + 1);
            if (sum & 64) break;
inner:
            if (v[j] == from) goto outer;
        }
        sum ^= i;
outer:
        sum += j;
    }
    return sum;
}

int main(void) {
    for (int i = -2; i < 10; i++) printf("%d ", dense(i));
    printf("\n%s %s %s %s %s %s\n", sparse(-100000), sparse(-1), sparse(17), sparse(65536), sparse(2147483647), sparse(3));
    printf("%d %d %d %d\n", wide(0x100000000LL), wide(-0x100000000LL), wide(5), wide(0x200000005LL));
    for (int c = -128; c < 128; c += 13) printf("%d ", chars((signed char)c));
    printf("%d %d %d\n", chars('c'), chars('7'), chars(-1));
    printf("%d %d %d %d\n", huge((__int128)1 << 100), huge((__int128)2 << 100), huge(-7), huge(0));
    unsigned total = 0;
    for (unsigned i = 1; i < 400; i++) total += collatz(i);
    printf("%u %d\n", total, ack(2, 6));
    for (int i = 0; i < 8; i++) printf("%d", logic(i & 1, i & 2, i & 4));
    printf(" %d\n", calls);
    char buf[64] = { 0 };
    for (int n = 1; n < 30; n += 4) {
        memset(buf, 0, sizeof buf);
        duff(buf, "abcdefghijklmnopqrstuvwxyz0123456789", n);
        printf("%s\n", buf);
    }
    printf("%ld\n", swaps(1, 2, 11));
    int v[12];
    for (int i = 0; i < 12; i++) v[i] = i * 7 % 12;
    for (int from = 0; from < 9; from++) {
        printf("%u %ld %ld\n", into_loop(&"goto into a loop"[from], from % 3), into_nest(v, 12, from), into_nest(v, 1, from));
    }
    int tri = 0;
    for (int i = 0; i < 30; i++) {
        for (int j = 0; j < i; j++) {
            if (j == 7) continue;
            if (i * j > 300) break;
            tri += i ^ j;
        }
    }
    do { tri -= 13; } while (tri > 100);
    printf("%d\n", tri);
    return dense(1);
}
