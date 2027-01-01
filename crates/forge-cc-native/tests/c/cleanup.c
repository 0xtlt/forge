#include <stdio.h>
static void drop(int *x) { printf(" %d", *x); *x = 0; }
#define AUTO __attribute__((__cleanup__(drop)))
struct big { int value[16]; };
static void destroy(struct big *x) { printf(" big=%d", x->value[0]); x->value[0] = 0; }
static struct big aggregate(void) {
    struct big b __attribute__((cleanup(destroy))) = {{7}};
    return b;
}
static int work(int n) {
    AUTO int a = 1, b = 2;
    if (n == 0) return a + b;
    for (AUTO int i = 0; i < 5; i++) {
        AUTO int nested = 10 + i;
        if (i == 0) continue;
        if (i == 2) break;
        switch (n) {
            case 1: { AUTO int x = 25; break; }
            case 2: { AUTO int x = 26; goto end; }
            default: return nested;
        }
    }
end:
    {
        int value = ({ AUTO int v = 64; v + n; });
        printf(" value=%d", value);
    }
    return b;
}
int main(void) {
    for (int i = 0; i < 4; ++i) {
        int v = work(i);
        printf(" result=%d\n", v);
    }
    int passes = 0;
again:
    {
        int n AUTO = ++passes;
        if (n == 1) goto again;
    }
    struct big x = aggregate();
    printf(" result=%d\n", x.value[0]);
    return 0;
}
