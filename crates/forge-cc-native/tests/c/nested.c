#include <stdio.h>
#include <stddef.h>

struct Node {
    int a;
    union {
        struct { int low, high; };
        long word;
    };
    int last;
};
struct Row {
    _Static_assert(sizeof(long) == 8, "LP64");
    struct Node entry[3];
};
struct __attribute__((packed)) Tight { char c; long v; };
static struct Row rows[] = {
    [1].entry[2].high = 13, 14,
    [2].entry[0].low = 42, -7, 9
};

static int special(void) {
    float x = __builtin_nanf("0x7fc00000");
    printf("%s %zu %d\n", __func__, sizeof(__func__), x != x);
    return 17;
}

int main(void) {
    struct Node n = {.high = 3, 7};
    printf("%d %d %d %zu %zu\n", n.low, n.high, n.last, sizeof(struct Tight),
           offsetof(struct Row, entry[2].high));
    printf("%d %d %d %d %d\n", rows[1].entry[2].high, rows[1].entry[2].last,
           rows[2].entry[0].low, rows[2].entry[0].high, rows[2].entry[0].last);
    printf("%d\n", special());
    return 0;
}
