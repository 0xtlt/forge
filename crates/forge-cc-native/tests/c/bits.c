#include <stddef.h>
#include <stdio.h>
struct Record {
    char c;
    unsigned a : 3;
    signed b : 5;
    unsigned d : 23;
    unsigned e : 2;
    char last;
};
static struct Record initial = {55, 7, -13, 131071, 3, 5};
enum Color { RED = 0, BLUE = 4 };
int tentative;
int tentative = 9;
static struct Record change(struct Record r, int step) {
    r.a += step;
    r.d >>= step;
    r.b++;
    r.e ^= step;
    return r;
}
int main(void) {
    struct Record s = {.c = 17, .b = -16, .d = 5, .e = 1, .a = 3};
    printf("%zu %zu %zu %d %d\n", sizeof(s), _Alignof(struct Record),
           offsetof(struct Record, last), tentative, (enum Color)-1 < 0);
    for (int i = 1; i < 5; i++) {
        struct Record r = change(initial, i);
        printf("%d %d %d %d %d %d\n", r.c, r.a, r.b, r.d, r.e, r.last);
    }
    printf("%d %d %d %d %d\n", s.c, s.b, s.d, s.e, s.a);
    return 0;
}
