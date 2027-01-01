#include <stdio.h>

union U { int a; struct { int b:3; unsigned d:5; } s; char c[4]; };
static union U bits = { .a = 0x7f7f7f7f, .s.b = 1 };
static union U bytes = { .a = -1, .c[2] = 5 };
static union U array[] = {
    [0].a = -1, [1].c = { 7, 8 }, [0].c[2] = 5, [1].c[3] = 9, [0].c[1] = 6
};
static int anchor;
static union { int *p; char c[sizeof(int *)]; } reloc = { .p = &anchor, .c[2] = 3 };
struct Nested { int head; union { int i; struct { union U u; int end; }; }; int tail; };
static struct Nested nested = {
    .head = 3, .i = -1, .end = 4, .u = { .a = -1 }, .u.s.b = 2, .u.s.d = 11, .tail = 6
};

int main(void) {
    union U local_bits = { .a = 0x7f7f7f7f, .s.b = 1 };
    union U local_bytes = { .a = -1, .c[2] = 5 };
    union U again = { .c = { 1, 2, 3, 4 }, .s.b = 1, .c[1] = 8, .c[2] = 9 };
    printf("%d %d %d %d %d %d\n", bits.s.b, bytes.c[0], bytes.c[2],
           local_bits.s.b, local_bytes.c[0], local_bytes.c[2]);
    for (int i = 0; i < 4; i++)
        printf("%d %d %d %d\n", array[0].c[i], array[1].c[i], again.c[i], reloc.c[i]);
    printf("%d %d %d %d %d\n", nested.head, nested.u.s.b, nested.u.s.d, nested.end, nested.tail);
    return 0;
}
