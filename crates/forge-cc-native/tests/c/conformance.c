#include <stdio.h>
#include <stddef.h>

struct Flags { _Bool a:1, b:1; unsigned c:6; };
static struct Flags saved = {4, 0.5, 37};
struct Pair { int a, b; int *p; };
struct Nested { int head; struct Pair p; int tail; };
static int n;
static struct Nested global = {
    .head = 7, .p.b = 5, .p.p = &n, .tail = 9, .p = { .a = 1 }
};
struct Vector { char s[5]; int x[3]; };
static struct Vector vec = { .s[4] = 'a', .s = "hi", .x[0] = 3, .x = { [2] = 7 } };
#pragma pack(push, 1)
struct Packet { char tag; int b:28; };
struct Separator { char tag; unsigned :0; int b:4; };
struct Near { unsigned x:2; char tag; unsigned y:7; };
#pragma pack(pop)
struct Wide { unsigned a:7; unsigned long b:64; signed c:9; } __attribute__((packed));
static struct Wide wide = { 93, 0xfedcba9876543210UL, -101 };
struct Compact { char a; int b __attribute__((packed)); char c; };
typedef int Aligned __attribute__((aligned(16)));
typedef int Unaligned __attribute__((aligned(1)));
struct Layout { char x; Aligned a; char y; Unaligned b; };
static volatile int effect;

__attribute__((noinline)) int fall(int x) {
    effect += x;
    if (x > 5) return 1;
}
__attribute__((noinline)) double fall_real(int x) {
    effect += x;
    if (x > 5) return 2.5;
}
__attribute__((noinline)) struct Pair fall_record(int x) {
    effect += x;
    if (x > 5) return (struct Pair){x, 0, NULL};
}
int choose(int x) { return x ? ({ return 5; 0; }) : 2; }
int reverse(int x) { return x ? 8 : ({ return 9; 7; }); }
int both(int x) { return x ? ({ return 4; 1; }) : ({ return 3; 1; }); }

int main(int argc, char **argv) {
    (void)argv;
    int x = argc * 4;
    struct Flags local = {x, 0, 27};
    int a = (local.a = x & 4);
    int b = (local.b = 256 * argc);
    printf("%d %d %d %d %d %d %d %d\n", saved.a, saved.b, saved.c,
           local.a, local.b, local.c, a, b);
    local.a ^= 4;
    local.b = 0.25;
    printf("%d %d\n", local.a, local.b);
    struct Nested obj = { .p.b = 5, .p = { .a = 1 }, .tail = 17 };
    struct Nested more = { .p = { .a = 10, .b = 12 }, .p.a = 14 };
    printf("%d %d %d %d %d %d %d %d %d %d\n", global.head, global.p.a,
           global.p.b, global.p.p == NULL, global.tail, obj.p.a, obj.p.b,
           obj.tail, more.p.a, more.p.b);
    printf("%s %d %d %d\n", vec.s, vec.s[4], vec.x[0], vec.x[2]);
    printf("%zu %zu\n", sizeof(struct Separator), _Alignof(struct Separator));
    struct Packet p = { 57, -13 };
    struct Near near = {3, 83, 91};
    p.b -= x;
    near.x = x + 1;
    near.y ^= x;
    printf("%zu %d %d %zu %d %d %d\n", sizeof p, p.tag, p.b, sizeof near,
           near.x, near.tag, near.y);
    printf("%zu %u %lx %d\n", sizeof wide, wide.a, wide.b, wide.c);
    wide.b += x;
    wide.c -= x;
    printf("%u %lx %d\n", wide.a, wide.b, wide.c);
    printf("%zu %zu %zu %zu %zu %zu %zu %zu\n", sizeof(struct Compact),
           offsetof(struct Compact,b), sizeof(Aligned), _Alignof(Aligned),
           _Alignof(Unaligned), sizeof(struct Layout), offsetof(struct Layout,a),
           offsetof(struct Layout,b));
    fall(argc);
    fall_real(argc);
    fall_record(argc);
    printf("%d %d %d %d %d %d %d\n", effect, choose(0), choose(1), reverse(0),
           reverse(1), both(0), both(1));
    int foo = 10, bar = 20;
#define foo foo + 1
#define ID(x) x
#define bar other + 2
#define other bar
    printf("%d %d %d\n", ID(foo), ID(ID(foo)), ID(bar));
    return 0;
}
