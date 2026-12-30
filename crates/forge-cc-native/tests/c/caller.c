#include "api.h"
#include <stddef.h>
#include <stdio.h>

_Static_assert(sizeof(Small) == 8, "trailing padding");
_Static_assert(offsetof(Pair, tag) == 8, "field offset");
_Static_assert(_Alignof(Big) == 8, "record alignment");

static double negate(double x) { return -x; }
static int same(const void *p, const void *q) { return p == q; }

int main(void) {
    printf("%.1f %.1f %d\n", on(0, 3), on(negate, 4), cmpsort(0, same));
#ifdef __x86_64__
    Packet packet;
    packet.head = 1234;
    packet.body.bits.wide = 54321;
    packet.body.tag = -7;
    packet.body.value = 398765;
    printf("%ld\n", packet_sum(packet, 99));
#endif
#ifdef __aarch64__
    WithBits sum = add_bits((WithBits){.d = 3.25}, (WithSeparator){1.5});
    printf("%.2f\n", sum.d);
#endif
    Small s = {.c = 17, .b = -15, .a = 10};
    Pair p = {s, 19};
    Triple t = triple((Triple){1.25, 2., 4.}, -2.);
    Quad q = quad((Quad){1,2,3,4});
    Mixed m = mixed((Mixed){1.25, -5});
    Big x = {.n = 123, .z = 14};
    Big y = big(x, p);
    Bits u = {.d = 1.0};
    Bits v = bits(u);
    printf("%d %d %d %lu %lu %d %d %lu %d\n", y.pair.s.a, y.pair.s.b,
           y.pair.s.c, y.pair.tag, y.n, y.z, x.z, x.n, p.s.a);
    printf("%.2f %.2f %.1f %.1f %d %.1f %ld %zu %zu\n", t.a, t.c, q.x,
           m.a, m.b, v.d, spill(1,2,3,4,5,6,7,p,8), sizeof(Big), _Alignof(Pair));
    printf("%d %f %d %ld %f %u %d %d %f %f %d\n",
           1, 2.5, 3, 4L, 5.25, 6u, 7, 8, 9.0, 10.0, 11);
    printf("%.2f\n", total(10, -1, 0.25f, 2, 1.0, 3, 2.0, 4, 3.5,
                          5, 4.5, 6, 8.0, 7, 9.0, 8, 0.5, 9, 0.25, 10, 0.75,
                          (const char *)"xyz"));
    Three s3 = { 1, 2, 3 };
    Unaligned u9 = move_double(11, (Unaligned){ 7, 1.25 }, 3, 0.5);
    TightDouble d8 = scale_double((TightDouble){ 2.5 }, 4.5);
    Padded f16 = move_float(9, (Padded){ 1.5f }, 4, 0.25f);
    Padded more = stack_float(1,2,3,4,5,6,7,8,9, f16,10);
    printf("%d %zu %d %.2f %.2f %zu %zu %.2f %.2f\n",
           on_stack(1,2,3,4,5,6,7,8,s3,97), sizeof(u9), u9.tag, u9.d, d8.d,
           sizeof(Padded), _Alignof(Padded), f16.f, more.f);
    TailPadding tail = move_tail(8, (TailPadding){ 2.5f }, 3, 0.75f);
    printf("%.2f\n", tail.f);
    AlignedQuad hfa = { {1, 2, 3, 4} };
    printf("%d %d\n", stack_hfa(1,2,3,4,5,6,7,8,9, 1,2,3,4,5,6,7,8, hfa,17),
           partial_hfa(1,2,3,4,5,6,7,8,9, 1,2,3,4,5,6, hfa,17));
    printf("%d\n", fp_only_hfa(1,2,3,4,5,6,7,8,9, hfa, (AlignedQuad){{4,3,2,1}},17));
    Lane lane = {2.25f};
    printf("%.2f\n", lane_sum(lane, (Lanes){1.5f, lane},
                             (NextLane){8.5, lane}, (PackedLane){2, lane}));
    TwoWords pair = {{.n = 31}, 29};
    ThreeWords bigarg = {19, 17, 13};
    Word word = {.n = 11};
    /* Leave exactly one GP register on SysV and AAPCS64 in turn. */
    printf("%ld %ld %ld\n", records(0, pair, 23, bigarg, word, 7.0),
           records(4, 1,2,3,4, pair, 23, bigarg, word, 7.0),
           records(6, 1,2,3,4,5,6, pair, 23, bigarg, word, 7.0));
    int number = 5, numbers[2] = {6, 7};
    const void *any = numbers + 1;
    union Source source = {&number};
    printf("%ld %ld\n", gather(&number, 1, 2, 3, 4, 5, numbers, 6, any, 7, source),
           gather(source, 1, 2, 3, 4, 5, any, 6, source, 7, numbers));
    return shared;
}
