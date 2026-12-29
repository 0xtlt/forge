#pragma once
typedef struct { int a; short b; char c; } Small;
typedef struct { Small s; unsigned long tag; } Pair;
struct Triple;
struct Triple triple(struct Triple, double);
typedef struct Triple { double a, b, c; } Triple;
typedef struct { float x, y, z, w; } Quad;
typedef struct { Pair pair; unsigned long n; int z; } Big;
typedef union { unsigned long n; double d; } Bits;
typedef struct { double a; int b; } Mixed;
Small small(Small, int);
Quad quad(Quad);
Pair pair(Pair);
Mixed mixed(Mixed);
Big big(Big, Pair);
Bits bits(Bits);
long spill(long, long, long, long, long, long, long, Pair, long);
extern long shared;
double total(unsigned n, ...);

typedef struct { char a, b, c; } Three;
typedef struct { char tag; double d; } __attribute__((packed)) Unaligned;
typedef struct __attribute__((packed)) { double d; } TightDouble;
typedef struct { float f __attribute__((aligned(16))); } Padded;
int on_stack(int, int, int, int, int, int, int, int, Three, char);
Unaligned move_double(int, Unaligned, int, double);
TightDouble scale_double(TightDouble, double);
Padded move_float(int, Padded, int, float);
typedef struct { float f; } __attribute__((aligned(16))) TailPadding;
TailPadding move_tail(int, TailPadding, int, float);
Padded stack_float(int, int, int, int, int, int, int, int, int, Padded, int);

#pragma pack(push, 1)
struct Byte { unsigned bits:3, other:5; };
#pragma pack(pop)
struct Device { int flag[2]; };
int update(struct Byte *, unsigned);
void wait_for(volatile struct Device *);
struct Neighbor { unsigned low:3; char mark; } __attribute__((packed));
int change_low(struct Neighbor *);

typedef struct { _Alignas(16) float v[4]; } AlignedQuad;
int stack_hfa(int, int, int, int, int, int, int, int, int,
              double, double, double, double, double, double, double, double, AlignedQuad, int);
int partial_hfa(int, int, int, int, int, int, int, int, int,
                double, double, double, double, double, double, AlignedQuad, double);
int fp_only_hfa(double, double, double, double, double, double, double, double, double,
                AlignedQuad, AlignedQuad, int);

/* The same nested record contributes at offsets 0, 4, 8 and 1. */
typedef struct { float f; } Lane;
typedef struct { float x; Lane y; } Lanes;
typedef struct { double x; Lane y; } NextLane;
typedef struct { char x; Lane y; } __attribute__((packed)) PackedLane;
float lane_sum(Lane, Lanes, NextLane, PackedLane);

double on(double(double), int);
int cmpsort(void *, int(const void *, const void *));

#ifdef __x86_64__
typedef union __attribute__((packed)) { unsigned small:5; int wide:17; } PackedBits;
typedef struct { PackedBits bits; signed char tag; unsigned value:19; } BitBody;
typedef struct __attribute__((packed)) { unsigned short head; BitBody body; } Packet;
long packet_sum(Packet, long);
#endif
#ifdef __aarch64__
/* Only the nonempty bit-field disqualifies the floating aggregate. */
typedef union { double d; char :3; } WithBits;
typedef struct { double d; char :0; } WithSeparator;
WithBits add_bits(WithBits, WithSeparator);
#endif

typedef union { long n; double d; void *p; } Word;
typedef struct { Word first; long second; } TwoWords;
typedef struct { long a, b, c; } ThreeWords;
long records(int before, ...);

/* The last ones no longer fit in registers. */
union Source { const int *number; const void *any; } __attribute__((transparent_union));
long gather(union Source, int, int, int, int, int, union Source, int, union Source, int, union Source);
