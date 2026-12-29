#include <stdio.h>
#include <stddef.h>

enum E { A, B } __attribute__((packed));
enum __attribute__((packed)) Signed { NEG = -129, POS = 127 };
enum Unsigned { MAX = 255 } __attribute__((__packed__));
struct ThreeEnums { enum E a, b, c; };
struct Modes {
    int word __attribute__((mode(word)));
    unsigned __attribute__((__mode__(__word__))) other;
};

#pragma pack(push, 4)
struct Packed { unsigned x:12; } __attribute__((packed));
struct Member { char c; unsigned x:12 __attribute__((packed)); char end; };
struct Short { unsigned short x:12; } __attribute__((packed));
struct Ordinary { char c; unsigned x; } __attribute__((packed));
#pragma pack(pop)
struct Tight { unsigned x:12; } __attribute__((packed));

int main(void) {
    struct Modes m = { -4294967297L, 8589934593UL };
    printf("%zu %zu %zu %d %zu %d\n", sizeof(enum E), sizeof(struct ThreeEnums),
           sizeof(enum Signed), (enum Signed)-1 < 0, sizeof(enum Unsigned), (enum Unsigned)-1 < 0);
    printf("%zu %zu %ld %lu\n", sizeof(m.word), sizeof(m), (long)m.word, (unsigned long)m.other);
    struct Packed p = { 0xabc };
    struct Member q = { 1, 0xdef, 2 };
    printf("%zu %zu %d %zu %zu %zu %d %d\n", sizeof(p), _Alignof(struct Packed),
           p.x, sizeof(q), _Alignof(struct Member), offsetof(struct Member, end), q.x, q.end);
    printf("%zu %zu %zu %zu %zu\n", sizeof(struct Short), _Alignof(struct Short),
           sizeof(struct Ordinary), sizeof(struct Tight), _Alignof(struct Tight));
    return 0;
}
