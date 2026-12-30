#include <stdio.h>
#pragma pack(push, 1)
struct Compact { char c; int i; };
#pragma pack(0)
struct Natural { char c; int i; };
#pragma pack(pop)
_Static_assert(sizeof(struct Compact) == 5 && sizeof(struct Natural) == 8, "pack reset");

extern int x __attribute__((aligned(64)));
extern int x __attribute__((aligned(16)));
int x = 7;
_Static_assert(__alignof__(x) == 64, "object alignment");
_Static_assert(_Alignof(int) == 4, "type unchanged");
static int prior(void);
int prior(void) { return x; }

struct P { char a; int b; } __attribute__((packed));
struct A { char a; int b __attribute__((aligned(32))); };
struct P packed;
struct A aligned;
int narrow __attribute__((aligned(2)));
_Static_assert(__alignof__(packed.b) == 1, "packed member");
_Static_assert(__alignof__(aligned.b) == 32, "explicit member");
_Static_assert(__alignof__(narrow) == 2, "explicit object");
int main(void) {
    int half __attribute__((aligned(2)));
    _Static_assert(__alignof__(half) == 2, "explicit local");
    int local __attribute__((aligned(64))) = 17;
    _Static_assert(_Alignof(local) == 64, "automatic object alignment");
    if ((unsigned long)&local % 64 || local != 17) return 1;
    printf("%zu %zu %zu %zu %lu %d\n", sizeof(struct Natural), _Alignof(x),
           __alignof__(x), __alignof__(local), (unsigned long)&x % 64, prior());
    return 0;
}
