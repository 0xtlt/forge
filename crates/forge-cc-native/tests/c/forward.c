// Functions that forward their variable arguments, and what the headers of the
// C library do with them. Clang has no __builtin_va_arg_pack().
#define _GNU_SOURCE
#include <errno.h>
#include <error.h>
#include <linux/tcp.h>
#include <stdarg.h>
#include <stdio.h>
#include <string.h>

#define FORWARD extern inline __attribute__((always_inline, gnu_inline, artificial))
#define NOINLINE __attribute__((noinline))
struct pair { long a, b; };
struct wide { long v[5]; };

NOINLINE int total(const char *types, ...) {
    va_list ap;
    int n = 0;
    va_start(ap, types);
    for (; *types; types++) switch (*types) {
        case 'i': n += va_arg(ap, int); break;
        case 'l': n += 2 * va_arg(ap, long); break;
        case 'd': n += 3 * va_arg(ap, double); break;
        case 's': n += strlen(va_arg(ap, char *)); break;
        case 'p': { struct pair p = va_arg(ap, struct pair); n += p.a * p.b; break; }
        case 'w': { struct wide w = va_arg(ap, struct wide); n += w.v[0] - w.v[4]; break; }
    }
    va_end(ap);
    return n;
}

// The library has another one: a use that is not a call is that of the library.
int sum(const char *types, ...);
int sum_one(const char *, int) __asm__("sum_one");
extern void too_many(void) __attribute__((error("too many arguments")));
extern int surely(int) __attribute__((warning("only a warning")));
FORWARD int sum(const char *types, ...) {
    static const char *const unused = "";
    if (__builtin_va_arg_pack_len() > 20) too_many();
    if (__builtin_va_arg_pack_len() == 0) return -1 - (types == unused);
    if (__builtin_va_arg_pack_len() < 2) return 1000 + total(types, __builtin_va_arg_pack());
    int n = 0;
    for (int i = 0; i < 2; i++) n += total(types, __builtin_va_arg_pack());
    return n;
}
#pragma GCC diagnostic ignored "-Wpragmas"
FORWARD int twice(int first, const char *types, ...) {
    return first * sum(types, __builtin_va_arg_pack()) + sum("ii", first, __builtin_va_arg_pack_len());
}
FORWARD int say(FILE *f, const char *format, ...) {
    return fprintf(f, format, __builtin_va_arg_pack());
}
// Forgotten once the actual definition is there.
FORWARD int replaced(int n, ...) { return total("i", __builtin_va_arg_pack()); }
int replaced(int n, ...) { return -n; }

static unsigned swap32(unsigned n) { __asm__("bswapl %0" : "=r"(n) : "0"(n)); return n; }
static unsigned long swap64(unsigned long n) { __asm__("bswap %0" : "=r"(n) : "0"(n)); return n; }

static int calls;
static int next(void) { return ++calls; }
int main(int argc, char **argv) {
    char c = 'a';
    short s = -7;
    float f = 2.5f;
    int array[3] = {4, 5, 6};
    struct pair p = {3, 15};
    struct wide w = {{9, 1, 1, 1, 2}};
    printf("%d %d %d\n", sum("", ""+0), sum(""), sum("i", 5));
    int n = sum("iiidl", c, s, next(), f, 7L);
    printf("%d %d\n", n, calls);
    n = sum("iiidl", s, c, next(), 1.0, -7L);
    printf("%d %d\n", n, calls);
    printf("%d %d %d\n", sum("spw", argv[0] ? "abc" : "", p, w), sum("pwi", p, w, array[1]), sum("w", w));
    printf("%d %d %d\n", twice(3, "id", 4, f), twice(5, ""), twice(argc, "s", "text"));
    say(stdout, "%s %c %d %.2f %p\n", "text", c, s, f, (void *)0);
    say(stdout, "none\n");
    printf("%d\n", replaced(1, 2));
    printf("%x %lx %x\n", swap32(0x12345678 + argc), swap64(0x123456789abcdef0 + argc), __constant_htonl(argc));
    struct tcphdr h = {0};
    h.source = __cpu_to_be16(80 + argc); h.syn = 1; h.seq = __cpu_to_be32(argc);
    for (unsigned i = 0; i < sizeof h; i++) printf("%02x", ((unsigned char *)&h)[i]);
    printf("\n");
    fflush(stdout);
    stderr = stdout;
    error_print_progname = 0;
    program_invocation_name = "forward";
    error(0, 0, "plain");
    error(0, ENOENT, "%s and %d", "text", argc);
    error_at_line(0, 0, "file.c", 12, "%.1f", f);
    printf("%d\n", (int)error_message_count);
    void (*report)(int, int, const char *, ...) = error;
    report(0, 0, "by %s", "pointer");
    if (argc) error(7, 0, "the end");
    return 0;
}
