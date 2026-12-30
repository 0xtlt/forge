extern int printf(const char *, ...);

#if !__has_builtin(__builtin_object_size) || !__has_builtin(__builtin___memcpy_chk) \
    || !__has_builtin(__builtin___memmove_chk) || !__has_builtin(__builtin___memset_chk)
#error missing checked memory builtin
#endif

#define S(x) printf("%zu %zu %zu %zu\n", __builtin_object_size(x, 0), \
        __builtin_object_size(x, 1), __builtin_object_size(x, 2), __builtin_object_size(x, 3))

struct header { int len; unsigned char text[9]; int tail; };
static struct header obj;

__attribute__((noinline)) static unsigned copy(unsigned char *dst, const unsigned char *src,
                                               unsigned long n, unsigned long capacity) {
    unsigned char *a = __builtin___memcpy_chk(dst, src, n, capacity);
    unsigned char *b = __builtin___memmove_chk(a + 1, a, n, capacity - 1);
    unsigned char *c = __builtin___memset_chk(a + n, 511, 2, capacity - n);
    return a[0] + b[0] + c[1] + (b != dst + 1) + (c != dst + n);
}

int main(int argc, char **argv) {
    unsigned char a[15];
    long words[10];
    S(a); S(a + 4); S(2 + a); S(&a[6]); S(&words[7]); S(&words); S(a + 15);
    S("sample"); S(obj.text); S(obj.text + 4); S(&obj.len); S(&obj.tail);
    S(&obj.text[3]); S(&obj.text); S((void *)&obj.text[4]);
    S(argv[0]);
    unsigned char rows[3][5];
    S(rows[1]); S(&rows[1]); S(rows[1] + 3); S(&rows[1][2]);
    S((a + 9) - 4);
#ifdef __APPLE__
    S(rows[1] + 6); S(rows[1] - 1); S(a + 16);
    unsigned char small[7];
    S(argc == 1 ? a : small);
#endif
    int count = 0;
    S(a + count++);
    unsigned char buf[64];
    unsigned char bytes[64];
    __builtin___memset_chk(bytes, 3, 64, __builtin_object_size(bytes, 0));
    unsigned sum = 0;
    for (unsigned n = 1; n <= 62; ++n) {
        bytes[0] = n;
        sum += copy(buf, bytes, n, __builtin_object_size(buf, 1));
    }
    printf("%d %u %d\n", count, sum, argc);
    return count;
}
