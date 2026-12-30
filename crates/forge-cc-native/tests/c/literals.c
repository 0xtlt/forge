/* What a program does with a string literal once a feature query announces __builtin_constant_p. */
int printf(const char *, ...);
unsigned long strlen(const char *);
#if !__has_builtin(__builtin_constant_p) || !__has_builtin(__builtin_strlen)
#error a supported feature is missing
#endif

/* Defined nowhere: no call may remain, at any level. */
unsigned long not_constant(const char *);
#define LITERAL(s) (sizeof(char[__builtin_constant_p(s) ? 1 : -1]) ? (s) : 0)
#define LENGTH(s) (__builtin_constant_p(s) ? sizeof(s) - 1 : not_constant(s))
#define SCAN(s) (__builtin_constant_p(s) ? __builtin_strlen(s) : not_constant(s))
#define EITHER(s, other) (__builtin_constant_p(s) ? (s) : (other))

/* Constant addresses. */
static const char *name = LITERAL("name");
static const struct { int key; const char *text; unsigned long length; } table[] = {
    {1, LITERAL("one"), LENGTH("one")}, {2, EITHER("two", 0), __builtin_strlen("two" + 1)}, {3, EITHER("three", 0) + 2, SCAN("th\0ree")},
};
static int values[4] = {4, 5, 6, 7};
static struct { char tag; int inner[3]; } record = {1, {8, 9, 10}};
static int *const chosen = sizeof(int) == 4 ? values + 1 : 0;
static int *const reversed = 2 + record.inner;
static const unsigned long address = (unsigned long)&values[3], other = (unsigned long)record.inner;
static int measure(void) { return 11; }
static int (*const function)(void) = 1 ? measure : 0;

/* Constant values. */
static char buffer[LENGTH("four") + SCAN("ab")];
enum { SIZE = SCAN("12345"), LIBRARY = strlen("ab\0cd"), SAME = __builtin_memcmp("abc", "abd", 2) == 0 };
static const int first = "\351t\351"[0], nonnull = !"x" + ("x" != 0) + (0 == "x") + ("" && 1) + ("y" ? 5 : 6);
static const _Bool set = EITHER("x", 0) != 0;
struct Bits { unsigned field : LENGTH("seven"); };
_Static_assert(__builtin_constant_p("x") && LENGTH("abc") == 3, "a literal");

static int select(unsigned long n) {
    switch (n) {
    case LENGTH("a"): return 1;
    case SCAN("bc"): return 2;
    default: return __builtin_constant_p("d") ? 3 : (int)not_constant("d");
    }
}
static int dead(int n) {
    if (!__builtin_constant_p("x")) not_constant("x");
    if (__builtin_constant_p("x") && n > 40) goto inside;
    if (!__builtin_constant_p(3)) {
    inside:
        n += 100;
    }
    if (0) return (int)not_constant("0");
    else if (n == 7) return 70;
    else if (1) n += 1;
    else if (n == 9) not_constant("9");
    else not_constant("else");
    switch (__builtin_constant_p("x")) {
    case 0: not_constant("switch"); break;
    default: n += 1000;
    }
    return n + (1 || not_constant("or")) + (0 && not_constant("and"));
}

int main(void) {
    static const char *const local = LITERAL("local");
    printf("%s %s %d\n", name, local, set);
    for (int i = 0; i < 3; i++) printf("%d %s %lu\n", table[i].key, table[i].text, table[i].length);
    printf("%d %d %d %d %d\n", *chosen, *reversed, *(int *)address, *(int *)other, function());
    printf("%d %d %d %d %d %d\n", (int)sizeof buffer, SIZE, LIBRARY, SAME, first, nonnull);
    printf("%d %d %d %d\n", select(1), select(2), select(3), (int)sizeof(struct Bits));
    printf("%d %d %d\n", dead(1), dead(7), dead(41));
    return 0;
}
