#ifdef __linux__
#define _GNU_SOURCE
#include <locale.h>
#endif
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

static long double (*parse)(const char *, char **) = strtold;
#ifdef __linux__
static long double (*split)(long double, long double *) = modfl;

// glibc's <stdio.h> redirects sscanf to an ISO entry point.
extern int legacy_scan(const char *, const char *, ...) __asm__("sscanf");
static const char prefixed[] = "X%Lf";

static int scan_formats(void) {
    struct { long double value; unsigned long guard; } out = {0, 42};
    static const char shared[] = "%Lf";
    void *destination = &out.value;
    if (sscanf("7 5", (const char *)"%Lf", (void *)&out.value) != 1
        || out.value != 7 || out.guard != 42) return 14;
    if (sscanf("8", &"%Lf"[0], destination) != 1
        || out.value != 8 || out.guard != 42) return 15;
    if (sscanf("9", shared, destination) != 1 || out.value != 9
        || out.guard != 42 || strcmp(shared, "%Lf")) return 16;
    if (sscanf("10", &prefixed[1], &out.value) != 1 || out.value != 10
        || out.guard != 42 || strcmp(prefixed, "X%Lf")) return 17;
    volatile int choose = 0;
    if (sscanf("11", choose++ ? shared : (const char *)(prefixed + 1), destination) != 1
        || choose != 1 || out.value != 11 || out.guard != 42) return 18;
    // The GNU allocation modifier shields %Lf in the set. ISO %a
    // consumes a float, followed by a literal '[' and another conversion.
    char *set = NULL;
    if (legacy_scan("Lf%L 12", "%a[%Lf] %Lf", &set, destination) != 2
        || strcmp(set, "Lf%L") || out.value != 12 || out.guard != 42) return 19;
    free(set);
    float a;
    if (sscanf("2[13]", "%a[%Lf]", &a, &out.value) != 2
        || a != 2 || out.value != 13 || out.guard != 42) return 20;
    return 0;
}

static int linux_imports(void) {
    // glibc's type-generic macros mention long double helpers even for double.
    volatile double d = 2.5;
    if (issignaling(d) || !iseqsig(d, 2.5) || iseqsig(d, 3.0)) return 22;
    if (!iscanonical(d++) || d != 3.5) return 23;
    volatile float f = 2.5f;
    volatile long double x = 10.5L;
    if (!iscanonical(f++) || f != 3.5f || !iscanonical(x)) return 24;
    int (*signaling)(long double) = __issignalingl;
    int (*equal)(long double, long double) = __iseqsigl;
    if (signaling(x) || !equal(x, 10.5L) || equal(x, 2.5L)) return 25;
    int n = 0;
    struct { long double value; unsigned long guard; } out = {0, 42};
    if (frexpl(x, &n) != 0.65625L || n != 4) return 2;
    if (split(x, &out.value) != 0.5L || out.value != 10 || out.guard != 42) return 3;
    if (logbl(x) != 3 || ilogbl(x) != 3 || scalblnl(x, 2L) != 42) return 4;
    volatile long double nan_value = nanl("");
    volatile long double infinity = INFINITY;
    if (nan_value == nan_value || !isnanl(nan_value) || isnanl(infinity)
        || !isnan(nan_value) || isnan(infinity)) return 5;
    int (*infinite)(long double) = isinfl;
    int (*finite_value)(long double) = finitel;
    if (!infinite(infinity) || infinite(x) || !finite_value(x) || finite_value(infinity)
        || !isinf(infinity) || isfinite(infinity)) return 21;
    x = 2;
    if (exp10l(x) != 100) return 6;
    locale_t loc = newlocale(LC_ALL_MASK, "C", (locale_t)0);
    if (!loc) return 7;
    char *end;
    long double y = strtold_l("2.5!", &end, loc);
    freelocale(loc);
    if (y != 2.5L || strcmp(end, "!")) return 8;
    if (sscanf("%Lf 3.25", "%%Lf %4Lf", &out.value) != 1
        || out.value != 3.25L || out.guard != 42) return 9;
    if (sscanf("abc 0x1.8p1", "%*[^%Lf ] %La", &out.value) != 1
        || out.value != 3 || out.guard != 42) return 10;
    void *destination = &out.value;
    if (sscanf("6.5", "%Lf", (void *)&out.value) != 1
        || out.value != 6.5L || out.guard != 42) return 11;
    // The scanset must still accept lowercase l. Neither %%Lf nor the
    // suppressed conversion consumes a destination.
    if (sscanf("%Lf abcl 8 7.5", "%%Lf %*[^]%Lf ] %*Lf %LG", destination) != 1
        || out.value != 7.5L || out.guard != 42) return 12;
    char *text;
    if (asprintf(&text, "%%Lf %.2Lf", out.value) != 8) return 13;
    int bad = strcmp(text, "%Lf 7.50");
    free(text);
    return bad ? 1 : scan_formats();
}
#endif

int main(void) {
    char text[64], *end;
    long double x = parse("1.25end", &end) + strtold("0.5", NULL);
    if (strcmp(end, "end") || x != 1.75L || ceill(x) != 2 || llroundl(x) != 2) return 1;
    snprintf(text, sizeof(text), "%%Lg %+.2Lf %.*Lg %lld", x, 3, x, 42LL);
    if (strcmp(text, "%Lg +1.75 1.75 42")) return 1;
#ifdef __linux__
    return linux_imports();
#else
    return 0;
#endif
}
