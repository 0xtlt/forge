// Volatile, constructors, thread-locals, linkage, relocations in data.
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

static int order[4], norder;
__attribute__((constructor)) static void first(void) { order[norder++] = 1; }
__attribute__((constructor)) static void second(void) { order[norder++] = 2; }

_Thread_local int tls_init = 40;
static _Thread_local int tls_zero;
static _Thread_local char tls_buf[32];
static volatile int vol = 3;
volatile struct { int a; volatile char b; long long c; } vs;
__attribute__((weak)) int weak_fn(int x) { return x + 1; }
__attribute__((weak)) int weak_data = 12;
extern int later;
int later = 55;
static const char *const names[] = { "alpha", "beta", "gamma", 0 };
static const char text[] = "some text";
static struct link { const struct link *next; const char *s; const int *p; intptr_t d; } chain[3] = {
    { &chain[1], text + 5, &later, 1 },
    { &chain[2], names[0] ? "lit" : "", 0, 2 },
    { &chain[0], &text[2], &order[3], (intptr_t)0x1234567812345678 },
};
int zeroed[1000];
__attribute__((aligned(64))) static char aligned_buf[100];
__attribute__((used)) static int kept = 9;
int _ZN3foo3barE = 4;
static int _R_local(int x) { return x - 1; }

static int next(void) {
    static int n = 100;
    return n++;
}
static void *thread(void *arg) {
    tls_init += (int)(intptr_t)arg;
    tls_zero = tls_init * 2;
    snprintf(tls_buf, sizeof tls_buf, "t%d", tls_zero);
    return (void *)(intptr_t)(tls_init * 1000 + tls_zero + (int)strlen(tls_buf));
}
__attribute__((noinline)) int vread(void) { return vol + vol * 10; }

int main(void) {
    printf("%d %d %d\n", norder, order[0], order[1]);
    void *r1, *r2;
    pthread_t a, b;
    pthread_create(&a, 0, thread, (void *)1);
    pthread_create(&b, 0, thread, (void *)2);
    pthread_join(a, &r1);
    pthread_join(b, &r2);
    printf("%ld %ld %d %d %zu\n", (long)(intptr_t)r1, (long)(intptr_t)r2, tls_init, tls_zero, strlen(tls_buf));
    vol = 4;
    vs.a = 5;
    vs.b = (char)(vs.a * 60);
    vs.c = vs.b + 1LL;
    vs.c++;
    printf("%d %d %d %lld\n", vread(), vs.a, vs.b, vs.c);
    printf("%d %d %d\n", weak_fn(4), weak_data, later);
    const struct link *l = &chain[0];
    for (int i = 0; i < 4; i++, l = l->next) printf("%s %d %llx;", l->s, l->p ? *l->p : -1, (unsigned long long)l->d);
    for (int i = 0; names[i]; i++) printf(" %s", names[i]);
    printf("\n");
    for (int i = 0; i < 1000; i += 111) zeroed[i] += i + next();
    long t = 0;
    for (int i = 0; i < 1000; i++) t += zeroed[i];
    printf("%ld %d %d %d %d\n", t, (int)((uintptr_t)aligned_buf % 64), kept, _ZN3foo3barE, _R_local(8));
    return next() - 100;
}
