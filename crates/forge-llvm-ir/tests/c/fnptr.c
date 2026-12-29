// Function pointers: identity of functions with the same body, callbacks, tables.
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define NOINLINE __attribute__((noinline))
NOINLINE int twin_a(int x) { return x * 3 + 1; }
NOINLINE int twin_b(int x) { return x * 3 + 1; }
static int twin_c(int x) { return x * 3 + 1; }
static int twin_d(int x) { return x * 3 + 1; }
static void destroy_transient(void *p) { (void)p; }
static void destroy_static(void *p) { (void)p; }
typedef int (*op)(int);
typedef void (*dtor)(void *);

NOINLINE const char *kind(dtor d) { return d == destroy_static ? "static" : d == destroy_transient ? "transient" : "other"; }
NOINLINE int same(op a, op b) { return a == b; }

static int add(int a, int b) { return a + b; }
static int sub(int a, int b) { return a - b; }
static int mul(int a, int b) { return a * b; }
static int (*const ops[])(int, int) = { add, sub, mul, 0 };

struct rec { char name[12]; int key; double w; };
static int by_key(const void *a, const void *b) {
    int x = ((const struct rec *)a)->key, y = ((const struct rec *)b)->key;
    return (x > y) - (x < y);
}
static int by_name(const void *a, const void *b) { return strcmp(((const struct rec *)a)->name, ((const struct rec *)b)->name); }
static int by_u64(const void *a, const void *b) {
    uint64_t x = *(const uint64_t *)a, y = *(const uint64_t *)b;
    return x < y ? -1 : x > y;
}

typedef struct node { struct node *l, *r; int v; } node;
static node *insert(node *n, int v) {
    if (!n) {
        n = calloc(1, sizeof *n);
        n->v = v;
        return n;
    }
    if (v < n->v) n->l = insert(n->l, v);
    else if (v > n->v) n->r = insert(n->r, v);
    return n;
}
static void walk(node *n, void (*visit)(int, void *), void *ctx) {
    if (!n) return;
    walk(n->l, visit, ctx);
    visit(n->v, ctx);
    walk(n->r, visit, ctx);
    free(n);
}
static void visit_hash(int v, void *ctx) { *(uint32_t *)ctx = *(uint32_t *)ctx * 31 + (uint32_t)v; }

int main(void) {
    printf("%d %d %d %d\n", same(twin_a, twin_b), same(twin_c, twin_d), same(twin_a, twin_a), same(twin_a, twin_c));
    printf("%d %d\n", twin_a(5) == twin_b(5), twin_c(6) + twin_d(7));
    printf("%s %s %s\n", kind(destroy_static), kind(destroy_transient), kind(free));
    for (int i = 0; ops[i]; i++) printf("%d ", ops[i](12, 5));
    printf("\n");
    struct rec r[50];
    uint32_t s = 7;
    for (int i = 0; i < 50; i++) {
        s = s * 1103515245u + 12345u;
        snprintf(r[i].name, sizeof r[i].name, "n%u", s % 1000);
        r[i].key = (int)(s >> 8) - 4000000;
        r[i].w = s / 3.0;
    }
    qsort(r, 50, sizeof r[0], by_key);
    for (int i = 0; i < 50; i += 7) printf("%s %d %.2f\n", r[i].name, r[i].key, r[i].w);
    qsort(r, 50, sizeof r[0], by_name);
    for (int i = 0; i < 50; i += 9) printf("%s %d\n", r[i].name, r[i].key);
    uint64_t k[33];
    for (int i = 0; i < 33; i++) k[i] = (uint64_t)(i * 7919) % 101 * 0x100000001ULL;
    qsort(k, 33, sizeof k[0], by_u64);
    uint64_t want = k[20];
    uint64_t *hit = bsearch(&want, k, 33, sizeof k[0], by_u64);
    printf("%d %llx\n", hit != NULL && *hit == want, (unsigned long long)k[32]);
    node *root = 0;
    for (int i = 0; i < 300; i++) root = insert(root, i * 7919 % 1009);
    uint32_t h = 1;
    walk(root, visit_hash, &h);
    printf("%u\n", h);
    return 0;
}
