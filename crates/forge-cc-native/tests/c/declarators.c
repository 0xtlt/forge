typedef int T;
struct Q { int (T); int (*call)(int); unsigned : 2; };

static int plus(int x) { return x + 1; }
static double twice(double d) { return d * 2; }
static double on(double(double), int k);
static double on(double cb(double), int k) { return cb(k); }
static int ignored(int(int)) { return 0; }
static int keep(int, int (*)(int), struct Q, int last) { return last; }
static int apply(int (__attribute__((unused)) *x),
                 int (* __attribute__((unused)) cb)(int)) {
    return cb(*x);
}
static int forward();
static int invoke(int n) { return forward(n, 2.0f); }
static int forward(int n, double d) { return n + (int)d; }

int main(void) {
    struct Q q = { .T = 23, .call = plus };
    if (apply(&q.T, q.call) != 24 || ignored(plus)) return 1;
    if (keep(11, plus, q, 19) != 19 || on(twice, 3) != 6) return 2;
    return invoke(40) != 42;
}
