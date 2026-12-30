// Exception specifications: filters (C++14), `noexcept`, what terminates, and
// the exceptions that pass. Each case that ends the program runs in a child.
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <stdexcept>
#include <sys/wait.h>
#include <unistd.h>

#define NOINLINE __attribute__((noinline))
#define ALWAYS __attribute__((always_inline)) inline

struct Guard { int n; ~Guard() { std::printf("~%d\n", n); } };
struct Base { virtual ~Base() {} };
struct Derived : Base {};

NOINLINE void fling(int k) {
    if (k == 1) throw 1;
    if (k == 2) throw Derived();
    if (k == 3) throw std::bad_exception();
    if (k == 4) throw 2.5;
    if (k == 5) throw std::runtime_error("five");
}

NOINLINE void nothing(int k) throw() { Guard g{1}; fling(k); }
NOINLINE void only_int(int k) throw(int) { Guard g{2}; fling(k); }
NOINLINE void two(int k) throw(Base, const char *) { fling(k); }
NOINLINE void with_bad(int k) throw(int, std::bad_exception) { Guard g{3}; fling(k); }
ALWAYS void inlined(int k) throw(int, Base) { Guard g{4}; fling(k); }
// The filter of `inlined` comes before the handlers of its caller.
NOINLINE int catcher(int k) { try { inlined(k); } catch (Base &) { return 1; } catch (double) { return 2; } return 0; }
NOINLINE void safe(int k) noexcept { Guard g{5}; fling(k); }
NOINLINE void swallows(int k) noexcept { try { fling(k); } catch (...) { std::puts("swallowed"); } }
ALWAYS void safe_inlined(int k) noexcept { fling(k); }
NOINLINE void around(int k) { Guard g{6}; try { safe_inlined(k); } catch (...) { std::puts("never"); } }
struct Dtor { int k; ~Dtor() { fling(k); } };
NOINLINE void destructor(int k) { Dtor d{k}; std::puts("body"); }
NOINLINE void twice(int k) { struct T { int k; ~T() noexcept(false) { fling(k); } } t{k}; fling(1); }
NOINLINE void rethrow_nothing(int k) { if (k) throw; }
NOINLINE void from_handler(int k) { try { fling(5); } catch (std::exception &) { Guard g{7}; fling(k); std::puts("handled"); } }
NOINLINE void uncaught(int k) { Guard g{8}; fling(k); }

static void on_terminate() { std::puts("terminate"); std::fflush(stdout); _exit(3); }
static void on_unexpected() { std::puts("unexpected"); throw 7; }
static void on_unexpected_bad() { std::puts("unexpected, rethrown"); throw; }

static void child(const char *name, void (*f)(int), int k, std::unexpected_handler h = nullptr) {
    std::printf("%s(%d)\n", name, k);
    std::fflush(stdout);
    pid_t pid = fork();
    if (pid == 0) {
        std::set_terminate(on_terminate);
        if (h) std::set_unexpected(h);
        try { f(k); } catch (int i) { std::printf("int %d\n", i); } catch (Base &) { std::puts("Base"); } catch (std::bad_exception &) { std::puts("bad_exception"); } catch (std::exception &e) { std::puts(e.what()); } catch (double) { std::puts("double"); }
        std::fflush(stdout);
        _exit(0);
    }
    int status = 0;
    waitpid(pid, &status, 0);
    std::printf("-> %d\n", WIFEXITED(status) ? WEXITSTATUS(status) : -WTERMSIG(status));
}

static void call_catcher(int k) { std::printf("catcher %d\n", catcher(k)); }
static void call_uncaught(int k) noexcept { uncaught(k); }

int main() {
    alarm(60);
#define CASE(f, ...) child(#f, f, __VA_ARGS__)
    for (int k = 0; k <= 5; k++) {
        CASE(nothing, k);
        CASE(only_int, k);
        CASE(only_int, k, on_unexpected);
        CASE(only_int, k, on_unexpected_bad);
        CASE(two, k);
        CASE(with_bad, k, on_unexpected_bad);
        CASE(call_catcher, k);
        CASE(safe, k);
        CASE(swallows, k);
        CASE(around, k);
        CASE(destructor, k);
        CASE(twice, k);
        CASE(from_handler, k);
        CASE(call_uncaught, k);
    }
    CASE(rethrow_nothing, 0);
    CASE(rethrow_nothing, 1);
}
