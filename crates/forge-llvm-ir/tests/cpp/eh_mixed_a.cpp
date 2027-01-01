#include "eh_mixed.h"
#include <unistd.h>

namespace { struct Hidden { int a; }; }

void note(const char *what, int n) { std::printf("%s%d ", what, n); }

int throw_a(int k) {
    Guard g(1);
    switch (k) {
    case 1: throw Shared{k};
    case 2: throw SharedChild(k, "from a");
    case 3: throw KeyedSecond(k);
    case 4: throw Wrapped<int>{k};
    case 5: throw Wrapped<long>{k};
    case 6: throw Hidden{k};
    case 7: throw std::runtime_error("seven");
    case 8: throw k;
    }
    return k * 10;
}
int relay_a(int k) { Guard g(2); return with_cleanup(throw_b, k) + with_catch(throw_c, k); }
const char *hidden_a(int (*f)(int), int k) { try { f(k); return "none"; } catch (Hidden &) { return "hidden a"; } catch (...) { return "other"; } }

template <class F> void attempt(const char *name, int k, F f) {
    std::printf("%s(%d): ", name, k);
    try {
        std::printf("%d", f());
    } catch (const KeyedSecond &e) { std::printf("KeyedSecond %s %d", e.text.c_str(), e.value());
    } catch (const Keyed &e) { std::printf("Keyed %d", e.value());
    } catch (const SharedChild &e) { std::printf("SharedChild %s", e.text.c_str());
    } catch (const Shared &e) { std::printf("Shared %d", e.v);
    } catch (const Wrapped<long> &e) { std::printf("Wrapped<long> %ld", e.value);
    } catch (const std::exception &e) { std::printf("exception %s", e.what());
    } catch (int i) { std::printf("int %d", i);
    } catch (...) { std::printf("unknown"); }
    std::printf("\n");
}

int main() {
    alarm(60);
    int (*const throwers[])(int) = {throw_a, throw_b, throw_c, relay_a, relay_b, relay_c};
    for (int t = 0; t < 6; t++) {
        auto f = throwers[t];
        for (int k = 0; k <= 8; k++) {
            std::printf("%d ", t);
            attempt("plain", k, [&] { return f(k); });
            attempt("cleanup", k, [&] { return with_cleanup(f, k); });
            attempt("catch", k, [&] { return with_catch(f, k); });
            attempt("no_throw", k, [&] { return no_throw(f, k); });
            attempt("only", k, [&] { return only<Shared>(f, k) + only<Keyed>(f, k); });
            attempt("counter", k, [&] { return counter(f, k); });
            const char *a = hidden_a(f, k), *b = hidden_b(f, k);
            std::printf("%s, %s\n", a, b);
        }
    }
    // An exception kept, and thrown again by another file's function.
    static std::exception_ptr kept;
    try { throw_b(3); } catch (...) { kept = std::current_exception(); }
    attempt("kept", 3, [] { return only<Wrapped<int>>([](int) -> int { std::rethrow_exception(kept); }, 1); });
}
