#include "eh_mixed.h"

namespace { struct Private { int b; }; }

Keyed::~Keyed() {}
int Keyed::value() const { return k; }

int throw_b(int k) {
    Guard g(3);
    try {
        return throw_a(k) + 1;
    } catch (Wrapped<int> &w) {
        w.value += 50;
        throw;
    } catch (const std::runtime_error &e) {
        throw SharedChild(k, e.what());
    } catch (int) {
        throw Private{k};
    }
}
int relay_b(int k) { Guard g(4); int r = only<Keyed>(throw_c, k); return r + with_cleanup(throw_a, k); }
const char *hidden_b(int (*f)(int), int k) { try { f(k); return "none"; } catch (Private &) { return "hidden b"; } catch (...) { return "other"; } }
