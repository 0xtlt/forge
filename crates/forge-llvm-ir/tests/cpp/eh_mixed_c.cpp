#include "eh_mixed.h"

KeyedSecond::KeyedSecond(int n) : SharedChild(n, "second") { k = n * 2; }
int KeyedSecond::value() const { return k + v; }

int throw_c(int k) {
    struct Last { int k; ~Last() { note("last", no_throw(throw_a, k)); } } last{k % 3 + 1};
    return with_catch(throw_b, k) + 5;
}
int relay_c(int k) {
    Guard g(5);
    try { return with_cleanup(relay_a, k) + with_cleanup(relay_b, k); } catch (SharedChild &s) { s.text += " relayed"; throw; }
}
