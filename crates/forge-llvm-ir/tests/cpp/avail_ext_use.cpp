// Calls of members another object instantiates: inlined, with the catch
// around them, and their addresses, which must be the other object's.
#include <cstdio>
#include "avail_ext.h"

static int total(int n) {
    Box<int> b{0};
    int caught = 0;
    for (int i = -n; i < n; ++i) {
        Box<int> c{i};
        try {
            b.add(c.get());
        } catch (const std::range_error &e) {
            ++caught;
        }
    }
    return b.get() * 1000 + caught;
}

int main() {
    std::printf("%d\n", total(50));
    Getter mine = &Box<int>::get;
    void (Box<int>::*add)(int) = &Box<int>::add;
    const void *p;
    __builtin_memcpy(&p, &add, sizeof p);
    std::printf("same getter: %d, same add: %d\n", mine == library_getter(), p == library_add());
    return 0;
}
