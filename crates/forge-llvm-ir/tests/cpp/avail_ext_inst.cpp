#include "avail_ext.h"

template struct Box<int>;

Getter library_getter() { return &Box<int>::get; }

const void *library_add() {
    void (Box<int>::*add)(int) = &Box<int>::add;
    const void *p;
    __builtin_memcpy(&p, &add, sizeof p);
    return p;
}
