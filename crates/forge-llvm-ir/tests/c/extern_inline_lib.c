/* The definitions of the `extern inline` functions of extern_inline_use.c. */
int twice(int x) {
    return 2 * x;
}

int copy_asm(int x) {
    return x;
}

typedef int (*unary)(int);

unary library_twice(void) {
    return twice;
}

unary library_copy_asm(void) {
    return copy_asm;
}
