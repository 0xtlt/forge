#include <stdio.h>

static unsigned factors[13], data[13][37], result[37];

#define REDUCE(count) do { \
    for (unsigned j = 0; j < count; j++) { \
        unsigned total = 0; \
        for (int k = 0; k < 13; ++k) { \
            total -= data[k][j] * factors[k]; \
        } \
        result[j] = total; \
    } \
    for (unsigned j = 0; j < 37; ++j) printf("%x ", result[j]); \
    putchar('\n'); \
} while (0)

int main(void) {
    for (unsigned i = 0; i < 13; ++i) {
        factors[i] = i * 19u + 2;
        for (unsigned j = 0; j < 37; ++j)
            data[i][j] = i * 31 + j;
    }
    REDUCE(4);
    REDUCE(8);
    REDUCE(16);
    REDUCE(19);
    REDUCE(32);
    REDUCE(37);
    /* If the output aliases coefficients, batching changes the answer. */
    for (unsigned j = 0; j < 12; ++j) {
        unsigned sum = 0;
        for (unsigned k = 0; k < 13; k++)
            sum += factors[k] * data[k][j];
        factors[j] = sum;
    }
    for (unsigned i = 0; i < 13; ++i)
        printf("%u\n", factors[i]);
    return 0;
}
