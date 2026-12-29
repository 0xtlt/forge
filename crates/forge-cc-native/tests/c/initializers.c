#include <stdio.h>
#include <stdint.h>

typedef struct { int x[2]; int n; } Item;
typedef struct { unsigned key; Item item; } Entry;
static Item s = { .x[0] = 77, 42 };
static Entry table[] = {
    [1].item.x[0] = 10, 11, 12, 13, 14, 15, 16, [4].key = 17
};
static double wide = (double)UINT64_MAX;
static double rounded = 16777217.0f;
static double math = (float)(14.0 / 8.0) - 0.125;
static int integral = (int)(-4.9);
static _Bool flag = 0.125;
static char text[] = {"ready"};

int main(void) {
    Item init = { .x = { 17, 18 }, .n = 19 };
    Entry entries[] = { 1, init, 2, 3, 4, 5 };
    int grid[3][2] = { 1, 2, [1][1] = 4, 5, 6 };
    printf("%d %d %d %.0f %.0f %.3f %d %d %s\n", s.x[0], s.x[1], s.n,
           wide, rounded, math, integral, flag, text);
    for (unsigned i = 0; i < sizeof table / sizeof table[0]; i++)
        printf("%u %d %d %d\n", table[i].key, table[i].item.x[0],
               table[i].item.x[1], table[i].item.n);
    for (unsigned i = 0; i < sizeof entries / sizeof entries[0]; i++)
        printf("%u %d %d %d\n", entries[i].key, entries[i].item.x[0],
               entries[i].item.x[1], entries[i].item.n);
    for (int i = 0; i < 3; i++)
        printf("%d %d\n", grid[i][0], grid[i][1]);
    return 0;
}
