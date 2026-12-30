#include <stdio.h>
struct Item {
    int a, b;
    union { unsigned u; unsigned char c[4]; } tag;
    signed int x:5;
    unsigned y:7;
};
static struct Item entries[9] = {
    [1 ... 5] = {.a=17, .b=39, .tag.u=0x12345678, .x=-4, .y=31},
    [3 ... 6].b = 77,
    [2 ... 4].tag.c[1] = 9,
    [5 ... 8].y = 81,
    [4].x = -2
};
static const char names[][6] = { [1 ... 3]="abc", [5 ... 7]="xyz" };
static int grid[4][7] = { [0 ... 2][1 ... 4] = -9, 3, 5, [3] = {2,1} };
int main(void) {
    for(int i=0;i<9;i++)
        printf("%d %d %u %d %u\n", entries[i].a, entries[i].b, entries[i].tag.u, entries[i].x, entries[i].y);
    for(int i=0;i<8;i++) printf("%s\n",names[i]);
    for(int i=0;i<4;i++) for(int j=0;j<7;j++) printf("%d ",grid[i][j]);
    return 0;
}
