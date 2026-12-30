#include <stdio.h>
#include <stddef.h>

typedef int (*action)(int);
static int add(int x) { return x + 7; }
static int sub(int x) { return x - 11; }
static action ops[] = { add, &sub };
static int data[] = { 11, 13, 17, 19 };
static int *tail = &data[2];
static const char *names[] = { "zero", "one", "two" };
static int dot(const int (*restrict p)[3], int n) {
    int t = 0;
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < 3; j++)
            t += p[i][j] * (j + 1);
    return t;
}

int main(void) {
    int grid[2][3] = { {1, 2, 3}, {4, [2] = 9} };
    int x = 0, i = -1;
    int *p = data;
    do {
        switch (i) {
            case -1: x += 2;
            case 0: x += 3; break;
            case 3: ++i; continue;
            case 5: goto done;
            default: x += (*ops[i & 1])(i); break;
        }
        ++i;
    } while (i < 9);
done:
    while (p != tail) x += *p++;
    int k = 0;
again:
    if (++k < 3) goto again;
    printf("%d %d %td %d %s %d\n", x, dot(grid, 2), p - data,
           *(tail + 1), names[k - 1], i);
    return x & 15;
}
