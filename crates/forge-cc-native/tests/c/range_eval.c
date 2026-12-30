struct Pair { int x,y; };
int main(void) {
    int a = 1, b = 4, c = 2;
    struct Pair p[8] = {
        [4 ... 7] = { .x=a++, .y=b++ },
        [1 ... 3].x = c++,
        [6] = { -1, -2 }
    };
    if (a != 2 || b != 5 || c != 3) return 1;
    for (int i=0; i!=8; ++i) {
        int x = i == 6 ? -1 : i == 0 ? 0 : i < 4 ? 2 : 1;
        int y = i == 6 ? -2 : i < 4 ? 0 : 4;
        if (p[i].x != x || p[i].y != y) return 2;
    }
    int k = 7;
    int m[3][4] = { [0 ... 1][2 ... 3] = k++, 9 };
    if (k != 8 || m[0][2] != 7 || m[1][3] != 7 || m[2][0] != 9) return 3;
    return 0;
}
