#include <stdio.h>
#if !__has_builtin(__builtin_expect_with_probability)
#error missing probability builtin
#endif
int f(int x, int b) {
    long v=__builtin_expect_with_probability(x++,b++,0.85);
    int h=__builtin_expect_with_probability(x==4,0,1.0/8.0)?7:9;
    int k=__builtin_expect_with_probability(x>7,1,1)?2:3;
    return v+4*x+11*b+13*h+17*k;
}
int main(void) {
    for(int i=-3;i<=11;i++)printf("%d ",f(i,i%3));
    return 0;
}
