#include <stdio.h>
static unsigned char flag = 4;
static int data[16];
static int *pos = data;
int main(void) {
    int a = __atomic_test_and_set(&flag, __ATOMIC_ACQUIRE);
    __atomic_clear(&flag, __ATOMIC_RELEASE);
    int b = __atomic_test_and_set(&flag, __ATOMIC_ACQ_REL);
    int *old = __atomic_fetch_add(&pos, sizeof(int) * 2, __ATOMIC_RELAXED);
    int *now = __atomic_sub_fetch(&pos, sizeof(int), __ATOMIC_SEQ_CST);
    printf("%d %d %d %ld %ld %ld\n", a,b,flag,(long)(old-data),(long)(now-data),(long)(pos-data));
    return 0;
}
