#include <stdint.h>
typedef struct { uint64_t sum; double mix; } Pair;
Pair c_sysv(uint64_t a,uint64_t b,uint64_t c,uint64_t d,uint64_t e,uint64_t f,uint64_t g,uint64_t h,double x,double y) {
  return (Pair){a+b*2+c*3+d*4+e*5+f*6+g*7+h*8, x*2+y};
}
extern Pair rust_sysv(uint64_t,uint64_t,uint64_t,uint64_t,uint64_t,uint64_t,uint64_t,uint64_t,double,double);
Pair c_invoke_rust(void) { return rust_sysv(1,2,3,4,5,6,7,8,1.25,2.5); }

#include <stdlib.h>

typedef struct { unsigned char v[19]; } Odd;
typedef struct __attribute__((aligned(64))) { uint64_t v[8]; } Aligned;
typedef struct { uint64_t v[49]; } Large;
typedef struct { uint64_t x, y; } Two;
extern uint64_t rust_stack(uint64_t, Odd, Aligned, Large, uint64_t, double);
extern uint64_t rust_crowded(uint64_t,uint64_t,uint64_t,uint64_t,uint64_t,Two,uint64_t);
__attribute__((noinline))
uint64_t c_stack(uint64_t first, Odd odd, Aligned aligned, Large large, uint64_t tail, double flag) {
    if ((uintptr_t)&aligned % 64) abort();
    uint64_t result = first + odd.v[0] + odd.v[18] + aligned.v[7] + large.v[48] + tail + (uint64_t)flag;
    *(volatile unsigned char *)&odd.v[18] = 233;
    *(volatile uint64_t *)&large.v[48] = 331;
    return result;
}
uint64_t c_crowded(uint64_t a,uint64_t b,uint64_t c,uint64_t d,uint64_t e,Two p,uint64_t tail) {
    return a+2*b+3*c+4*d+5*e+6*p.x+7*p.y+8*tail;
}
uint64_t c_to_rust(void) {
    Odd odd = {.v = {[0]=3,[18]=5}};
    Aligned aligned = {.v = {[7]=7}};
    Large large = {.v = {[48]=11}};
    return rust_stack(2,odd,aligned,large,13,17.0) + rust_crowded(1,2,3,4,5,(Two){6,7},8);
}
