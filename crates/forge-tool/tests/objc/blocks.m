#import <Foundation/Foundation.h>
typedef int (^Adder)(int);
static int dead;
@interface Holder : NSObject @property(copy) Adder adder; @end
@implementation Holder - (void)dealloc { dead++; } @end
static Adder make(int n) { return ^(int x) { return x + n; }; }
static void run(void (^b)(void)) { b(); }
typedef struct { double x, y, z; } P3;
typedef P3 (^Mk)(double);
int main(void) {
  @autoreleasepool {
    Adder a = make(5);
    __block int total = 0;
    __block NSMutableString *str = [NSMutableString string];
    for (int i = 0; i < 10; i++) run(^{ total += a(i); [str appendFormat:@"%d,", i]; });
    printf("%d %s\n", total, str.UTF8String);
    Holder *h = [Holder new];
    __weak Holder *w = h;
    h.adder = ^(int x) { Holder *s = w; return s ? x * 2 : -1; };
    printf("%d\n", h.adder(21));
    dispatch_queue_t q = dispatch_queue_create("q", DISPATCH_QUEUE_SERIAL);
    dispatch_semaphore_t sem = dispatch_semaphore_create(0);
    __block long sum = 0;
    for (int i = 0; i < 100; i++) dispatch_async(q, ^{ sum += i; if (i == 99) dispatch_semaphore_signal(sem); });
    dispatch_semaphore_wait(sem, DISPATCH_TIME_FOREVER);
    printf("%ld\n", sum);
    Mk mk = ^(double d) { return (P3){d, d + 1, d + total}; };
    P3 p = mk(2);
    printf("%g %g %g\n", p.x, p.y, p.z);
    int (^fact)(int);
    __block __weak int (^wf)(int);
    wf = fact = ^(int n) { return n < 2 ? 1 : n * wf(n - 1); };
    printf("%d\n", fact(6));
    [@[ @1, @2, @3 ] enumerateObjectsUsingBlock:^(NSNumber *o, NSUInteger i, BOOL *stop) { printf("%d ", o.intValue); if (i == 1) *stop = YES; }];
    puts("");
  }
  printf("dead %d\n", dead);
  return dead != 1;
}
