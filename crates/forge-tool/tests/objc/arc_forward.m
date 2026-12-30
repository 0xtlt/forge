#import <Foundation/Foundation.h>
#include <stdio.h>

static int live;
@interface Counter : NSObject
- (NSInteger)order:(Counter *)other;
- (BOOL)test:(Counter *)b error:(NSError **)error count:(NSInteger)n other:(Counter *)other context:(void *)context;
- (BOOL)take:(Counter * __attribute__((ns_consumed)))b;
@end

@implementation Counter
- (instancetype)init {
    if ((self = [super init])) ++live;
    return self;
}
- (NSInteger)order:(Counter *)other { return other ? 37 : 19; }
- (BOOL)test:(Counter *)b error:(NSError **)error count:(NSInteger)n other:(Counter *)other context:(void *)context {
    return b && n == 9 && !other && !error && !context;
}
- (BOOL)take:(Counter * __attribute__((ns_consumed)))b { return b != nil; }
- (void)dealloc { --live; }
@end

static Counter *owner;
static __weak Counter *watch;

__attribute__((noinline))
NSInteger forward(Counter *a, Counter *b) {
    return [a order:b];
}

__attribute__((noinline))
BOOL forwardBool(Counter *a, Counter *b, NSInteger n) {
    return [a test:b error:NULL count:n other:nil context:NULL];
}

__attribute__((noinline))
BOOL consumed(Counter *a, Counter *b) {
    return [a take:b];
}

__attribute__((noinline))
NSInteger precise(Counter *a, Counter *b) {
    __attribute__((objc_precise_lifetime)) Counter *held = a;
    return [held order:b];
}

__attribute__((noinline))
NSInteger escaped(Counter *a, Counter *b) {
    owner = b;
    return [a order:b];
}

__attribute__((noinline))
NSInteger observe(Counter *a, Counter *b) {
    watch = a;
    return [watch order:b];
}

__attribute__((noinline))
static void dropOwner(void) { owner = nil; }

__attribute__((noinline))
NSInteger borrow(Counter *a, Counter *b) {
    dropOwner();
    return [a order:b];
}

__attribute__((noinline))
NSInteger throwing(Counter *a, Counter *b) {
    @try {
        if (!b) @throw a;
        return [a order:b];
    } @catch (Counter *caught) {
        return [caught order:nil];
    }
}

int main(void) {
    @autoreleasepool {
        Counter *a = [Counter new], *b = [Counter new];
        if (!forwardBool(a, b, 9) || forwardBool(a, nil, 9) || forwardBool(nil, b, 9)) return 2;
        if (!consumed(a, b) || consumed(a, nil)) return 3;
        printf("%ld %ld %ld\n", (long)forward(a, b), (long)forward(a, nil), (long)forward(nil, b));
        printf("%ld %ld\n", (long)precise(a, b), (long)escaped(a, b));
        printf("%ld %ld\n", (long)observe(a, b), (long)throwing(a, nil));
        owner = [Counter new];
        printf("%ld\n", (long)borrow(owner, b));
    }
    printf("live %d weak %d\n", live, watch != nil);
    return live != 0;
}
