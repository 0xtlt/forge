#import <Foundation/Foundation.h>
#include <stdio.h>

static int live;
@interface Counter : NSObject
- (NSInteger)order:(Counter *)other;
@end

@implementation Counter
- (instancetype)init {
    if ((self = [super init])) ++live;
    return self;
}
- (NSInteger)order:(Counter *)other { return other ? 37 : 19; }
- (void)dealloc { --live; }
@end

static Counter *owner;
static __weak Counter *watch;

__attribute__((noinline))
NSInteger forward(Counter *a, Counter *b) {
    return [a order:b];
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
        printf("%ld %ld %ld\n", (long)forward(a, b), (long)forward(a, nil), (long)forward(nil, b));
        printf("%ld %ld\n", (long)precise(a, b), (long)escaped(a, b));
        printf("%ld %ld\n", (long)observe(a, b), (long)throwing(a, nil));
        owner = [Counter new];
        printf("%ld\n", (long)borrow(owner, b));
    }
    printf("live %d weak %d\n", live, watch != nil);
    return live != 0;
}
