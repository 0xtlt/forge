// An object that a method returns and its caller drops ends right there, and
// not with the autorelease pool, if the runtime sees one call after the other.
#import <Foundation/Foundation.h>
static int alive, most, weird;
@interface Item : NSObject { @public long value; } @end
@implementation Item
- (instancetype)init { if ((self = [super init]) && ++alive > most) most = alive; return self; }
- (void)dealloc { alive--; weird += value < 0; }
@end
@interface Source : NSObject
@property (nonatomic, strong) Source *other;
- (Item *)item:(long)value;
@end
@implementation Source
- (Item *)item:(long)value { Item *i = [Item new]; i->value = value; return i; }
@end
__attribute__((noinline)) static long mix(long x) { return x * 31 + alive; }

// More values than registers, so some move at each call.
__attribute__((noinline)) static long crowded(Source *s, long n, const long *a) {
  long v[12], sum = 0;
  for (int k = 0; k < 12; k++) v[k] = a[k & 3] * (k + n);
  long p = v[0], q = v[1], r = v[2], t = v[3], u = v[4], w = v[5], x = v[6], y = v[7], z = v[8], e = v[9], f = v[10], g = v[11];
  for (long i = 0; i < n; i++) {
    { Item *one = [s item:p + i]; sum += mix(one->value ^ q); }
    p += r * i; q ^= t + sum;
    { Item *two = [s.other item:q & 1023]; sum += mix(two->value + u); }
    r -= w; t += x ^ i; u += y; w ^= z + sum;
    [s item:r & 7];
    x += e; y -= f; z ^= g; e += i; f ^= sum; g += p;
    printf("%ld %d\n", sum, alive);
  }
  return sum + p + q + r + t + u + w + x + y + z + e + f + g;
}

// Every call has a cleanup here: the two calls are in different blocks.
__attribute__((noinline)) static long guarded(Source *s, long n) {
  __block long sum = 0;
  __block Item *last = nil;
  for (long i = 0; i < n; i++) {
    void (^add)(Item *) = ^(Item *it) { sum += it->value; last = it; };
    @try {
      add([s item:i]);
      if (i == 3) @throw [NSException exceptionWithName:@"three" reason:nil userInfo:nil];
      add([s.other item:i * 2]);
    } @catch (NSException *e) { sum += 1000; }
    printf("%ld %d\n", sum, alive);
  }
  return sum + last->value;
}

// A method that returns what another one returned.
static Item *pass(Source *s, long v) { return [s item:v]; }
__attribute__((noinline)) static Item *outer(Source *s, long v) { return v & 1 ? pass(s, v) : [s.other item:v]; }

int main(void) {
  @autoreleasepool {
    Source *s = [Source new];
    s.other = [Source new];
    const long a[4] = {3, 1, 4, 1};
    printf("%ld\n", crowded(s, 6, a));
    printf("%ld\n", guarded(s, 6));
    for (long i = 0; i < 4; i++) printf("%ld %d\n", outer(s, i)->value, alive);
    printf("alive %d most %d\n", alive, most);
  }
  printf("alive %d weird %d\n", alive, weird);
  return alive;
}
