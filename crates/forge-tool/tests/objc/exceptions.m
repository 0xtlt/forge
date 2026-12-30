#import <Foundation/Foundation.h>
static int dead;
@interface T : NSObject @end
@implementation T - (void)dealloc { dead++; } @end
@interface MyEx : NSException @end
@implementation MyEx @end
static void thrower(int k) {
  T *t __attribute__((unused)) = [T new];
  if (k == 1) @throw [NSException exceptionWithName:@"E1" reason:@"r1" userInfo:nil];
  if (k == 2) @throw [[MyEx alloc] initWithName:@"E2" reason:@"r2" userInfo:@{@"a":@1}];
  if (k == 3) @throw @"string";
  if (k == 4) [@[] objectAtIndex:3];
  if (k == 5) [NSException raise:@"E5" format:@"f %d", k];
}
static int f(int k) {
  int r = 0;
  @try { thrower(k); r = 1; }
  @catch (MyEx *e) { printf("my %s\n", e.reason.UTF8String); r = 2; }
  @catch (NSException *e) { printf("ns %s %s\n", e.name.UTF8String, e.reason.UTF8String); r = 3; }
  @catch (id o) { printf("id %s\n", [[o description] UTF8String]); r = 4; }
  @finally { printf("finally %d\n", k); }
  return r;
}
static int nested(void) {
  @try {
    @try { thrower(1); }
    @catch (NSException *e) { @throw; }
    @finally { puts("inner finally"); }
  } @catch (...) { puts("outer any"); return 9; }
  return 0;
}
static int syn(id o) { @synchronized(o) { @try { thrower(1); } @catch (NSString *s) { return 1; } @finally { puts("sf"); } } return 0; }
int main(void) {
  @autoreleasepool {
    for (int k = 0; k < 6; k++) printf("r %d\n", f(k));
    printf("%d\n", nested());
    @try { syn([T new]); } @catch (id e) { puts("sync threw"); }
  }
  printf("dead %d\n", dead);
  return 0;
}
