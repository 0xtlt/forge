#import <Foundation/Foundation.h>
#import <objc/runtime.h>
#import <objc/message.h>
@protocol Shape <NSObject> @required - (double)area; @optional - (NSString *)label; @property (readonly) int sides; @end
@interface Base : NSObject @property (nonatomic) BOOL flag; @property (nonatomic, weak) id owner; + (instancetype)make; @end
@interface Sq : Base <Shape, NSCopying> { __strong NSString *_s[2]; } @property (nonatomic) double w; @end
@interface Base () @property (nonatomic, strong) NSDictionary *dict; @end
static int loads;
@implementation Base
+ (void)load { loads++; } + (void)initialize { if (self == [Base class]) printf("init Base\n"); }
+ (instancetype)make { return [self new]; }
- (void)dealloc { printf("dealloc %s\n", class_getName([self class])); }
@end
@implementation Sq
- (double)area { return _w * _w; } - (int)sides { return 4; }
- (id)copyWithZone:(NSZone *)z { Sq *s = [[[self class] allocWithZone:z] init]; s.w = _w; return s; }
- (BOOL)respondsToSelector:(SEL)s { return [super respondsToSelector:s]; }
@end
@interface NSString (Rev) - (NSString *)rev; @end
@implementation NSString (Rev)
+ (void)load { loads += 10; }
- (NSString *)rev { NSMutableString *m = [NSMutableString string]; for (NSInteger i = self.length - 1; i >= 0; i--) [m appendFormat:@"%C", [self characterAtIndex:i]]; return m; } @end
typedef NS_ENUM(NSInteger, Color) { Red, Green };
static NSString *const kKey = @"key"; NSString *gName = @"global é 漢";
__attribute__((objc_direct_members)) @interface D : NSObject - (int)direct:(int)x; @end
@implementation D - (int)direct:(int)x { return x * 7; } @end
@implementation NSObject (Generic) - (id)lazy { static dispatch_once_t once; static id v; dispatch_once(&once, ^{ v = @[@1, @2.5, @YES, @'c']; }); return v; } @end
static id maybe(int k) { if (k & 1) return @(k); return nil; }
int main(int argc, char **argv) { @autoreleasepool {
  printf("loads %d\n", loads);
  __weak Sq *weak; { Sq *s = [Sq make]; s.w = 1.5 * argc; weak = s; s.dict = @{kKey: @[@1, @"two"], @"n": [NSNull null]}; s.owner = s;
    printf("%g %d %d %s\n", s.area, s.sides, [s respondsToSelector:@selector(label)], [[s.dict description] UTF8String]);
    Sq *c = [s copy]; printf("%g %d\n", c.w, [c conformsToProtocol:@protocol(Shape)]); }
  printf("weak %d\n", weak == nil);
  printf("%s %s\n", [[@"héllo" rev] UTF8String], [gName UTF8String]);
  printf("%d %s\n", [[D new] direct:argc + 5], [[[[D new] performSelector:@selector(lazy)] description] UTF8String]);
  SEL sel = NSSelectorFromString(@"uppercaseString"); id (*f)(id, SEL) = (id (*)(id, SEL))objc_msgSend; printf("%s\n", [f(@"abc", sel) UTF8String]);
  id t = nil; for (int i = 0; i < 6; i++) { id m = maybe(i); if (m) t = m; } printf("%d\n", [t intValue]);
  for (NSNumber *n in @[@3, @1, @2]) { if ([n intValue] == 1) continue; printf("e%d ", [n intValue]); } printf("\n");
  NSArray *sorted = [@[@3, @1, @2] sortedArrayUsingComparator:^NSComparisonResult(id a, id b) { return [a compare:b]; }]; printf("%s\n", [[sorted componentsJoinedByString:@","] UTF8String]);
  NSError *err = nil; [NSString stringWithContentsOfFile:@"/nope" encoding:NSUTF8StringEncoding error:&err]; printf("%ld\n", (long)err.code);
  @synchronized(gName) { printf("sync\n"); }
  if (@available(macOS 11.0, *)) printf("avail\n");
  NSRange r = [@"abcdef" rangeOfString:@"cd"]; printf("%lu %lu\n", (unsigned long)r.location, (unsigned long)r.length);
  unsigned n; Method *ms = class_copyMethodList([Sq class], &n); NSMutableArray *names = [NSMutableArray array]; for (unsigned i = 0; i < n; i++) [names addObject:[NSString stringWithFormat:@"%s %s", sel_getName(method_getName(ms[i])), method_getTypeEncoding(ms[i])]]; free(ms);
  for (NSString *x in [names sortedArrayUsingSelector:@selector(compare:)]) printf("%s\n", x.UTF8String);
  } return 0; }
