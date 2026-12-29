#import <Foundation/Foundation.h>
static int live;
static int deallocs;

@protocol Shape <NSObject>
- (double)area;
@optional
- (NSString *)nickname;
@property(readonly) NSString *label;
@end

@interface Base : NSObject <Shape> {
  @protected int _tag;
}
@property(nonatomic, strong) NSString *name;
@property(nonatomic, copy) NSArray<NSNumber *> *values;
@property(nonatomic, weak) Base *parent;
@property(atomic, strong) NSMutableDictionary *info;
@property(class, readonly) int liveCount;
@property(nonatomic) struct CGThing { double a, b, c, d; } thing;
- (instancetype)initWithName:(NSString *)name;
+ (instancetype)make:(NSString *)name;
@end

@implementation Base
+ (void)load { puts("load"); }
+ (void)initialize { if (self == [Base class]) live = 0; }
+ (int)liveCount { return live; }
- (instancetype)initWithName:(NSString *)name {
  if ((self = [super init])) { _name = name; _tag = 7; live++; _info = [NSMutableDictionary new]; }
  return self;
}
+ (instancetype)make:(NSString *)name { return [[self alloc] initWithName:name]; }
- (void)dealloc { live--; deallocs++; }
- (double)area { return 0; }
- (NSString *)label { return [NSString stringWithFormat:@"%@#%d", self.name, _tag]; }
@end

@interface Square : Base
@property double side;
@end
@implementation Square
- (double)area { return self.side * self.side + [super area]; }
- (NSString *)nickname { return @"carré"; }
@end

@interface Square (Extra)
- (double)perimeter;
@end
@implementation Square (Extra)
- (double)perimeter { return 4 * self.side; }
@end

@interface NSString (Twice)
- (NSString *)twice;
@end
@implementation NSString (Twice)
- (NSString *)twice { return [self stringByAppendingString:self]; }
@end

int main(int argc, char **argv) {
  @autoreleasepool {
    NSMutableArray *all = [NSMutableArray array];
    for (int i = 0; i < 5; i++) {
      Square *s = [Square make:[NSString stringWithFormat:@"sq%d", i]];
      s.side = i + 0.5;
      s.values = @[ @(i), @(i * 2), @YES ];
      s.info[@"k"] = @{ @"i" : @(i), @"s" : [@"ab" twice] };
      s.thing = (struct CGThing){i, 2, 3, 4};
      if (all.count) s.parent = all.lastObject;
      [all addObject:s];
    }
    double total = 0;
    for (Square *s in all) {
      total += s.area + s.perimeter + s.thing.a;
      printf("%s %s %g %s\n", s.label.UTF8String, s.nickname.UTF8String, s.area, [[s.info description] UTF8String]);
      if ([s respondsToSelector:@selector(nickname)] && [s conformsToProtocol:@protocol(Shape)]) printf("conforms %s\n", s.parent.name.UTF8String ?: "none");
    }
    printf("total %g live %d\n", total, Base.liveCount);
    NSArray *sorted = [all sortedArrayUsingComparator:^NSComparisonResult(Square *a, Square *b) { return a.side < b.side ? NSOrderedDescending : NSOrderedAscending; }];
    printf("first %s\n", [[sorted.firstObject name] UTF8String]);
    Class c = NSClassFromString(@"Square");
    printf("class %s super %s\n", [NSStringFromClass(c) UTF8String], [NSStringFromClass([c superclass]) UTF8String]);
  }
  printf("live %d deallocs %d\n", live, deallocs);
  return live != 0;
}
