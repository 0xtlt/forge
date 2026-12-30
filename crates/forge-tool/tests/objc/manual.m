#import <Foundation/Foundation.h>
static int live;
@interface Node : NSObject { @public NSString *name; Node *next; int n; }
@property (nonatomic, retain) NSMutableArray *items;
@property (nonatomic, copy) NSString *title;
@property (atomic, assign) long count;
@property (class, nonatomic, readonly) int total;
- (id)initWithName:(NSString *)s;
@end
@implementation Node
@synthesize items = _items, title = _title, count = _count;
+ (int)total { return live; }
- (id)initWithName:(NSString *)s { if ((self = [super init])) { name = [s retain]; n = 3; _items = [[NSMutableArray alloc] init]; live++; } return self; }
- (void)dealloc { live--; [name release]; [_items release]; [_title release]; [next release]; [super dealloc]; }
- (NSString *)description { return [NSString stringWithFormat:@"<%@ %d %ld %@>", name, n, _count, _title]; }
@end
static Node *make(int i) { return [[[Node alloc] initWithName:[NSString stringWithFormat:@"n%d", i]] autorelease]; }
int main(void) {
  NSAutoreleasePool *pool = [[NSAutoreleasePool alloc] init];
  Node *head = nil;
  for (int i = 0; i < 5; i++) { Node *x = make(i); [x.items addObject:@(i)]; x.title = [NSString stringWithFormat:@"t%d", i * i]; x.count = i; x->next = [head retain]; head = x; }
  for (Node *p = head; p; p = p->next) printf("%s %lu\n", [[p description] UTF8String], (unsigned long)[p.items count]);
  __block int sum = 0;
  void (^b)(int) = [[^(int v) { sum += v + (int)head.count; } copy] autorelease];
  for (int i = 0; i < 4; i++) b(i);
  printf("%d live %d\n", sum, Node.total);
  @synchronized(head) { sum++; }
  struct S { int a; float f; } s = {1, 2.5f}; NSValue *v = [NSValue valueWithBytes:&s objCType:@encode(struct S)]; struct S t; [v getValue:&t]; printf("%d %g %s\n", t.a, t.f, [v objCType]);
  NSRect r = NSMakeRect(1, 2, 3, 4); NSRect q = [[NSValue valueWithRect:r] rectValue]; printf("%g\n", q.size.width + q.origin.y);
  long double big = [[NSNumber numberWithDouble:2.5] doubleValue]; printf("%Lg\n", big);
  [pool drain]; printf("live %d\n", live); return 0; }
