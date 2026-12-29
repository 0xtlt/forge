#import <Foundation/Foundation.h>
#include <vector>
#include <string>
#include <map>
#include <stdexcept>
#include <functional>
#include <algorithm>
#include <memory>
static int dead, cdead;
@interface T : NSObject { std::vector<std::string> names; std::map<std::string, NSNumber *> m; }
- (void)add:(const std::string &)s; - (std::string)join;
@end
struct C { int v; C(int v) : v(v) {} ~C() { cdead++; } };
@implementation T
- (void)add:(const std::string &)s { names.push_back(s); m[s] = @(names.size()); }
- (std::string)join { std::string r; for (auto &n : names) { r += n; r += ":" + std::string([[m[n] stringValue] UTF8String]) + " "; } return r; }
- (void)dealloc { dead++; }
@end
template <class X> struct Box { X x; X get() const { return x; } };
static void thrower(int k) {
  T *t = [T new]; C c(k); [t add:"x"];
  if (k == 1) throw std::runtime_error("cpp");
  if (k == 2) @throw [NSException exceptionWithName:@"N" reason:@"objc" userInfo:nil];
  if (k == 3) throw 42;
  if (k == 4) throw std::string("str");
  if (k == 5) @throw @"obj";
}
static int f(int k) {
  try { thrower(k); return 0; }
  catch (const std::exception &e) { printf("std %s\n", e.what()); return 1; }
  catch (NSException *e) { printf("ns %s\n", e.reason.UTF8String); return 2; }
  catch (int i) { printf("int %d\n", i); return 3; }
  catch (...) { puts("any"); return 4; }
}
static int g(int k) {
  @try { thrower(k); } @catch (NSException *e) { printf("@ns %s\n", e.reason.UTF8String); return 2; } @catch (...) { puts("@any"); return 5; } @finally { puts("@fin"); }
  return 0;
}
int main() {
  @autoreleasepool {
    T *t = [T new];
    for (auto s : {"one", "two", "three"}) [t add:s];
    printf("%s\n", [t join].c_str());
    for (int k = 0; k < 6; k++) printf("f %d\n", f(k));
    for (int k = 0; k < 6; k++) printf("g %d\n", g(k));
    std::vector<NSString *> v{@"b", @"a", @"c"};
    std::sort(v.begin(), v.end(), [](NSString *a, NSString *b) { return [a compare:b] == NSOrderedAscending; });
    for (NSString *s : v) printf("%s", s.UTF8String);
    puts("");
    Box<NSString *> b{@"boxed"};
    std::function<int(int)> fn = [b](int x) { return (int)b.get().length + x; };
    int (^bl)(int) = ^(int x) { return fn(x) + (int)v.size(); };
    printf("%d\n", bl(3));
    auto p = std::make_shared<C>(9);
    void (^bb)() = ^{ printf("%d\n", p->v); };
    bb();
  }
  printf("dead %d cdead %d\n", dead, cdead);
}
