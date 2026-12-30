#ifndef FH1_OWNERSHIP_OBJC_H
#define FH1_OWNERSHIP_OBJC_H
#import <Foundation/Foundation.h>
@interface FH1Owner : NSObject {
    fh1_cell _cell;
}
- (instancetype)init NS_UNAVAILABLE;
- (instancetype)initWithBuffer:(fa_buffer_v1)buffer;
- (instancetype)initWithHandle:(uint64_t)handle;
- (void)close;
- (fa_buffer_v1)takeBuffer;
- (uint64_t)takeHandle;
- (const fh1_cell *)beginBorrow;
- (void)endBorrow;
@end
static inline void fh1_end_loan(FH1Owner *__strong *owner) { [*owner endBorrow]; }
#endif
