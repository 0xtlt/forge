@implementation FH1Owner
- (instancetype)initWithBuffer:(fa_buffer_v1)b {
    if ((self = [super init]))
        _cell.buffer = b;
    return self;
}
- (instancetype)initWithHandle:(uint64_t)h {
    if (!h)
        abort();
    if ((self = [super init]))
        _cell.handle = h;
    return self;
}
- (void)close {
    fh1_cell_close(&_cell);
}
- (void)dealloc {
    [self close];
}
- (fa_buffer_v1)takeBuffer {
    fa_buffer_v1 b;
    fh1_cell_take(&_cell, &b, NULL);
    return b;
}
- (uint64_t)takeHandle {
    uint64_t h;
    fh1_cell_take(&_cell, NULL, &h);
    return h;
}
- (const fh1_cell *)beginBorrow {
    fh1_cell_begin(&_cell);
    return &_cell;
}
- (void)endBorrow {
    fh1_cell_end(&_cell);
}
@end
