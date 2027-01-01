struct RESOURCEBorrow: _FH1Borrowable {
    var _fh1Borrow: _FH1Borrow<RESOURCE> { .init(owner: nil, handle: handle) }
    fileprivate let handle: UInt64
    var context: UnsafeMutableRawPointer? { fh1_context(handle, TAG) }
}
final class RESOURCE: _FH1Borrowable {
    var _fh1Borrow: _FH1Borrow<RESOURCE> { .init(owner: self, handle: 0) }
    private let cell = UnsafeMutablePointer<fh1_cell>.allocate(capacity: 1)
    fileprivate init(adopting h: UInt64) {
        precondition(h != 0)
        cell.initialize(to: fh1_cell())
        cell.pointee.handle = h
    }
    convenience init?(context: UnsafeMutableRawPointer?, drop: @escaping @convention(c) (UnsafeMutableRawPointer?) -> Void) {
        let h = fh1_create(TAG, context, drop, 0)
        guard h != 0 else { return nil }
        self.init(adopting: h)
    }
    fileprivate func take() -> UInt64 {
        var h: UInt64 = 0
        fh1_cell_take(cell, nil, &h)
        return h
    }
    fileprivate func begin() -> UInt64 {
        fh1_cell_begin(cell)
        return cell.pointee.handle
    }
    fileprivate func end() { fh1_cell_end(cell) }
    func close() { fh1_cell_close(cell) }
    deinit { close(); cell.deinitialize(count: 1); cell.deallocate() }
}
