// Only owners need a cell loan. A forwarded handle is already borrowed by the caller.
struct _FH1Borrow<Owner> {
    fileprivate let owner: Owner?
    fileprivate let handle: UInt64
}
protocol _FH1Borrowable<Owner> {
    associatedtype Owner
    var _fh1Borrow: _FH1Borrow<Owner> { get }
}

final class _FH1OwnedVec<Element> {
    private let cell = UnsafeMutablePointer<fh1_cell>.allocate(capacity: 1)
    fileprivate init(adopting b: fa_buffer_v1) {
        precondition(_isPOD(Element.self), "OwnedVec requires trivial value elements")
        cell.initialize(to: fh1_cell())
        cell.pointee.buffer = b
    }
    convenience init?(copying src: [Element], capacity: Int) {
        precondition(_isPOD(Element.self), "OwnedVec requires trivial value elements")
        let stride = MemoryLayout<Element>.stride
        guard capacity >= src.count, capacity <= Int.max / stride else { return nil }
        var b = fa_buffer_v1()
        guard fh1_alloc(&b, src.count * stride, capacity * stride, MemoryLayout<Element>.alignment) != 0 else { return nil }
        if !src.isEmpty {
            src.withUnsafeBytes { b.data!.copyMemory(from: $0.baseAddress!, byteCount: $0.count) }
        }
        self.init(adopting: b)
    }
    func withBuffer<R>(_ body: (UnsafeBufferPointer<Element>) throws -> R) rethrows -> R {
        fh1_cell_begin(cell)
        defer { fh1_cell_end(cell) }
        let b = cell.pointee.buffer
        let n = b.len / MemoryLayout<Element>.stride
        if n == 0 { return try body(.init(start: nil, count: 0)) }
        return try b.data!.withMemoryRebound(to: Element.self, capacity: n) {
            try body(.init(start: $0, count: n))
        }
    }
    fileprivate func take() -> fa_buffer_v1 {
        var b = fa_buffer_v1()
        fh1_cell_take(cell, &b, nil)
        return b
    }
    func close() { fh1_cell_close(cell) }
    deinit { close(); cell.deinitialize(count: 1); cell.deallocate() }
}
typealias _FH1OwnedBytes = _FH1OwnedVec<UInt8>
final class _FH1OwnedString {
    private let bytes: _FH1OwnedBytes
    fileprivate init(adopting b: fa_buffer_v1) { bytes = .init(adopting: b) }
    init?(copying src: String, capacity: Int) {
        guard let b = _FH1OwnedBytes(copying: Array(src.utf8), capacity: capacity) else { return nil }
        bytes = b
    }
    func string() -> String { bytes.withBuffer { String(decoding: $0, as: UTF8.self) } }
    fileprivate func take() -> fa_buffer_v1 { bytes.take() }
    func close() { bytes.close() }
}
