import CStuff
public enum StoreError: Error, Equatable { case missing(String), full }
public actor Store {
    private var items: [String: Int] = [:]
    private let limit: Int
    public init(limit: Int) { self.limit = limit }
    public func set(_ key: String, _ value: Int) throws {
        guard items[key] != nil || items.count < limit else { throw StoreError.full }
        items[key] = value
    }
    public func get(_ key: String) async throws -> Int {
        await Task.yield()
        guard let v = items[key] else { throw StoreError.missing(key) }
        return v
    }
    public var count: Int { items.count }
}
public func digest(_ s: String) -> UInt32 { var s = s; return s.withUTF8 { cstuff_hash($0.baseAddress, $0.count) } }
public func twice(_ x: Int32) -> Int32 { cstuff_twice(x) }
