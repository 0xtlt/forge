import XCTest
@testable import Core
final class CoreTests: XCTestCase {
    func testMatrix() { let i = Matrix(3, 3) { $0 == $1 ? 1 : 0 }, m = Matrix(3, 3) { Double($0 + $1) }; XCTAssertEqual(i * m, m); XCTAssertEqual(m.trace, 6) }
    func testStore() async throws { let s = Store(limit: 1); try await s.set("a", 4); let v = try await s.get("a"); XCTAssertEqual(v, 4)
        do { _ = try await s.get("b"); XCTFail() } catch { XCTAssertEqual(error as? StoreError, .missing("b")) } }
    func testDepth() async { let d = await depth(100_000); XCTAssertEqual(d, 100_000) }
}
