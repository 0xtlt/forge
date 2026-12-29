import Testing
import Core
@Test func sums() async { #expect(await squares(10) == 285) }
@Test(arguments: ["a", "forge"]) func digests(s: String) { #expect(digest(s) == digest(s + "")) }
@Suite struct Loading { @Test func missing() async { await #expect(throws: StoreError.missing("x")) { try await load(Store(limit: 1), ["x"]) } } }
