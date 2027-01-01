// Constant stack: calls in tail position of any depth, and calls that are not.
import Darwin
@inline(never) func here() -> UInt { var x = 0; return withUnsafeMutablePointer(to: &x) { UInt(bitPattern: $0) } }
nonisolated(unsafe) var low = UInt.max, high = UInt.min
@inline(never) func mark() { let h = here(); low = min(low, h); high = max(high, h) }
func sum(_ n: Int) async -> Int { if n % 1000 == 0 { mark() }; if n == 0 { return 0 }; return n &+ (await sum(n - 1)) }
func pass(_ n: Int, _ acc: Int) async -> Int { if n % 1000 == 0 { mark() }; return n == 0 ? acc : await pass(n - 1, acc &* 31 &+ n) }
func even(_ n: Int) async throws -> Bool { if n == 0 { return true }; return try await odd(n - 1) }
func odd(_ n: Int) async throws -> Bool { if n == 0 { struct E: Error {}; throw E() }; return try await even(n - 1) }
@main struct Main {
    static func main() async {
        mark(); low = .max; high = .min
        print(await sum(1_000_000)); print("constant", high - low < 4096)
        low = .max; high = .min
        print(await pass(1_000_000, 1)); print("constant", high - low < 4096)
        print(try! await even(500_000)); do { print(try await even(500_001)) } catch { print("odd") }
    }
}
