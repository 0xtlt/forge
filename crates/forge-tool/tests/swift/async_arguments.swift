// Asynchronous functions with more arguments than there are registers.
struct Wide { var a: Int, b: Double, c: Int32, d: Float, e: Int8, f: String }
@inline(never) func yield() async { await Task.yield() }
@inline(never) func ten(_ a: Int, _ b: Int, _ c: Int, _ d: Int, _ e: Int, _ f: Int, _ g: Int, _ h: Int, _ i: Int, _ j: Int) async -> Int {
    await yield()
    return a &+ 2 &* b &+ 3 &* c &+ 4 &* d &+ 5 &* e &+ 6 &* f &+ 7 &* g &+ 8 &* h &+ 9 &* i &+ 10 &* j
}
@inline(never) func small(_ a: Int8, _ b: Int16, _ c: Int32, _ d: Int64, _ e: UInt8, _ f: UInt16, _ g: UInt32, _ h: Bool, _ i: Int8, _ j: Int16, _ k: UInt8, _ l: Bool, _ m: Int32) async throws -> Int {
    await yield()
    if a == 0 { throw Bad.zero(Int(m)) }
    let x = Int(a) &+ Int(b) &+ Int(c) &+ Int(d), y = Int(e) &+ Int(f) &+ Int(g) &+ (h ? 1 : 0)
    return x &* 3 &+ y &* 5 &+ Int(i) &* 7 &+ Int(j) &* 11 &+ Int(k) &* 13 &+ (l ? 17 : 0) &+ Int(m) &* 19
}
enum Bad: Error { case zero(Int) }
@inline(never) func floats(_ a: Double, _ b: Float, _ c: Double, _ d: Double, _ e: Double, _ f: Double, _ g: Double, _ h: Double, _ i: Double, _ j: Float, _ k: Int, _ w: Wide) async -> Double {
    await yield()
    let s = a + Double(b) * 2 + c * 3 + d * 4 + e * 5
    let t = f * 6 + g * 7 + h * 8 + i * 9 + Double(j) * 10
    return s + t + Double(k) + Double(w.a) + w.b + Double(w.c) + Double(w.d) + Double(w.e) + Double(w.f.count)
}
// From few stack arguments to many, and back.
@inline(never) func up(_ n: Int, _ a: Int) async -> Int {
    if n == 0 { return a }
    return await down(n - 1, a, a &+ 1, a &+ 2, a &+ 3, a &+ 4, a &+ 5, a &+ 6, a &+ 7, a &+ 8, a &+ 9, a &+ 10)
}
@inline(never) func down(_ n: Int, _ a: Int, _ b: Int, _ c: Int, _ d: Int, _ e: Int, _ f: Int, _ g: Int, _ h: Int, _ i: Int, _ j: Int, _ k: Int) async -> Int {
    if n == 0 { return a ^ b ^ c ^ d ^ e ^ f ^ g ^ h ^ i ^ j ^ k }
    if n % 3 == 0 { return await down(n - 1, k, j, i, h, g, f, e, d, c, b, a &+ 1) }
    return await up(n - 1, a &+ k &* 31)
}
func generic<A: Sendable, B: Sendable, C: Sendable, D: Sendable, E: Sendable>(_ a: A, _ b: B, _ c: C, _ d: D, _ e: E, _ f: @Sendable (A, B, C, D, E) async -> String) async -> (String, A, E) {
    await yield()
    return (await f(a, b, c, d, e), a, e)
}
@main struct Main {
    static func main() async {
        print(await ten(1, 2, 3, 4, 5, 6, 7, 8, 9, 10))
        for k in 0..<3 {
            do { print(try await small(Int8(k), -2, 3, -4, 5, 6, 7, true, -8, 9, 10, false, Int32(k) - 12)) } catch { print("caught", error) }
        }
        print(await floats(1.5, 2.5, 3.5, 4.5, 5.5, 6.5, 7.5, 8.5, 9.5, 10.5, 11, Wide(a: 1, b: 2.25, c: 3, d: 4.5, e: -5, f: "six")))
        for n in [0, 1, 2, 3, 10, 1000, 200_000] { print(n, await up(n, 5)) }
        print(await generic(1, "b", 3.5, [4], Optional(5 as Int8)) { "\($0) \($1) \($2) \($3) \(String(describing: $4))" })
    }
}
