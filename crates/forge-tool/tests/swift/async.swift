import Foundation
protocol Source: Sendable { associatedtype Item: Sendable; func next(_ k: Int) async throws -> Item?; var size: Int { get async } }
struct Words: Source { let w: [String]; func next(_ k: Int) async throws -> String? { await Task.yield(); return k < w.count ? w[k] : nil }; var size: Int { get async { w.count } } }
struct Squares: Source { func next(_ k: Int) async throws -> Int? { if k == 4 { throw Oops.late(k) }; return k * k }; var size: Int { get async { await Task.yield(); return -1 } } }
enum Oops: Error, Equatable { case late(Int), empty }
func drain<S: Source>(_ s: S) async -> String {
    var out = "\(await s.size):"; var k = 0
    do { while let x = try await s.next(k) { out += " \(x)"; k += 1 } } catch { out += " !\(error)" }
    return out
}
actor Bank {
    private var accounts: [String: Int] = [:]
    var log: [String] = []
    func put(_ n: Int, in a: String) { accounts[a, default: 0] += n; log.append("\(a)+\(n)") }
    func move(_ n: Int, from a: String, to b: String) async throws -> Int {
        guard let have = accounts[a], have >= n else { throw Oops.empty }
        accounts[a] = have - n
        await Task.yield()
        accounts[b, default: 0] += n
        return accounts[b]!
    }
    func total() -> Int { accounts.values.reduce(0, +) }
    nonisolated func name() -> String { "bank" }
}
@MainActor final class Screen { var lines: [String] = []; func show(_ s: String) { lines.append(s) } }
struct Countdown: AsyncSequence { let from: Int; struct Iterator: AsyncIteratorProtocol { var n: Int; mutating func next() async -> Int? { guard n > 0 else { return nil }; await Task.yield(); defer { n -= 1 }; return n } }; func makeAsyncIterator() -> Iterator { Iterator(n: from) } }
enum Trace { @TaskLocal static var id = "none" }
func traced(_ depth: Int) async -> String { depth == 0 ? Trace.id : await Trace.$id.withValue("\(Trace.id)/\(depth)") { await traced(depth - 1) } }
func typed(_ k: Int) async throws(Oops) -> Int { if k > 2 { throw .late(k) }; await Task.yield(); return k }
func big(_ n: Int) async -> (Int, Double, String, [Int], Int?, (Int8, Int8)) { await Task.yield(); return (n, Double(n) / 3, "\(n)", Array(0..<n), n % 2 == 0 ? n : nil, (1, 2)) }
func fib(_ n: Int) async -> Int { if n < 2 { return n }; async let a = fib(n - 1); let b = await fib(n - 2); return await a + b }
final class Box: @unchecked Sendable { var v = 0; let l = NSLock(); func add(_ n: Int) { l.lock(); v += n; l.unlock() }; deinit { print("box gone") } }
func callback(_ n: Int, _ done: @escaping @Sendable (Result<Int, Error>) -> Void) { DispatchQueue.global().asyncAfter(deadline: .now() + .milliseconds(2)) { done(n < 0 ? .failure(Oops.empty) : .success(n * 2)) } }
func wrapped(_ n: Int) async throws -> Int { try await withCheckedThrowingContinuation { c in callback(n) { c.resume(with: $0) } } }
func cancelled() async -> String {
    let t = Task { () -> String in
        do { try await withTaskCancellationHandler { try await Task.sleep(nanoseconds: 5_000_000_000) } onCancel: {}; return "slept" } catch is CancellationError { return "cancelled \(Task.isCancelled)" } catch { return "other" }
    }
    t.cancel(); return await t.value
}
@main struct Main {
    static func main() async throws {
        print(await drain(Words(w: ["a", "b", "c"])), await drain(Squares()))
        let bank = Bank()
        await withTaskGroup(of: Void.self) { g in for k in 1...50 { g.addTask { await bank.put(k, in: k % 2 == 0 ? "x" : "y") } } }
        print(await bank.total(), bank.name(), await bank.log.count, try await bank.move(100, from: "x", to: "z"))
        do { _ = try await bank.move(1_000_000, from: "x", to: "z") } catch let e as Oops { print("oops", e) }
        let sum = try await withThrowingTaskGroup(of: (Int, Int).self, returning: [Int].self) { g in
            for k in 0..<20 { g.addTask { try await Task.sleep(nanoseconds: UInt64(20 - k) * 20_000); return (k, try await wrapped(k)) } }
            var out = [Int](repeating: 0, count: 20); for try await (k, v) in g { out[k] = v }; return out
        }
        print(sum)
        do { try await withThrowingTaskGroup(of: Int.self) { g in for k in 0..<5 { g.addTask { try await wrapped(k == 3 ? -1 : k) } }; while let _ = try await g.next() {} } } catch { print("group", error) }
        for await n in Countdown(from: 3) { print("count", n) }
        let (stream, c) = AsyncStream.makeStream(of: Int.self)
        let producer = Task { for k in 0..<5 { c.yield(k); await Task.yield() }; c.finish() }
        var got: [Int] = []; for await x in stream.map({ $0 * 3 }).filter({ $0 % 2 == 0 }) { got.append(x) }; await producer.value
        print(got, await traced(4))
        for k in 1...4 { do { print(try await typed(k)) } catch { print("typed", error) } }
        let b = await big(5); print(b.0, b.1, b.2, b.3, b.4 as Any, b.5); print(await big(4).4 as Any)
        print(await fib(15), await cancelled())
        let screen = await Screen(); await screen.show("one"); await MainActor.run { screen.show("two") }; print(await screen.lines)
        do { let box = Box(); await withTaskGroup(of: Void.self) { g in for k in 0..<100 { g.addTask(priority: k % 2 == 0 ? .high : .low) { box.add(k) } } }; print(box.v) }
        let f: @Sendable (Int) async throws -> Int = { n in if n == 2 { throw Oops.late(n) }; return try await wrapped(n) }
        for n in 1...3 { do { print(try await f(n)) } catch { print("closure", error) } }
        let d = Task.detached { () async throws -> Int in throw Oops.empty }; print(await d.result)
        try await ContinuousClock().sleep(for: .milliseconds(1)); print("end")
    }
}
