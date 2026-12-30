public func squares(_ n: Int) async -> Int {
    await withTaskGroup(of: Int.self) { g in
        for k in 0..<n { g.addTask { await Task.yield(); return k * k } }
        return await g.reduce(0, +)
    }
}
public func load(_ store: Store, _ keys: [String]) async throws -> [Int] {
    try await withThrowingTaskGroup(of: (Int, Int).self) { g in
        for (n, k) in keys.enumerated() { g.addTask { (n, try await store.get(k)) } }
        var out = [Int](repeating: 0, count: keys.count)
        for try await (n, v) in g { out[n] = v }
        return out
    }
}
public func depth(_ n: Int) async -> Int { n == 0 ? 0 : 1 + (await depth(n - 1)) }
