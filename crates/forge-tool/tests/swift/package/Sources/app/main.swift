import Core
let store = Store(limit: 3)
for (n, k) in ["a", "b", "c"].enumerated() { try await store.set(k, n * 10) }
print(try await load(store, ["c", "a", "b"]))
do { _ = try await load(store, ["a", "zz"]) } catch { print("error:", error) }
do { try await store.set("d", 1) } catch { print("error:", error) }
print(await squares(100), await depth(50_000), digest("forge"), twice(21))
let m = Matrix(40, 40) { Double($0 * 3 + $1) / 7 }
print((m * m).trace, await store.count)
