// swift-tools-version: 6.0
import PackageDescription
let package = Package(
    name: "Demo",
    platforms: [.macOS(.v14)],
    products: [.library(name: "Core", targets: ["Core"]), .executable(name: "app", targets: ["app"])],
    targets: [
        .target(name: "CStuff"),
        .target(name: "Core", dependencies: ["CStuff"]),
        .executableTarget(name: "app", dependencies: ["Core"]),
        .testTarget(name: "CoreTests", dependencies: ["Core"]),
        .testTarget(name: "CoreSwiftTests", dependencies: ["Core"]),
    ]
)
