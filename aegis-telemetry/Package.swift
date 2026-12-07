// swift-tools-version: 6.0
import PackageDescription

let package = Package(
    name: "AegisTelemetry",
    platforms: [
        .iOS(.v17),
        .macOS(.v14),
    ],
    products: [
        .library(name: "AegisTelemetryCore", targets: ["AegisTelemetryCore"]),
    ],
    targets: [
        .target(
            name: "AegisTelemetryCore",
            path: "Sources/AegisTelemetryCore"
        ),
        .target(
            name: "AegisResearchApp",
            dependencies: ["AegisTelemetryCore"],
            path: "Sources/AegisResearchApp"
        ),
        .testTarget(
            name: "AegisTelemetryTests",
            dependencies: ["AegisTelemetryCore"],
            path: "Tests/AegisTelemetryTests"
        ),
    ]
)
