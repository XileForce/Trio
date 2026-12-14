// swift-tools-version: 6.0
import PackageDescription

// Standalone macOS desktop-only numerical parity utility.
// Outside the mobile Trio/iOS dependency graph; no treatment authority,
// no HealthKit, no pump drivers, no network, no UI.
let package = Package(
    name: "AegisOfflineParity",
    platforms: [
        .macOS(.v14),
    ],
    products: [
        .library(name: "AegisOfflineParityCore", targets: ["AegisOfflineParityCore"]),
        .executable(name: "aegis-offline-parity", targets: ["AegisOfflineParityCLI"]),
    ],
    targets: [
        .target(
            name: "AegisOfflineParityCore",
            path: "Sources/AegisOfflineParityCore"
        ),
        .executableTarget(
            name: "AegisOfflineParityCLI",
            dependencies: ["AegisOfflineParityCore"],
            path: "Sources/AegisOfflineParityCLI"
        ),
        .testTarget(
            name: "AegisOfflineParityTests",
            dependencies: ["AegisOfflineParityCore"],
            path: "Tests/AegisOfflineParityTests"
        ),
    ]
)
