// swift-tools-version: 6.0
import PackageDescription

// Standalone macOS desktop-only numerical parity & execution candidate package.
// Outside the mobile Trio/iOS dependency graph; no treatment authority,
// no HealthKit, no pump drivers, no network, no UI.
let package = Package(
    name: "AegisOfflineParity",
    platforms: [
        .macOS(.v14),
    ],
    products: [
        .library(name: "AegisOfflineParityCore", targets: ["AegisOfflineParityCore"]),
        .library(name: "ArtifactVerification", targets: ["ArtifactVerification"]),
        .library(name: "ReferenceVerification", targets: ["ReferenceVerification"]),
        .library(name: "DesktopExecutionCandidate", targets: ["DesktopExecutionCandidate"]),
        .executable(name: "aegis-offline-parity", targets: ["AegisOfflineParityCLI"]),
    ],
    dependencies: [
        .package(path: "../aegis-observational"),
    ],
    targets: [
        .target(
            name: "AegisOfflineParityCore",
            path: "Sources/AegisOfflineParityCore"
        ),
        .target(
            name: "ArtifactVerification",
            dependencies: ["AegisOfflineParityCore"],
            path: "Sources/ArtifactVerification"
        ),
        .target(
            name: "ReferenceVerification",
            dependencies: ["AegisOfflineParityCore"],
            path: "Sources/ReferenceVerification"
        ),
        .target(
            name: "DesktopExecutionCandidate",
            dependencies: [
                "AegisOfflineParityCore",
                "ArtifactVerification",
                "ReferenceVerification",
            ],
            path: "Sources/DesktopExecutionCandidate"
        ),
        .executableTarget(
            name: "AegisOfflineParityCLI",
            dependencies: [
                "AegisOfflineParityCore",
                "DesktopExecutionCandidate",
                .product(name: "AegisObservationalCore", package: "aegis-observational"),
            ],
            path: "Sources/AegisOfflineParityCLI"
        ),
        .testTarget(
            name: "AegisOfflineParityTests",
            dependencies: [
                "AegisOfflineParityCore",
                "ArtifactVerification",
                "ReferenceVerification",
                "DesktopExecutionCandidate",
            ],
            path: "Tests/AegisOfflineParityTests"
        ),
    ]
)
