// swift-tools-version: 6.0
import PackageDescription

// Independent observational research package. No external dependencies.
// No pump drivers, treatment-control libraries, or therapy-setting writers.
let package = Package(
    name: "AegisObservational",
    platforms: [
        .iOS(.v17),
        .macOS(.v14),
    ],
    products: [
        .library(name: "AegisObservationalCore", targets: ["AegisObservationalCore"]),
        .library(name: "AegisObservationalHarness", targets: ["AegisObservationalHarness"]),
    ],
    targets: [
        .target(
            name: "AegisObservationalCore",
            path: "Sources/AegisObservationalCore"
        ),
        .target(
            name: "AegisObservationalHarness",
            dependencies: ["AegisObservationalCore"],
            path: "Sources/AegisObservationalHarness"
        ),
        .testTarget(
            name: "AegisObservationalTests",
            dependencies: ["AegisObservationalCore", "AegisObservationalHarness"],
            path: "Tests/AegisObservationalTests"
        ),
    ]
)
