import XCTest
import AegisObservationalHarness
@testable import AegisObservationalCore

final class IsolationTests: XCTestCase {
    private func sourceRoot() -> URL {
        URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
    }

    private func swiftFiles(under root: URL) -> [URL] {
        guard let enumerator = FileManager.default.enumerator(
            at: root,
            includingPropertiesForKeys: nil
        ) else {
            return []
        }
        return enumerator.compactMap { item in
            guard let url = item as? URL, url.pathExtension == "swift" else { return nil }
            return url
        }
    }

    func testResearchModuleImportsStayInsideFoundationAndSwiftUI() throws {
        let files = swiftFiles(under: sourceRoot().appendingPathComponent("Sources")) +
            swiftFiles(under: sourceRoot().appendingPathComponent("SyntheticResearchApp"))
        XCTAssertFalse(files.isEmpty)
        let allowed: Set<String> = [
            "Foundation",
            "SwiftUI",
            "AegisObservationalCore",
            "Darwin",
            "Glibc",
            "Musl",
            "UIKit",
        ]
        let scopedImports = [
            "Sources/AegisObservationalCore/SyntheticIntegratedResearch.swift": "CoreML",
            "Sources/AegisObservationalCore/SyntheticComputeUnitComparison.swift": "CoreML",
            "Sources/AegisObservationalCore/PhysicalHardwareProfile.swift": "CoreML",
            "Sources/AegisObservationalHarness/SyntheticResearchView.swift": "Charts",
            "Sources/AegisObservationalCore/SHA256Digest.swift": "CryptoKit",
            "SyntheticResearchApp/App.swift": "AegisObservationalHarness",
        ]
        for file in files {
            let relative = String(file.path.dropFirst(sourceRoot().path.count + 1))
            let text = try String(contentsOf: file, encoding: .utf8)
            for line in text.components(separatedBy: .newlines) {
                let trimmed = line.trimmingCharacters(in: .whitespacesAndNewlines)
                guard trimmed.hasPrefix("import ") else { continue }
                let module = trimmed.dropFirst("import ".count).trimmingCharacters(in: .whitespaces)
                XCTAssertTrue(
                    allowed.contains(String(module)) || scopedImports[relative] == String(module),
                    "Unexpected import \(module) in \(file.lastPathComponent)"
                )
            }
        }
    }

    func testNoTherapyOrPumpDriverReferences() throws {
        let banned = [
            "import LoopKit",
            "import Trio",
            "import HealthKit",
            "import CoreData",
            "LoopKit",
            "RileyLink",
            "MinimedKit",
            "OmniBLE",
            "OmniKit",
            "DanaKit",
            "determineBasal",
            "enactBasal",
            "deliverBolus",
            "setTempBasal",
            "HKHealthStore",
            "requestAuthorization",
        ]
        let roots = [
            sourceRoot().appendingPathComponent("Sources"),
            sourceRoot().appendingPathComponent("SyntheticResearchApp"),
            sourceRoot().appendingPathComponent("Package.swift"),
        ]
        var inspected = ""
        for root in roots {
            var isDirectory: ObjCBool = false
            if FileManager.default.fileExists(atPath: root.path, isDirectory: &isDirectory), isDirectory.boolValue {
                for file in swiftFiles(under: root) {
                    inspected += try String(contentsOf: file, encoding: .utf8)
                }
            } else {
                inspected += try String(contentsOf: root, encoding: .utf8)
            }
        }
        for token in banned {
            XCTAssertFalse(inspected.contains(token), "Banned reference present: \(token)")
        }
        XCTAssertFalse(inspected.contains(".package("))
    }

    func testHarnessDoesNotClaimSwiftUIOnLinux() {
        #if os(Linux)
        XCTAssertFalse(AegisResearchSettingsViewAvailability.swiftUILinked)
        #else
        XCTAssertTrue(AegisResearchSettingsViewAvailability.swiftUILinked)
        #endif
    }

    func testPumpDisabledHarnessConstants() async throws {
        let directory = FileManager.default.temporaryDirectory
            .appendingPathComponent("aegis_obs_\(UUID().uuidString)")
        let session = ResearchSession.makePumpDisabledHarness(directoryURL: directory)
        let view = await session.presentation(modelProvenance: nil)
        XCTAssertFalse(view.pumpAttached)
        XCTAssertFalse(view.treatmentControlLinked)
        XCTAssertFalse(view.exposesLiveForecast)
        XCTAssertFalse(view.exposesAlarm)
        XCTAssertFalse(view.exposesDosingAdvice)
        XCTAssertEqual(view.operatingState, .disabled)
    }
}
