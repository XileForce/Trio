import Foundation
import XCTest
@testable import AegisObservationalCore

final class SyntheticIntegratedResearchTests: XCTestCase {
    func testShadowSnapshotsAreDistinctAndVerifiable() throws {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        defer { try? FileManager.default.removeItem(at: root) }
        let first = try SyntheticShadowArchive.publish(record: ["record_id": "first"], id: "first", root: root)
        let firstURL = try XCTUnwrap(FileManager.default.contentsOfDirectory(at: root,
            includingPropertiesForKeys: nil).first)
        let records = firstURL.appendingPathComponent("shadow_forecasts.jsonl")
        let manifest = firstURL.appendingPathComponent("archive_manifest.json")
        let firstBytes = try Data(contentsOf: records)
        let firstManifest = try Data(contentsOf: manifest)
        XCTAssertEqual(SHA256Digest.hex(firstBytes), first)
        XCTAssertNotEqual(try SyntheticShadowArchive.publish(record: ["record_id": "second"], id: "second", root: root), first)
        XCTAssertEqual(try Data(contentsOf: records), firstBytes)
        XCTAssertEqual(try Data(contentsOf: manifest), firstManifest)
        XCTAssertEqual(try FileManager.default.contentsOfDirectory(atPath: root.path).count, 2)
        XCTAssertThrowsError(try SyntheticShadowArchive.publish(record: [:], id: "blocked", root: records))
        XCTAssertEqual(try Data(contentsOf: records), firstBytes)
    }

    func testReplayPreservesSyntheticIdentityAndRejectsConflict() throws {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        defer { try? FileManager.default.removeItem(at: root) }
        let record: [String: Any] = ["record_id": "fixture", "evidence_classification": "synthetic_fixture", "example": 1]
        let digest = try SyntheticShadowArchive.publish(record: record, id: "fixture", root: root)
        let generation = try XCTUnwrap(FileManager.default.contentsOfDirectory(at: root, includingPropertiesForKeys: nil).first)
        XCTAssertEqual(try SyntheticShadowArchive.republish(snapshot: generation, root: root), digest)
        var conflict = record
        conflict["example"] = 2
        XCTAssertThrowsError(try SyntheticShadowArchive.publish(record: conflict, id: "fixture", root: root))
        XCTAssertEqual(try FileManager.default.contentsOfDirectory(atPath: root.path).count, 2)
    }

    #if canImport(CoreML)
    func testContextPackingPreservesObservedZeroAndMissingMask() throws {
        var raw = [Double?](repeating: nil, count: 288 * 19)
        raw[0] = 2
        raw[18] = 6
        raw[19] = -2
        let packed = try SyntheticIntegratedResearch.pack(raw)
        XCTAssertEqual(packed.count, 288 * 38)
        XCTAssertEqual([packed[0], packed[1], packed[18], packed[19], packed[20], packed[37], packed[38], packed[57]],
                       [0, 0, 1, 1, 0, 1, -1, 1])
        XCTAssertThrowsError(try SyntheticIntegratedResearch.pack(Array(raw.prefix(144 * 19)), steps: 144))
        raw[0] = .infinity
        XCTAssertThrowsError(try SyntheticIntegratedResearch.pack(raw))
    }

    func testActualSyntheticParityAndMissingness() throws {
        guard let directory = ProcessInfo.processInfo.environment["AEGIS_INTEGRATED_FIXTURES"] else {
            throw XCTSkip("Phase 1.24 staged synthetic Core ML fixtures not supplied")
        }
        let url = URL(fileURLWithPath: directory)
        let workflow = try SyntheticIntegratedResearch(fixtures: url)
        let parity = try workflow.verifyParity()
        XCTAssertEqual(parity.count, 10)
        for precision in ["fp32", "fp16"] {
            let cases = parity.filter { $0.key.hasPrefix(precision) }.values
            let maxAbs = cases.map(\.maxAbs).max() ?? .infinity
            let meanAbs = cases.map(\.meanAbs).reduce(0, +) / Double(cases.count)
            print("SWIFT_COREML \(precision) cases=\(cases.count) max_abs=\(maxAbs) mean_abs=\(meanAbs)")
        }
        XCTAssertThrowsError(try SyntheticIntegratedResearch.verifyArtifact(fixtures: url, precision: "fp32", identity: "other"))
        let ordinary = try workflow.run(.ordinary, exportRoot: nil)
        XCTAssertEqual(ordinary.observationHistory.map(\.minute), Array(stride(from: -180, through: 0, by: 30)))
        XCTAssertEqual(ordinary.observationHistory.map(\.glucoseMgDl), [113, 116, 110, 104, 107, 103, 100])
        XCTAssertEqual(ordinary.forecasts.first?.horizon, 5)
        XCTAssertEqual(ordinary.forecasts.count, 48)
        XCTAssertTrue(ordinary.forecasts.allSatisfy { $0.point != nil && $0.low != nil && $0.high != nil })
        for scenario in [SyntheticResearchScenario.missingContext, .unavailableModel, .invalidArtifact] {
            let result = try workflow.run(scenario, exportRoot: nil)
            XCTAssertEqual(result.observationHistory.map(\.glucoseMgDl), ordinary.observationHistory.map(\.glucoseMgDl))
            XCTAssertEqual(result.tree.compactMap { $0 }.count, 48)
            XCTAssertTrue(result.forecasts.allSatisfy { $0.point == nil && $0.low == nil && $0.high == nil })
        }
    }
    #endif
}
