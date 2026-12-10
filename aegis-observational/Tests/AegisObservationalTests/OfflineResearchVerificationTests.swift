import Foundation
import XCTest
@testable import AegisObservationalCore

final class OfflineResearchVerificationTests: XCTestCase {
    static var kit: URL {
        URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent()
            .deletingLastPathComponent().deletingLastPathComponent()
            .appendingPathComponent("aegis-research/native_reference_kit/phase130_v2")
    }

    func testSourceBackedOfflineContracts() throws {
        let environment = ProcessInfo.processInfo.environment
        let report = try OfflineResearchVerification.verify(kit: Self.kit,
            export: environment["AEGIS_PHASE130_ARCHIVES"].map { URL(fileURLWithPath: $0) })
        XCTAssertEqual(report.coverage["raw"]?.count, 47)
        XCTAssertEqual(report.coverage["preparedConditional"]?.count, 23)
        XCTAssertEqual(report.coverage["unsupportedRaw"]?.count, 25)
        XCTAssertEqual(report.outcomes["wrong_order"], ["ABSTAIN_SCHEMA_MISMATCH"])
        XCTAssertEqual(report.outcomes["missing_artifact"], ["MISSING_ARTIFACT"])
        XCTAssertEqual(report.outcomes["60"]?.first, "OK")
        XCTAssertEqual(report.outcomes["width_gate"]?.first, "ABSTAIN_INTERVAL_TOO_WIDE")
        print("PHASE130_OFFLINE \(String(decoding: try JSONEncoder().encode(report), as: UTF8.self))")
    }

    func testDefensiveRepresentationAndCompositionRejection() throws {
        let names = try OfflineResearchVerification.schema("test", (0..<72).map { "x\($0)" })
        let weights = Array(repeating: [0.5, 0.5, -0.1], count: 48)
        XCTAssertThrowsError(try NativeExtendedResearchGraph(schema: names, independent: Array(repeating: nil, count: 48),
            conditioned: nil, residual: Array(repeating: nil, count: 48),
            keep: Array(repeating: true, count: 72), weights: weights))
        let point = Array<Double?>(repeating: 100, count: 48)
        XCTAssertThrowsError(try ResearchComposition.calibrated(point, offsets: point, pads: Array(repeating: -1, count: 48)))
        let bad = Data(#"{"names":["a"],"objective":"multiclass","trees":[[{"id":0,"value":1}]]}"#.utf8)
        XCTAssertThrowsError(try JSONDecoder().decode(SyntheticNumericBooster.self, from: bad).compile(identity: "bad"))
        let bytes = try Data(contentsOf: Self.kit.appendingPathComponent("models.json"))
        let document = try XCTUnwrap(JSONSerialization.jsonObject(with: bytes) as? [String: Any])
        var bundle = try XCTUnwrap((document["short"] as? [[String: Any]])?.first)
        let rows = try XCTUnwrap(document["rows"] as? [[Any]])
        func compile(insulin: Bool = false, identity: String = "synthetic_short_30_v2") throws -> SyntheticShortHorizon.Model {
            let fixture = try JSONDecoder().decode(SyntheticShortHorizon.self, from: JSONSerialization.data(withJSONObject: bundle))
            let names = try XCTUnwrap((bundle["heads"] as? [String: [String: Any]])?["pt"]?["names"] as? [String])
            return try fixture.compile(schema: OfflineResearchVerification.schema("short", names), lineage: .phase13,
                dependencies: .init(artifactIdentity: identity, requiresInsulin: insulin))
        }
        XCTAssertThrowsError(try compile(insulin: true)) {
            XCTAssertEqual($0 as? LightweightModelError, .malformed("short_horizon_dependencies"))
        }
        XCTAssertThrowsError(try compile(identity: "wrong_artifact"))
        let missing = Data(#"{"artifactIdentity":"synthetic_short_30_v2"}"#.utf8)
        XCTAssertThrowsError(try JSONDecoder().decode(SyntheticShortHorizon.Dependencies.self, from: missing))
        bundle["units"] = "invalid"
        XCTAssertThrowsError(try compile(), "Wrong output units must reject the artifact")
        bundle["units"] = "mg/dL"
        bundle["padding"] = -100
        let crossed = try compile()
        XCTAssertEqual(crossed.predict(names: crossed.names, row: rows[0].map { $0 as? Double }).reason, "INVALID_UNCERTAINTY_BOUNDS")
        bundle["padding"] = 0
        var heads = try XCTUnwrap(bundle["heads"] as? [String: [String: Any]])
        var pt = try XCTUnwrap(heads["pt"])
        pt["trees"] = Array(repeating: [["id": 0, "value": Double.greatestFiniteMagnitude]], count: 2)
        heads["pt"] = pt
        bundle["heads"] = heads
        let overflow = try compile()
        XCTAssertEqual(overflow.predict(names: overflow.names, row: rows[0].map { $0 as? Double }).reason, "NONFINITE_OUTPUT")
    }

    func testCausalCutoffAndBatchAvailability() throws {
        let bytes = try Data(contentsOf: Self.kit.appendingPathComponent("preprocessing.json"))
        var changed = try XCTUnwrap(JSONSerialization.jsonObject(with: bytes) as? [String: Any])
        let cutoff = try XCTUnwrap(changed["causalCutoff"] as? Int)
        for (key, event, value) in [("glucose","event","glucose"), ("wearables","start","value")] {
            let rows = try XCTUnwrap(changed[key] as? [[String: Any]])
            changed[key] = rows.map { row in
                guard (row[event] as? Int ?? 0) > cutoff || (row["available"] as? Int ?? 0) > cutoff else { return row }
                var row = row
                row[value] = 201
                return row
            }
        }
        let original = try JSONDecoder().decode(OfflineResearchPreparation.self, from: bytes)
        let revised = try JSONDecoder().decode(OfflineResearchPreparation.self, from: JSONSerialization.data(withJSONObject: changed))
        XCTAssertEqual(original.features(cutoff: cutoff), revised.features(cutoff: cutoff))
        XCTAssertEqual(try original.context(cutoff: cutoff), try revised.context(cutoff: cutoff))
        XCTAssertThrowsError(try original.context(cutoff: cutoff, length: 144))

        let names = (0..<72).map { "x\($0)" }
        let schema = try OfflineResearchVerification.schema("batch", names)
        let point = TreeBooster(trees: [.init(nodes: [.leaf(1, nodeID: 0)])])
        let direct = try SyntheticNumericBooster.compile(identity: "direct", names: names, horizon: 5, point: point)
        let cond = try SyntheticNumericBooster.compile(identity: "cond", names: names + ["horizon_minutes"], horizon: 5, point: point)
        let single = try SyntheticNumericBooster.compile(identity: "resid", names: [names[0]], horizon: 5, point: point)
        let resid = try NativeExtendedResearchGraph.Residual(booster: single, imputer: [0], mean: [0], scale: [1],
            coefficients: [1e308], intercept: 100)
        let graph = try NativeExtendedResearchGraph(schema: schema, independent: Array(repeating: direct, count: 48),
            conditioned: cond, residual: Array(repeating: resid, count: 48),
            keep: [true] + Array(repeating: false, count: 71), weights: Array(repeating: [0.25,0.5,0.25], count: 48))
        let valid = Array<Double?>(repeating: 0, count: 72)
        let invalid = [2.0] + valid.dropFirst()
        XCTAssertNotNil(try graph.predict(names: names, rows: [valid]).ensemble[0][0])
        XCTAssertNil(try graph.predict(names: names, rows: [valid, invalid]).ensemble[0][0])
    }

    #if canImport(CoreML)
    func testOfflineInputThroughExtendedEngine() throws {
        guard let directory = NativeStructuralVerificationTests.stagedFixtures else { throw XCTSkip("Synthetic Core ML assets not staged") }
        let engine = try SyntheticIntegratedResearch(fixtures: directory)
        let kit = Self.kit
        let preparation = try JSONDecoder().decode(OfflineResearchPreparation.self,
            from: Data(contentsOf: kit.appendingPathComponent("preprocessing.json")))
        let report = try NativeStructuralVerification.verify(fixture: kit.appendingPathComponent("integration.json"),
            coreML: engine, repetitions: 5, offline: preparation)
        XCTAssertEqual(report.maxDifferences["packed"], 0)
        XCTAssertNotNil(report.maxDifferences["method_high"])
        print("PHASE130_INTEGRATED \(String(decoding: try JSONEncoder().encode(report), as: UTF8.self))")
    }
    #endif
}
