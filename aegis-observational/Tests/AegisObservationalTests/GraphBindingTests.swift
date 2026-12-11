import XCTest
@testable import AegisObservationalCore

/// Exercises the actual Swift graph loader against the independently
/// generated trusted binding contract in Fixtures/graph_binding_v1.
/// The contract and its receipt are produced by
/// scripts/generate_graph_binding_fixture.py (Python hashlib), not by the
/// loader under test.
final class GraphBindingTests: XCTestCase {
    private func fixture(_ name: String) -> URL {
        URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .appendingPathComponent("Fixtures/graph_binding_v1/\(name)")
    }

    private func loadArtifact(_ name: String, names: [String]) throws -> CompiledResearchPoint {
        let data = try Data(contentsOf: fixture(name))
        return try CompiledResearchPoint(data: data, expectedSHA256: SHA256Digest.hex(data),
                                         schemaID: "synthetic_extended_schema_v1", names: names)
    }

    private var names72: [String] { (0..<72).map { "f\($0)" } }
    private var keepMask: [Bool] { (0..<72).map { $0 < 46 } }

    private struct Loaded {
        let graph: NativeExtendedResearchGraph
        let artifacts: [String: CompiledResearchPoint]
    }

    private func loadGraph(useGen2IndependentA: Bool = false) throws -> Loaded {
        let names = names72
        let subset = zip(names, keepMask).compactMap { $1 ? $0 : nil }
        let schema = try ResearchFeatureSchema(identity: "synthetic_extended_schema_v1",
                                               names: names, units: names.map { _ in "unit" })
        let a = try loadArtifact(useGen2IndependentA ? "independent_a_gen2.json" : "independent_a.json", names: names)
        let b = try loadArtifact("independent_b.json", names: names)
        let c = try loadArtifact("conditioned.json", names: names + ["horizon_minutes"])
        let r = try loadArtifact("residual.json", names: subset)
        let width = subset.count
        let residual = try NativeExtendedResearchGraph.Residual(
            point: r, imputer: Array(repeating: 0, count: width),
            mean: Array(repeating: 0, count: width), scale: Array(repeating: 1, count: width),
            coefficients: Array(repeating: 0.01, count: width), intercept: 0,
            dependencyID: "synthetic_residual_stats_v1")
        let horizons = Array(stride(from: 5, through: 240, by: 5))
        let independent: [CompiledResearchPoint?] = horizons.map { $0 == 10 ? b : a }
        let weights = horizons.map { _ in [0.4, 0.3, 0.3] }
        let graph = try NativeExtendedResearchGraph(
            schema: schema, pointIndependent: independent, conditioned: c,
            residual: Array(repeating: residual, count: 48), keep: keepMask, weights: weights)
        return Loaded(graph: graph, artifacts: ["a": a, "b": b, "c": c, "r": r])
    }

    private func contractData() throws -> Data {
        try Data(contentsOf: fixture("contract.json"))
    }

    private func receipt() throws -> String {
        try String(contentsOf: fixture("contract.receipt"), encoding: .utf8)
            .trimmingCharacters(in: .whitespacesAndNewlines)
    }

    /// Mutates the contract and re-signs it with the matching receipt.
    /// This simulates an authentically generated but wrong trusted manifest
    /// (the exact situation strict binding exists to reject): the artifacts
    /// loaded into the graph no longer match what the manifest declares.
    private func mutatedContract(_ mutate: (inout [[String: Any]]) -> Void) throws -> (Data, String) {
        let object = try JSONSerialization.jsonObject(with: contractData()) as! [String: Any]
        var components = object["components"] as! [[String: Any]]
        mutate(&components)
        var mutated = object
        mutated["components"] = components
        let data = try JSONSerialization.data(withJSONObject: mutated, options: [.sortedKeys])
        return (data, SHA256Digest.hex(data))
    }

    private func mutatedContractObject(_ mutate: (inout [String: Any]) -> Void) throws -> (Data, String) {
        var object = try JSONSerialization.jsonObject(with: contractData()) as! [String: Any]
        mutate(&object)
        let data = try JSONSerialization.data(withJSONObject: object, options: [.sortedKeys])
        return (data, SHA256Digest.hex(data))
    }

    // MARK: positive cases

    func testValidGraphPassesStrictBinding() throws {
        let loaded = try loadGraph()
        XCTAssertNoThrow(try loaded.graph.verifyBinding(
            contractData: contractData(), expectedGraphID: "synthetic_broad_graph_v1",
            expectedManifestSHA256: receipt()))
    }

    func testBoundGraphStillComputesPredictions() throws {
        let loaded = try loadGraph()
        try loaded.graph.verifyBinding(
            contractData: contractData(), expectedGraphID: "synthetic_broad_graph_v1",
            expectedManifestSHA256: receipt())
        let schema = try ResearchFeatureSchema(identity: "synthetic_extended_schema_v1",
                                               names: names72, units: names72.map { _ in "unit" })
        let row = names72.map { _ in 1.0 } as [Double?]
        let output = try loaded.graph.predict(names: names72, rows: [row])
        XCTAssertEqual(output.ensemble.count, 1)
        XCTAssertEqual(output.ensemble[0].count, 48)
        XCTAssertNotNil(output.ensemble[0][0] ?? nil)
        _ = schema
    }

    // MARK: negative cases

    func testIncorrectManifestReceiptRejected() throws {
        let loaded = try loadGraph()
        XCTAssertThrowsError(try loaded.graph.verifyBinding(
            contractData: contractData(), expectedGraphID: "synthetic_broad_graph_v1",
            expectedManifestSHA256: String(repeating: "0", count: 64))) { error in
            XCTAssertEqual(error as? GraphBindingError, .manifestReceiptMismatch)
        }
    }

    func testBroadRecentGraphSubstitutionRejected() throws {
        let loaded = try loadGraph()
        // The caller knows it is loading the recent graph; a contract for the
        // broad graph must not satisfy it.
        XCTAssertThrowsError(try loaded.graph.verifyBinding(
            contractData: contractData(), expectedGraphID: "synthetic_recent_graph_v1",
            expectedManifestSHA256: receipt())) { error in
            XCTAssertEqual(error as? GraphBindingError,
                           .graphSubstitution(expected: "synthetic_recent_graph_v1", actual: "synthetic_broad_graph_v1"))
        }
    }

    func testIncorrectArtifactIdentityRejected() throws {
        let loaded = try loadGraph()
        let (data, receipt) = try mutatedContract { components in
            components[0]["artifactID"] = "synthetic_independent_WRONG"
        }
        XCTAssertThrowsError(try loaded.graph.verifyBinding(
            contractData: data, expectedGraphID: "synthetic_broad_graph_v1",
            expectedManifestSHA256: receipt)) { error in
            XCTAssertEqual(error as? GraphBindingError, .artifactIdentityMismatch(role: "independent", horizon: 5))
        }
    }

    func testTamperedArtifactDigestInContractRejected() throws {
        let loaded = try loadGraph()
        let (data, receipt) = try mutatedContract { components in
            components[0]["artifactSHA256"] = String(repeating: "a", count: 64)
        }
        XCTAssertThrowsError(try loaded.graph.verifyBinding(
            contractData: data, expectedGraphID: "synthetic_broad_graph_v1",
            expectedManifestSHA256: receipt)) { error in
            XCTAssertEqual(error as? GraphBindingError, .artifactMismatch(role: "independent", horizon: 5))
        }
    }

    func testIncorrectComponentRoleRejected() throws {
        let loaded = try loadGraph()
        let (data, receipt) = try mutatedContract { components in
            // Demote the conditioned binding into an independent one: the
            // contract then structurally mis-describes the graph.
            if let index = components.firstIndex(where: { ($0["role"] as? String) == "conditioned" }) {
                components[index]["horizonMinutes"] = 20
            }
        }
        XCTAssertThrowsError(try loaded.graph.verifyBinding(
            contractData: data, expectedGraphID: "synthetic_broad_graph_v1",
            expectedManifestSHA256: receipt)) { error in
            XCTAssertEqual(error as? GraphBindingError, .contractShape("conditioned_horizon"))
        }
    }

    func testSwappedHorizonAssignmentsRejected() throws {
        let loaded = try loadGraph()
        let (data, receipt) = try mutatedContract { components in
            // Swap the artifact expectations for horizons 5 and 10.
            let independents = components.indices.filter {
                (components[$0]["role"] as? String) == "independent"
                    && ((components[$0]["horizonMinutes"] as? Int) == 5 || (components[$0]["horizonMinutes"] as? Int) == 10)
            }
            guard independents.count == 2 else { return }
            let first = independents[0], second = independents[1]
            let idA = components[first]["artifactID"]
            let shaA = components[first]["artifactSHA256"]
            components[first]["artifactID"] = components[second]["artifactID"]
            components[first]["artifactSHA256"] = components[second]["artifactSHA256"]
            components[second]["artifactID"] = idA
            components[second]["artifactSHA256"] = shaA
        }
        XCTAssertThrowsError(try loaded.graph.verifyBinding(
            contractData: data, expectedGraphID: "synthetic_broad_graph_v1",
            expectedManifestSHA256: receipt)) { error in
            guard case .artifactIdentityMismatch? = error as? GraphBindingError else {
                return XCTFail("expected artifactIdentityMismatch, got \(error)")
            }
        }
    }

    func testIncorrectResidualDependencyRejected() throws {
        let loaded = try loadGraph()
        let (data, receipt) = try mutatedContract { components in
            if let index = components.firstIndex(where: { ($0["role"] as? String) == "residual" }) {
                components[index]["residualDependencyID"] = "synthetic_residual_stats_WRONG"
            }
        }
        XCTAssertThrowsError(try loaded.graph.verifyBinding(
            contractData: data, expectedGraphID: "synthetic_broad_graph_v1",
            expectedManifestSHA256: receipt)) { error in
            guard case .residualDependencyMismatch? = error as? GraphBindingError else {
                return XCTFail("expected residualDependencyMismatch, got \(error)")
            }
        }
    }

    func testTamperedArtifactBytesRejectedAtLoad() throws {
        var data = try Data(contentsOf: fixture("independent_a.json"))
        let original = SHA256Digest.hex(data)
        data[data.startIndex + 10] ^= 0x20
        // Correct receipt, tampered payload: integrity verification must reject.
        XCTAssertThrowsError(try CompiledResearchPoint(
            data: data, expectedSHA256: original,
            schemaID: "synthetic_extended_schema_v1", names: names72)) { error in
            XCTAssertEqual(error as? LightweightModelError, .hashMismatch)
        }
    }

    func testMixedGraphGenerationsRejected() throws {
        // Generation 2 artifact bytes for horizon 5 (same declared artifactID
        // but different content, simulating a generation mix); the trusted
        // generation-1 contract must reject them.
        let loaded = try loadGraph(useGen2IndependentA: true)
        XCTAssertThrowsError(try loaded.graph.verifyBinding(
            contractData: contractData(), expectedGraphID: "synthetic_broad_graph_v1",
            expectedManifestSHA256: receipt())) { error in
            guard case .artifactMismatch? = error as? GraphBindingError else {
                return XCTFail("expected artifactMismatch, got \(error)")
            }
        }
    }

    func testMissingMandatoryComponentBindingRejected() throws {
        let loaded = try loadGraph()
        let (data, receipt) = try mutatedContract { components in
            if let index = components.firstIndex(where: {
                ($0["role"] as? String) == "independent" && ($0["horizonMinutes"] as? Int) == 15
            }) {
                components.remove(at: index)
            }
        }
        XCTAssertThrowsError(try loaded.graph.verifyBinding(
            contractData: data, expectedGraphID: "synthetic_broad_graph_v1",
            expectedManifestSHA256: receipt)) { error in
            XCTAssertEqual(error as? GraphBindingError, .unexpectedArtifact(role: "independent", horizon: 15))
        }
    }

    func testSameWidthFeatureReorderingRejected() throws {
        // A same-width but reordered semantic schema is not silently accepted:
        // artifact construction requires exact positional ordering.
        let data = try Data(contentsOf: fixture("independent_a.json"))
        var object = try JSONSerialization.jsonObject(with: data) as! [String: Any]
        var names = object["semanticNames"] as! [String]
        names.swapAt(0, 1)
        object["semanticNames"] = names
        let reordered = try JSONSerialization.data(withJSONObject: object, options: [.sortedKeys])
        XCTAssertThrowsError(try CompiledResearchPoint(
            data: reordered, expectedSHA256: SHA256Digest.hex(reordered),
            schemaID: "synthetic_extended_schema_v1", names: names72))
    }

    func testSchemaMismatchRejected() throws {
        let loaded = try loadGraph()
        let (data, receipt) = try mutatedContractObject { object in
            object["schemaID"] = "synthetic_extended_schema_WRONG"
        }
        XCTAssertThrowsError(try loaded.graph.verifyBinding(
            contractData: data, expectedGraphID: "synthetic_broad_graph_v1",
            expectedManifestSHA256: receipt)) { error in
            guard case .schemaMismatch? = error as? GraphBindingError else {
                return XCTFail("expected schemaMismatch, got \(error)")
            }
        }
    }
}
