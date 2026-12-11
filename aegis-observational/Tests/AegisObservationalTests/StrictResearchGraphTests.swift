import XCTest
@testable import AegisObservationalCore

/// Strict verified research execution: artifact binding plus numerical
/// dependency binding against independently generated synthetic receipts
/// (Fixtures/graph_binding_v1, scripts/generate_graph_binding_fixture.py).
final class StrictResearchGraphTests: XCTestCase {
    private let graphID = "synthetic_broad_graph_v1"
    private let generation = "synthetic_generation_1"

    private func fixture(_ name: String) -> URL {
        URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .appendingPathComponent("Fixtures/graph_binding_v1/\(name)")
    }

    private func receipt(_ name: String) throws -> String {
        try String(contentsOf: fixture(name), encoding: .utf8).trimmingCharacters(in: .whitespacesAndNewlines)
    }

    private var names72: [String] { (0..<72).map { "f\($0)" } }
    private var keepMask: [Bool] { (0..<72).map { $0 < 46 } }

    private struct Numbers {
        var imputer = 0.0
        var mean = 0.0
        var scale = 1.0
        var coefficient = 0.01
        var intercept = 0.0
        var weights = [0.4, 0.3, 0.3]
        var weightHorizonIndex: Int? = nil
        var dependencyID = "synthetic_residual_stats_v1"
    }

    private func artifact(_ name: String, names: [String]) throws -> CompiledResearchPoint {
        let data = try Data(contentsOf: fixture(name))
        return try CompiledResearchPoint(data: data, expectedSHA256: SHA256Digest.hex(data),
                                         schemaID: "synthetic_extended_schema_v1", names: names)
    }

    private func graph(_ numbers: Numbers = Numbers()) throws -> NativeExtendedResearchGraph {
        let names = names72
        let subset = zip(names, keepMask).compactMap { $1 ? $0 : nil }
        let width = subset.count
        let schema = try ResearchFeatureSchema(identity: "synthetic_extended_schema_v1",
                                               names: names, units: names.map { _ in "unit" })
        let a = try artifact("independent_a.json", names: names)
        let b = try artifact("independent_b.json", names: names)
        let c = try artifact("conditioned.json", names: names + ["horizon_minutes"])
        let r = try artifact("residual.json", names: subset)
        let residual = try NativeExtendedResearchGraph.Residual(
            point: r, imputer: Array(repeating: numbers.imputer, count: width),
            mean: Array(repeating: numbers.mean, count: width), scale: Array(repeating: numbers.scale, count: width),
            coefficients: Array(repeating: numbers.coefficient, count: width), intercept: numbers.intercept,
            dependencyID: numbers.dependencyID)
        let horizons = NativeExtendedResearchGraph.horizons
        let weights = horizons.indices.map { $0 == numbers.weightHorizonIndex ? numbers.weights : [0.4, 0.3, 0.3] }
        return try NativeExtendedResearchGraph(
            schema: schema, pointIndependent: horizons.map { $0 == 10 ? b : a }, conditioned: c,
            residual: Array(repeating: residual, count: 48), keep: keepMask, weights: weights)
    }

    private func dependencies() throws -> Data { try Data(contentsOf: fixture("numerical_dependencies_v1.json")) }

    /// Re-signs a mutated trusted specification: an authentic but wrong
    /// specification, which strict verification must reject.
    private func mutatedDependencies(_ mutate: (inout [String: Any]) -> Void) throws -> (Data, String) {
        var object = try JSONSerialization.jsonObject(with: dependencies()) as! [String: Any]
        mutate(&object)
        let data = try JSONSerialization.data(withJSONObject: object, options: [.sortedKeys])
        return (data, SHA256Digest.hex(data))
    }

    private func verify(_ graph: NativeExtendedResearchGraph, dependencyData: Data? = nil, dependencyReceipt: String? = nil,
                        contractReceipt: String? = nil, expectedGeneration: String? = nil) throws -> VerifiedResearchGraph {
        try VerifiedResearchGraph.verify(
            graph, contractData: Data(contentsOf: fixture("contract.json")),
            contractReceipt: contractReceipt ?? receipt("contract.receipt"),
            dependencyData: dependencyData ?? dependencies(),
            dependencyReceipt: dependencyReceipt ?? receipt("numerical_dependencies_v1.receipt"),
            expectedGraphID: graphID, expectedGeneration: expectedGeneration ?? generation)
    }

    private func assertRejected(_ expression: @autoclosure () throws -> VerifiedResearchGraph,
                                _ expected: GraphBindingError, file: StaticString = #filePath, line: UInt = #line) {
        var produced: VerifiedResearchGraph?
        XCTAssertThrowsError(produced = try expression(), file: file, line: line) { error in
            XCTAssertEqual(error as? GraphBindingError, expected, file: file, line: line)
        }
        XCTAssertNil(produced, "a failed verification must not yield a scorable graph", file: file, line: line)
    }

    func testDependencyReceiptIsIndependentPythonDigest() throws {
        XCTAssertEqual(SHA256Digest.hex(try dependencies()), try receipt("numerical_dependencies_v1.receipt"))
        XCTAssertEqual(SHA256Digest.portableHex(try dependencies()), try receipt("numerical_dependencies_v1.receipt"))
    }

    func testVerifiedGraphScoresIdenticallyToLegacyPath() throws {
        let legacy = try graph()
        let verified = try verify(legacy)
        XCTAssertEqual(verified.generation, generation)
        XCTAssertEqual(verified.manifestID, "synthetic_graph_binding_manifest_v1")
        let row = names72.map { _ in 1.0 } as [Double?]
        let strict = try verified.predict(names: names72, rows: [row])
        let unbound = try legacy.predict(names: names72, rows: [row])
        XCTAssertEqual(strict.ensemble, unbound.ensemble)
        XCTAssertEqual(strict.residual, unbound.residual)
        XCTAssertNotNil(strict.ensemble[0][0] ?? nil)
    }

    func testUnverifiedGraphCannotBeScoredStrictly() throws {
        assertRejected(try verify(graph(), contractReceipt: String(repeating: "0", count: 64)), .manifestReceiptMismatch)
    }

    func testDependencyReceiptMismatchRejected() throws {
        assertRejected(try verify(graph(), dependencyReceipt: String(repeating: "0", count: 64)), .dependencyReceiptMismatch)
    }

    func testUnexpectedGenerationRejected() throws {
        assertRejected(try verify(graph(), expectedGeneration: "synthetic_generation_2"), .dependencyIdentityMismatch("generation"))
    }

    func testSameIdentifierDifferentCoefficientsRejected() throws {
        var numbers = Numbers(); numbers.coefficient = 0.02
        assertRejected(try verify(graph(numbers)), .residualStatisticsMismatch(field: "coefficients", horizon: 5))
    }

    func testSameIdentifierDifferentImputationRejected() throws {
        var numbers = Numbers(); numbers.imputer = 0.5
        assertRejected(try verify(graph(numbers)), .residualStatisticsMismatch(field: "imputer", horizon: 5))
    }

    func testSameIdentifierDifferentScalingRejected() throws {
        var mean = Numbers(); mean.mean = 1.0
        assertRejected(try verify(graph(mean)), .residualStatisticsMismatch(field: "mean", horizon: 5))
        var scale = Numbers(); scale.scale = 2.0
        assertRejected(try verify(graph(scale)), .residualStatisticsMismatch(field: "scale", horizon: 5))
    }

    func testSameIdentifierDifferentInterceptRejected() throws {
        var numbers = Numbers(); numbers.intercept = 0.25
        assertRejected(try verify(graph(numbers)), .residualStatisticsMismatch(field: "intercept", horizon: 5))
    }

    func testHorizonComponentWeightsBound() throws {
        var numbers = Numbers(); numbers.weights = [0.5, 0.25, 0.25]; numbers.weightHorizonIndex = 7
        assertRejected(try verify(graph(numbers)), .componentWeightMismatch(horizon: 40))
    }

    func testResidualProjectionBound() throws {
        let (data, digest) = try mutatedDependencies { object in
            var keep = object["keepIndices"] as! [Int]
            keep.swapAt(0, 1)
            object["keepIndices"] = keep
        }
        assertRejected(try verify(graph(), dependencyData: data, dependencyReceipt: digest), .projectionMismatch)
    }

    func testMissingMandatoryDependencyRejected() throws {
        let (data, digest) = try mutatedDependencies { object in
            var residuals = object["residuals"] as! [[String: Any]]
            residuals.removeAll { ($0["horizonMinutes"] as? Int) == 120 }
            object["residuals"] = residuals
        }
        assertRejected(try verify(graph(), dependencyData: data, dependencyReceipt: digest), .missingDependency(horizon: 120))
    }

    func testResidualDependencyIdentityBound() throws {
        var numbers = Numbers(); numbers.dependencyID = "synthetic_residual_stats_v2"
        // The contract check catches the identifier first; the numeric spec agrees.
        XCTAssertThrowsError(try verify(graph(numbers)))
    }

    func testInconsistentManifestIdentityRejected() throws {
        let (manifest, manifestDigest) = try mutatedDependencies { $0["manifestID"] = "synthetic_graph_binding_manifest_v2" }
        assertRejected(try verify(graph(), dependencyData: manifest, dependencyReceipt: manifestDigest),
                       .dependencyIdentityMismatch("manifestID"))
        let (gen, genDigest) = try mutatedDependencies { $0["generation"] = "synthetic_generation_2" }
        assertRejected(try verify(graph(), dependencyData: gen, dependencyReceipt: genDigest),
                       .dependencyIdentityMismatch("generation"))
        let (contract, contractDigest) = try mutatedDependencies { $0["contractSHA256"] = String(repeating: "b", count: 64) }
        assertRejected(try verify(graph(), dependencyData: contract, dependencyReceipt: contractDigest),
                       .dependencyIdentityMismatch("contractSHA256"))
    }
}
