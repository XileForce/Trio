import Foundation
import XCTest
@testable import AegisObservationalCore

final class PointOnlyResearchTests: XCTestCase {
    func testLightGBMAndOriginalSwiftReferences() throws {
        let data = try Data(contentsOf: OfflineResearchVerificationTests.kit.appendingPathComponent("models.json"))
        let fixture = try JSONDecoder().decode(Fixture.self, from: data)
        let numeric = fixture.deep.numeric
        let tree = try numeric.booster()
        let legacy = try SyntheticNumericBooster.legacyArtifact(identity: "original", names: numeric.names,
            horizon: 5, point: tree).sealed()
        for internalNames in [numeric.names, numeric.names.indices.map({ "Column_\($0)" })] {
            let model = try load(.init(objective: numeric.objective, names: internalNames, trees: numeric.trees),
                names: numeric.names)
            for (row, expected) in zip(fixture.deep.rows, fixture.deep.expected) {
                let converted = row.map { $0.map { Double(Float($0)) } }
                let original = try tree.trees.indices.reduce(tree.baseScore) { total, i in
                    total + tree.learningRate * (try legacy.pointTreeLeaf(treeIndex: i, features: converted))
                }
                XCTAssertEqual(try model.predictPoint(row), original, accuracy: 1e-9)
                XCTAssertEqual(try model.predictPoint(row), expected, accuracy: 1e-9)
            }
            XCTAssertThrowsError(try model.predictQuantiles([])) {
                XCTAssertEqual($0 as? LightweightModelError, .malformed("point_only_no_quantiles"))
            }
        }
    }

    func testIdentityAndMalformedBytesRejected() throws {
        let leaf = node(0)
        let good = SyntheticNumericBooster(objective: "regression", names: ["Column_0", "Column_1"], trees: [[leaf]])
        let names = ["first", "second"]
        let data = try encode(good, names: names)
        let hash = SHA256Digest.hex(data)
        XCTAssertThrowsError(try CompiledResearchPoint(data: data + Data([32]), expectedSHA256: hash, schemaID: "ordered", names: names))
        let truncated = Data(data.dropLast())
        XCTAssertThrowsError(try CompiledResearchPoint(data: truncated, expectedSHA256: SHA256Digest.hex(truncated), schemaID: "ordered", names: names))
        XCTAssertThrowsError(try CompiledResearchPoint(data: data, expectedSHA256: hash, schemaID: "wrong", names: names))
        XCTAssertThrowsError(try CompiledResearchPoint(data: data, expectedSHA256: hash, schemaID: "ordered", names: names.reversed()))
        XCTAssertThrowsError(try CompiledResearchPoint(data: data, expectedSHA256: hash, schemaID: "ordered", names: ["first"]))
        XCTAssertThrowsError(try load(.init(objective: "regression", names: good.names.reversed(), trees: [[leaf]]), names: names))
        XCTAssertThrowsError(try load(.init(objective: "quantile", names: good.names, trees: [[leaf]]), names: names))
        for tree in [[split(0, 3, 1, 2), node(1), node(2)], [split(0, 0, 1, 2), node(1)],
                     [split(0, 0, 1, 0), node(1)], [leaf, node(2)], [leaf, leaf],
                     [split(0, 0, 1, 1), node(1)], [split(0, 0, 1, 2, "Zero"), node(1), node(2)]] {
            XCTAssertThrowsError(try load(.init(objective: "regression", names: good.names, trees: [tree]), names: names))
        }
        let deep = (0..<65).map { split($0, 0, $0 + 1, $0 + 66) } + (65...130).map(node)
        XCTAssertThrowsError(try load(.init(objective: "regression", names: good.names, trees: [deep]), names: names))
        let overLimit = Data(count: LightweightModelLimits.maxArtifactBytes + 1)
        XCTAssertThrowsError(try CompiledResearchPoint(data: overLimit, expectedSHA256: hash, schemaID: "ordered", names: names)) {
            XCTAssertEqual($0 as? LightweightModelError, .bounds("artifact_bytes"))
        }
    }

    func testMaskedRowsAtIntegratedGraphBoundary() throws {
        struct Pre: Decodable { let prepared: [[Double?]]; let masked: [[Double?]] }
        struct Spec: Decodable { let extendedNames: [String] }
        let kit = OfflineResearchVerificationTests.kit
        let spec = try JSONDecoder().decode(Spec.self, from: Data(contentsOf: kit.appendingPathComponent("structural_spec.json")))
        let fixture = try JSONDecoder().decode(Pre.self, from: Data(contentsOf: kit.appendingPathComponent("preprocessing.json")))
        let names = spec.extendedNames
        let schema = try OfflineResearchVerification.schema("ordered", names)
        let index = try XCTUnwrap(names.firstIndex(of: "carbs_g_1h"))
        let selected = ["carbs_g_1h", "iob_u"]
        let projection = names.filter(selected.contains)
        let keep = names.map(selected.contains)
        let head = try load(.init(objective: "regression", names: names, trees: [[split(0, index, 1, 2), node(1), node(2)]]), names: names)
        let condNames = names + ["horizon_minutes"]
        let conditioned = try load(.init(objective: "regression", names: condNames, trees: [[node(0)]]), names: condNames)
        let res = try load(.init(objective: "regression", names: projection, trees: [[node(0)]]), names: projection)
        func bind(_ c: CompiledResearchPoint, _ r: CompiledResearchPoint) throws -> NativeExtendedResearchGraph {
            let residual = try NativeExtendedResearchGraph.Residual(point: r, imputer: [0,0], mean: [0,0], scale: [1,1],
                coefficients: [0,0], intercept: 0)
            return try .init(schema: schema, pointIndependent: Array(repeating: head, count: 48), conditioned: c,
                residual: Array(repeating: residual, count: 48), keep: keep, weights: Array(repeating: [1,0,0], count: 48))
        }
        let wrongCond = Array(condNames.reversed())
        let wrongProj = Array(projection.reversed())
        XCTAssertThrowsError(try bind(load(.init(objective: "regression", names: wrongCond, trees: [[node(0)]]), names: wrongCond), res))
        XCTAssertThrowsError(try bind(conditioned, load(.init(objective: "regression", names: wrongProj, trees: [[node(0)]]), names: wrongProj)))
        let graph = try bind(conditioned, res)
        let prepared = try MaskedResearchInput(schema: schema, names: names, unmaskedRows: fixture.prepared)
        XCTAssertEqual(prepared.rows, fixture.masked)
        let output = try graph.predict(prepared).ensemble.map { $0[0] }
        let expected = fixture.masked.map { ($0[index] ?? -.infinity) <= 0 ? 1.0 : 2.0 }
        XCTAssertEqual(output, expected.map(Optional.some))
        XCTAssertEqual(try graph.predict(names: names, rows: fixture.prepared).ensemble.map { $0[0] }, output)
        XCTAssertThrowsError(try graph.predict(names: names.reversed(), rows: fixture.prepared))
        XCTAssertThrowsError(try graph.predict(names: names, rows: [[.infinity] + Array(repeating: nil, count: 71)]))
    }

    func testOptionalScaleBenchmark() throws {
        let mode = ProcessInfo.processInfo.environment["AEGIS_PHASE132_SCALE"]
        guard mode == "legacy" || mode == "point" else { return }
        let report = try OfflineResearchVerification.benchmarkScale(kit: OfflineResearchVerificationTests.kit, legacy: mode == "legacy")
        print("PHASE132_SCALE \(String(decoding: try JSONEncoder().encode(report), as: UTF8.self))")
    }

    private struct Fixture: Decodable { let deep: Probe }
    private struct Probe: Decodable {
        let numeric: SyntheticNumericBooster
        let rows: [[Double?]]
        let expected: [Double]
        private enum CodingKeys: String, CodingKey { case rows, expected }
        init(from decoder: Decoder) throws {
            numeric = try SyntheticNumericBooster(from: decoder)
            let c = try decoder.container(keyedBy: CodingKeys.self)
            rows = try c.decode([[Double?]].self, forKey: .rows)
            expected = try c.decode([Double].self, forKey: .expected)
        }
    }

    private func encode(_ model: SyntheticNumericBooster, names: [String]) throws -> Data {
        try JSONEncoder().encode(CompiledResearchPoint.payload(identity: "synthetic_test", schemaID: "ordered", names: names, booster: model))
    }

    private func load(_ model: SyntheticNumericBooster, names: [String]) throws -> CompiledResearchPoint {
        let data = try encode(model, names: names)
        return try CompiledResearchPoint(data: data, expectedSHA256: SHA256Digest.hex(data), schemaID: "ordered", names: names)
    }

    private func node(_ i: Int) -> SyntheticNumericBooster.Node {
        .init(id: i, value: Double(i), feature: nil, threshold: nil, missing: nil, defaultLeft: nil, left: nil, right: nil)
    }

    private func split(_ id: Int, _ feature: Int, _ left: Int, _ right: Int, _ missing: String = "NaN") -> SyntheticNumericBooster.Node {
        .init(id: id, value: nil, feature: feature, threshold: 0, missing: missing, defaultLeft: true, left: left, right: right)
    }
}
