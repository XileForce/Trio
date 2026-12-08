import XCTest
@testable import AegisObservationalCore

final class FixtureContractTests: XCTestCase {
    func testManifestDigestsMatchTrackedFixtures() throws {
        let data = try Data(contentsOf: fixture("lightweight_fixtures_manifest_v1.json"))
        let manifest = try JSONDecoder().decode(FixtureManifest.self, from: data)
        XCTAssertEqual(manifest.schemaVersion, "aegis.lightweight_fixtures_manifest.v1")
        XCTAssertEqual(manifest.generatorVersion, "aegis.lightweight_fixtures.generator.v2")
        XCTAssertEqual(manifest.files.count, 2)
        for (name, file) in manifest.files {
            let bytes = try Data(contentsOf: fixture(name))
            XCTAssertEqual(bytes.count, file.bytes, name)
            XCTAssertEqual(SHA256Digest.hex(bytes), file.sha256, name)
        }
    }

    func testCompiledModelMatchesGoldenAbstentionAndTrajectory() throws {
        let bundle = try JSONDecoder().decode(V2GoldenBundle.self, from: Data(contentsOf: fixture("lightweight_golden_fixtures_v1.json")))
        XCTAssertEqual(bundle.generatorVersion, "aegis.lightweight_fixtures.generator.v2")
        var byID: [String: CompiledLightweightModel] = [:]
        for artifact in bundle.models.values {
            let compiled = try CompiledLightweightModel(artifact: artifact)
            byID[artifact.modelID] = compiled
        }
        for artifact in bundle.abstentionModels.values {
            byID[artifact.modelID] = try CompiledLightweightModel(artifact: artifact)
        }
        for sample in bundle.cases {
            try assertParity(byID, sample)
        }
        for sample in bundle.abstentionCases {
            try assertParity(byID, sample)
        }
        try assertParity(byID, bundle.incompleteRuntimeCase)
        let realistic = try CompiledLightweightModel(artifact: bundle.realisticScale.model)
        XCTAssertEqual(realistic.nodeCount, 200 * 61 * 3)
        for sample in bundle.realisticScale.cases {
            let prediction = try realistic.predict(sample.features, context: sample.context.evaluationContext)
            assertExact(prediction, sample.expected, sample.id)
        }
        let indexes = bundle.realisticScale.horizonIndexes
        XCTAssertEqual(indexes["15"], 2)
        XCTAssertEqual(indexes["30"], 5)
        XCTAssertEqual(indexes["60"], 11)
        XCTAssertEqual(indexes["120"], 23)
        XCTAssertEqual(bundle.realisticScale.cases.count, 48)
    }

    func testMalformedFixturesAndConstructsAreRejected() throws {
        let file = try JSONDecoder().decode(MalformedFile.self, from: Data(contentsOf: fixture("lightweight_malformed_fixtures_v1.json")))
        XCTAssertEqual(file.cases.count, 13)
        for item in file.cases {
            do {
                _ = try materialize(item)
                XCTFail("\(item.id) was accepted")
            } catch let error as LightweightModelError {
                XCTAssertTrue(
                    error.contractNote.contains(item.expectMessageContains),
                    "\(item.id) note \(error.contractNote) did not contain \(item.expectMessageContains)"
                )
            } catch {
                XCTFail("\(item.id) threw \(error)")
            }
        }
    }

    private func assertParity(_ models: [String: CompiledLightweightModel], _ sample: V2Case) throws {
        let compiled = try XCTUnwrap(models[sample.modelID], sample.id)
        let prediction = try compiled.predict(sample.features, context: sample.context.evaluationContext)
        let reference = try compiled.artifact.predictWithoutIntegrity(sample.features, context: sample.context.evaluationContext)
        XCTAssertEqual(prediction, reference, sample.id)
        assertExact(prediction, sample.expected, sample.id)
    }

    private func assertExact(_ prediction: LightweightPrediction, _ expected: V2Expected, _ id: String) {
        XCTAssertEqual(prediction.abstained, expected.abstained, id)
        XCTAssertEqual(prediction.abstentionReason, expected.abstainReason, id)
        XCTAssertEqual(prediction.runtimeStatus, expected.runtimeStatus, id)
        XCTAssertEqual(prediction.researchRuntimeCompleteness, expected.researchRuntimeCompleteness, id)
        XCTAssertEqual(prediction.omittedConditions, expected.omittedConditions, id)
        XCTAssertEqual(prediction.unsupportedRequiredConditions, expected.unsupportedRequiredConditions, id)
        if expected.abstained {
            XCTAssertNil(prediction.pointMgDl, id)
            XCTAssertNil(prediction.q05, id)
            XCTAssertNil(prediction.q95, id)
        } else {
            XCTAssertEqual(prediction.pointMgDl, expected.point, id)
            XCTAssertEqual(prediction.q05, expected.q05, id)
            XCTAssertEqual(prediction.q95, expected.q95, id)
        }
    }

    private func materialize(_ item: MalformedCase) throws -> CompiledLightweightModel {
        if let construct = item.construct, construct.kind == "utf8_space_pad" {
            let core = Data((construct.core ?? "").utf8)
            var bytes = core
            let total = construct.totalBytes ?? 0
            if bytes.count < total {
                bytes.append(Data(repeating: 0x20, count: total - bytes.count))
            }
            return try CompiledLightweightModel(artifactData: bytes)
        }
        if let construct = item.construct, construct.kind == "repeated_leaf_tree" {
            return try CompiledLightweightModel(artifact: leafForest(counts: [construct.nodeCount ?? 0]))
        }
        if let construct = item.construct, construct.kind == "repeated_leaf_trees" {
            let count = construct.trees ?? 0
            let width = construct.nodesPerTree ?? 0
            return try CompiledLightweightModel(artifact: leafForest(counts: Array(repeating: width, count: count)))
        }
        guard var artifact = item.payload else {
            throw LightweightModelError.malformed("missing_payload")
        }
        if item.construct?.kind == "set_first_threshold" {
            artifact.trees?.trees[0].nodes[0].threshold = Double.infinity
        }
        return try CompiledLightweightModel(artifact: artifact)
    }

    private func leafForest(counts: [Int]) -> LightweightModelArtifact {
        func leaves(_ count: Int) -> LightweightTree {
            LightweightTree(nodes: (0..<count).map { LightweightNode.leaf(0, nodeID: $0) })
        }
        let head = TreeBooster(trees: [leaves(1)])
        return LightweightModelArtifact(
            modelID: "limit",
            modelFamily: "lightgbm_direct",
            horizonMinutes: 60,
            featureNames: ["bg_now"],
            preprocessing: PreprocessingSpec(imputerMedians: [1]),
            abstention: AbstentionSpec(minFiniteFeatures: 0, maxMissingFraction: 1, minCgmMgDl: 0, maxCgmMgDl: 500),
            trees: TreeBooster(trees: counts.map(leaves)),
            quantileHeads: [
                "0.05": QuantileHead(trees: head),
                "0.95": QuantileHead(trees: head),
            ]
        )
    }

    private func fixture(_ name: String) -> URL {
        URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .appendingPathComponent("Fixtures/\(name)")
    }
}

private struct FixtureManifest: Decodable {
    var schemaVersion: String
    var generatorVersion: String
    var files: [String: FixtureFile]

    private enum CodingKeys: String, CodingKey {
        case schemaVersion = "schema_version"
        case generatorVersion = "generator_version"
        case files
    }
}

private struct FixtureFile: Decodable {
    var sha256: String
    var bytes: Int
}

private struct V2GoldenBundle: Decodable {
    var generatorVersion: String
    var models: [String: LightweightModelArtifact]
    var cases: [V2Case]
    var abstentionCases: [V2Case]
    var incompleteRuntimeCase: V2Case
    var abstentionModels: [String: LightweightModelArtifact]
    var realisticScale: RealisticScale

    private enum CodingKeys: String, CodingKey {
        case generatorVersion = "generator_version"
        case models
        case cases
        case abstentionCases = "abstention_cases"
        case incompleteRuntimeCase = "incomplete_runtime_case"
        case abstentionModels = "abstention_models"
        case realisticScale = "realistic_scale"
    }
}

private struct RealisticScale: Decodable {
    var model: LightweightModelArtifact
    var cases: [V2Case]
    var horizonIndexes: [String: Int]

    private enum CodingKeys: String, CodingKey {
        case model
        case cases
        case horizonIndexes = "horizon_indexes"
    }
}

private struct V2Case: Decodable {
    var id: String
    var modelID: String
    var features: [Double?]
    var context: GoldenEvaluationContext
    var expected: V2Expected

    private enum CodingKeys: String, CodingKey {
        case id
        case modelID = "model_id"
        case features
        case context
        case expected
    }
}

private struct GoldenEvaluationContext: Decodable {
    var inputSchemaVersion: String?
    var dataAgeSeconds: Double?
    var observationStalenessSeconds: Double?
    var eligibilityFlags: [String]

    var evaluationContext: EvaluationContext {
        EvaluationContext(
            inputSchemaVersion: inputSchemaVersion,
            dataAgeSeconds: dataAgeSeconds,
            observationStalenessSeconds: observationStalenessSeconds,
            eligibilityFlags: Set(eligibilityFlags)
        )
    }

    private enum CodingKeys: String, CodingKey {
        case inputSchemaVersion = "input_schema_version"
        case dataAgeSeconds = "data_age_seconds"
        case observationStalenessSeconds = "observation_staleness_seconds"
        case eligibilityFlags = "eligibility_flags"
    }
}

private struct V2Expected: Decodable {
    var abstained: Bool
    var point: Double?
    var q05: Double?
    var q95: Double?
    var abstainReason: String?
    var runtimeStatus: String
    var researchRuntimeCompleteness: String
    var omittedConditions: [String]
    var unsupportedRequiredConditions: [String]

    private enum CodingKeys: String, CodingKey {
        case abstained
        case point
        case q05
        case q95
        case abstainReason = "abstain_reason"
        case runtimeStatus = "runtime_status"
        case researchRuntimeCompleteness = "research_runtime_completeness"
        case omittedConditions = "omitted_conditions"
        case unsupportedRequiredConditions = "unsupported_required_conditions"
    }
}

private struct MalformedFile: Decodable {
    var cases: [MalformedCase]
}

private struct MalformedCase: Decodable {
    var id: String
    var expectMessageContains: String
    var payload: LightweightModelArtifact?
    var construct: MalformedConstruct?

    private enum CodingKeys: String, CodingKey {
        case id
        case expectMessageContains = "expect_message_contains"
        case payload
        case construct
    }
}

private struct MalformedConstruct: Decodable {
    var kind: String
    var core: String?
    var totalBytes: Int?
    var nodeCount: Int?
    var trees: Int?
    var nodesPerTree: Int?

    private enum CodingKeys: String, CodingKey {
        case kind
        case core
        case totalBytes = "total_bytes"
        case nodeCount = "node_count"
        case trees
        case nodesPerTree = "nodes_per_tree"
    }
}
