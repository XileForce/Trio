import XCTest
@testable import AegisObservationalCore

final class GoldenParityTests: XCTestCase {
    func testPythonLightweightFixtureMatchesExactly() throws {
        let data = try Data(contentsOf: fixture("lightweight_golden_fixtures_v1.json"))
        let bundle = try JSONDecoder().decode(GoldenBundle.self, from: data)
        XCTAssertEqual(bundle.schemaVersion, "aegis.lightweight_golden_fixtures.v1")
        XCTAssertEqual(bundle.models.count, 3)
        XCTAssertEqual(bundle.cases.count, 30)
        XCTAssertEqual(bundle.branchProbes.count, 2)

        var models: [String: LightweightModelArtifact] = [:]
        for (family, artifact) in bundle.models {
            XCTAssertEqual(artifact.modelFamily, family)
            try artifact.validateIntegrity()
            models[family] = artifact
        }

        var expectedError: [String: Double] = [:]
        var libraryError: [String: Double] = [:]
        var libraryCases: [String: Int] = [:]
        for sample in bundle.cases {
            guard let artifact = models[sample.modelFamily] else {
                XCTFail("missing model \(sample.modelFamily)")
                continue
            }
            let prediction = try artifact.predict(sample.features, context: sample.context.evaluationContext)
            let compiled = try CompiledLightweightModel(artifact: artifact)
            let compiledPrediction = try compiled.predict(sample.features, context: sample.context.evaluationContext)
            XCTAssertEqual(compiledPrediction.pointMgDl, prediction.pointMgDl, sample.id)
            XCTAssertEqual(compiledPrediction.q05, prediction.q05, sample.id)
            XCTAssertEqual(compiledPrediction.q95, prediction.q95, sample.id)
            XCTAssertEqual(compiledPrediction.abstained, prediction.abstained, sample.id)
            XCTAssertEqual(compiledPrediction.abstentionReason, prediction.abstentionReason, sample.id)
            if sample.expected.abstained {
                XCTAssertTrue(prediction.abstained, sample.id)
                XCTAssertNil(prediction.pointMgDl, sample.id)
                XCTAssertNil(prediction.q05, sample.id)
                XCTAssertNil(prediction.q95, sample.id)
                continue
            }
            XCTAssertFalse(prediction.abstained, sample.id)
            absorb(&expectedError, sample.modelFamily, prediction.pointMgDl, sample.expected.point, sample.id, exact: true)
            absorb(&expectedError, sample.modelFamily, prediction.q05, sample.expected.q05, sample.id, exact: true)
            absorb(&expectedError, sample.modelFamily, prediction.q95, sample.expected.q95, sample.id, exact: true)
            if let library = sample.library {
                libraryCases[sample.modelFamily, default: 0] += 1
                absorb(&libraryError, sample.modelFamily, prediction.pointMgDl, library.point, sample.id, exact: false)
                absorb(&libraryError, sample.modelFamily, prediction.q05, library.q05, sample.id, exact: false)
                absorb(&libraryError, sample.modelFamily, prediction.q95, library.q95, sample.id, exact: false)
            }
        }

        for family in ["ridge_ar", "lightgbm_direct", "lightgbm_hybrid_ridge"] {
            XCTAssertEqual(expectedError[family] ?? -1, 0, family)
            XCTAssertLessThanOrEqual(libraryError[family] ?? 0, 1e-12, family)
        }
        XCTAssertEqual(libraryCases["ridge_ar"], 5)
        XCTAssertEqual(libraryCases["lightgbm_direct"], 5)
        XCTAssertEqual(libraryCases["lightgbm_hybrid_ridge"], 5)
        XCTAssertEqual(expectedError["ridge_ar"], 0)
        XCTAssertEqual(expectedError["lightgbm_direct"], 0)
        XCTAssertEqual(expectedError["lightgbm_hybrid_ridge"], 0)
        XCTAssertEqual(libraryError["lightgbm_direct"], 0)

        let direct = try XCTUnwrap(models["lightgbm_direct"])
        let compiledDirect = try CompiledLightweightModel(artifact: direct)
        for probe in bundle.branchProbes {
            XCTAssertEqual(probe.modelID, direct.modelID)
            XCTAssertEqual(
                try compiledDirect.pointTreeLeaf(treeIndex: probe.treeIndex, features: probe.leftFeatures),
                probe.expectedLeftLeaf
            )
            XCTAssertEqual(
                try compiledDirect.pointTreeLeaf(treeIndex: probe.treeIndex, features: probe.rightFeatures),
                probe.expectedRightLeaf
            )
            XCTAssertEqual(
                try compiledDirect.pointTreeLeaf(treeIndex: probe.treeIndex, features: probe.missingFeatures),
                probe.expectedMissingLeaf
            )
        }
    }

    private func absorb(
        _ worst: inout [String: Double],
        _ family: String,
        _ actual: Double?,
        _ expected: Double?,
        _ caseID: String,
        exact: Bool
    ) {
        guard let actual, let expected else {
            XCTFail("\(caseID) missing numeric output")
            return
        }
        let delta = abs(actual - expected)
        worst[family] = max(worst[family] ?? 0, delta)
        if exact {
            XCTAssertEqual(actual, expected, caseID)
        }
    }

    private func fixture(_ name: String) -> URL {
        URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .appendingPathComponent("Fixtures/\(name)")
    }
}

private struct GoldenBundle: Decodable {
    var schemaVersion: String
    var models: [String: LightweightModelArtifact]
    var cases: [GoldenCase]
    var branchProbes: [BranchProbe]

    private enum CodingKeys: String, CodingKey {
        case schemaVersion = "schema_version"
        case models
        case cases
        case branchProbes = "branch_probes"
    }
}

private struct GoldenCase: Decodable {
    var id: String
    var modelFamily: String
    var features: [Double?]
    var context: GoldenContext
    var expected: GoldenOutput
    var library: GoldenOutput?

    private enum CodingKeys: String, CodingKey {
        case id
        case modelFamily = "model_family"
        case features
        case context
        case expected
        case library
    }
}

private struct GoldenContext: Decodable {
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

private struct GoldenOutput: Decodable {
    var abstained: Bool
    var point: Double?
    var q05: Double?
    var q95: Double?

    private enum CodingKeys: String, CodingKey {
        case abstained
        case point
        case q05
        case q95
    }

    init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        abstained = try container.decodeIfPresent(Bool.self, forKey: .abstained) ?? false
        point = try container.decodeIfPresent(Double.self, forKey: .point)
        q05 = try container.decodeIfPresent(Double.self, forKey: .q05)
        q95 = try container.decodeIfPresent(Double.self, forKey: .q95)
    }
}

private struct BranchProbe: Decodable {
    var modelID: String
    var treeIndex: Int
    var leftFeatures: [Double?]
    var rightFeatures: [Double?]
    var missingFeatures: [Double?]
    var expectedLeftLeaf: Double
    var expectedRightLeaf: Double
    var expectedMissingLeaf: Double

    private enum CodingKeys: String, CodingKey {
        case modelID = "model_id"
        case treeIndex = "tree_index"
        case leftFeatures = "left_features"
        case rightFeatures = "right_features"
        case missingFeatures = "missing_features"
        case expectedLeftLeaf = "expected_left_leaf"
        case expectedRightLeaf = "expected_right_leaf"
        case expectedMissingLeaf = "expected_missing_leaf"
    }
}
