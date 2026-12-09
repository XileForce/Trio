import XCTest
@testable import AegisObservationalCore

final class RawTrajectoryParityTests: XCTestCase {
    func testRawArchiveProducesThePythonTrajectory() throws {
        let data = try Data(contentsOf: fixture("phase17_raw_trajectory_parity_v1.json"))
        let document = try JSONDecoder().decode(RawTrajectoryDocument.self, from: data)
        XCTAssertEqual(document.schemaVersion, "aegis.phase17_raw_trajectory.v1")
        XCTAssertEqual(document.featureNames, NativeContextualFeatures.names)
        XCTAssertEqual(document.horizonSteps, 48)
        XCTAssertEqual(document.independent.count, 48)
        XCTAssertEqual(document.residual.count, 48)
        XCTAssertTrue(document.prohibitedForTreatment)
        XCTAssertEqual(
            document.components,
            ["independent_horizon", "horizon_conditioned", "statistical_residual"]
        )

        let independent = try document.independent.map { try CompiledLightweightModel(artifact: $0) }
        let conditioned = try CompiledLightweightModel(artifact: document.conditioned)
        let residual = try document.residual.map { try CompiledLightweightModel(artifact: $0) }
        var featureGap = 0.0
        var trajectoryGap = 0.0
        for sample in document.cases {
            let row = NativeContextualFeatures.row(
                archive: document.archive,
                originUTC: sample.originUTC
            )
            XCTAssertEqual(row.count, sample.expectedFeatures.count)
            for (actual, expected) in zip(row, sample.expectedFeatures) {
                featureGap = max(featureGap, abs(actual - expected))
            }
            let trajectory = try NativeContextualFeatures.trajectory(
                archive: document.archive,
                originUTC: sample.originUTC,
                independent: independent,
                conditioned: conditioned,
                residual: residual,
                weights: document.ensembleWeights
            )
            XCTAssertEqual(trajectory.count, 48)
            for (actual, expected) in zip(trajectory, sample.expectedTrajectory) {
                trajectoryGap = max(trajectoryGap, abs(actual - expected))
            }
        }
        XCTAssertEqual(featureGap, 0, "feature gap \(featureGap)")
        XCTAssertEqual(trajectoryGap, 0, "trajectory gap \(trajectoryGap)")

        let probe = document.leakProbe
        let hidden = NativeContextualFeatures.row(
            archive: document.leakArchive,
            originUTC: probe.originUTC
        )
        XCTAssertEqual(hidden[0], probe.causalBgNow)
        XCTAssertNotEqual(hidden[0], 999)
    }

    private func fixture(_ name: String) -> URL {
        URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .appendingPathComponent("Fixtures/\(name)")
    }
}

private struct RawTrajectoryDocument: Decodable {
    var schemaVersion: String
    var featureNames: [String]
    var horizonSteps: Int
    var components: [String]
    var archive: NativeContextualArchive
    var leakArchive: NativeContextualArchive
    var independent: [LightweightModelArtifact]
    var conditioned: LightweightModelArtifact
    var residual: [LightweightModelArtifact]
    var ensembleWeights: [[Double]]
    var leakProbe: LeakProbe
    var cases: [RawTrajectoryCase]
    var prohibitedForTreatment: Bool

    private enum CodingKeys: String, CodingKey {
        case schemaVersion = "schema_version"
        case featureNames = "feature_names"
        case horizonSteps = "horizon_steps"
        case components
        case archive
        case leakArchive = "leak_archive"
        case independent
        case conditioned
        case residual
        case ensembleWeights = "ensemble_weights"
        case leakProbe = "leak_probe"
        case cases
        case prohibitedForTreatment = "prohibited_for_treatment"
    }
}

private struct LeakProbe: Decodable {
    var originUTC: Int
    var causalBgNow: Double

    private enum CodingKeys: String, CodingKey {
        case originUTC = "origin_utc"
        case causalBgNow = "causal_bg_now"
    }
}

private struct RawTrajectoryCase: Decodable {
    var originUTC: Int
    var expectedFeatures: [Double]
    var expectedTrajectory: [Double]

    private enum CodingKeys: String, CodingKey {
        case originUTC = "origin_utc"
        case expectedFeatures = "expected_features"
        case expectedTrajectory = "expected_trajectory"
    }
}
