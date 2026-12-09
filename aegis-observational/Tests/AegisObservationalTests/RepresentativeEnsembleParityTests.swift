import XCTest
#if canImport(Darwin)
import Darwin
#endif
@testable import AegisObservationalCore

final class RepresentativeEnsembleParityTests: XCTestCase {
    func testRepresentativeTrajectoryEnsembleMatchesPythonExactly() throws {
        let bytes = try Data(contentsOf: fixture("representative_trajectory_ensemble_v1.json"))
        let manifestBytes = try Data(contentsOf: fixture("lightweight_fixtures_manifest_v1.json"))
        let manifest = try JSONDecoder().decode(EnsembleManifest.self, from: manifestBytes)
        let recorded = try XCTUnwrap(manifest.files["representative_trajectory_ensemble_v1.json"])
        XCTAssertEqual(bytes.count, recorded.bytes)
        XCTAssertEqual(SHA256Digest.hex(bytes), recorded.sha256)

        let document = try JSONDecoder().decode(EnsembleDocument.self, from: bytes)
        XCTAssertEqual(document.schemaVersion, "aegis.representative_trajectory_ensemble.v1")
        XCTAssertEqual(document.weights, "synthetic")
        XCTAssertTrue(document.notATrainedCheckpoint)
        XCTAssertTrue(document.notPersonalHealthData)
        let architecture = document.architecture
        XCTAssertEqual(architecture.kind, "multi_horizon_ensemble")
        XCTAssertEqual(architecture.horizonSteps, 48)
        XCTAssertEqual(architecture.stepMinutes, 5)
        XCTAssertEqual(architecture.horizonMinutes, 240)
        XCTAssertEqual(architecture.independentEstimators, 40)
        XCTAssertEqual(architecture.conditionedEstimators, 40)
        XCTAssertEqual(architecture.residualEstimators, 25)
        XCTAssertEqual(architecture.numLeaves, 31)
        XCTAssertEqual(architecture.nodesPerTree, 61)
        XCTAssertEqual(architecture.maxDepth, 5)
        XCTAssertEqual(architecture.featureWidth, 60)
        XCTAssertEqual(architecture.trainingLearningRate, 0.05)
        XCTAssertEqual(architecture.formulaLearningRate, 1)
        XCTAssertEqual(architecture.fullHorizonForestCount, 3160)
        XCTAssertEqual(architecture.memberOrder, [
            "independent_horizon",
            "horizon_conditioned",
            "statistical_residual",
        ])
        XCTAssertEqual(document.cases.count, 48)

        let context = document.context.evaluationContext
        let before = memoryKilobytes()
        let clock = ContinuousClock()
        let coldStart = clock.now
        let independent = try CompiledLightweightModel(
            artifact: try XCTUnwrap(document.members["independent_horizon"])
        )
        let conditioned = try CompiledLightweightModel(
            artifact: try XCTUnwrap(document.members["horizon_conditioned"])
        )
        let residual = try CompiledLightweightModel(
            artifact: try XCTUnwrap(document.members["statistical_residual"])
        )
        let cold = clock.now - coldStart
        XCTAssertEqual(independent.nodeCount, 40 * 61 * 3)
        XCTAssertEqual(conditioned.nodeCount, 40 * 61 * 3)
        XCTAssertEqual(residual.nodeCount, 25 * 61 * 3)
        XCTAssertEqual(independent.artifact.modelFamily, "lightgbm_direct")
        XCTAssertEqual(conditioned.artifact.modelFamily, "lightgbm_direct")
        XCTAssertEqual(residual.artifact.modelFamily, "lightgbm_hybrid_ridge")
        XCTAssertEqual(conditioned.artifact.featureNames.last, "horizon_minutes")

        var points: [Double] = []
        let warmStart = clock.now
        for sample in document.cases {
            let weightSum = sample.weights.reduce(0, +)
            XCTAssertEqual(weightSum, 1.0, accuracy: 0, sample.id)
            XCTAssertTrue(sample.weights.allSatisfy { $0 >= 0 }, sample.id)
            let ind = try independent.predict(sample.features, context: context)
            let cond = try conditioned.predict(sample.conditionedFeatures, context: context)
            let res = try residual.predict(sample.features, context: context)
            assertExact(ind, sample.members.independentHorizon, sample.id + " independent")
            assertExact(cond, sample.members.horizonConditioned, sample.id + " conditioned")
            assertExact(res, sample.members.statisticalResidual, sample.id + " residual")
            let indPoint = try XCTUnwrap(ind.pointMgDl)
            let condPoint = try XCTUnwrap(cond.pointMgDl)
            let resPoint = try XCTUnwrap(res.pointMgDl)
            let indLow = try XCTUnwrap(ind.q05)
            let condLow = try XCTUnwrap(cond.q05)
            let resLow = try XCTUnwrap(res.q05)
            let indHigh = try XCTUnwrap(ind.q95)
            let condHigh = try XCTUnwrap(cond.q95)
            let resHigh = try XCTUnwrap(res.q95)
            let point = sample.weights[0] * indPoint
                + sample.weights[1] * condPoint
                + sample.weights[2] * resPoint
            let q05 = sample.weights[0] * indLow
                + sample.weights[1] * condLow
                + sample.weights[2] * resLow
            let q95 = sample.weights[0] * indHigh
                + sample.weights[1] * condHigh
                + sample.weights[2] * resHigh
            XCTAssertEqual(point, sample.expected.point, sample.id)
            XCTAssertEqual(q05, sample.expected.q05, sample.id)
            XCTAssertEqual(q95, sample.expected.q95, sample.id)
            XCTAssertLessThanOrEqual(q05, point, sample.id)
            XCTAssertLessThanOrEqual(point, q95, sample.id)
            points.append(point)
        }
        let warm = clock.now - warmStart
        XCTAssertEqual(points.count, 48)
        XCTAssertGreaterThan(Set(points).count, 1)
        let after = memoryKilobytes()
        let report = """
        REPRESENTATIVE cold_init_us=\(microseconds(cold)) \
        warm_trajectory_us=\(microseconds(warm)) \
        rss_kib_before=\(before.rss) rss_kib_after=\(after.rss) \
        peak_rss_kib=\(after.peak) \
        nodes=\(independent.nodeCount + conditioned.nodeCount + residual.nodeCount) \
        max_abs=0 steps=48 trees_per_member=40/40/25 leaves=31 depth=5
        """
        print(report)
        XCTAssertGreaterThan(microseconds(cold), 0)
        XCTAssertGreaterThan(microseconds(warm), 0)
        XCTAssertGreaterThan(after.peak, 0)
    }

    private func assertExact(_ prediction: LightweightPrediction, _ expected: EnsembleNumbers, _ label: String) {
        XCTAssertFalse(prediction.abstained, label)
        XCTAssertEqual(prediction.pointMgDl, expected.point, label)
        XCTAssertEqual(prediction.q05, expected.q05, label)
        XCTAssertEqual(prediction.q95, expected.q95, label)
    }

    private func fixture(_ name: String) -> URL {
        URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .appendingPathComponent("Fixtures/\(name)")
    }

    private func memoryKilobytes() -> (rss: Int, peak: Int) {
        let text = (try? String(contentsOfFile: "/proc/self/status", encoding: .utf8)) ?? ""
        func field(_ name: String) -> Int {
            for line in text.split(separator: "\n") where line.hasPrefix(name) {
                let digits = line.split(whereSeparator: { $0.isNumber == false })
                return Int(digits.first ?? "0") ?? 0
            }
            return 0
        }
        let rss = field("VmRSS:")
        let peak = field("VmHWM:")
        if rss == 0, peak == 0 {
            return darwinFootprint()
        }
        return (rss, peak)
    }

    private func darwinFootprint() -> (rss: Int, peak: Int) {
        #if canImport(Darwin)
        var info = mach_task_basic_info()
        var count = mach_msg_type_number_t(
            MemoryLayout<mach_task_basic_info>.size / MemoryLayout<natural_t>.size
        )
        let result = withUnsafeMutablePointer(to: &info) { pointer -> kern_return_t in
            pointer.withMemoryRebound(to: integer_t.self, capacity: Int(count)) { raw in
                task_info(
                    mach_task_self_,
                    task_flavor_t(MACH_TASK_BASIC_INFO),
                    raw,
                    &count
                )
            }
        }
        guard result == KERN_SUCCESS else { return (0, 0) }
        let kib = Int(info.resident_size / 1024)
        return (kib, kib)
        #else
        return (0, 0)
        #endif
    }

    private func microseconds(_ duration: Duration) -> Int64 {
        let parts = duration.components
        return parts.seconds * 1_000_000 + parts.attoseconds / 1_000_000_000_000
    }
}

private struct EnsembleManifest: Decodable {
    var files: [String: EnsembleManifestFile]
}

private struct EnsembleManifestFile: Decodable {
    var sha256: String
    var bytes: Int
}

private struct EnsembleDocument: Decodable {
    var schemaVersion: String
    var weights: String
    var notATrainedCheckpoint: Bool
    var notPersonalHealthData: Bool
    var architecture: EnsembleArchitecture
    var context: EnsembleContext
    var members: [String: LightweightModelArtifact]
    var cases: [EnsembleCase]

    private enum CodingKeys: String, CodingKey {
        case schemaVersion = "schema_version"
        case weights
        case notATrainedCheckpoint = "not_a_trained_checkpoint"
        case notPersonalHealthData = "not_personal_health_data"
        case architecture
        case context
        case members
        case cases
    }
}

private struct EnsembleArchitecture: Decodable {
    var kind: String
    var horizonSteps: Int
    var stepMinutes: Int
    var horizonMinutes: Int
    var independentEstimators: Int
    var conditionedEstimators: Int
    var residualEstimators: Int
    var numLeaves: Int
    var nodesPerTree: Int
    var maxDepth: Int
    var featureWidth: Int
    var trainingLearningRate: Double
    var formulaLearningRate: Double
    var fullHorizonForestCount: Int
    var memberOrder: [String]

    private enum CodingKeys: String, CodingKey {
        case kind
        case horizonSteps = "horizon_steps"
        case stepMinutes = "step_minutes"
        case horizonMinutes = "horizon_minutes"
        case independentEstimators = "independent_estimators"
        case conditionedEstimators = "conditioned_estimators"
        case residualEstimators = "residual_estimators"
        case numLeaves = "num_leaves"
        case nodesPerTree = "nodes_per_tree"
        case maxDepth = "max_depth"
        case featureWidth = "feature_width"
        case trainingLearningRate = "training_learning_rate"
        case formulaLearningRate = "formula_learning_rate"
        case fullHorizonForestCount = "full_horizon_forest_count"
        case memberOrder = "member_order"
    }
}

private struct EnsembleContext: Decodable {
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

private struct EnsembleCase: Decodable {
    var id: String
    var features: [Double?]
    var conditionedFeatures: [Double?]
    var weights: [Double]
    var members: EnsembleMemberOutputs
    var expected: EnsembleNumbers

    private enum CodingKeys: String, CodingKey {
        case id
        case features
        case conditionedFeatures = "conditioned_features"
        case weights
        case members
        case expected
    }
}

private struct EnsembleMemberOutputs: Decodable {
    var independentHorizon: EnsembleNumbers
    var horizonConditioned: EnsembleNumbers
    var statisticalResidual: EnsembleNumbers

    private enum CodingKeys: String, CodingKey {
        case independentHorizon = "independent_horizon"
        case horizonConditioned = "horizon_conditioned"
        case statisticalResidual = "statistical_residual"
    }
}

private struct EnsembleNumbers: Decodable {
    var point: Double
    var q05: Double
    var q95: Double
}
