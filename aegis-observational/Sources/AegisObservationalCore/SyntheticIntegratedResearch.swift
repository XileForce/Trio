#if canImport(CoreML)
import CoreML
import Darwin
import Foundation

public enum SyntheticResearchScenario: String, Sendable, CaseIterable {
    case ordinary, missingContext, unavailableModel, invalidArtifact, interrupted, storageFailure
}

enum SyntheticResearchError: Error, Equatable {
    case invalidFixture(String)
}

public struct SyntheticIntegratedResearch {
    public struct Parity: Codable, Sendable {
        public let maxAbs: Double
        public let meanAbs: Double
    }

    public struct Forecast: Codable, Sendable {
        public let horizon: Int
        public let point: Double?
        public let low: Double?
        public let high: Double?
    }

    public struct Observation: Codable, Sendable {
        public let minute: Int
        public let glucoseMgDl: Double
    }

    public struct Result: Codable, Sendable {
        public let scenario: String
        public let observationHistory: [Observation]
        public let treeIdentity: String
        public let contextIdentity: String
        public let contextStatus: String
        public let missingContextCells: Int
        public let tree: [Double?]
        public let forecasts: [Forecast]
        public let timings: [String: Double]
        public let archiveRecordID: String?
        public let archiveSHA256: String?
        public let archiveStatus: String
    }

    public static let identity = "synthetic_tree_lstm_ensemble_v1"
    public static let architecture = "lstm_typed_step_v1"
    static let horizons = Array(stride(from: 5, through: 240, by: 5))
    private static let memberNames = ["independent_horizon", "horizon_conditioned", "statistical_residual"]
    private static let contextCases = ["fully_observed", "missing_context", "alternate_masked", "all_missing", "boundary_pattern"]
    private static let components = ["lgbm": "synthetic_representative_ensemble_v1", "lstm": architecture]
    private static let normalization = "synthetic_affine_context288_v1"
    private static let weightsSHA = "0cf3db6e2401c2282473f664bae0d9a31a5d592adda976c9a4a642cb5d433cb5"
    private static let observationPrefix = [
        Observation(minute: -180, glucoseMgDl: 113),
        Observation(minute: -150, glucoseMgDl: 116),
        Observation(minute: -120, glucoseMgDl: 110),
        Observation(minute: -90, glucoseMgDl: 104),
        Observation(minute: -60, glucoseMgDl: 107),
        Observation(minute: -30, glucoseMgDl: 103),
    ]

    struct Example: Decodable {
        let id: String
        let raw: [Double?]
        let packed: [Float]
        let expected: [Double]
    }

    private struct TreeDocument: Decodable {
        struct Quantiles: Decodable {
            let point: Double
            let q05: Double
            let q95: Double
        }
        struct Row: Decodable {
            let features: [Double?]
            let conditionedFeatures: [Double?]
            let weights: [Double]
            let horizonMinutes: Int
            let expected: Quantiles
            let members: [String: Quantiles]
        }
        struct Context: Decodable {
            let inputSchemaVersion: String
            let dataAgeSeconds: Double
            let observationStalenessSeconds: Double
            let eligibilityFlags: [String]
        }
        let notATrainedCheckpoint: Bool
        let notPersonalHealthData: Bool
        let cases: [Row]
        let context: Context
    }

    private struct ArtifactMembers: Decodable {
        let members: [String: LightweightModelArtifact]
    }

    private struct AssetManifest: Decodable {
        let schemaVersion: String
        let architectureId: String
        let precision: String
        let evidenceClassification: String
        let prohibitedForTreatment: Bool
        let syntheticWeightSha256: String
        let inputShape: [Int]
        let outputShape: [Int]
        let filesSha256: [String: String]
    }

    private struct TreeManifest: Decodable {
        struct Entry: Decodable { let sha256: String }
        let files: [String: Entry]
    }

    let examples: [Example]
    private let trees: [CompiledLightweightModel]
    private let treeDocument: TreeDocument
    private let treeSHA: String
    private let models: [String: MLModel]
    let fixtures: URL
    public let initialization: [String: Double]

    public init(fixtures: URL) throws {
        self.fixtures = fixtures
        let start = ContinuousClock.now
        let decoder = JSONDecoder()
        decoder.keyDecodingStrategy = .convertFromSnakeCase
        let name = "representative_trajectory_ensemble_v1.json"
        let bytes = try Data(contentsOf: fixtures.appendingPathComponent(name))
        let manifest = try decoder.decode(TreeManifest.self, from: Data(contentsOf:
            fixtures.appendingPathComponent("lightweight_fixtures_manifest_v1.json")))
        treeSHA = SHA256Digest.hex(bytes)
        try Self.require(treeSHA == manifest.files[name]?.sha256, "tree checksum")
        let document = try decoder.decode(TreeDocument.self, from: bytes)
        // LightweightModelArtifact owns its own snake-case Codable contract.
        let rawMembers = try JSONDecoder().decode(ArtifactMembers.self, from: bytes).members
        trees = try Self.memberNames.map { name in
            guard let artifact = rawMembers[name] else { throw SyntheticResearchError.invalidFixture(name) }
            return try CompiledLightweightModel(artifact: artifact)
        }
        try Self.require(document.notATrainedCheckpoint && document.notPersonalHealthData &&
            document.cases.map(\.horizonMinutes) == Self.horizons, "tree identity or horizons")
        treeDocument = document
        examples = try decoder.decode([Example].self, from: Data(contentsOf: fixtures.appendingPathComponent("context.json")))
        try Self.require(examples.map(\.id) == Self.contextCases, "reference case inventory")
        let treeMs = Self.elapsed(start)
        var loaded: [String: MLModel] = [:]
        var timing = ["tree_and_fixture_ms": treeMs]
        for precision in ["fp32", "fp16"] {
            let before = ContinuousClock.now
            loaded[precision] = try Self.load(fixtures: fixtures, precision: precision)
            timing["\(precision)_verify_compile_load_ms"] = Self.elapsed(before)
        }
        models = loaded
        timing["total_ms"] = Self.elapsed(start)
        initialization = timing
    }

    static func pack(_ raw: [Double?], steps: Int = 288) throws -> [Float] {
        try require(steps == 288 && raw.count == steps * 19, "context must be 288 × 19")
        var output: [Float] = []
        output.reserveCapacity(steps * 38)
        for step in 0..<steps {
            let row = raw[(step * 19)..<((step + 1) * 19)]
            for value in row {
                let normalized = value.map { Float(($0 - 2) / 4) } ?? 0
                try require(normalized.isFinite, "nonfinite context")
                output.append(normalized)
            }
            output.append(contentsOf: row.map { $0 == nil ? 0 : 1 })
        }
        return output
    }

    public static func verifyArtifact(fixtures: URL, precision: String, identity: String = architecture) throws {
        try require(["fp32", "fp16"].contains(precision) && identity == architecture, "model identity")
        let package = fixtures.appendingPathComponent("\(identity)_\(precision).mlpackage")
        try require(FileManager.default.fileExists(atPath: package.path), "missing model package")
        let decoder = JSONDecoder()
        decoder.keyDecodingStrategy = .convertFromSnakeCase
        let manifest = try decoder.decode(AssetManifest.self, from: Data(contentsOf:
            fixtures.appendingPathComponent("\(precision).manifest.json")))
        try require(manifest.schemaVersion == "aegis.synthetic_coreml_artifact.v1" &&
            manifest.architectureId == architecture && manifest.precision == precision &&
            manifest.evidenceClassification == "synthetic_fixture" && manifest.prohibitedForTreatment &&
            manifest.syntheticWeightSha256 == weightsSHA &&
            manifest.inputShape == [1, 288, 38] && manifest.outputShape == [1, 48, 3], "artifact manifest")
        let files = ["Manifest.json", "Data/com.apple.CoreML/model.mlmodel", "Data/com.apple.CoreML/weights/weight.bin"]
        try require(Set(manifest.filesSha256.keys) == Set(files), "package inventory")
        guard let enumerator = FileManager.default.enumerator(at: package,
            includingPropertiesForKeys: [.isRegularFileKey, .isSymbolicLinkKey]) else {
            throw SyntheticResearchError.invalidFixture("missing model package")
        }
        var verified: Set<String> = []
        for case let file as URL in enumerator {
            let values = try file.resourceValues(forKeys: [.isRegularFileKey, .isSymbolicLinkKey])
            try require(values.isSymbolicLink != true, "package symlink")
            if values.isRegularFile == true {
                let path = String(file.path.dropFirst(package.path.count + 1))
                try require(SHA256Digest.hex(Data(contentsOf: file)) == manifest.filesSha256[path], "package digest")
                verified.insert(path)
            }
        }
        try require(verified == Set(files), "missing model package files")
    }

    static func load(fixtures: URL, precision: String, computeUnits: MLComputeUnits = .cpuOnly) throws -> MLModel {
        try verifyArtifact(fixtures: fixtures, precision: precision)
        let package = fixtures.appendingPathComponent("\(architecture)_\(precision).mlpackage")
        let compiled = try MLModel.compileModel(at: package)
        defer { try? FileManager.default.removeItem(at: compiled) }
        let config = MLModelConfiguration()
        config.computeUnits = computeUnits
        return try MLModel(contentsOf: compiled, configuration: config)
    }

    public func predictPreparedContext(_ packed: [Float], precision: String) throws -> [Double] {
        try Self.require(packed.count == 288 * 38 && packed.allSatisfy(\.isFinite), "Core ML input shape or values")
        guard let model = models[precision] else { throw SyntheticResearchError.invalidFixture("model unavailable") }
        return try Self.predict(model: model, packed: packed)
    }

    static func predict(model: MLModel, packed: [Float]) throws -> [Double] {
        let input = try MLMultiArray(shape: [1, 288, 38], dataType: .float32)
        input.withUnsafeMutableBufferPointer(ofType: Float.self) { buffer, _ in
            _ = buffer.initialize(from: packed)
        }
        let output = try model.prediction(from: MLDictionaryFeatureProvider(dictionary: ["features": input]))
        guard output.featureNames.count == 1, let name = output.featureNames.first,
              let values = output.featureValue(for: name)?.multiArrayValue,
              values.shape.map(\.intValue) == [1, 48, 3] else {
            throw SyntheticResearchError.invalidFixture("Core ML output shape")
        }
        let result = try (0..<48).flatMap { step in
            try (0..<3).map { quantile in
                let value = values[[0, NSNumber(value: step), NSNumber(value: quantile)]].doubleValue
                try Self.require(value.isFinite, "nonfinite Core ML output")
                return value
            }
        }
        return result
    }

    public func verifyParity() throws -> [String: Parity] {
        var report: [String: Parity] = [:]
        for precision in ["fp32", "fp16"] {
            for example in examples {
                let packed = try Self.pack(example.raw)
                try Self.require(packed == example.packed && example.expected.count == 144, "packed reference mismatch")
                let errors = zip(try predictPreparedContext(packed, precision: precision), example.expected).map { abs($0 - $1) }
                guard let maximum = errors.max(), errors.allSatisfy(\.isFinite),
                      maximum <= (precision == "fp32" ? 0.001 : 0.05) else {
                    throw SyntheticResearchError.invalidFixture("Core ML numerical parity")
                }
                report["\(precision)/\(example.id)"] = Parity(maxAbs: maximum, meanAbs: errors.reduce(0, +) / 144)
            }
        }
        return report
    }

    public func run(_ scenario: SyntheticResearchScenario, exportRoot: URL?) throws -> Result {
        try run(scenario, exportRoot: exportRoot, writer: nil)
    }

    func run(_ scenario: SyntheticResearchScenario, exportRoot: URL?, writer: SyntheticShadowArchive.Writer?) throws -> Result {
        let start = ContinuousClock.now
        try Task.checkCancellation()
        let example = examples[scenario == .missingContext ? 3 : 0]
        let packed = try Self.pack(example.raw)
        try Self.require(packed == example.packed, "packed reference mismatch")
        let names = ["bg_now", "bg_roc_15m", "hr"] + (3..<60).map { String(format: "ctx_%02d", $0) }
        let prepared = try treeDocument.cases.map { row in
            try Self.require(row.features.count == names.count && row.weights.count == 3 &&
                row.conditionedFeatures == row.features + [Double(row.horizonMinutes)], "tree feature order or weights")
            let named = Dictionary(uniqueKeysWithValues: zip(names + ["horizon_minutes"], row.conditionedFeatures))
            return try trees.map { tree in
                try tree.artifact.featureNames.map { name -> Double? in
                    guard let value = named[name] else { throw SyntheticResearchError.invalidFixture("tree column \(name)") }
                    return value
                }
            }
        }
        let prepMs = Self.elapsed(start)
        let eval = treeDocument.context
        let context = EvaluationContext(inputSchemaVersion: eval.inputSchemaVersion, dataAgeSeconds: eval.dataAgeSeconds,
            observationStalenessSeconds: eval.observationStalenessSeconds, eligibilityFlags: Set(eval.eligibilityFlags))
        let treeStart = ContinuousClock.now
        let rawTree = try prepared.map { features in
            try zip(trees, features).map { try $0.predict($1, context: context) }
        }
        let treeMs = Self.elapsed(treeStart)
        let lstmStart = ContinuousClock.now
        let contextStatus: String
        let lstm: [Double]?
        switch scenario {
        case .missingContext:
            contextStatus = "Missing context"
            lstm = nil
        case .unavailableModel:
            let missing = fixtures.appendingPathComponent("unavailable")
            try Self.expectRejection(.invalidFixture("missing model package")) {
                try Self.verifyArtifact(fixtures: missing, precision: "fp32")
            }
            contextStatus = "Model unavailable"
            lstm = nil
        case .invalidArtifact:
            let invalid = fixtures.appendingPathComponent("invalid")
            try Self.expectRejection(.invalidFixture("package digest")) {
                try Self.verifyArtifact(fixtures: invalid, precision: "fp32")
            }
            contextStatus = "Invalid artifact rejected"
            lstm = nil
        default:
            contextStatus = "FP32 inference available"
            lstm = try predictPreparedContext(packed, precision: "fp32")
        }
        let lstmMs = Self.elapsed(lstmStart)
        let combineStart = ContinuousClock.now
        let treePoints: [Double?] = try zip(rawTree, treeDocument.cases).map { predictions, row in
            var blended = [0.0, 0, 0]
            for (index, prediction) in predictions.enumerated() {
                guard !prediction.abstained, let point = prediction.pointMgDl,
                      let low = prediction.q05, let high = prediction.q95,
                      let expected = row.members[Self.memberNames[index]] else { return nil }
                try Self.require(point == expected.point && low == expected.q05 && high == expected.q95,
                    "tree member numerical parity")
                for (q, value) in [point, low, high].enumerated() { blended[q] += row.weights[index] * value }
            }
            try Self.require(blended == [row.expected.point, row.expected.q05, row.expected.q95],
                "tree ensemble numerical parity")
            return blended[0]
        }
        // Toy output transform and calibration, independent of all frozen personalized parameters.
        let contextual = Self.horizons.indices.map { index in lstm.map { 110 + 12 * $0[index * 3 + 1] } }
        let points: [Double?] = zip(treePoints, contextual).map { tree, context in
            guard let tree, let context else { return nil }
            return 0.75 * tree + 0.25 * context + 2
        }
        let method = SyntheticMethodCReliability(intercepts: Array(repeating: 3, count: 48),
            disagreementSlopes: Array(repeating: 0.125, count: 48), conformalMultipliers: Array(repeating: 1.5, count: 48),
            forecastComponentIDs: Self.components, normalizationID: Self.normalization)
        let uncertainty = try method.predictUncertainty(lgbmPred: treePoints, lstmPred: contextual, pointForecast: points,
            forecastComponentIDs: Self.components, normalizationID: Self.normalization)
        let forecast = try Self.horizons.enumerated().map { index, horizon in
            if lstm != nil {
                let tree = treeDocument.cases[index].expected.point
                let context = 110 + 12 * example.expected[index * 3 + 1]
                let point = 0.75 * tree + 0.25 * context + 2
                let half = (3 + 0.125 * abs(context - tree)) * 1.5
                guard uncertainty.validMask[index], let actual = points[index], let low = uncertainty.low[index],
                      let high = uncertainty.high[index], low <= actual, actual <= high,
                      abs(actual - point) <= 0.003, abs(low - (point - half)) <= 0.00525,
                      abs(high - (point + half)) <= 0.00525 else {
                    throw SyntheticResearchError.invalidFixture("integrated reference parity")
                }
            } else {
                try Self.require(points[index] == nil && !uncertainty.validMask[index] &&
                    uncertainty.low[index] == nil && uncertainty.high[index] == nil, "missingness propagation")
            }
            return Forecast(horizon: horizon, point: points[index], low: uncertainty.low[index], high: uncertainty.high[index])
        }
        let combineMs = Self.elapsed(combineStart)
        if scenario == .interrupted { withUnsafeCurrentTask { $0?.cancel() } }
        try Task.checkCancellation()
        let exportStart = ContinuousClock.now
        var recordID: String?
        var digest: String?
        var archiveStatus = "Not exported"
        if let exportRoot {
            do {
                let exported = try export(forecast: forecast, scenario: scenario, contextStatus: contextStatus,
                    latency: Self.elapsed(start), root: exportRoot, writer: writer)
                recordID = exported.recordID
                digest = exported.digest
                archiveStatus = "Archive checksums verified"
            } catch is CancellationError {
                throw CancellationError()
            } catch {
                archiveStatus = "Research storage failed; no archive published"
            }
        }
        let history = Self.observationPrefix + [Observation(minute: 0, glucoseMgDl: treeDocument.cases[0].features[0]!)]
        return Result(scenario: scenario.rawValue, observationHistory: history,
            treeIdentity: Self.components["lgbm"]!, contextIdentity: Self.architecture, contextStatus: contextStatus,
            missingContextCells: example.raw.filter { $0 == nil }.count, tree: treePoints, forecasts: forecast,
            timings: ["preprocessing_ms": prepMs, "tree_ms": treeMs, "lstm_ms": lstmMs,
                "ensemble_uncertainty_ms": combineMs, "serialization_ms": Self.elapsed(exportStart),
                "complete_ms": Self.elapsed(start)], archiveRecordID: recordID, archiveSHA256: digest, archiveStatus: archiveStatus)
    }

    private func export(forecast: [Forecast], scenario: SyntheticResearchScenario, contextStatus: String,
                        latency: Double, root: URL, writer: SyntheticShadowArchive.Writer? = nil) throws -> (recordID: String, digest: String) {
        let recordID = "sim-synthetic-\(scenario.rawValue)-\(UUID().uuidString)"
        let pairs = forecast.map { ("\($0.horizon)m", $0) }
        let point: [String: Any] = Dictionary(uniqueKeysWithValues: pairs.map { ($0, $1.point as Any? ?? NSNull()) })
        let available = Dictionary(uniqueKeysWithValues: pairs.map { ($0, $1.point != nil) })
        let uncertainty = Dictionary(uniqueKeysWithValues: pairs.compactMap { key, value in
            guard let lo = value.low, let pt = value.point, let hi = value.high else { return nil as (String, [String: Double])? }
            return (key, ["low": lo, "point": pt, "high": hi])
        })
        let record: [String: Any] = [
            "record_id": recordID, "origin_utc": 1_800_000_000, "input_cutoff_utc": 1_800_000_000,
            "generated_utc": 1_800_000_001, "recorded_utc": 1_800_000_002,
            "model_identity": Self.identity, "freeze_receipt_sha256": treeSHA,
            "component_identities": Self.components, "synthetic_lstm_weight_sha256": Self.weightsSHA,
            "feature_contract_id": Self.normalization, "calibration_identity": "synthetic_plus2_methodc_v1",
            "supported_horizons_min": Self.horizons, "forecast_units": "mg/dL", "ml_forecasts": point,
            "forecast_availability": available, "uncertainty": uncertainty, "native_trio_scenarios": [:],
            "input_availability": ["synthetic_cgm": true, "contextual_lstm_reason": contextStatus],
            "inference_perf_ms": latency, "evidence_classification": "synthetic_fixture",
        ]
        let digest = try SyntheticShadowArchive.publish(record: record, id: recordID, root: root, writer: writer)
        return (recordID: recordID, digest: digest)
    }

    public static func memory() -> [String: UInt64] {
        var result: [String: UInt64] = [:]
        result["current_rss_bytes"] = ResourceMonitor.readResidentBytes()
        var usage = rusage()
        if getrusage(RUSAGE_SELF, &usage) == 0 { result["peak_rss_bytes"] = UInt64(usage.ru_maxrss) }
        return result
    }

    private static func require(_ condition: @autoclosure () throws -> Bool, _ label: String) throws {
        if try !condition() { throw SyntheticResearchError.invalidFixture(label) }
    }

    private static func expectRejection(_ expected: SyntheticResearchError, _ operation: () throws -> Void) throws {
        do { try operation() } catch let error as SyntheticResearchError where error == expected { return }
        throw SyntheticResearchError.invalidFixture("invalid package was accepted")
    }

    private static func elapsed(_ start: ContinuousClock.Instant) -> Double {
        let time = (ContinuousClock.now - start).components
        return Double(time.seconds) * 1_000 + Double(time.attoseconds) / 1e15
    }
}
#endif
