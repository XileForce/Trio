#if canImport(CoreML)
import Foundation

public enum NativeStructuralVerification {
    public struct Report: Codable, Sendable {
        public let fixtureSHA256: String
        public let maxDifferences: [String: Double]
        public let milliseconds: [String: Double]
        public let p95Milliseconds: [String: Double]
        public let repetitions: Int
        public let memoryBefore: [String: UInt64]
        public let memoryAfter: [String: UInt64]
    }

    private struct Fixture: Decodable {
        struct Graph: Decodable {
            struct Ridge: Decodable {
                let imputer_statistics: [Double]
                let scaler_mean: [Double]
                let scaler_scale: [Double]
                let ridge_coef: [Double]
                let ridge_intercept: Double
            }
            let specs: [[Double]]
            let keep: [Bool]
            let ridge: Ridge
            let weights: [[Double]]
            let unavailable: [Int]
            let expected: [String: [[Double?]]]

            func compile(_ schema: ResearchFeatureSchema) throws -> NativeExtendedResearchGraph {
                let names = schema.names
                let subset = zip(names, keep).compactMap { $1 ? $0 : nil }
                guard specs.count == 3, specs.allSatisfy({ $0.count == 4 }) else {
                    throw NativeResearchContractError.graphShape
                }
                func model(_ index: Int, names: [String]) throws -> CompiledLightweightModel {
                    let spec = specs[index]
                    guard let feature = Int(exactly: spec[0]), names.indices.contains(feature) else {
                        throw NativeResearchContractError.graphShape
                    }
                    let tree = LightweightTree(nodes: [
                        .split(nodeID: 0, feature: feature, threshold: spec[1], left: 1, right: 2, defaultLeft: true),
                        .leaf(spec[2], nodeID: 1), .leaf(spec[3], nodeID: 2),
                    ])
                    let booster = TreeBooster(trees: [tree])
                    let artifact = LightweightModelArtifact(modelID: "synthetic_stump_\(index)",
                        modelFamily: "lightgbm_direct", horizonMinutes: 5, featureNames: names,
                        preprocessing: PreprocessingSpec(imputerMedians: Array(repeating: 0, count: names.count)),
                        abstention: AbstentionSpec(minFiniteFeatures: 0, maxMissingFraction: 1, minCgmMgDl: 0, maxCgmMgDl: 500),
                        trees: booster, quantileHeads: ["0.05": QuantileHead(trees: booster), "0.95": QuantileHead(trees: booster)])
                    return try CompiledLightweightModel(artifact: artifact.sealed())
                }
                let direct = try model(0, names: names)
                let conditioned = try model(1, names: names + ["horizon_minutes"])
                let residual = try NativeExtendedResearchGraph.Residual(booster: model(2, names: subset),
                    imputer: ridge.imputer_statistics, mean: ridge.scaler_mean, scale: ridge.scaler_scale,
                    coefficients: ridge.ridge_coef, intercept: ridge.ridge_intercept)
                return try NativeExtendedResearchGraph(schema: schema,
                    independent: (0..<48).map { unavailable.contains($0) ? nil : direct }, conditioned: conditioned,
                    residual: Array(repeating: residual, count: 48), keep: keep, weights: weights)
            }
        }

        let version: String
        let tolerance: [String: Double]
        let records: [CausalResearchGlucose]
        let cutoffs: [Int]
        let integratedOrigins: [Int]?
        let causalNames: [String]
        let causalExpected: [[Double?]]
        let shortSchema: ResearchFeatureSchema
        let longSchema: ResearchFeatureSchema
        let shortRows: [[Double?]]
        let longRows: [[Double?]]
        let broad: Graph
        let recent: Graph
        let parentWeights: [[Double]]
        let parent: [[Double?]]
        let contextNames: [String]
        let raw: [[[Float?]]]
        let packed: [[[Float]]]
        let stats: [ResearchContext288.Stats]
        let targetCenter: Double
        let targetScale: Double
        let tensor: [[[Double]]]
        let restored: [[Double?]]
        let blend: [[Double?]]
        let offsets: [Double?]
        let pads: [Double?]
        let corrected: [[Double?]]
        let low: [[Double?]]
        let high: [[Double?]]
        let intercepts: [Double]
        let slopes: [Double]
        let multipliers: [Double]
        let dependencies: [String: String]
        let normalization: String
        let errHat: [[Double?]]
        let halfWidth: [[Double?]]
        let valid: [[Bool]]
        let methodLow: [[Double?]]
        let methodHigh: [[Double?]]
    }

    public enum Error: Swift.Error {
        case fixture(String)
        case mismatch(String, Int, Double?, Double?)
    }

    public static func verify(fixture url: URL, coreML: SyntheticIntegratedResearch, repetitions: Int = 20,
                              exportRoot: URL? = nil, offline: OfflineResearchPreparation? = nil) throws -> Report {
        let before = SyntheticIntegratedResearch.memory()
        let start = ContinuousClock.now
        let data = try Data(contentsOf: url)
        let digest = SHA256Digest.hex(data)
        let f = try JSONDecoder().decode(Fixture.self, from: data)
        guard f.cutoffs.count >= 6, (f.integratedOrigins == nil) == (offline == nil),
              f.integratedOrigins.map({ $0.count == 3 }) ?? true else { throw Error.fixture("offline inputs") }
        let origins = f.integratedOrigins ?? [0,3,5].map { f.cutoffs[$0] }
        let short = try ResearchFeatureSchema(identity: f.shortSchema.identity, names: f.shortSchema.names, units: f.shortSchema.units)
        let long = try ResearchFeatureSchema(identity: f.longSchema.identity, names: f.longSchema.names, units: f.longSchema.units)
        guard f.version == "phase128_public_synthetic_v1", short.names.count == 44, long.names.count == 72,
              f.causalNames == NativeCausalResearchFeatures.supported, f.raw.count == 3, f.tensor.count == 3,
              f.longRows.count == f.raw.count, repetitions > 0 else { throw Error.fixture("schema or batch") }
        let broad = try f.broad.compile(long)
        let recent = try f.recent.compile(long)
        let method = SyntheticMethodCReliability(intercepts: f.intercepts, disagreementSlopes: f.slopes,
            conformalMultipliers: f.multipliers, forecastComponentIDs: f.dependencies, normalizationID: f.normalization)
        let initMs = elapsed(start)
        var maxima: [String: Double] = [:]
        var samples: [String: [Double]] = [:]
        func check(_ name: String, _ actual: [Double?], _ expected: [Double?], _ tolerance: String) throws {
            guard actual.count == expected.count, let limit = f.tolerance[tolerance] else { throw Error.fixture(name) }
            for (index, values) in zip(actual, expected).enumerated() {
                switch values {
                case (nil, nil): continue
                case let (x?, y?) where abs(x - y) <= limit:
                    maxima[name] = max(maxima[name, default: 0], abs(x - y))
                default: throw Error.mismatch(name, index, values.0, values.1)
                }
            }
        }
        func checkMatrix(_ name: String, _ actual: [[Double?]], _ expected: [[Double?]], _ tolerance: String) throws {
            guard actual.count == expected.count else { throw Error.fixture(name) }
            for (left, right) in zip(actual, expected) { try check(name, left, right, tolerance) }
        }
        func mark(_ name: String, _ start: ContinuousClock.Instant, record: Bool) {
            if record { samples[name, default: []].append(elapsed(start)) }
        }
        for iteration in 0...repetitions {
            try Task.checkCancellation()
            let record = iteration > 0
            let total = ContinuousClock.now
            let causal = f.cutoffs.map { cutoff in
                let row = NativeCausalResearchFeatures.row(f.records, cutoff: cutoff)
                return f.causalNames.map { row[$0] }
            }
            let featureRows = offline.map { preparation in origins.map { preparation.features(cutoff: $0) } }
            let longRows = featureRows?.map { row in long.names.map { row[$0] } } ?? f.longRows
            let shortRows = featureRows?.map { row in short.names.map { row[$0] } } ?? f.shortRows
            let provided = try shortRows.map { try short.validate(names: short.names, values: $0) }
            let raw = try offline.map { preparation in try origins.map { try preparation.context(cutoff: $0) } } ?? f.raw
            let packed = try raw.map { try ResearchContext288.pack(names: f.contextNames, rows: $0, stats: f.stats) }
            mark("preprocessing", total, record: record)
            let treeStart = ContinuousClock.now
            let l = try broad.predict(names: long.names, rows: longRows)
            let r = try recent.predict(names: long.names, rows: longRows)
            mark("tree_inference", treeStart, record: record)
            let mlStart = ContinuousClock.now
            let tensor = try packed.map { try coreML.predictPreparedContext($0, precision: "fp32") }
            mark("coreml_fp32", mlStart, record: record)
            let arithmeticStart = ContinuousClock.now
            let restored = try tensor.map { try ResearchContext288.inverseMedian($0, center: f.targetCenter, scale: f.targetScale) }
            let parents = try zip(l.ensemble, r.ensemble).map { try ResearchComposition.parent(broad: $0, recent: $1, weights: f.parentWeights) }
            let equal = try zip(parents, restored).map { try ResearchComposition.equal(parent: $0, contextual: $1) }
            let calibration = try equal.map { try ResearchComposition.calibrated($0, offsets: f.offsets, pads: f.pads) }
            let reliability = try parents.indices.map { index in
                try method.predictUncertainty(lgbmPred: parents[index], lstmPred: restored[index], pointForecast: calibration[index].point,
                    forecastComponentIDs: f.dependencies, normalizationID: f.normalization)
            }
            mark("ensemble_calibration_method_c", arithmeticStart, record: record)
            mark("structural_total_without_export", total, record: record)
            if let root = exportRoot {
                let exportStart = ContinuousClock.now
                for index in calibration.indices {
                    try publish(uncertainty: reliability[index], origin: origins[index], digest: digest,
                                featureIdentity: long.identity, elapsedMS: elapsed(total), root: root)
                }
                mark("structural_archive_publication", exportStart, record: record)
                mark("structural_total_with_export", total, record: record)
            }
            if record { continue }
            try checkMatrix("causal", causal, f.causalExpected, "features")
            try checkMatrix("short_schema_values", provided, f.shortRows, offline == nil ? "packed" : "features")
            try checkMatrix("long_schema_values", longRows.map { try long.validate(names: long.names, values: $0) },
                            f.longRows, offline == nil ? "packed" : "features")
            try checkMatrix("packed", packed.map { $0.map { Double($0) } },
                f.packed.map { $0.flatMap { $0.map { Double($0) } } }, "packed")
            for (label, graph, expected) in [("broad", l, f.broad.expected), ("recent", r, f.recent.expected)] {
                for (key, actual) in [("independent", graph.independent), ("conditioned", graph.conditioned),
                                      ("residual", graph.residual), ("ensemble", graph.ensemble)] {
                    guard let matrix = expected[key] else { throw Error.fixture(key) }
                    try checkMatrix("\(label)_\(key)", actual, matrix, "graph")
                }
            }
            try checkMatrix("parent", parents, f.parent, "graph")
            let expectedTensor = f.tensor.map { $0.flatMap { $0 } }
            for index in tensor.indices {
                try check("coreml_fp32", tensor[index].map(Optional.some), expectedTensor[index].map(Optional.some), "fp32")
                let fp16 = try coreML.predictPreparedContext(packed[index], precision: "fp16")
                try check("coreml_fp16", fp16.map(Optional.some), expectedTensor[index].map(Optional.some), "fp16")
            }
            try checkMatrix("inverse_target", restored, f.restored, "restored")
            try checkMatrix("equal", equal, f.blend, "arithmetic")
            try checkMatrix("calibrated_point", calibration.map(\.point), f.corrected, "arithmetic")
            try checkMatrix("calibrated_low", calibration.map(\.low), f.low, "arithmetic")
            try checkMatrix("calibrated_high", calibration.map(\.high), f.high, "arithmetic")
            try checkMatrix("method_error", reliability.map(\.errHat), f.errHat, "arithmetic")
            try checkMatrix("method_half_width", reliability.map(\.halfWidth), f.halfWidth, "arithmetic")
            try checkMatrix("method_low", reliability.map(\.low), f.methodLow, "arithmetic")
            try checkMatrix("method_high", reliability.map(\.high), f.methodHigh, "arithmetic")
            guard reliability.map(\.validMask) == f.valid else { throw Error.fixture("Method C valid mask") }
        }
        var medians = samples.mapValues { values in
            let ordered = values.sorted()
            return (ordered[(ordered.count - 1) / 2] + ordered[ordered.count / 2]) / 2
        }
        medians["structural_initialization"] = initMs
        let p95 = samples.mapValues { $0.sorted()[Int(ceil(0.95 * Double($0.count))) - 1] }
        return Report(fixtureSHA256: digest, maxDifferences: maxima,
            milliseconds: medians, p95Milliseconds: p95, repetitions: repetitions,
            memoryBefore: before, memoryAfter: SyntheticIntegratedResearch.memory())
    }

    private static func publish(uncertainty: SyntheticMethodCReliability.Result, origin: Int, digest: String,
                                featureIdentity: String, elapsedMS: Double, root: URL) throws {
        let id = "phase128-structural-\(UUID().uuidString)"
        let keys = NativeExtendedResearchGraph.horizons.map { "\($0)m" }
        let points: [String: Any] = Dictionary(uniqueKeysWithValues: zip(keys, uncertainty.point.map { $0 as Any? ?? NSNull() }))
        let availability = Dictionary(uniqueKeysWithValues: zip(keys, uncertainty.point.map { $0 != nil }))
        let intervals = Dictionary(uniqueKeysWithValues: keys.indices.compactMap { index -> (String, [String: Double])? in
            guard let low = uncertainty.low[index], let point = uncertainty.point[index],
                  let high = uncertainty.high[index] else { return nil }
            return (keys[index], ["low": low, "point": point, "high": high])
        })
        let body: [String: Any] = [
            "record_id": id, "origin_utc": origin, "input_cutoff_utc": origin, "generated_utc": origin + 1,
            "recorded_utc": origin + 2, "model_identity": "synthetic_structural_equal_v1",
            "freeze_receipt_sha256": digest, "feature_contract_id": featureIdentity,
            "calibration_identity": "synthetic_phase128_offsets_and_pads_v1", "forecast_units": "mg/dL",
            "supported_horizons_min": NativeExtendedResearchGraph.horizons, "ml_forecasts": points,
            "forecast_availability": availability, "uncertainty": intervals, "native_trio_scenarios": [:],
            "inference_perf_ms": elapsedMS, "evidence_classification": "synthetic_fixture",
        ]
        _ = try SyntheticShadowArchive.publish(record: body, id: id, root: root)
    }

    private static func elapsed(_ start: ContinuousClock.Instant) -> Double {
        let time = (ContinuousClock.now - start).components
        return Double(time.seconds) * 1000 + Double(time.attoseconds) / 1e15
    }
}
#endif
