import Foundation

public enum OfflineResearchVerification {
    public struct Report: Codable, Sendable {
        public let differences: [String: Double]
        public let coverage: [String: [String]]
        public let outcomes: [String: [String]]
        public let timings: [String: Double]
        public let archiveByGeneration: [String: Double]
        public let memoryBefore: [String: UInt64]
        public let memoryAfter: [String: UInt64]
    }

    private struct Spec: Decodable {
        let version: String
        let shortNames: [String]
        let extendedNames: [String]
        let preparedMaskedNames: [String]
        let sequenceNames: [String]
        let featureTolerance: Double
        let treeTolerance: Double
        let contextTolerance: Double
        let fixtures: [String: String]
    }
    private struct Preprocessing: Decodable {
        let origins: [Int]
        let featureRows: [[Double?]]
        let contextNames: [String]
        let raw: [[[Float?]]]
        let packed: [[[Float]]]
        let masks: [[[Float]]]
        let stats: [ResearchContext288.Stats]
        let prepared: [[Double?]]
        let masked: [[Double?]]
        let causalCutoff: Int
    }
    private struct DeepProbe: Decodable {
        let rows: [[Double?]]
        let expected: [Double]
    }
    private struct Models: Decodable {
        let short: [SyntheticShortHorizon]
        let rows: [[Double?]]
        let deep: SyntheticNumericBooster
        let narrowReasons: [String]
        let scaleTemplate: SyntheticNumericBooster
    }
    public enum Error: Swift.Error {
        case fixture(String)
        case mismatch(String, Int, Double?, Double?)
    }

    public static func pointScaleBenchmarkJSON(kit: URL) throws -> String {
        let report = try benchmarkScale(kit: kit, legacy: false)
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys]
        return String(decoding: try encoder.encode(report), as: UTF8.self)
    }

    static func benchmarkScale(kit: URL, legacy: Bool) throws -> ScaleReport {
        let before = memory()
        let start = ContinuousClock.now
        let fixture = try JSONDecoder().decode(Models.self,
            from: Data(contentsOf: kit.appendingPathComponent("models.json")))
        let template = try fixture.scaleTemplate.booster()
        guard let unit = template.trees.first, unit.nodes.count == 61, template.trees.count == 1 else {
            throw Error.fixture("scale template")
        }
        let names = fixture.scaleTemplate.names
        let schema = try schema("synthetic_scale72", names)
        let kept = Array(names.prefix(46))
        guard let pointUnit = fixture.scaleTemplate.trees.first else { throw Error.fixture("scale template") }
        var profile: [String: Double] = [:]
        func record(_ key: String, _ value: Double) { profile[key, default: 0] += value }
        let templateMS = elapsed(start)
        var encodedBytes = 0
        var compiledNodes = 0
        var buffers: [[(Data, String, [String])]] = []
        let preparation = ContinuousClock.now
        for g in 0..<2 {
            var group: [(Data, String, [String])] = []
            for i in 0..<97 {
                let columns = i < 48 ? names : (i == 48 ? names + ["horizon_minutes"] : kept)
                let count = i <= 48 ? 40 : 20
                let id = "scale_\(g)_\(i)"
                var tick = ContinuousClock.now
                let item: (Data, String, [String])
                if legacy {
                    let point = TreeBooster(trees: Array(repeating: unit, count: count))
                    let artifact = SyntheticNumericBooster.legacyArtifact(identity: id, names: columns, horizon: 5, point: point)
                    record("construction", elapsed(tick))
                    let sealed = try artifact.sealed(profile: record)
                    tick = .now
                    item = (try sealed.canonicalData(), sealed.integritySHA256, columns)
                    record("serialization", elapsed(tick))
                } else {
                    let point = SyntheticNumericBooster(objective: "regression", names: columns.indices.map { "Column_\($0)" },
                        trees: Array(repeating: pointUnit, count: count))
                    let payload = CompiledResearchPoint.payload(identity: id, schemaID: schema.identity, names: columns, booster: point)
                    record("construction", elapsed(tick))
                    tick = .now
                    let data = try JSONEncoder().encode(payload)
                    record("serialization", elapsed(tick))
                    tick = .now
                    item = (data, SHA256Digest.hex(data), columns)
                    record("seal_sha256", elapsed(tick))
                }
                encodedBytes += item.0.count
                group.append(item)
            }
            buffers.append(group)
        }
        let prepMS = elapsed(preparation)
        let preparedMemory = memory()
        let initStart = ContinuousClock.now
        let graphs = try buffers.map { group in
            let boosters = try group.map { data, sha, columns -> NativeExtendedResearchGraph.Booster in
                if legacy {
                    let model = try CompiledLightweightModel(artifactData: data, profile: record)
                    compiledNodes += model.nodeCount
                    return .legacy(model)
                }
                let model = try CompiledResearchPoint(data: data, expectedSHA256: sha,
                    schemaID: schema.identity, names: columns, profile: record)
                compiledNodes += model.nodeCount
                return .point(model)
            }
            let tick = ContinuousClock.now
            let residual = try boosters.dropFirst(49).map { b in
                try NativeExtendedResearchGraph.Residual(booster: b, width: kept.count,
                    imputer: Array(repeating: 0, count: kept.count), mean: Array(repeating: 0, count: kept.count),
                    scale: Array(repeating: 1, count: kept.count), coefficients: Array(repeating: 0, count: kept.count),
                    intercept: 100)
            }
            let graph = try NativeExtendedResearchGraph(schema: schema, boosters: boosters.prefix(48).map(Optional.some),
                conditioned: boosters[48], residual: residual, keep: names.map(kept.contains),
                weights: Array(repeating: [0.25,0.5,0.25], count: 48))
            record("graph_binding", elapsed(tick))
            return graph
        }
        let compileMS = elapsed(initStart)
        let loadedMemory = memory()
        buffers.removeAll()
        guard compiledNodes == (legacy ? 1_068_720 : 356_240) else { throw Error.fixture("scale counts") }
        let rows: [[Double?]] = [Array(repeating: 0, count: 72), Array(repeating: 120, count: 72)]
        var timings: [Double] = []
        var values: [Double] = []
        for _ in 0..<6 {
            let tick = ContinuousClock.now
            let predictions = try graphs.map { try $0.predict(names: names, rows: rows) }
            timings.append(elapsed(tick))
            let cells = predictions.flatMap { [$0.independent, $0.conditioned, $0.residual, $0.ensemble] }
                .flatMap { $0 }.flatMap { $0 }
            guard cells.allSatisfy({ $0?.isFinite == true }) else {
                throw Error.fixture("nonfinite scale")
            }
            values = cells.compactMap { $0 }
        }
        let after = memory()
        let warm = timings.dropFirst().sorted()
        let digest = SHA256Digest.hex(try JSONEncoder().encode(values))
        return ScaleReport(metrics: ["graphs": Double(graphs.count), "boosters": Double(graphs.count * 97),
            "point_trees": 5840, "compiled_nodes": Double(compiledNodes), "encoded_bytes": Double(encodedBytes),
            "template_ms": templateMS, "offline_ms": prepMS, "cold_ms": compileMS,
            "warm_median_ms": warm[2], "warm_p95_ms": warm[4]], stages: profile,
            memory: ["before": before, "prepared": preparedMemory, "loaded": loadedMemory, "final": after], predictionSHA256: digest)
    }

    struct ScaleReport: Encodable {
        let metrics: [String: Double]
        let stages: [String: Double]
        let memory: [String: [String: UInt64]]
        let predictionSHA256: String
    }

    public static func verify(kit: URL, export: URL? = nil) throws -> Report {
        let memoryBefore = memory()
        let start = ContinuousClock.now
        let decoder = JSONDecoder()
        func data(_ filename: String) throws -> Data { try Data(contentsOf: kit.appendingPathComponent(filename)) }
        let spec = try decoder.decode(Spec.self, from: data("structural_spec.json"))
        let inputs = try data("preprocessing.json")
        let modelData = try data("models.json")
        guard spec.version == "phase130_synthetic_v2", spec.shortNames.count == 44, spec.extendedNames.count == 72,
              spec.fixtures["preprocessing.json"] == SHA256Digest.hex(inputs),
              spec.fixtures["models.json"] == SHA256Digest.hex(modelData) else { throw Error.fixture("kit integrity") }
        let f = try decoder.decode(Preprocessing.self, from: inputs)
        let prepared = try decoder.decode(OfflineResearchPreparation.self, from: inputs)
        let modelFixture = try decoder.decode(Models.self, from: modelData)
        let modelsJSON = try JSONSerialization.jsonObject(with: modelData) as? [String: Any]
        guard let deep = modelsJSON?["deep"], f.contextNames == spec.sequenceNames,
              f.contextNames == ResearchContext288.names else { throw Error.fixture("ordering") }
        let probe = try decoder.decode(DeepProbe.self, from: JSONSerialization.data(withJSONObject: deep))
        let shortSchema = try schema("phase129_short44", spec.shortNames)
        let longSchema = try schema("phase129_extended72", spec.extendedNames)
        let dependencies = try decoder.decode([SyntheticShortHorizon.Dependencies].self, from: data("short_dependencies_v1.json"))
        guard dependencies.count == modelFixture.short.count else { throw Error.fixture("short dependency count") }
        let short = try zip(modelFixture.short, dependencies).map {
            try $0.compile(schema: shortSchema, lineage: .phase13, dependencies: $1)
        }
        let probeModel = try modelFixture.deep.compile(identity: "synthetic_numeric_depth21")
        let initialize = elapsed(start)
        guard !f.origins.isEmpty, f.featureRows.allSatisfy({ $0.count == 72 }), !short.isEmpty,
              f.origins.count == f.featureRows.count, f.origins.count == f.raw.count,
              f.origins.count == f.masks.count, f.origins.count == f.packed.count else { throw Error.fixture("origin alignment") }
        let rawNames = Set(NativeCausalResearchFeatures.supported + OfflineResearchPreparation.additionalNames)
        let coverage = spec.extendedNames.filter(rawNames.contains)
        let indices = spec.extendedNames.indices.filter { rawNames.contains(spec.extendedNames[$0]) }
        let coveredWithValues = indices.filter { index in f.featureRows.contains { $0[index] != nil } }
        guard coveredWithValues.count == indices.count else { throw Error.fixture("unpopulated feature") }
        var differences: [String: Double] = [:]
        func check(_ name: String, _ actual: [Double?], _ expected: [Double?], limit: Double) throws {
            guard actual.count == expected.count else { throw Error.fixture(name) }
            for (i, cell) in zip(actual, expected).enumerated() {
                switch cell {
                case (nil, nil): continue
                case let (a?, b?) where abs(a-b) <= limit:
                    differences[name] = max(differences[name, default: 0], abs(a-b))
                default: throw Error.mismatch(name, i, cell.0, cell.1)
                }
            }
        }
        var prepMS: [Double] = []
        var rawRows: [[String:Double]] = []
        for (i, cutoff) in f.origins.enumerated() {
            let t = ContinuousClock.now
            let features = prepared.features(cutoff: cutoff)
            let raw = try prepared.context(cutoff: cutoff)
            let packed = try ResearchContext288.pack(names: f.contextNames, rows: raw, stats: f.stats)
            rawRows.append(features)
            prepMS.append(elapsed(t))
            try check("tabular_\(i)", coverage.map { features[$0] }, indices.map { f.featureRows[i][$0] }, limit: spec.featureTolerance)
            try check("raw_context_\(i)", raw.flatMap { $0.map { $0.map(Double.init) } },
                f.raw[i].flatMap { $0.map { $0.map(Double.init) } }, limit: spec.contextTolerance)
            try check("packed", packed.map { Double($0) }, f.packed[i].flatMap { $0.map { Double($0) } }, limit: spec.contextTolerance)
            try check("masks", stride(from: 0, to: packed.count, by: 38).flatMap { start in
                packed[start+19..<start+38].map(Double.init)
            }, f.masks[i].flatMap { $0.map(Double.init) }, limit: 0)
        }
        guard f.prepared.count == f.masked.count else { throw Error.fixture("mask cases") }
        for (row, expected) in zip(f.prepared, f.masked) {
            try check("conditional_masking", OfflineResearchPreparation.maskPrepared(schema: longSchema, names: spec.extendedNames,
                values: row), expected, limit: 0)
        }
        let probeActual = try probe.rows.map { try probeModel.rawResearchBooster($0.map { $0.map { Double(Float($0)) } }) }
        try check("numeric_depth21", probeActual.map(Optional.some), probe.expected.map(Optional.some), limit: spec.treeTolerance)
        var outcomes: [String: [String]] = [:]
        var inferMS: [Double] = []
        var emitted: [(SyntheticShortHorizon.Model, SyntheticShortHorizon.Result, Int)] = []
        for (index, pair) in zip(short, modelFixture.short).enumerated() {
            let (model, bundle) = pair
            let actual = modelFixture.rows.map { model.predict(names: spec.shortNames, row: $0) }
            guard actual.map(\.reason) == bundle.reasons, actual.count == bundle.expected.count else {
                throw Error.fixture("short reasons: \(model.horizon) \(actual.map(\.reason))")
            }
            for (i, result) in actual.enumerated() {
                if let values = result.values {
                    try check("short_\(model.horizon)", values.map(Optional.some), bundle.expected[i].map(Optional.some),
                        limit: spec.treeTolerance)
                }
            }
            let other = try bundle.compile(schema: shortSchema, lineage: .phase15, dependencies: dependencies[index])
            guard model.identity != other.identity else { throw Error.fixture("dependency identities") }
            outcomes[String(model.horizon)] = actual.map(\.reason)
            let swapped = Array(spec.shortNames.prefix(2).reversed()) + spec.shortNames.dropFirst(2)
            outcomes["wrong_order"] = [model.predict(names: swapped, row: modelFixture.rows[0]).reason]
            outcomes["missing_artifact"] = [SyntheticShortHorizon.predict(model: nil, names: spec.shortNames, row: modelFixture.rows[0]).reason]
            for (index, featureRow) in rawRows.enumerated() {
                let t = ContinuousClock.now
                let result = model.predict(names: spec.shortNames, row: spec.shortNames.map { featureRow[$0] })
                inferMS.append(elapsed(t))
                emitted.append((model, result, f.origins[index]))
            }
        }
        if let model = short.last {
            let reasons = modelFixture.rows.map { model.predict(names: spec.shortNames, row: $0, width: 10).reason }
            guard reasons == modelFixture.narrowReasons else { throw Error.fixture("narrow gate") }
            outcomes["width_gate"] = reasons
        }
        var archiveTimes: [String: Double] = [:]
        if let export, !emitted.isEmpty {
            let digest = SHA256Digest.hex(modelData)
            let writer = SyntheticShadowArchive.Writer(root: export)
            var existing = 0
            for count in [0, 16, 64, 128] {
                while existing < count {
                    let (model, result, origin) = emitted[existing % emitted.count]
                    try publish(model, result: result, origin: origin, digest: digest, root: export, writer: writer)
                    existing += 1
                }
                let (model, result, origin) = emitted[existing % emitted.count]
                let t = ContinuousClock.now
                try publish(model, result: result, origin: origin, digest: digest, root: export, writer: writer)
                archiveTimes[String(count)] = elapsed(t)
                existing += 1
            }
        }
        let unsupported = spec.extendedNames.filter { !rawNames.contains($0) }
        return Report(differences: differences, coverage: ["raw": coverage, "preparedConditional": spec.preparedMaskedNames,
            "unsupportedRaw": unsupported], outcomes: outcomes,
            timings: ["kit_load_compile_ms": initialize, "preprocessing_median_ms": median(prepMS),
                "short_inference_median_ms": median(inferMS), "verification_total_ms": elapsed(start)],
            archiveByGeneration: archiveTimes, memoryBefore: memoryBefore, memoryAfter: memory())
    }

    static func schema(_ id: String, _ names: [String]) throws -> ResearchFeatureSchema {
        try ResearchFeatureSchema(identity: id, names: names, units: names.map { _ in "source-native" })
    }

    private static func publish(_ model: SyntheticShortHorizon.Model, result: SyntheticShortHorizon.Result,
                                origin: Int, digest: String, root: URL, writer: SyntheticShadowArchive.Writer) throws {
        let id = "phase130-short-\(UUID().uuidString)"
        let key = "\(model.horizon)m"
        let point: Any = result.values.map { $0[0] } as Any? ?? NSNull()
        let interval = result.values.map { [key: ["point": $0[0], "low": $0[1], "high": $0[2]]] } ?? [:]
        _ = try SyntheticShadowArchive.publish(record: [
            "record_id": id, "origin_utc": origin, "input_cutoff_utc": origin, "generated_utc": origin + 1,
            "recorded_utc": origin + 2, "model_identity": model.identity, "freeze_receipt_sha256": digest,
            "feature_contract_id": "phase129_short44", "calibration_identity": "synthetic_short_conformal_v2",
            "forecast_units": "mg/dL", "supported_horizons_min": [model.horizon], "ml_forecasts": [key: point],
            "forecast_availability": [key: result.values != nil], "uncertainty": interval, "native_trio_scenarios": [:],
            "inference_perf_ms": 0, "evidence_classification": "synthetic_fixture",
        ], id: id, root: root, writer: writer)
    }

    static func elapsed(_ start: ContinuousClock.Instant) -> Double {
        let time = (ContinuousClock.now - start).components
        return Double(time.seconds)*1000 + Double(time.attoseconds)/1e15
    }

    static func median(_ samples: [Double]) -> Double { samples.sorted()[samples.count/2] }

    static func memory() -> [String: UInt64] {
        #if canImport(CoreML)
        SyntheticIntegratedResearch.memory()
        #else
        [:]
        #endif
    }
}
