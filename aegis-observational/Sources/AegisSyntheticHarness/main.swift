import AegisObservationalCore
import Foundation

private struct HarnessManifest: Decodable {
    struct Entry: Decodable {
        let bytes: Int
        let sha256: String
    }

    let files: [String: Entry]
}

private struct Context288Contract: Decodable {
    let schemaVersion: String
    let architecture: String
    let contextSteps: Int
    let rejectedContextSteps: Int
    let channels: Int
    let observationMasks: Int
    let packedWidth: Int
    let parameters: Int

    enum CodingKeys: String, CodingKey {
        case schemaVersion = "schema_version"
        case architecture = "architecture_id"
        case contextSteps = "context_steps"
        case rejectedContextSteps = "rejected_context_steps"
        case channels
        case observationMasks = "observation_masks"
        case packedWidth = "packed_width"
        case parameters
    }
}

private struct HarnessEnsembleDoc: Decodable {
    struct CaseRow: Decodable {
        let id: String
        let features: [Double?]
        let conditionedFeatures: [Double?]
        let weights: [Double]

        enum CodingKeys: String, CodingKey {
            case id
            case features
            case conditionedFeatures = "conditioned_features"
            case weights
        }
    }

    struct ContextBlock: Decodable {
        let inputSchemaVersion: String?
        let dataAgeSeconds: Double?
        let observationStalenessSeconds: Double?
        let eligibilityFlags: [String]

        enum CodingKeys: String, CodingKey {
            case inputSchemaVersion = "input_schema_version"
            case dataAgeSeconds = "data_age_seconds"
            case observationStalenessSeconds = "observation_staleness_seconds"
            case eligibilityFlags = "eligibility_flags"
        }
    }

    let schemaVersion: String
    let weights: String
    let context: ContextBlock
    let members: [String: LightweightModelArtifact]
    let cases: [CaseRow]

    enum CodingKeys: String, CodingKey {
        case schemaVersion = "schema_version"
        case weights
        case context
        case members
        case cases
    }
}

private func parseArgs() -> (fixturesDir: URL, outDir: URL, reps: Int) {
    let args = CommandLine.arguments
    var fixturesPath = "Tests/Fixtures"
    var outPath = "/tmp/aegis_synth_harness_out"
    var reps = 50
    var i = 1
    while i < args.count {
        switch args[i] {
        case "--fixtures-dir" where i + 1 < args.count:
            fixturesPath = args[i + 1]
            i += 2
        case "--out-dir" where i + 1 < args.count:
            outPath = args[i + 1]
            i += 2
        case "--reps" where i + 1 < args.count:
            reps = max(1, Int(args[i + 1]) ?? 50)
            i += 2
        default:
            i += 1
        }
    }
    return (URL(fileURLWithPath: fixturesPath), URL(fileURLWithPath: outPath), reps)
}

private func ms(_ dur: Duration) -> Double {
    let c = dur.components
    return Double(c.seconds) * 1000.0 + Double(c.attoseconds) / 1e15
}

private func quantile(_ sorted: [Double], _ q: Double) -> Double {
    guard !sorted.isEmpty else { return 0.0 }
    let idx = min(sorted.count - 1, max(0, Int(Double(sorted.count - 1) * q)))
    return sorted[idx]
}

private func canonicalJSON(_ value: Any) throws -> Data {
    let opts: JSONSerialization.WritingOptions = [.sortedKeys, .withoutEscapingSlashes]
    return try JSONSerialization.data(withJSONObject: value, options: opts)
}

private func run() throws {
    let (fixturesDir, outDir, reps) = parseArgs()
    let fm = FileManager.default
    try fm.createDirectory(at: outDir, withIntermediateDirectories: true)

    // 1. Load and verify fixture manifest + SHA-256
    let manURL = fixturesDir.appendingPathComponent("lightweight_fixtures_manifest_v1.json")
    let man = try JSONDecoder().decode(HarnessManifest.self, from: Data(contentsOf: manURL))
    let ensName = "representative_trajectory_ensemble_v1.json"
    let ensBytes = try Data(contentsOf: fixturesDir.appendingPathComponent(ensName))
    guard let ensRec = man.files[ensName],
          ensBytes.count == ensRec.bytes,
          SHA256Digest.hex(ensBytes) == ensRec.sha256
    else {
        throw NSError(domain: "AegisSyntheticHarness", code: 1, userInfo: [
            NSLocalizedDescriptionKey: "Fixture SHA-256 verification failed",
        ])
    }

    // 2. Verify Context-288 LSTM contract (rejects 144; native Apple Core ML blocked on Linux)
    let ctxURL = fixturesDir.appendingPathComponent("context288_lstm_contract_v1.json")
    let ctxDoc = try JSONDecoder().decode(Context288Contract.self, from: Data(contentsOf: ctxURL))
    guard ctxDoc.contextSteps == 288,
          ctxDoc.rejectedContextSteps == 144,
          ctxDoc.channels == 19,
          ctxDoc.observationMasks == 19,
          ctxDoc.packedWidth == 38,
          ctxDoc.parameters == 31177
    else {
        throw NSError(domain: "AegisSyntheticHarness", code: 2, userInfo: [
            NSLocalizedDescriptionKey: "Invalid Context-288 contract",
        ])
    }

    let doc = try JSONDecoder().decode(HarnessEnsembleDoc.self, from: ensBytes)
    let clock = ContinuousClock()

    // 3. Cold initialization
    let tCold0 = clock.now
    guard let indArt = doc.members["independent_horizon"],
          let condArt = doc.members["horizon_conditioned"],
          let resArt = doc.members["statistical_residual"]
    else {
        throw NSError(domain: "AegisSyntheticHarness", code: 3, userInfo: [
            NSLocalizedDescriptionKey: "Missing ensemble member in fixture",
        ])
    }
    let indModel = try CompiledLightweightModel(artifact: indArt)
    let condModel = try CompiledLightweightModel(artifact: condArt)
    let resModel = try CompiledLightweightModel(artifact: resArt)
    let coldMs = ms(clock.now - tCold0)

    // 4. Warm single-origin latency (reps iterations)
    let evalContext = EvaluationContext(
        inputSchemaVersion: doc.context.inputSchemaVersion,
        dataAgeSeconds: doc.context.dataAgeSeconds,
        observationStalenessSeconds: doc.context.observationStalenessSeconds,
        eligibilityFlags: Set(doc.context.eligibilityFlags)
    )
    let firstCase = doc.cases[0]
    var singleLat: [Double] = []
    singleLat.reserveCapacity(reps)
    for _ in 0..<reps {
        let t0 = clock.now
        _ = try indModel.predict(firstCase.features, context: evalContext)
        _ = try condModel.predict(firstCase.conditionedFeatures, context: evalContext)
        _ = try resModel.predict(firstCase.features, context: evalContext)
        singleLat.append(ms(clock.now - t0))
    }
    let singleSorted = singleLat.sorted()

    // 5. Warm 48-step trajectory batch latency (20 reps) & output capture
    var batchLat: [Double] = []
    var finalPoints: [Double] = []
    var finalLow: [Double] = []
    var finalHigh: [Double] = []
    for rep in 0..<20 {
        let t0 = clock.now
        var pts: [Double] = []
        var los: [Double] = []
        var his: [Double] = []
        for sample in doc.cases {
            let p1 = try indModel.predict(sample.features, context: evalContext)
            let p2 = try condModel.predict(sample.conditionedFeatures, context: evalContext)
            let p3 = try resModel.predict(sample.features, context: evalContext)
            let pt = sample.weights[0] * (p1.pointMgDl ?? 0)
                + sample.weights[1] * (p2.pointMgDl ?? 0)
                + sample.weights[2] * (p3.pointMgDl ?? 0)
            let lo = sample.weights[0] * (p1.q05 ?? 0)
                + sample.weights[1] * (p2.q05 ?? 0)
                + sample.weights[2] * (p3.q05 ?? 0)
            let hi = sample.weights[0] * (p1.q95 ?? 0)
                + sample.weights[1] * (p2.q95 ?? 0)
                + sample.weights[2] * (p3.q95 ?? 0)
            pts.append(pt)
            los.append(lo)
            his.append(hi)
        }
        batchLat.append(ms(clock.now - t0))
        if rep == 19 {
            finalPoints = pts
            finalLow = los
            finalHigh = his
        }
    }
    let batchSorted = batchLat.sorted()

    // 6. Build and write aegis_shadow_archive_v2 record
    let tSer0 = clock.now
    let horizons = Array(stride(from: 5, through: 240, by: 5))
    var mlForecasts: [String: Double] = [:]
    var availMap: [String: Bool] = [:]
    var uncMap: [String: [String: Double]] = [:]
    for (idx, h) in horizons.enumerated() {
        let key = "\(h)m"
        mlForecasts[key] = finalPoints[idx]
        availMap[key] = true
        uncMap[key] = [
            "low": finalLow[idx],
            "point": finalPoints[idx],
            "high": finalHigh[idx],
        ]
    }
    let originUTC = 1_800_000_000
    let record: [String: Any] = [
        "record_id": "swift_synth_001",
        "origin_utc": originUTC,
        "input_cutoff_utc": originUTC,
        "generated_utc": originUTC + 1,
        "recorded_utc": originUTC + 2,
        "model_identity": "synthetic_representative_ensemble_v1",
        "freeze_receipt_sha256": ensRec.sha256,
        "feature_contract_id": "synthetic_60f_context288_contract_v1",
        "calibration_identity": "synthetic_quantile_weighted_v1",
        "supported_horizons_min": horizons,
        "forecast_units": "mg/dL",
        "ml_forecasts": mlForecasts,
        "forecast_availability": availMap,
        "uncertainty": uncMap,
        "native_trio_scenarios": [
            "IOB": ["available": false, "status": "UNAVAILABLE_SYNTHETIC_FIXTURE"],
            "COB": ["available": false, "status": "UNAVAILABLE_SYNTHETIC_FIXTURE"],
            "UAM": ["available": false, "status": "UNAVAILABLE_SYNTHETIC_FIXTURE"],
            "ZT": ["available": false, "status": "UNAVAILABLE_SYNTHETIC_FIXTURE"],
        ],
        "input_availability": [
            "cgm": true,
            "contextual_lstm_288": false,
            "contextual_lstm_reason": "UNAVAILABLE_HOST_FRAMEWORK_BLOCKED",
        ],
        "inference_perf_ms": quantile(singleSorted, 0.5),
        "evidence_classification": "synthetic_fixture",
    ]
    let recData = try canonicalJSON(record)
    let recDigest = SHA256Digest.hex(recData)
    let jsonlData = recData + Data([0x0A])
    let jsonlURL = outDir.appendingPathComponent("shadow_forecasts.jsonl")
    try jsonlData.write(to: jsonlURL, options: .atomic)
    let archSHA = SHA256Digest.hex(jsonlData)

    let manifest: [String: Any] = [
        "schema_version": "aegis_shadow_archive_v2",
        "snapshot_id": "swift_synth_demo_v1",
        "record_count": 1,
        "record_digests": ["swift_synth_001": recDigest],
        "archive_sha256": archSHA,
        "healthkit_write_prohibited": true,
        "treatment_authority": false,
        "provenance_note": "self_generated_checksum_integrity_only",
    ]
    let manData = try canonicalJSON(manifest)
    try manData.write(to: outDir.appendingPathComponent("archive_manifest.json"), options: .atomic)
    let serMs = ms(clock.now - tSer0)

    let summary: [String: Any] = [
        "status": "OK",
        "cold_init_ms": (coldMs * 1000).rounded() / 1000,
        "single_origin_reps": reps,
        "single_origin_median_ms": (quantile(singleSorted, 0.5) * 1000).rounded() / 1000,
        "single_origin_p95_ms": (quantile(singleSorted, 0.95) * 1000).rounded() / 1000,
        "batch_48_median_ms": (quantile(batchSorted, 0.5) * 1000).rounded() / 1000,
        "batch_48_p95_ms": (quantile(batchSorted, 0.95) * 1000).rounded() / 1000,
        "archive_serialization_ms": (serMs * 1000).rounded() / 1000,
        "contextual_lstm_status": "UNAVAILABLE_HOST_FRAMEWORK_BLOCKED",
        "archive_sha256": archSHA,
        "record_digest": recDigest,
        "out_dir": outDir.path,
    ]
    let outData = try canonicalJSON(summary)
    print(String(data: outData, encoding: .utf8) ?? "{}")
}

try run()
