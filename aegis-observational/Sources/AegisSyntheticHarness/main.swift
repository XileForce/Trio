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

private struct StepForecast {
    let point: Double?
    let low: Double?
    let high: Double?
    let available: Bool
}

private func evaluateTrajectory(
    cases: [HarnessEnsembleDoc.CaseRow],
    indModel: CompiledLightweightModel,
    condModel: CompiledLightweightModel,
    resModel: CompiledLightweightModel,
    contextForStep: (Int) -> EvaluationContext
) throws -> [StepForecast] {
    var out: [StepForecast] = []
    out.reserveCapacity(cases.count)
    for (idx, sample) in cases.enumerated() {
        let ctx = contextForStep(idx)
        let p1 = try indModel.predict(sample.features, context: ctx)
        let p2 = try condModel.predict(sample.conditionedFeatures, context: ctx)
        let p3 = try resModel.predict(sample.features, context: ctx)
        guard !p1.abstained, !p2.abstained, !p3.abstained,
              let pt1 = p1.pointMgDl, pt1.isFinite,
              let pt2 = p2.pointMgDl, pt2.isFinite,
              let pt3 = p3.pointMgDl, pt3.isFinite
        else {
            out.append(StepForecast(point: nil, low: nil, high: nil, available: false))
            continue
        }
        let pt = sample.weights[0] * pt1 + sample.weights[1] * pt2 + sample.weights[2] * pt3
        if let l1 = p1.q05, let l2 = p2.q05, let l3 = p3.q05,
           let h1 = p1.q95, let h2 = p2.q95, let h3 = p3.q95,
           l1.isFinite, l2.isFinite, l3.isFinite,
           h1.isFinite, h2.isFinite, h3.isFinite
        {
            let lo = sample.weights[0] * l1 + sample.weights[1] * l2 + sample.weights[2] * l3
            let hi = sample.weights[0] * h1 + sample.weights[1] * h2 + sample.weights[2] * h3
            if lo <= pt, pt <= hi {
                out.append(StepForecast(point: pt, low: lo, high: hi, available: true))
                continue
            }
        }
        out.append(StepForecast(point: pt, low: nil, high: nil, available: true))
    }
    return out
}

private func buildV2Record(
    recordID: String,
    originUTC: Int,
    modelIdentity: String,
    freezeSHA: String,
    horizons: [Int],
    steps: [StepForecast],
    perfMs: Double
) -> [String: Any] {
    var mlForecasts: [String: Any] = [:]
    var availMap: [String: Bool] = [:]
    var uncMap: [String: [String: Double]] = [:]
    for (idx, h) in horizons.enumerated() {
        let key = "\(h)m"
        let st = steps[idx]
        if st.available, let pt = st.point, pt.isFinite {
            mlForecasts[key] = pt
            availMap[key] = true
            if let lo = st.low, let hi = st.high, lo.isFinite, hi.isFinite {
                uncMap[key] = ["low": lo, "point": pt, "high": hi]
            }
        } else {
            mlForecasts[key] = NSNull()
            availMap[key] = false
        }
    }
    return [
        "record_id": recordID,
        "origin_utc": originUTC,
        "input_cutoff_utc": originUTC,
        "generated_utc": originUTC + 1,
        "recorded_utc": originUTC + 2,
        "model_identity": modelIdentity,
        "freeze_receipt_sha256": freezeSHA,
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
            "contextual_lstm_reason": "NOT_RUN_BY_TREE_HARNESS",
        ],
        "inference_perf_ms": perfMs,
        "evidence_classification": "synthetic_fixture",
    ]
}

private func run() throws {
    let (fixturesDir, outDir, reps) = parseArgs()
    let fm = FileManager.default
    try fm.createDirectory(at: outDir, withIntermediateDirectories: true)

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

    let evalContext = EvaluationContext(
        inputSchemaVersion: doc.context.inputSchemaVersion,
        dataAgeSeconds: doc.context.dataAgeSeconds,
        observationStalenessSeconds: doc.context.observationStalenessSeconds,
        eligibilityFlags: Set(doc.context.eligibilityFlags)
    )
    let firstCase = doc.cases[0]
    _ = try indModel.predict(firstCase.features, context: evalContext)
    _ = try condModel.predict(firstCase.conditionedFeatures, context: evalContext)
    _ = try resModel.predict(firstCase.features, context: evalContext)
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

    var batchLat: [Double] = []
    let fullSteps = try evaluateTrajectory(
        cases: doc.cases, indModel: indModel, condModel: condModel, resModel: resModel,
        contextForStep: { _ in evalContext }
    )
    for _ in 0..<reps {
        let t0 = clock.now
        _ = try evaluateTrajectory(
            cases: doc.cases,
            indModel: indModel,
            condModel: condModel,
            resModel: resModel,
            contextForStep: { _ in evalContext }
        )
        batchLat.append(ms(clock.now - t0))
    }
    let batchSorted = batchLat.sorted()

    // Synthetic Method C arithmetic check on horizons 5m..240m
    let methodC = SyntheticMethodCReliability(
        intercepts: Array(repeating: 4.0, count: 48),
        disagreementSlopes: Array(repeating: 0.25, count: 48),
        conformalMultipliers: Array(repeating: 1.5, count: 48),
        forecastComponentIDs: ["lgbm": "lgbm_parent", "lstm": "contextual_lstm"],
        normalizationID: "sealed_epoch_sidecar"
    )
    let ptsOpt = fullSteps.map(\.point)
    let mockLSTM = ptsOpt.map { $0.map { $0 + 2.0 } }
    func evaluateMethodC() throws -> SyntheticMethodCReliability.Result {
        try methodC.predictUncertainty(
            lgbmPred: ptsOpt,
            lstmPred: mockLSTM,
            pointForecast: ptsOpt,
            forecastComponentIDs: ["lgbm": "lgbm_parent", "lstm": "contextual_lstm"],
            normalizationID: "sealed_epoch_sidecar"
        )
    }
    let mcRes = try evaluateMethodC()
    var methodCLat: [Double] = []
    for _ in 0..<reps {
        let t0 = clock.now
        _ = try evaluateMethodC()
        methodCLat.append(ms(clock.now - t0))
    }
    methodCLat.sort()
    guard mcRes.validMask.allSatisfy({ $0 }) else {
        throw NSError(domain: "AegisSyntheticHarness", code: 4, userInfo: [
            NSLocalizedDescriptionKey: "Method C check failed on complete trajectory",
        ])
    }

    // Record 2: Partial availability via forced abstention on steps >= 24 (no zero substitution)
    let partialSteps = try evaluateTrajectory(
        cases: doc.cases,
        indModel: indModel,
        condModel: condModel,
        resModel: resModel,
        contextForStep: { idx in idx < 24 ? evalContext : .unspecified }
    )

    let horizons48 = Array(stride(from: 5, through: 240, by: 5))
    let perfMed = quantile(singleSorted, 0.5)
    let rec1 = buildV2Record(
        recordID: "swift_synth_001",
        originUTC: 1_800_000_000,
        modelIdentity: "synthetic_representative_ensemble_v1",
        freezeSHA: ensRec.sha256,
        horizons: horizons48,
        steps: fullSteps,
        perfMs: perfMed
    )
    let rec2 = buildV2Record(
        recordID: "swift_synth_002",
        originUTC: 1_800_000_300,
        modelIdentity: "synthetic_representative_ensemble_v1",
        freezeSHA: ensRec.sha256,
        horizons: horizons48,
        steps: partialSteps,
        perfMs: perfMed
    )
    // Record 3: Short-horizon [30, 60] (step indices 5 and 11)
    let rec3 = buildV2Record(
        recordID: "swift_synth_003",
        originUTC: 1_800_000_600,
        modelIdentity: "synthetic_short_horizon_v1",
        freezeSHA: ensRec.sha256,
        horizons: [30, 60],
        steps: [fullSteps[5], fullSteps[11]],
        perfMs: perfMed
    )

    let allRecords = [rec1, rec2, rec3]
    func serialize() throws -> String {
        var digests: [String: String] = [:]
        var jsonlData = Data()
        for rec in allRecords {
            let rd = try canonicalJSON(rec)
            let rid = rec["record_id"] as! String
            digests[rid] = SHA256Digest.hex(rd)
            jsonlData.append(rd)
            jsonlData.append(0x0A)
        }
        let jsonlURL = outDir.appendingPathComponent("shadow_forecasts.jsonl")
        try jsonlData.write(to: jsonlURL, options: .atomic)
        let archSHA = SHA256Digest.hex(jsonlData)

        let manifest: [String: Any] = [
            "schema_version": "aegis_shadow_archive_v2",
            "snapshot_id": "swift_synth_demo_v2",
            "record_count": allRecords.count,
            "record_digests": digests,
            "archive_sha256": archSHA,
            "healthkit_write_prohibited": true,
            "treatment_authority": false,
            "provenance_note": "self_generated_checksum_integrity_only",
        ]
        let manData = try canonicalJSON(manifest)
        try manData.write(to: outDir.appendingPathComponent("archive_manifest.json"), options: .atomic)
        return archSHA
    }
    let archSHA = try serialize()
    var serializationLat: [Double] = []
    for _ in 0..<reps {
        let t0 = clock.now
        _ = try serialize()
        serializationLat.append(ms(clock.now - t0))
    }
    serializationLat.sort()

    let summary: [String: Any] = [
        "status": "OK",
        "record_count": allRecords.count,
        "cold_init_ms": (coldMs * 1000).rounded() / 1000,
        "single_origin_reps": reps,
        "single_origin_median_ms": (perfMed * 1000).rounded() / 1000,
        "single_origin_p95_ms": (quantile(singleSorted, 0.95) * 1000).rounded() / 1000,
        "batch_48_median_ms": (quantile(batchSorted, 0.5) * 1000).rounded() / 1000,
        "batch_48_p95_ms": (quantile(batchSorted, 0.95) * 1000).rounded() / 1000,
        "batch_48_reps": reps,
        "archive_serialization_median_ms": quantile(serializationLat, 0.5),
        "archive_serialization_p95_ms": quantile(serializationLat, 0.95),
        "archive_serialization_reps": reps,
        "method_c_median_ms": quantile(methodCLat, 0.5),
        "method_c_p95_ms": quantile(methodCLat, 0.95),
        "method_c_reps": reps,
        "method_c_synthetic_valid": mcRes.validMask.filter { $0 }.count,
        "method_c_err_hat": mcRes.errHat,
        "method_c_half_width": mcRes.halfWidth,
        "method_c_low": mcRes.low,
        "method_c_high": mcRes.high,
        "contextual_lstm_status": "NOT_RUN_BY_TREE_HARNESS",
        "archive_sha256": archSHA,
        "out_dir": outDir.path,
    ]
    let outData = try canonicalJSON(summary)
    print(String(data: outData, encoding: .utf8) ?? "{}")
}

if CommandLine.arguments.contains("--point-scale") {
    let args = CommandLine.arguments
    let kit: URL
    if let index = args.firstIndex(of: "--kit"), index + 1 < args.count {
        kit = URL(fileURLWithPath: args[index + 1])
    } else {
        kit = URL(fileURLWithPath: FileManager.default.currentDirectoryPath)
            .appendingPathComponent("aegis-research/native_reference_kit/phase130_v2")
    }
    print(try OfflineResearchVerification.pointScaleBenchmarkJSON(kit: kit))
} else {
#if canImport(CoreML)
    if CommandLine.arguments.contains("--hardware-profile") {
        if #available(macOS 14.4, iOS 17.4, *) {
            try await PhysicalHardwareProfile.runCommand()
        } else {
            throw NSError(domain: "AegisSyntheticHarness", code: 14, userInfo: [
                NSLocalizedDescriptionKey: "MLComputePlan requires macOS 14.4",
            ])
        }
    } else {
        try run()
    }
#else
    try run()
#endif
}
