import Foundation
#if canImport(Darwin)
import Darwin
#endif

#if canImport(CoreML)
import CoreML

/// Physical-hardware measurements for the synthetic research model.
/// CPU-only stays the canonical reference. A requested compute policy and a
/// Core ML placement plan are not observed accelerator execution.
@available(macOS 14.4, iOS 17.4, *)
public enum PhysicalHardwareProfile {
    public static let observedExecution = "ACCELERATOR_EXECUTION_NOT_MEASURED"
    private static let policies = ["cpuOnly", "cpuAndGPU", "cpuAndNeuralEngine", "all"]

    public static func runCommand() async throws {
        let args = CommandLine.arguments
        let mode = value(args, "--mode") ?? "suite"
        let fixtures = URL(fileURLWithPath: value(args, "--fixtures-dir") ?? "Tests/Fixtures")
        let policy = value(args, "--policy") ?? "cpuOnly"
        let precision = value(args, "--precision") ?? "fp32"
        let warmup = intValue(args, "--warmup") ?? 20
        let iterations = intValue(args, "--iterations") ?? 100
        switch mode {
        case "measure":
            let measurement = measure(fixtures: fixtures, policy: policy, precision: precision, warmup: warmup, iterations: iterations)
            print(try encode(measurement))
        case "plan":
            print(try encode(await inspectAll(fixtures: fixtures, precision: precision)))
        case "cycle":
            let cycles = intValue(args, "--iterations") ?? 100
            print(try encode(measureCycles(fixtures: fixtures, warmup: warmup, iterations: cycles)))
        case "energy":
            let seconds = Double(intValue(args, "--seconds") ?? 30)
            print(try encode(measureEnergy(fixtures: fixtures, activeSeconds: seconds)))
        case "memory-study":
            let study = intValue(args, "--study") ?? 5
            let cycles = intValue(args, "--iterations") ?? 512
            let useAutorelease = (value(args, "--autorelease") ?? "false") == "true"
            let useWriter = (value(args, "--use-writer") ?? "false") == "true"
            print(try encode(runMemoryStudy(fixtures: fixtures, study: study, cycles: cycles, useAutorelease: useAutorelease, useWriter: useWriter)))
        case "archive-bench":
            let popDir = URL(fileURLWithPath: value(args, "--population-dir") ?? "/tmp/aegis_pop", isDirectory: true)
            print(try encode(runArchiveBench(populationRoot: popDir)))
        case "suite":
            let out = value(args, "--out").map { URL(fileURLWithPath: $0) }
            let report = try await suite(fixtures: fixtures)
            let text = try encode(report)
            if let out {
                try text.write(to: out, atomically: true, encoding: .utf8)
            }
            print(text)
        default:
            throw NSError(domain: "PhysicalHardwareProfile", code: 1, userInfo: [
                NSLocalizedDescriptionKey: "unknown mode \(mode)",
            ])
        }
    }

    // MARK: - Measurement

    private struct FixtureCase: Decodable {
        let raw: [Double?]
        let expected: [Double]
    }

    struct LatencySummary: Codable {
        let count: Int
        let median: Double
        let p95: Double
        let p99: Double
        let min: Double
        let max: Double
        let stdev: Double
    }

    struct PolicyMeasurement: Codable {
        let policy: String
        let precision: String
        let availableComputeDevices: [String]
        let initialized: Bool
        let predicted: Bool
        let cases: Int
        let modelIdentity: String?
        let compileMilliseconds: Double?
        let loadMilliseconds: Double?
        let firstPredictionMilliseconds: Double?
        let warm: LatencySummary?
        let peakRSSBytes: UInt64
        let steadyRSSBytes: UInt64
        let outputs: [[Double]]?
        let warmOutputs: [[Double]]?
        let warmDriftMaxAbsDiff: Double?
        let warmSamples: [Double]?
        let error: String?
        let observedExecution: String
    }

    struct PlanInspection: Codable {
        let policy: String
        let precision: String
        let requestedPolicy: String
        let availableComputeDevices: [String]
        let structure: String
        let operationCount: Int
        let preferredCounts: [String: Int]
        let supportedButNotNeuralEngine: Int
        let placementUnknown: Int
        let neuralEngineUnsupportedOperators: [String]
        let estimatedCostWeightSum: Double?
        let observedExecution: String
        let error: String?
    }

    struct CycleReport: Codable {
        let iterations: Int
        let initializationMilliseconds: Double
        let stages: [String: LatencySummary]
        let rssBefore: UInt64
        let rssAfterInit: UInt64
        let rssAfter: UInt64
        let peakRSSBytes: UInt64
        let publications: Int
        let failedPublications: Int
        let verifiedArchiveGenerations: Int
        let sealedGenerations: Int
        let sealingPendingGenerations: Int
        let sealingFailureGenerations: Int?
        let sealingFailureCountStatus: String
        let neverCommittedGenerations: Int
        let reconciledDigestCount: Int
        let publicationClassification: String
        let archiveIntegrityStatus: String
        let modelLoadCount: Int
        let observedExecution: String
        let error: String?
    }

    struct EnergyReport: Codable {
        let powerSource: String
        let thermalState: String
        let sampleIntervalSeconds: Double
        let idleSampleCount: Int
        let activeSampleCount: Int
        let idleMeanWatts: Double?
        let idleStdevWatts: Double?
        let activeMeanWatts: Double?
        let activeDurationSeconds: Double
        let forecastCycles: Int
        let status: String
        let joulesPerCycle: Double?
        let estimatedDailyJoules: Double?
        let limitation: String
        let observedExecution: String
    }

    private static func measure(
        fixtures: URL, policy: String, precision: String, warmup: Int, iterations: Int
    ) -> PolicyMeasurement {
        let devices = SyntheticIntegratedResearch.availableComputeDevices()
        let memoryBefore = SyntheticIntegratedResearch.memory()
        func finish(
            initialized: Bool, predicted: Bool, cases: Int, modelIdentity: String?,
            compile: Double?, load: Double?, first: Double?, warm: LatencySummary?,
            outputs: [[Double]]?, warmOutputs: [[Double]]?, warmDrift: Double?, samples: [Double]?, error: String?
        ) -> PolicyMeasurement {
            let memory = SyntheticIntegratedResearch.memory()
            return PolicyMeasurement(
                policy: policy, precision: precision, availableComputeDevices: devices,
                initialized: initialized, predicted: predicted, cases: cases,
                modelIdentity: modelIdentity,
                compileMilliseconds: compile, loadMilliseconds: load,
                firstPredictionMilliseconds: first, warm: warm,
                peakRSSBytes: memory["peak_rss_bytes"] ?? 0,
                steadyRSSBytes: memory["current_rss_bytes"] ?? memoryBefore["current_rss_bytes"] ?? 0,
                outputs: outputs, warmOutputs: warmOutputs, warmDriftMaxAbsDiff: warmDrift,
                warmSamples: samples, error: error, observedExecution: observedExecution
            )
        }
        guard let units = computeUnits(policy) else {
            return finish(initialized: false, predicted: false, cases: 0, modelIdentity: nil, compile: nil, load: nil, first: nil, warm: nil, outputs: nil, warmOutputs: nil, warmDrift: nil, samples: nil, error: "unsupported_policy:\(policy)")
        }
        var stage = "fixture"
        do {
            let cases = try loadCases(fixtures)
            let packed = try cases.map { try SyntheticIntegratedResearch.pack($0.raw) }
            stage = "verify"
            try SyntheticIntegratedResearch.verifyArtifact(fixtures: fixtures, precision: precision)
            let package = fixtures.appendingPathComponent("lstm_typed_step_v1_\(precision).mlpackage")
            stage = "compile"
            let compileStart = ContinuousClock.now
            let compiled = try MLModel.compileModel(at: package)
            let compileMs = milliseconds(since: compileStart)
            defer { try? FileManager.default.removeItem(at: compiled) }
            let config = MLModelConfiguration()
            config.computeUnits = units
            stage = "load"
            let loadStart = ContinuousClock.now
            let model = try MLModel(contentsOf: compiled, configuration: config)
            let loadMs = milliseconds(since: loadStart)
            let identity = describeModelIdentity(model)
            stage = "predict"
            let firstStart = ContinuousClock.now
            let firstOutput = try SyntheticIntegratedResearch.predict(model: model, packed: packed[0])
            let firstMs = milliseconds(since: firstStart)
            stage = "warmup"
            for _ in 0..<warmup {
                _ = try SyntheticIntegratedResearch.predict(model: model, packed: packed[0])
            }
            stage = "measure"
            var samples: [Double] = []
            samples.reserveCapacity(iterations)
            for _ in 0..<iterations {
                let tick = ContinuousClock.now
                _ = try SyntheticIntegratedResearch.predict(model: model, packed: packed[0])
                samples.append(milliseconds(since: tick))
            }
            var outputs = [firstOutput]
            if cases.count > 1 {
                outputs += try packed.dropFirst().map { try SyntheticIntegratedResearch.predict(model: model, packed: $0) }
            }
            guard outputs.count == cases.count, outputs.allSatisfy({ $0.count == 144 && $0.allSatisfy(\.isFinite) }) else {
                return finish(initialized: true, predicted: false, cases: cases.count, modelIdentity: identity, compile: compileMs, load: loadMs, first: firstMs, warm: summary(samples), outputs: nil, warmOutputs: nil, warmDrift: nil, samples: samples, error: "output_shape")
            }
            stage = "warm_verify"
            let warmOutputs = try packed.map { try SyntheticIntegratedResearch.predict(model: model, packed: $0) }
            guard warmOutputs.count == cases.count, warmOutputs.allSatisfy({ $0.count == 144 && $0.allSatisfy(\.isFinite) }) else {
                return finish(initialized: true, predicted: false, cases: cases.count, modelIdentity: identity, compile: compileMs, load: loadMs, first: firstMs, warm: summary(samples), outputs: outputs, warmOutputs: nil, warmDrift: nil, samples: samples, error: "warm_output_shape_or_nonfinite")
            }
            var maxDrift = 0.0
            for idx in firstOutput.indices {
                let diff = abs(warmOutputs[0][idx] - firstOutput[idx])
                guard diff.isFinite else {
                    return finish(initialized: true, predicted: false, cases: cases.count, modelIdentity: identity, compile: compileMs, load: loadMs, first: firstMs, warm: summary(samples), outputs: outputs, warmOutputs: warmOutputs, warmDrift: nil, samples: samples, error: "warm_drift_nonfinite")
                }
                maxDrift = max(maxDrift, diff)
            }
            return finish(initialized: true, predicted: true, cases: cases.count, modelIdentity: identity, compile: compileMs, load: loadMs, first: firstMs, warm: summary(samples), outputs: outputs, warmOutputs: warmOutputs, warmDrift: maxDrift, samples: samples, error: nil)
        } catch {
            let initialized = stage == "predict" || stage == "warmup" || stage == "measure" || stage == "warm_verify"
            return finish(initialized: initialized, predicted: false, cases: 0, modelIdentity: nil, compile: nil, load: nil, first: nil, warm: nil, outputs: nil, warmOutputs: nil, warmDrift: nil, samples: nil, error: "\(stage): \(error)")
        }
    }

    private static func inspectAll(fixtures: URL, precision: String) async -> [PlanInspection] {
        var rows: [PlanInspection] = []
        for policy in policies {
            rows.append(await inspect(fixtures: fixtures, policy: policy, precision: precision))
        }
        return rows
    }

    private static func inspect(fixtures: URL, policy: String, precision: String) async -> PlanInspection {
        let devices = SyntheticIntegratedResearch.availableComputeDevices()
        func row(structure: String, count: Int, preferred: [String: Int], unsupported: Int, unknown: Int, operators: [String], cost: Double?, error: String?) -> PlanInspection {
            PlanInspection(
                policy: policy, precision: precision, requestedPolicy: policy,
                availableComputeDevices: devices, structure: structure, operationCount: count,
                preferredCounts: preferred, supportedButNotNeuralEngine: unsupported,
                placementUnknown: unknown, neuralEngineUnsupportedOperators: operators,
                estimatedCostWeightSum: cost, observedExecution: observedExecution, error: error
            )
        }
        guard let units = computeUnits(policy) else {
            return row(structure: "unsupported", count: 0, preferred: [:], unsupported: 0, unknown: 0, operators: [], cost: nil, error: "unsupported_policy")
        }
        do {
            try SyntheticIntegratedResearch.verifyArtifact(fixtures: fixtures, precision: precision)
            let package = fixtures.appendingPathComponent("lstm_typed_step_v1_\(precision).mlpackage")
            let compiled = try await MLModel.compileModel(at: package)
            defer { try? FileManager.default.removeItem(at: compiled) }
            let config = MLModelConfiguration()
            config.computeUnits = units
            let plan = try await MLComputePlan.load(contentsOf: compiled, configuration: config)
            _ = try MLModel(contentsOf: compiled, configuration: config)
            return summarize(plan: plan, policy: policy, precision: precision, devices: devices)
        } catch {
            return row(structure: "unavailable", count: 0, preferred: [:], unsupported: 0, unknown: 0, operators: [], cost: nil, error: String(describing: error))
        }
    }

    private static func summarize(plan: MLComputePlan, policy: String, precision: String, devices: [String]) -> PlanInspection {
        var preferred: [String: Int] = [:]
        var unsupported = 0
        var unknown = 0
        var operators = Set<String>()
        var cost = 0.0
        var sawCost = false
        var count = 0
        func note(name: String, usage: MLComputePlan.DeviceUsage?, weight: Double?) {
            count += 1
            if let weight, weight.isFinite {
                cost += weight
                sawCost = true
            }
            guard let usage else {
                unknown += 1
                return
            }
            let labels = usage.supported.map(deviceLabel)
            let choice = deviceLabel(usage.preferred)
            preferred[choice, default: 0] += 1
            if !labels.contains("neuralEngine") {
                unsupported += 1
                operators.insert(name)
            }
        }
        let structure: String
        switch plan.modelStructure {
        case .program(let program):
            structure = "program"
            func walk(_ block: MLModelStructure.Program.Block) {
                for operation in block.operations {
                    note(
                        name: operation.operatorName,
                        usage: plan.deviceUsage(for: operation),
                        weight: plan.estimatedCost(of: operation)?.weight
                    )
                    for nested in operation.blocks { walk(nested) }
                }
            }
            if let main = program.functions["main"] {
                walk(main.block)
            } else {
                for function in program.functions.values { walk(function.block) }
            }
        case .neuralNetwork(let network):
            structure = "neuralNetwork"
            for layer in network.layers {
                note(name: layer.type, usage: plan.deviceUsage(for: layer), weight: nil)
            }
        case .pipeline:
            structure = "pipeline"
        case .unsupported:
            structure = "unsupported"
        @unknown default:
            structure = "unknown"
        }
        return PlanInspection(
            policy: policy, precision: precision, requestedPolicy: policy,
            availableComputeDevices: devices, structure: structure, operationCount: count,
            preferredCounts: preferred, supportedButNotNeuralEngine: unsupported,
            placementUnknown: unknown, neuralEngineUnsupportedOperators: operators.sorted(),
            estimatedCostWeightSum: sawCost && cost.isFinite ? cost : nil,
            observedExecution: observedExecution, error: nil
        )
    }

    private static func measureCycles(fixtures: URL, warmup: Int, iterations: Int) -> CycleReport {
        let before = SyntheticIntegratedResearch.memory()["current_rss_bytes"] ?? 0
        do {
            let research = try SyntheticIntegratedResearch(fixtures: fixtures)
            let afterInit = SyntheticIntegratedResearch.memory()["current_rss_bytes"] ?? 0
            let root = FileManager.default.temporaryDirectory.appendingPathComponent("aegis-cycle-\(UUID().uuidString)", isDirectory: true)
            try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
            defer { try? FileManager.default.removeItem(at: root) }
            let writer = SyntheticShadowArchive.Writer(root: root)
            var warmupFailures = 0
            var expectedDigests: [String: String] = [:]
            for _ in 0..<warmup {
                let result = try withPool(true) {
                    try research.run(.ordinary, exportRoot: root, writer: writer)
                }
                if isPublicationVerified(result), let rid = result.archiveRecordID, let sha = result.archiveSHA256 {
                    expectedDigests[rid] = sha
                } else {
                    warmupFailures += 1
                }
            }
            var buckets: [String: [Double]] = [:]
            var verifiedPublications = 0
            var failedPublications = 0
            var committedRecordIDs = Set<String>()
            for _ in 0..<iterations {
                let result = try withPool(true) {
                    try research.run(.ordinary, exportRoot: root, writer: writer)
                }
                if isPublicationVerified(result), let recordID = result.archiveRecordID, let sha = result.archiveSHA256 {
                    verifiedPublications += 1
                    committedRecordIDs.insert(recordID)
                    expectedDigests[recordID] = sha
                    for (key, value) in result.timings where value.isFinite {
                        buckets[key, default: []].append(value)
                    }
                } else {
                    failedPublications += 1
                }
            }
            let integrity = try SyntheticShadowArchive.verifyIntegrity(root: root)
            let summaryClassification = classifyCyclePublication(
                expectedTotal: warmup + iterations,
                warmupFailures: warmupFailures,
                verifiedPublications: verifiedPublications,
                failedPublications: failedPublications,
                committedRecordIDCount: committedRecordIDs.count,
                integrity: integrity,
                expectedDigests: expectedDigests,
                observedSealingFailures: nil
            )
            let loads = research.initialization.keys.filter { $0.contains("verify_compile_load") }.count
            let after = SyntheticIntegratedResearch.memory()
            return CycleReport(
                iterations: iterations,
                initializationMilliseconds: research.initialization["total_ms"] ?? 0,
                stages: buckets.mapValues(summary),
                rssBefore: before, rssAfterInit: afterInit,
                rssAfter: after["current_rss_bytes"] ?? 0,
                peakRSSBytes: after["peak_rss_bytes"] ?? 0,
                publications: verifiedPublications,
                failedPublications: failedPublications,
                verifiedArchiveGenerations: integrity.generationCount,
                sealedGenerations: integrity.sealedGenerationCount,
                sealingPendingGenerations: summaryClassification.sealingPendingGenerations,
                sealingFailureGenerations: summaryClassification.sealingFailureGenerations,
                sealingFailureCountStatus: summaryClassification.sealingFailureCountStatus,
                neverCommittedGenerations: summaryClassification.neverCommittedGenerations,
                reconciledDigestCount: summaryClassification.reconciledDigestCount,
                publicationClassification: summaryClassification.publicationClassification,
                archiveIntegrityStatus: integrity.status.rawValue,
                modelLoadCount: loads,
                observedExecution: observedExecution,
                error: summaryClassification.error
            )
        } catch {
            return CycleReport(
                iterations: 0, initializationMilliseconds: 0, stages: [:],
                rssBefore: before, rssAfterInit: before, rssAfter: before, peakRSSBytes: 0,
                publications: 0, failedPublications: iterations,
                verifiedArchiveGenerations: 0, sealedGenerations: 0,
                sealingPendingGenerations: 0, sealingFailureGenerations: nil,
                sealingFailureCountStatus: "UNKNOWN_VERIFICATION_FAILED",
                neverCommittedGenerations: warmup + iterations,
                reconciledDigestCount: 0,
                publicationClassification: "VERIFICATION_FAILED",
                archiveIntegrityStatus: "VERIFICATION_FAILED",
                modelLoadCount: 0, observedExecution: observedExecution,
                error: String(describing: error)
            )
        }
    }

    public struct CyclePublicationSummary: Sendable, Equatable {
        public let sealingPendingGenerations: Int
        public let sealingFailureGenerations: Int?
        public let sealingFailureCountStatus: String
        public let neverCommittedGenerations: Int
        public let reconciledDigestCount: Int
        public let publicationClassification: String
        public let error: String?
    }

    public static func classifyCyclePublication(
        expectedTotal: Int,
        warmupFailures: Int,
        verifiedPublications: Int,
        failedPublications: Int,
        committedRecordIDCount: Int,
        integrity: ArchiveIntegrityReport,
        expectedDigests: [String: String],
        observedSealingFailures: Int?
    ) -> CyclePublicationSummary {
        let sealingPending = max(0, integrity.generationCount - integrity.sealedGenerationCount)
        let neverCommitted = max(0, expectedTotal - integrity.generationCount)
        let reconciledCount = expectedDigests.filter { integrity.verifiedRecordDigests[$0.key] == $0.value }.count
        var cycleErrors: [String] = []
        if warmupFailures > 0 { cycleErrors.append("warmup_publication_failures:\(warmupFailures)") }
        if failedPublications > 0 { cycleErrors.append("measured_publication_failures:\(failedPublications)") }
        if committedRecordIDCount != verifiedPublications {
            cycleErrors.append("duplicate_or_missing_record_ids:\(committedRecordIDCount)/\(verifiedPublications)")
        }
        if integrity.generationCount != expectedTotal {
            cycleErrors.append("verified_generation_mismatch:\(integrity.generationCount)/\(expectedTotal)")
        }
        if expectedDigests.count != expectedTotal {
            cycleErrors.append("incomplete_expected_digest_inventory:\(expectedDigests.count)/\(expectedTotal)")
        }
        if reconciledCount != expectedDigests.count {
            cycleErrors.append("digest_reconciliation_mismatch:\(reconciledCount)/\(expectedDigests.count)")
        }
        if let observedSealingFailures, observedSealingFailures > 0 {
            cycleErrors.append("explicit_sealing_failures:\(observedSealingFailures)")
        }
        let failureStatus = observedSealingFailures == nil
            ? "UNKNOWN_FROM_ARCHIVE_SCAN"
            : "OBSERVED_EXPLICIT_COUNT"
        let classification: String
        if let observedSealingFailures, observedSealingFailures > 0 {
            classification = "COMMITTED_WITH_EXPLICIT_SEALING_FAILURE"
        } else if !cycleErrors.isEmpty {
            classification = "PUBLICATION_OR_VERIFICATION_FAILED"
        } else if sealingPending > 0 {
            classification = "COMMITTED_AND_VERIFIED_WITH_NORMAL_UNSEALED"
        } else {
            classification = "ALL_COMMITTED_SEALED_AND_VERIFIED"
        }
        return CyclePublicationSummary(
            sealingPendingGenerations: sealingPending,
            sealingFailureGenerations: observedSealingFailures,
            sealingFailureCountStatus: failureStatus,
            neverCommittedGenerations: neverCommitted,
            reconciledDigestCount: reconciledCount,
            publicationClassification: classification,
            error: cycleErrors.isEmpty ? nil : cycleErrors.joined(separator: ";")
        )
    }

    private static func isPublicationVerified(_ result: SyntheticIntegratedResearch.Result) -> Bool {
        guard result.archiveStatus == "Archive checksums verified",
              let digest = result.archiveSHA256, digest.count == 64,
              let recordID = result.archiveRecordID, !recordID.isEmpty else {
            return false
        }
        return true
    }

    // MARK: - Energy

    private struct BatteryReading {
        let timeSeconds: Double
        let watts: Double
        let signedAmps: Double
        let voltage: Double
        let percent: Double
        let external: Bool
        let isCharging: Bool
        let sampleDurationSeconds: Double
    }

    private static func measureEnergy(fixtures: URL, activeSeconds: Double) -> EnergyReport {
        let thermal = thermalState()
        let limitation = "Battery current and voltage from IORegistry, sampled about twice a second with monotonic ContinuousClock. Requires confirmed battery discharge (ExternalConnected=false, IsCharging=false, signed Amperage < 0). While external power is connected or charging, amperage is not incremental workload discharge, so the result stays inconclusive. This is not a per-rail CPU, GPU, or Neural Engine measurement and not an iPhone Duo battery result."
        do {
            let research = try SyntheticIntegratedResearch(fixtures: fixtures)
            let root = FileManager.default.temporaryDirectory.appendingPathComponent("aegis-energy-\(UUID().uuidString)", isDirectory: true)
            try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
            defer { try? FileManager.default.removeItem(at: root) }
            let writer = SyntheticShadowArchive.Writer(root: root)
            for _ in 0..<5 {
                _ = try withPool(true) {
                    try research.run(.ordinary, exportRoot: root, writer: writer)
                }
            }
            let idleBefore = collectBattery(seconds: 8)
            let activeClock = ContinuousClock.now
            var cycles = 0
            var activeSamples: [BatteryReading] = []
            var lastSampleClock = ContinuousClock.now
            if let firstSample = readBattery(since: activeClock) {
                activeSamples.append(firstSample)
            }
            while seconds(since: activeClock) < activeSeconds {
                let result = try withPool(true) {
                    try research.run(.ordinary, exportRoot: root, writer: writer)
                }
                if isPublicationVerified(result) {
                    cycles += 1
                }
                if seconds(since: lastSampleClock) >= 0.5 {
                    if let sample = readBattery(since: activeClock) {
                        activeSamples.append(sample)
                    }
                    lastSampleClock = ContinuousClock.now
                }
            }
            let duration = seconds(since: activeClock)
            let idleAfter = collectBattery(seconds: 8)
            let idle = idleBefore + idleAfter
            let allSamples = idle + activeSamples
            let hasInvalidMetadata = allSamples.contains { !$0.watts.isFinite || $0.voltage <= 0 }
            let hasExternalOrCharging = allSamples.contains { $0.external || $0.isCharging || $0.signedAmps >= 0 }
            let powerSource: String
            if allSamples.isEmpty || hasInvalidMetadata {
                powerSource = "ambiguous_or_unavailable"
            } else if hasExternalOrCharging {
                powerSource = "external_or_charging"
            } else {
                powerSource = "battery_confirmed"
            }
            let idleWatts = idle.map(\.watts)
            let activeWatts = activeSamples.map(\.watts)
            let idleMean = mean(idleWatts)
            let activeMean = mean(activeWatts)
            let idleSd = stdev(idleWatts)
            let samplingOverhead = allSamples.reduce(0.0) { $0 + $1.sampleDurationSeconds }
            var status = "ENERGY_DIFFERENCE_INCONCLUSIVE"
            var joules: Double?
            var daily: Double?
            if powerSource == "battery_confirmed", idle.count >= 4, activeSamples.count >= 4,
               let idleMean, let activeMean, let idleSd, cycles > 0, duration > samplingOverhead {
                let delta = activeMean - idleMean
                let resolution = max(idleSd, 0.5)
                let effectiveDuration = duration - activeSamples.reduce(0.0) { $0 + $1.sampleDurationSeconds }
                if delta > 0, abs(delta) >= resolution, effectiveDuration > 0 {
                    let perCycle = delta * effectiveDuration / Double(cycles)
                    if perCycle.isFinite, perCycle > 0 {
                        joules = perCycle
                        daily = perCycle * 288
                        status = "MEASURED"
                    }
                }
            }
            return EnergyReport(
                powerSource: powerSource, thermalState: thermal, sampleIntervalSeconds: 0.5,
                idleSampleCount: idle.count, activeSampleCount: activeSamples.count,
                idleMeanWatts: idleMean, idleStdevWatts: idleSd, activeMeanWatts: activeMean,
                activeDurationSeconds: duration, forecastCycles: cycles, status: status,
                joulesPerCycle: joules, estimatedDailyJoules: daily,
                limitation: limitation + String(format: " Sampling overhead: %.3fs.", samplingOverhead),
                observedExecution: observedExecution
            )
        } catch {
            return EnergyReport(
                powerSource: "unknown", thermalState: thermal, sampleIntervalSeconds: 0.5,
                idleSampleCount: 0, activeSampleCount: 0, idleMeanWatts: nil, idleStdevWatts: nil,
                activeMeanWatts: nil, activeDurationSeconds: 0, forecastCycles: 0,
                status: "ENERGY_DIFFERENCE_INCONCLUSIVE", joulesPerCycle: nil, estimatedDailyJoules: nil,
                limitation: limitation + " Measurement failed: \(error)",
                observedExecution: observedExecution
            )
        }
    }

    private static func collectBattery(seconds durationSeconds: Double) -> [BatteryReading] {
        let start = ContinuousClock.now
        var rows: [BatteryReading] = []
        while seconds(since: start) < durationSeconds {
            if let row = readBattery(since: start) { rows.append(row) }
            Thread.sleep(forTimeInterval: 0.5)
        }
        return rows
    }

    private static func readBattery(since origin: ContinuousClock.Instant) -> BatteryReading? {
        #if os(macOS)
        let sampleStart = ContinuousClock.now
        let process = Process()
        process.executableURL = URL(fileURLWithPath: "/usr/sbin/ioreg")
        process.arguments = ["-r", "-n", "AppleSmartBattery", "-a"]
        let pipe = Pipe()
        process.standardOutput = pipe
        process.standardError = FileHandle.nullDevice
        do { try process.run() } catch { return nil }
        let data = pipe.fileHandleForReading.readDataToEndOfFile()
        process.waitUntilExit()
        let sampleDuration = seconds(since: sampleStart)
        guard let list = try? PropertyListSerialization.propertyList(from: data, format: nil) as? [[String: Any]],
              let item = list.first,
              let external = item["ExternalConnected"] as? Bool,
              let isCharging = item["IsCharging"] as? Bool else { return nil }
        let voltage = number(item["Voltage"]).map { $0 / 1000 }
        let signedAmps = number(item["Amperage"]).map { $0 / 1000 }
        guard let voltage, let signedAmps, voltage > 0 else { return nil }
        let watts = voltage * abs(signedAmps)
        guard watts.isFinite else { return nil }
        let current = number(item["CurrentCapacity"]) ?? 0
        let maxCapacity = number(item["MaxCapacity"]) ?? 1
        let percent = maxCapacity > 0 ? 100 * current / maxCapacity : 0
        return BatteryReading(
            timeSeconds: seconds(since: origin),
            watts: watts,
            signedAmps: signedAmps,
            voltage: voltage,
            percent: percent,
            external: external,
            isCharging: isCharging,
            sampleDurationSeconds: sampleDuration
        )
        #else
        return nil
        #endif
    }

    // MARK: - Suite

    struct LatencyGroup: Codable {
        let compile: LatencySummary
        let load: LatencySummary
        let firstPrediction: LatencySummary
        let warm: LatencySummary
        let peakRSSBytes: LatencySummary
        let batchMedianMilliseconds: [Double]
    }

    struct SuiteReport: Codable {
        let precision: [String: AggregatePlan]
        let forecastCycle: CycleReport
        let energy: EnergyReport
        let instruments: String
        let instrumentsAvailable: Bool
        let developerDirectory: String
        let canonicalReference: String
        let observedExecution: String
    }

    private static func suite(fixtures: URL) async throws -> SuiteReport {
        var output: [String: AggregatePlan] = [:]
        let reference = try loadCases(fixtures).map(\.expected)
        var canonicalColdFP32ByRound: [Int: [[Double]]] = [:]
        var canonicalWarmFP32ByBatch: [Int: [[Double]]] = [:]
        for precision in ["fp32", "fp16"] {
            let planData = try runChild(["--hardware-profile", "--mode", "plan", "--fixtures-dir", fixtures.path, "--precision", precision])
            let plans = try JSONDecoder().decode([PlanInspection].self, from: planData)
            var coldSamples: [String: [PolicyMeasurement]] = [:]
            var warmSamples: [String: [PolicyMeasurement]] = [:]
            var parity: [SyntheticComputeUnitResult] = []
            var warmParity: [SyntheticComputeUnitResult] = []
            var errors: [String] = []
            var expectedModelIdentity: String?
            for round in 0..<5 {
                var cpuOutputs: [[Double]]?
                var roundRows: [PolicyMeasurement] = []
                for policy in rotated(round) {
                    let data = try runChild([
                        "--hardware-profile", "--mode", "measure", "--fixtures-dir", fixtures.path,
                        "--policy", policy, "--precision", precision, "--warmup", "0", "--iterations", "1",
                    ])
                    let row = try JSONDecoder().decode(PolicyMeasurement.self, from: data)
                    roundRows.append(row)
                    if let error = row.error { errors.append("cold \(precision) \(policy): \(error)") }
                    if let identity = row.modelIdentity {
                        if let expected = expectedModelIdentity, expected != identity {
                            errors.append("cold \(precision) \(policy): model_identity_mismatch")
                        } else {
                            expectedModelIdentity = identity
                        }
                    }
                    if policy == "cpuOnly" {
                        cpuOutputs = row.outputs
                        if precision == "fp32", let outputs = row.outputs {
                            canonicalColdFP32ByRound[round] = outputs
                        }
                    }
                }
                let canonicalRef = precision == "fp32" ? cpuOutputs : (canonicalColdFP32ByRound[round] ?? canonicalColdFP32ByRound[0])
                for row in roundRows {
                    coldSamples[row.policy, default: []].append(row)
                    if let outputs = row.outputs, let cpuOutputs {
                        parity.append(ComputeUnitParityEvaluator.evaluate(
                            policy: row.policy, precision: precision, platform: "macOS",
                            availableComputeDevices: row.availableComputeDevices,
                            outputs: outputs, cpuReference: cpuOutputs, pythonReference: reference,
                            canonicalCPUFP32Reference: canonicalRef,
                            measurementID: "cold-\(precision)-\(row.policy)-\(round)"
                        ))
                    }
                }
            }
            for batch in 0..<3 {
                var warmCPUOutputs: [[Double]]?
                var batchRows: [PolicyMeasurement] = []
                for policy in rotated(batch) {
                    let data = try runChild([
                        "--hardware-profile", "--mode", "measure", "--fixtures-dir", fixtures.path,
                        "--policy", policy, "--precision", precision, "--warmup", "20", "--iterations", "100",
                    ])
                    let row = try JSONDecoder().decode(PolicyMeasurement.self, from: data)
                    batchRows.append(row)
                    if let error = row.error { errors.append("warm \(precision) \(policy): \(error)") }
                    if row.warmOutputs == nil || (row.warm?.count ?? 0) == 0 {
                        errors.append("warm \(precision) \(policy): missing_warm_measurement")
                    }
                    if let identity = row.modelIdentity {
                        if let expected = expectedModelIdentity, expected != identity {
                            errors.append("warm \(precision) \(policy): model_identity_mismatch")
                        } else {
                            expectedModelIdentity = identity
                        }
                    }
                    if let drift = row.warmDriftMaxAbsDiff, let tol = ComputeUnitParityEvaluator.tolerance(for: precision), drift > tol {
                        errors.append("warm \(precision) \(policy): warm_drift_exceeded:\(drift)")
                    }
                    if policy == "cpuOnly" {
                        warmCPUOutputs = row.warmOutputs
                        if precision == "fp32", let outputs = row.warmOutputs {
                            canonicalWarmFP32ByBatch[batch] = outputs
                        }
                    }
                }
                let warmCanonicalRef = precision == "fp32" ? warmCPUOutputs : (canonicalWarmFP32ByBatch[batch] ?? canonicalWarmFP32ByBatch[0])
                for row in batchRows {
                    warmSamples[row.policy, default: []].append(row)
                    if let warmOutputs = row.warmOutputs, let warmCPUOutputs {
                        warmParity.append(ComputeUnitParityEvaluator.evaluate(
                            policy: row.policy, precision: precision, platform: "macOS",
                            availableComputeDevices: row.availableComputeDevices,
                            outputs: warmOutputs, cpuReference: warmCPUOutputs, pythonReference: reference,
                            canonicalCPUFP32Reference: warmCanonicalRef,
                            measurementID: "warm-\(precision)-\(row.policy)-\(batch)"
                        ))
                    }
                }
            }
            let suiteAcceptance = ComputeUnitParityEvaluator.evaluateSuite(
                parity,
                expectedPrecision: precision,
                expectedPolicies: policies,
                expectedRepetitions: 5,
                expectedCases: reference.count,
                requireCanonicalCPUFP32Comparison: true
            )
            let warmSuiteAcceptance = ComputeUnitParityEvaluator.evaluateSuite(
                warmParity,
                expectedPrecision: precision,
                expectedPolicies: policies,
                expectedRepetitions: 3,
                expectedCases: reference.count,
                requireCanonicalCPUFP32Comparison: true
            )
            let overall: String
            if !errors.isEmpty {
                overall = "MEASUREMENT_INCOMPLETE"
            } else if suiteAcceptance.status != "NUMERICAL_PARITY_PASS" {
                overall = suiteAcceptance.status
            } else if warmSuiteAcceptance.status != "NUMERICAL_PARITY_PASS" {
                overall = warmSuiteAcceptance.status
            } else {
                overall = "NUMERICAL_PARITY_PASS"
            }
            output[precision] = AggregatePlan(
                plans: plans,
                cold: group(coldSamples),
                warm: group(warmSamples),
                parity: parity,
                warmParity: warmParity,
                suiteAcceptance: suiteAcceptance,
                warmSuiteAcceptance: warmSuiteAcceptance,
                overall: overall,
                errors: errors
            )
        }
        let cycleData = try runChild([
            "--hardware-profile", "--mode", "cycle", "--fixtures-dir", fixtures.path,
            "--warmup", "20", "--iterations", "100",
        ])
        let energyData = try runChild([
            "--hardware-profile", "--mode", "energy", "--fixtures-dir", fixtures.path, "--seconds", "30",
        ])
        let capability = detectInstrumentsCapability()
        return SuiteReport(
            precision: output,
            forecastCycle: try JSONDecoder().decode(CycleReport.self, from: cycleData),
            energy: try JSONDecoder().decode(EnergyReport.self, from: energyData),
            instruments: capability.summary,
            instrumentsAvailable: capability.available,
            developerDirectory: capability.developerDirectory,
            canonicalReference: "cpuOnly FP32",
            observedExecution: observedExecution
        )
    }

    struct AggregatePlan: Codable {
        let plans: [PlanInspection]
        let cold: [String: LatencyGroup]
        let warm: [String: LatencyGroup]
        let parity: [SyntheticComputeUnitResult]
        let warmParity: [SyntheticComputeUnitResult]
        let suiteAcceptance: SuiteAcceptanceReport
        let warmSuiteAcceptance: SuiteAcceptanceReport
        let overall: String
        let errors: [String]
    }

    private static func group(_ samples: [String: [PolicyMeasurement]]) -> [String: LatencyGroup] {
        var result: [String: LatencyGroup] = [:]
        for (policy, rows) in samples {
            let pooled = rows.flatMap { $0.warmSamples ?? [] }
            let batchMedians = rows.compactMap { $0.warm?.median }
            result[policy] = LatencyGroup(
                compile: summary(rows.compactMap(\.compileMilliseconds)),
                load: summary(rows.compactMap(\.loadMilliseconds)),
                firstPrediction: summary(rows.compactMap(\.firstPredictionMilliseconds)),
                warm: summary(pooled.isEmpty ? batchMedians : pooled),
                peakRSSBytes: summary(rows.map { Double($0.peakRSSBytes) }),
                batchMedianMilliseconds: batchMedians
            )
        }
        return result
    }

    // MARK: - Helpers

    private static func describeModelIdentity(_ model: MLModel) -> String {
        let inputs = model.modelDescription.inputDescriptionsByName.keys.sorted().joined(separator: ",")
        let outputs = model.modelDescription.outputDescriptionsByName.keys.sorted().joined(separator: ",")
        return "inputs=[\(inputs)]|outputs=[\(outputs)]"
    }

    public struct InstrumentsCapability: Sendable, Equatable {
        public let available: Bool
        public let developerDirectory: String
        public let hasCoreMLTemplate: Bool
        public let summary: String
    }

    public static func detectInstrumentsCapability() -> InstrumentsCapability {
        #if os(macOS)
        func runTool(_ path: String, _ args: [String]) -> (status: Int32, stdout: String) {
            let process = Process()
            process.executableURL = URL(fileURLWithPath: path)
            process.arguments = args
            let out = Pipe()
            let err = Pipe()
            process.standardOutput = out
            process.standardError = err
            do { try process.run() } catch { return (-1, "") }
            let data = out.fileHandleForReading.readDataToEndOfFile()
            process.waitUntilExit()
            return (process.terminationStatus, String(decoding: data, as: UTF8.self).trimmingCharacters(in: .whitespacesAndNewlines))
        }
        let devDirResult = runTool("/usr/bin/xcode-select", ["-p"])
        let devDir = devDirResult.status == 0 && !devDirResult.stdout.isEmpty ? devDirResult.stdout : "unknown"
        let traceResult = runTool("/usr/bin/xcrun", ["xctrace", "list", "templates"])
        let available = traceResult.status == 0 && !traceResult.stdout.isEmpty
        let hasCoreML = available && traceResult.stdout.localizedCaseInsensitiveContains("Core ML")
        let summary = available
            ? "xctrace available (developerDir=\(devDir), coreMLTemplate=\(hasCoreML)). Trace not recorded in suite; MLComputePlan placement is not observed execution."
            : "xctrace unavailable (developerDir=\(devDir)). MLComputePlan placement is not observed execution."
        return InstrumentsCapability(
            available: available,
            developerDirectory: devDir,
            hasCoreMLTemplate: hasCoreML,
            summary: summary
        )
        #else
        return InstrumentsCapability(
            available: false,
            developerDirectory: "iOS",
            hasCoreMLTemplate: false,
            summary: "xctrace unavailable on iOS. MLComputePlan placement is not observed execution."
        )
        #endif
    }

    private static func loadCases(_ fixtures: URL) throws -> [FixtureCase] {
        let cases = try JSONDecoder().decode([FixtureCase].self, from: Data(contentsOf: fixtures.appendingPathComponent("context.json")))
        if cases.isEmpty || cases.contains(where: { $0.expected.count != 144 }) {
            throw NSError(domain: "PhysicalHardwareProfile", code: 2, userInfo: [
                NSLocalizedDescriptionKey: "fixture case inventory",
            ])
        }
        return cases
    }

    private static func computeUnits(_ policy: String) -> MLComputeUnits? {
        switch policy {
        case "cpuOnly": return .cpuOnly
        case "cpuAndGPU": return .cpuAndGPU
        case "cpuAndNeuralEngine": return .cpuAndNeuralEngine
        case "all": return .all
        default: return nil
        }
    }

    private static func deviceLabel(_ device: MLComputeDevice) -> String {
        switch device {
        case .cpu: return "cpu"
        case .gpu: return "gpu"
        case .neuralEngine: return "neuralEngine"
        @unknown default: return "unknown"
        }
    }

    private static func rotated(_ offset: Int) -> [String] {
        (0..<policies.count).map { policies[($0 + offset) % policies.count] }
    }

    private static func runChild(_ args: [String]) throws -> Data {
        #if os(macOS)
        let process = Process()
        process.executableURL = URL(fileURLWithPath: CommandLine.arguments[0])
        process.arguments = args
        let output = Pipe()
        process.standardOutput = output
        process.standardError = FileHandle.nullDevice
        try process.run()
        let data = output.fileHandleForReading.readDataToEndOfFile()
        process.waitUntilExit()
        if process.terminationStatus != 0 {
            throw NSError(domain: "PhysicalHardwareProfile", code: Int(process.terminationStatus), userInfo: [
                NSLocalizedDescriptionKey: "child exited \(process.terminationStatus)",
            ])
        }
        return data
        #else
        throw NSError(domain: "PhysicalHardwareProfile", code: -1, userInfo: [
            NSLocalizedDescriptionKey: "child process execution unavailable on iOS",
        ])
        #endif
    }

    private static func summary(_ values: [Double]) -> LatencySummary {
        let finite = values.filter(\.isFinite).sorted()
        guard !finite.isEmpty else {
            return LatencySummary(count: 0, median: 0, p95: 0, p99: 0, min: 0, max: 0, stdev: 0)
        }
        return LatencySummary(
            count: finite.count,
            median: quantile(finite, 0.50),
            p95: quantile(finite, 0.95),
            p99: quantile(finite, 0.99),
            min: finite[0],
            max: finite[finite.count - 1],
            stdev: stdev(finite) ?? 0
        )
    }

    private static func quantile(_ sorted: [Double], _ q: Double) -> Double {
        let index = min(sorted.count - 1, max(0, Int((Double(sorted.count - 1) * q).rounded(.toNearestOrAwayFromZero))))
        return sorted[index]
    }

    private static func mean(_ values: [Double]) -> Double? {
        let finite = values.filter(\.isFinite)
        guard !finite.isEmpty else { return nil }
        return finite.reduce(0, +) / Double(finite.count)
    }

    private static func stdev(_ values: [Double]) -> Double? {
        let finite = values.filter(\.isFinite)
        guard finite.count > 1, let average = mean(finite) else { return nil }
        let variance = finite.reduce(0) { $0 + ($1 - average) * ($1 - average) } / Double(finite.count - 1)
        return variance.squareRoot()
    }

    private static func milliseconds(since start: ContinuousClock.Instant) -> Double {
        let time = (ContinuousClock.now - start).components
        return Double(time.seconds) * 1_000 + Double(time.attoseconds) / 1e15
    }

    private static func seconds(since start: ContinuousClock.Instant) -> Double {
        let time = (ContinuousClock.now - start).components
        return Double(time.seconds) + Double(time.attoseconds) / 1e18
    }

    // MARK: - Stage E Memory Study & Archive Bench

    struct MemorySnapshot: Codable {
        let label: String
        let cycle: Int
        let currentRSSBytes: UInt64
        let peakRSSBytes: UInt64
        let physFootprintBytes: UInt64
        let mallocInUseBytes: UInt64
        let mallocAllocatedBytes: UInt64
        let mallocBlocksInUse: UInt64
    }

    struct MemoryStudyReport: Codable {
        let study: Int
        let studyName: String
        let cycles: Int
        let useAutorelease: Bool
        let useWriter: Bool
        let checkpoints: [MemorySnapshot]
        let afterRelief: MemorySnapshot
        let error: String?
    }

    struct ArchiveBenchReport: Codable {
        let populationPath: String
        let initial: MemorySnapshot
        let reconstructionMilliseconds: Double
        let postReconstruction: MemorySnapshot
        let postReconstructionRelief: MemorySnapshot
        let warmPublishMedianMilliseconds: Double
        let warmPublishP95Milliseconds: Double
        let sealingMedianMilliseconds: Double
        let segments: Int
        let sealedGenerations: Int
        let warmRebuilds: Int
        let postWarm: MemorySnapshot
        let postWarmRelief: MemorySnapshot
        let integrityStatus: String
        let verifiedGenerations: Int
        let error: String?
    }

    private static func snapshotMemory(label: String, cycle: Int) -> MemorySnapshot {
        let mem = SyntheticIntegratedResearch.memory()
        var physFootprint: UInt64 = 0
        var mallocInUse: UInt64 = 0
        var mallocAllocated: UInt64 = 0
        var mallocBlocks: UInt64 = 0
        #if canImport(Darwin)
        var vmInfo = task_vm_info_data_t()
        var vmCount = mach_msg_type_number_t(MemoryLayout<task_vm_info_data_t>.size / MemoryLayout<natural_t>.size)
        let kr = withUnsafeMutablePointer(to: &vmInfo) { ptr in
            ptr.withMemoryRebound(to: integer_t.self, capacity: Int(vmCount)) { intPtr in
                task_info(mach_task_self_, task_flavor_t(TASK_VM_INFO), intPtr, &vmCount)
            }
        }
        if kr == KERN_SUCCESS {
            physFootprint = UInt64(vmInfo.phys_footprint)
        }
        var stats = malloc_statistics_t()
        malloc_zone_statistics(nil, &stats)
        mallocInUse = UInt64(stats.size_in_use)
        mallocAllocated = UInt64(stats.size_allocated)
        mallocBlocks = UInt64(stats.blocks_in_use)
        #endif
        return MemorySnapshot(
            label: label,
            cycle: cycle,
            currentRSSBytes: mem["current_rss_bytes"] ?? 0,
            peakRSSBytes: mem["peak_rss_bytes"] ?? 0,
            physFootprintBytes: physFootprint,
            mallocInUseBytes: mallocInUse,
            mallocAllocatedBytes: mallocAllocated,
            mallocBlocksInUse: mallocBlocks
        )
    }

    private static func withPool<T>(_ enabled: Bool, _ body: () throws -> T) rethrows -> T {
        #if canImport(ObjectiveC)
        if enabled {
            return try autoreleasepool(invoking: body)
        }
        #endif
        return try body()
    }

    private static func runMemoryStudy(
        fixtures: URL, study: Int, cycles: Int, useAutorelease: Bool, useWriter: Bool
    ) -> MemoryStudyReport {
        let names = [
            1: "persistent_model_load_only",
            2: "repeated_inference_no_archive",
            3: "serialization_no_filesystem",
            4: "archive_publication_no_coreml",
            5: "complete_synthetic_forecast_cycles",
        ]
        let name = names[study] ?? "unknown"
        var snapshots: [MemorySnapshot] = [snapshotMemory(label: "before_init", cycle: 0)]
        let checkpointSet: Set<Int> = [10, 100, 512, cycles]
        do {
            let root = FileManager.default.temporaryDirectory.appendingPathComponent("aegis-memstudy-\(UUID().uuidString)", isDirectory: true)
            try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
            defer { try? FileManager.default.removeItem(at: root) }

            let research: SyntheticIntegratedResearch? = (study == 4) ? nil : try withPool(useAutorelease) {
                try SyntheticIntegratedResearch(fixtures: fixtures)
            }
            let writer: SyntheticShadowArchive.Writer? = useWriter ? SyntheticShadowArchive.Writer(root: root) : nil
            snapshots.append(snapshotMemory(label: "after_init", cycle: 0))

            let samplePayload: [String: Any] = [
                "record_id": "synthetic-mem-study",
                "origin_utc": 1_800_000_000,
                "input_cutoff_utc": 1_800_000_000,
                "generated_utc": 1_800_000_001,
                "recorded_utc": 1_800_000_002,
                "model_identity": SyntheticIntegratedResearch.identity,
                "supported_horizons_min": Array(stride(from: 5, through: 240, by: 5)),
                "forecast_units": "mg/dL",
                "evidence_classification": "synthetic_fixture",
            ]

            for i in 1...max(1, cycles) {
                try withPool(useAutorelease) {
                    switch study {
                    case 1:
                        break
                    case 2:
                        _ = try research?.run(.ordinary, exportRoot: nil)
                    case 3:
                        if let res = try research?.run(.ordinary, exportRoot: nil) {
                            let enc = JSONEncoder()
                            enc.outputFormatting = [.sortedKeys]
                            _ = try enc.encode(res)
                        }
                    case 4:
                        let rid = "sim-synthetic-archive-only-\(i)"
                        var rec = samplePayload
                        rec["record_id"] = rid
                        _ = try SyntheticShadowArchive.publish(record: rec, id: rid, root: root, writer: writer)
                    case 5:
                        _ = try research?.run(.ordinary, exportRoot: root, writer: writer)
                    default:
                        break
                    }
                }
                if checkpointSet.contains(i) {
                    snapshots.append(snapshotMemory(label: "cycle_\(i)", cycle: i))
                }
            }
            #if canImport(Darwin)
            malloc_zone_pressure_relief(nil, 0)
            #endif
            let afterRelief = snapshotMemory(label: "after_relief", cycle: cycles)
            return MemoryStudyReport(
                study: study, studyName: name, cycles: cycles,
                useAutorelease: useAutorelease, useWriter: useWriter,
                checkpoints: snapshots, afterRelief: afterRelief, error: nil
            )
        } catch {
            return MemoryStudyReport(
                study: study, studyName: name, cycles: cycles,
                useAutorelease: useAutorelease, useWriter: useWriter,
                checkpoints: snapshots, afterRelief: snapshotMemory(label: "error", cycle: 0),
                error: String(describing: error)
            )
        }
    }

    private static func runArchiveBench(populationRoot: URL) -> ArchiveBenchReport {
        let initial = snapshotMemory(label: "initial", cycle: 0)
        do {
            let writer = SyntheticShadowArchive.Writer(root: populationRoot)
            let coldStart = ContinuousClock.now
            try withPool(true) {
                _ = try SyntheticShadowArchive.publish(
                    record: ["record_id": "cold-probe", "evidence_classification": "synthetic_fixture"],
                    id: "cold-probe", root: populationRoot, writer: writer
                )
            }
            let coldMs = milliseconds(since: coldStart)
            let postRecon = snapshotMemory(label: "post_reconstruction", cycle: 0)
            #if canImport(Darwin)
            malloc_zone_pressure_relief(nil, 0)
            #endif
            let postReconRelief = snapshotMemory(label: "post_reconstruction_relief", cycle: 0)

            var samples: [Double] = []
            var sealingSamples: [Double] = []
            let rebuildsBefore = writer.rebuilds
            for i in 0..<12 {
                var stages: [String: Double] = [:]
                let tick = ContinuousClock.now
                try withPool(true) {
                    _ = try SyntheticShadowArchive.publish(
                        record: ["record_id": "warm-probe-\(i)", "evidence_classification": "synthetic_fixture"],
                        id: "warm-probe-\(i)", root: populationRoot, writer: writer,
                        profile: { stages[$0, default: 0] += $1 }
                    )
                }
                if i > 0 {
                    samples.append(milliseconds(since: tick))
                    sealingSamples.append(stages["sealing", default: 0])
                }
            }
            let postWarm = snapshotMemory(label: "post_warm", cycle: 12)
            #if canImport(Darwin)
            malloc_zone_pressure_relief(nil, 0)
            #endif
            let postWarmRelief = snapshotMemory(label: "post_warm_relief", cycle: 12)
            let integrity = try SyntheticShadowArchive.verifyIntegrity(root: populationRoot)
            let warmSum = summary(samples)
            let sealSum = summary(sealingSamples)
            return ArchiveBenchReport(
                populationPath: populationRoot.path,
                initial: initial,
                reconstructionMilliseconds: coldMs,
                postReconstruction: postRecon,
                postReconstructionRelief: postReconRelief,
                warmPublishMedianMilliseconds: warmSum.median,
                warmPublishP95Milliseconds: warmSum.p95,
                sealingMedianMilliseconds: sealSum.median,
                segments: writer.seals,
                sealedGenerations: writer.sealedGenerationCount,
                warmRebuilds: writer.rebuilds - rebuildsBefore,
                postWarm: postWarm,
                postWarmRelief: postWarmRelief,
                integrityStatus: integrity.status.rawValue,
                verifiedGenerations: integrity.generationCount,
                error: nil
            )
        } catch {
            return ArchiveBenchReport(
                populationPath: populationRoot.path,
                initial: initial,
                reconstructionMilliseconds: 0,
                postReconstruction: initial,
                postReconstructionRelief: initial,
                warmPublishMedianMilliseconds: 0,
                warmPublishP95Milliseconds: 0,
                sealingMedianMilliseconds: 0,
                segments: 0,
                sealedGenerations: 0,
                warmRebuilds: 0,
                postWarm: initial,
                postWarmRelief: initial,
                integrityStatus: "FAILED",
                verifiedGenerations: 0,
                error: String(describing: error)
            )
        }
    }

    private static func number(_ value: Any?) -> Double? {
        switch value {
        case let number as Int: return Double(number)
        case let number as Double: return number
        case let number as NSNumber: return number.doubleValue
        default: return nil
        }
    }

    private static func thermalState() -> String {
        switch ProcessInfo.processInfo.thermalState {
        case .nominal: return "nominal"
        case .fair: return "fair"
        case .serious: return "serious"
        case .critical: return "critical"
        @unknown default: return "unknown"
        }
    }

    private static func encode<T: Encodable>(_ value: T) throws -> String {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys]
        let data = try encoder.encode(value)
        return String(decoding: data, as: UTF8.self)
    }

    private static func value(_ args: [String], _ name: String) -> String? {
        guard let index = args.firstIndex(of: name), index + 1 < args.count else { return nil }
        return args[index + 1]
    }

    private static func intValue(_ args: [String], _ name: String) -> Int? {
        value(args, name).flatMap(Int.init)
    }
}
#endif
