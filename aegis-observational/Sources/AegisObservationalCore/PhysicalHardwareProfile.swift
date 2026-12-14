import Foundation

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
        let compileMilliseconds: Double?
        let loadMilliseconds: Double?
        let firstPredictionMilliseconds: Double?
        let warm: LatencySummary?
        let peakRSSBytes: UInt64
        let steadyRSSBytes: UInt64
        let outputs: [[Double]]?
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
            initialized: Bool, predicted: Bool, cases: Int,
            compile: Double?, load: Double?, first: Double?, warm: LatencySummary?,
            outputs: [[Double]]?, samples: [Double]?, error: String?
        ) -> PolicyMeasurement {
            let memory = SyntheticIntegratedResearch.memory()
            return PolicyMeasurement(
                policy: policy, precision: precision, availableComputeDevices: devices,
                initialized: initialized, predicted: predicted, cases: cases,
                compileMilliseconds: compile, loadMilliseconds: load,
                firstPredictionMilliseconds: first, warm: warm,
                peakRSSBytes: memory["peak_rss_bytes"] ?? 0,
                steadyRSSBytes: memory["current_rss_bytes"] ?? memoryBefore["current_rss_bytes"] ?? 0,
                outputs: outputs, warmSamples: samples, error: error, observedExecution: observedExecution
            )
        }
        guard let units = computeUnits(policy) else {
            return finish(initialized: false, predicted: false, cases: 0, compile: nil, load: nil, first: nil, warm: nil, outputs: nil, samples: nil, error: "unsupported_policy:\(policy)")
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
                return finish(initialized: true, predicted: false, cases: cases.count, compile: compileMs, load: loadMs, first: firstMs, warm: summary(samples), outputs: nil, samples: samples, error: "output_shape")
            }
            return finish(initialized: true, predicted: true, cases: cases.count, compile: compileMs, load: loadMs, first: firstMs, warm: summary(samples), outputs: outputs, samples: samples, error: nil)
        } catch {
            let initialized = stage == "predict" || stage == "warmup" || stage == "measure"
            return finish(initialized: initialized, predicted: false, cases: 0, compile: nil, load: nil, first: nil, warm: nil, outputs: nil, samples: nil, error: "\(stage): \(error)")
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
            for _ in 0..<warmup {
                _ = try research.run(.ordinary, exportRoot: root)
            }
            let publishedBefore = (try? FileManager.default.contentsOfDirectory(at: root, includingPropertiesForKeys: nil).count) ?? 0
            var buckets: [String: [Double]] = [:]
            for _ in 0..<iterations {
                let result = try research.run(.ordinary, exportRoot: root)
                for (key, value) in result.timings where value.isFinite {
                    buckets[key, default: []].append(value)
                }
            }
            let publishedAfter = (try? FileManager.default.contentsOfDirectory(at: root, includingPropertiesForKeys: nil).count) ?? publishedBefore
            let loads = research.initialization.keys.filter { $0.contains("verify_compile_load") }.count
            let after = SyntheticIntegratedResearch.memory()
            return CycleReport(
                iterations: iterations,
                initializationMilliseconds: research.initialization["total_ms"] ?? 0,
                stages: buckets.mapValues(summary),
                rssBefore: before, rssAfterInit: afterInit,
                rssAfter: after["current_rss_bytes"] ?? 0,
                peakRSSBytes: after["peak_rss_bytes"] ?? 0,
                publications: publishedAfter - publishedBefore, modelLoadCount: loads,
                observedExecution: observedExecution, error: nil
            )
        } catch {
            return CycleReport(
                iterations: 0, initializationMilliseconds: 0, stages: [:],
                rssBefore: before, rssAfterInit: before, rssAfter: before, peakRSSBytes: 0,
                publications: 0, modelLoadCount: 0, observedExecution: observedExecution,
                error: String(describing: error)
            )
        }
    }

    // MARK: - Energy

    private struct BatteryReading {
        let time: Double
        let watts: Double
        let percent: Double
        let external: Bool
    }

    private static func measureEnergy(fixtures: URL, activeSeconds: Double) -> EnergyReport {
        let thermal = thermalState()
        let limitation = "Battery current and voltage from IORegistry, sampled about twice a second. While external power is connected, amperage is charge current and is not incremental load, so the result stays inconclusive. This is not a per-rail CPU, GPU, or Neural Engine measurement and not an iPhone Duo battery result."
        do {
            let research = try SyntheticIntegratedResearch(fixtures: fixtures)
            let root = FileManager.default.temporaryDirectory.appendingPathComponent("aegis-energy-\(UUID().uuidString)", isDirectory: true)
            try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
            defer { try? FileManager.default.removeItem(at: root) }
            for _ in 0..<5 { _ = try research.run(.ordinary, exportRoot: root) }
            let idleBefore = collectBattery(seconds: 8)
            let activeStart = Date()
            var cycles = 0
            var activeSamples: [BatteryReading] = []
            var lastSample = Date.distantPast
            while Date().timeIntervalSince(activeStart) < activeSeconds {
                _ = try research.run(.ordinary, exportRoot: root)
                cycles += 1
                if Date().timeIntervalSince(lastSample) >= 0.5, let sample = readBattery() {
                    activeSamples.append(sample)
                    lastSample = Date()
                }
            }
            let idleAfter = collectBattery(seconds: 8)
            let idle = idleBefore + idleAfter
            let charging = (idle + activeSamples).contains(where: \.external)
            let powerSource = charging ? "external_or_charging" : "battery"
            let idleWatts = idle.map(\.watts)
            let activeWatts = activeSamples.map(\.watts)
            let idleMean = mean(idleWatts)
            let activeMean = mean(activeWatts)
            let idleSd = stdev(idleWatts)
            let duration = Date().timeIntervalSince(activeStart)
            var status = "MEASURED"
            var joules: Double?
            var daily: Double?
            if charging {
                status = "ENERGY_DIFFERENCE_INCONCLUSIVE"
            } else if let idleMean, let activeMean, let idleSd, cycles > 0, duration > 0 {
                let delta = activeMean - idleMean
                let resolution = max(idleSd, 0.5)
                if abs(delta) < resolution || activeSamples.count < 4 {
                    status = "ENERGY_DIFFERENCE_INCONCLUSIVE"
                } else if delta > 0 {
                    let perCycle = delta * duration / Double(cycles)
                    if perCycle.isFinite {
                        joules = perCycle
                        daily = perCycle * 288
                    }
                } else {
                    status = "ENERGY_DIFFERENCE_INCONCLUSIVE"
                }
            } else {
                status = "ENERGY_DIFFERENCE_INCONCLUSIVE"
            }
            return EnergyReport(
                powerSource: powerSource, thermalState: thermal, sampleIntervalSeconds: 0.5,
                idleSampleCount: idle.count, activeSampleCount: activeSamples.count,
                idleMeanWatts: idleMean, idleStdevWatts: idleSd, activeMeanWatts: activeMean,
                activeDurationSeconds: duration, forecastCycles: cycles, status: status,
                joulesPerCycle: joules, estimatedDailyJoules: daily, limitation: limitation,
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

    private static func collectBattery(seconds: Double) -> [BatteryReading] {
        let start = Date()
        var rows: [BatteryReading] = []
        while Date().timeIntervalSince(start) < seconds {
            if let row = readBattery() { rows.append(row) }
            Thread.sleep(forTimeInterval: 0.5)
        }
        return rows
    }

    private static func readBattery() -> BatteryReading? {
        let process = Process()
        process.executableURL = URL(fileURLWithPath: "/usr/sbin/ioreg")
        process.arguments = ["-r", "-n", "AppleSmartBattery", "-a"]
        let pipe = Pipe()
        process.standardOutput = pipe
        process.standardError = FileHandle.nullDevice
        do { try process.run() } catch { return nil }
        let data = pipe.fileHandleForReading.readDataToEndOfFile()
        process.waitUntilExit()
        guard let list = try? PropertyListSerialization.propertyList(from: data, format: nil) as? [[String: Any]],
              let item = list.first else { return nil }
        let voltage = number(item["Voltage"]).map { $0 / 1000 }
        let amperage = number(item["Amperage"]).map { $0 / 1000 }
        guard let voltage, let amperage, voltage > 0 else { return nil }
        let watts = voltage * abs(amperage)
        guard watts.isFinite else { return nil }
        let current = number(item["CurrentCapacity"]) ?? 0
        let maxCapacity = number(item["MaxCapacity"]) ?? 1
        let percent = maxCapacity > 0 ? 100 * current / maxCapacity : 0
        let external = (item["ExternalConnected"] as? Bool) ?? false
        return BatteryReading(time: Date().timeIntervalSince1970, watts: watts, percent: percent, external: external)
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
        let canonicalReference: String
        let observedExecution: String
    }

    private static func suite(fixtures: URL) async throws -> SuiteReport {
        var output: [String: AggregatePlan] = [:]
        let reference = try loadCases(fixtures).map(\.expected)
        for precision in ["fp32", "fp16"] {
            let planData = try runChild(["--hardware-profile", "--mode", "plan", "--fixtures-dir", fixtures.path, "--precision", precision])
            let plans = try JSONDecoder().decode([PlanInspection].self, from: planData)
            var coldSamples: [String: [PolicyMeasurement]] = [:]
            var warmSamples: [String: [PolicyMeasurement]] = [:]
            var parity: [SyntheticComputeUnitResult] = []
            var errors: [String] = []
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
                    if policy == "cpuOnly" { cpuOutputs = row.outputs }
                }
                for row in roundRows {
                    coldSamples[row.policy, default: []].append(row)
                    if let outputs = row.outputs, let cpuOutputs {
                        parity.append(ComputeUnitParityEvaluator.evaluate(
                            policy: row.policy, precision: precision, platform: "macOS",
                            availableComputeDevices: row.availableComputeDevices,
                            outputs: outputs, cpuReference: cpuOutputs, pythonReference: reference
                        ))
                    }
                }
            }
            for batch in 0..<3 {
                for policy in rotated(batch) {
                    let data = try runChild([
                        "--hardware-profile", "--mode", "measure", "--fixtures-dir", fixtures.path,
                        "--policy", policy, "--precision", precision, "--warmup", "20", "--iterations", "100",
                    ])
                    let row = try JSONDecoder().decode(PolicyMeasurement.self, from: data)
                    warmSamples[row.policy, default: []].append(row)
                    if let error = row.error { errors.append("warm \(precision) \(policy): \(error)") }
                }
            }
            let acceptance = ComputeUnitParityEvaluator.overallAcceptance(parity)
            output[precision] = AggregatePlan(
                plans: plans,
                cold: group(coldSamples),
                warm: group(warmSamples),
                parity: parity,
                overall: errors.isEmpty ? acceptance : "MEASUREMENT_INCOMPLETE",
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
        return SuiteReport(
            precision: output,
            forecastCycle: try JSONDecoder().decode(CycleReport.self, from: cycleData),
            energy: try JSONDecoder().decode(EnergyReport.self, from: energyData),
            instruments: "xctrace is unavailable with Command Line Tools alone. MLComputePlan placement is not observed execution.",
            canonicalReference: "cpuOnly FP32",
            observedExecution: observedExecution
        )
    }

    struct AggregatePlan: Codable {
        let plans: [PlanInspection]
        let cold: [String: LatencyGroup]
        let warm: [String: LatencyGroup]
        let parity: [SyntheticComputeUnitResult]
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
