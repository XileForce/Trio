import AegisObservationalCore
import AegisObservationalHarness
import CoreML
import SwiftUI
import UIKit

private struct PolicyLatencyResult: Encodable {
    let policy: String
    let precision: String
    let coldCompileLoadMs: Double
    let firstPredictMs: Double
    let warmMedianMs: Double
    let warmP95Ms: Double
    let warmP99Ms: Double
    let error: String?
}

private struct DeviceComputeUnitsReport: Encodable {
    let deviceModel: String
    let osVersion: String
    let thermalStateBefore: Int
    let thermalStateAfter: Int
    let batteryLevelBefore: Float
    let batteryLevelAfter: Float
    let batteryState: Int
    let memoryBefore: [String: UInt64]
    let memoryAfter: [String: UInt64]
    let fp32Parity: [SyntheticComputeUnitResult]
    let fp16Parity: [SyntheticComputeUnitResult]
    let policyLatencies: [PolicyLatencyResult]
}

@MainActor
private func runComputeUnitsOnDevice(fixtures: URL, root: URL) {
    UIDevice.current.isBatteryMonitoringEnabled = true
    let memBefore = SyntheticIntegratedResearch.memory()
    let thermBefore = ProcessInfo.processInfo.thermalState.rawValue
    let batBefore = UIDevice.current.batteryLevel
    let batState = UIDevice.current.batteryState.rawValue

    do {
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        let engine = try SyntheticIntegratedResearch(fixtures: fixtures)
        let fp32 = engine.compareComputeUnits(precision: "fp32")
        let fp16 = engine.compareComputeUnits(precision: "fp16")

        let inputArr = try MLMultiArray(shape: [1, 288, 38], dataType: .float32)
        for i in 0..<(288 * 38) { inputArr[i] = 0.0 }
        let provider = try MLDictionaryFeatureProvider(dictionary: ["features": MLFeatureValue(multiArray: inputArr)])

        let policies: [(String, MLComputeUnits)] = [
            ("cpuOnly", .cpuOnly),
            ("cpuAndGPU", .cpuAndGPU),
            ("cpuAndNeuralEngine", .cpuAndNeuralEngine),
            ("all", .all),
        ]
        var latencies: [PolicyLatencyResult] = []
        for (prec, pkgName) in [("fp32", "lstm_typed_step_v1_fp32.mlpackage"), ("fp16", "lstm_typed_step_v1_fp16.mlpackage")] {
            let pkgURL = fixtures.appendingPathComponent(pkgName)
            for (pName, units) in policies {
                do {
                    let tCold0 = DispatchTime.now().uptimeNanoseconds
                    let compiled = try MLModel.compileModel(at: pkgURL)
                    let cfg = MLModelConfiguration()
                    cfg.computeUnits = units
                    let model = try MLModel(contentsOf: compiled, configuration: cfg)
                    let tCold1 = DispatchTime.now().uptimeNanoseconds
                    let coldMs = Double(tCold1 - tCold0) / 1_000_000.0

                    let tFirst0 = DispatchTime.now().uptimeNanoseconds
                    _ = try model.prediction(from: provider)
                    let tFirst1 = DispatchTime.now().uptimeNanoseconds
                    let firstMs = Double(tFirst1 - tFirst0) / 1_000_000.0

                    var warm: [Double] = []
                    for _ in 0..<20 {
                        let tw0 = DispatchTime.now().uptimeNanoseconds
                        _ = try model.prediction(from: provider)
                        let tw1 = DispatchTime.now().uptimeNanoseconds
                        warm.append(Double(tw1 - tw0) / 1_000_000.0)
                    }
                    let sorted = warm.sorted()
                    let med = (sorted[9] + sorted[10]) / 2.0
                    let p95 = sorted[min(sorted.count - 1, Int(0.95 * Double(sorted.count - 1)))]
                    let p99 = sorted[min(sorted.count - 1, Int(0.99 * Double(sorted.count - 1)))]
                    latencies.append(PolicyLatencyResult(
                        policy: pName, precision: prec, coldCompileLoadMs: coldMs,
                        firstPredictMs: firstMs, warmMedianMs: med, warmP95Ms: p95, warmP99Ms: p99, error: nil
                    ))
                } catch {
                    latencies.append(PolicyLatencyResult(
                        policy: pName, precision: prec, coldCompileLoadMs: 0,
                        firstPredictMs: 0, warmMedianMs: 0, warmP95Ms: 0, warmP99Ms: 0,
                        error: String(describing: error)
                    ))
                }
            }
        }

        let report = DeviceComputeUnitsReport(
            deviceModel: UIDevice.current.model,
            osVersion: UIDevice.current.systemVersion,
            thermalStateBefore: thermBefore,
            thermalStateAfter: ProcessInfo.processInfo.thermalState.rawValue,
            batteryLevelBefore: batBefore,
            batteryLevelAfter: UIDevice.current.batteryLevel,
            batteryState: batState,
            memoryBefore: memBefore,
            memoryAfter: SyntheticIntegratedResearch.memory(),
            fp32Parity: fp32,
            fp16Parity: fp16,
            policyLatencies: latencies
        )
        let enc = JSONEncoder()
        enc.outputFormatting = [.prettyPrinted, .sortedKeys]
        try enc.encode(report).write(to: root.appendingPathComponent("compute-units-result.json"), options: .atomic)
    } catch {
        try? Data(String(describing: error).utf8).write(to: root.appendingPathComponent("compute-units-error.txt"), options: .atomic)
    }
}

@main
struct AegisSyntheticResearchApp: App {
    private let arguments = ProcessInfo.processInfo.arguments
    private let defaultRun = UUID()

    var body: some Scene {
        WindowGroup {
            let index = arguments.firstIndex(of: "--fixture")
            let fixture = index.flatMap { arguments.dropFirst($0 + 1).first }
                .flatMap(SyntheticResearchScenario.init(rawValue:))
            let run = arguments.firstIndex(of: "--run-id").flatMap { arguments.dropFirst($0 + 1).first }
                .flatMap(UUID.init(uuidString:)) ?? defaultRun
            let fixturesURL = Bundle.main.bundleURL.appendingPathComponent("SyntheticFixtures")
            let rootURL = URL.documentsDirectory.appendingPathComponent(run.uuidString, isDirectory: true)
            if arguments.contains("--compute-units") {
                Text("Aegis Compute Units Benchmark Complete")
                    .task { runComputeUnitsOnDevice(fixtures: fixturesURL, root: rootURL) }
            } else {
                SyntheticResearchView(
                    fixtures: fixturesURL,
                    root: rootURL,
                    initialScenario: fixture,
                    benchmark: arguments.contains("--benchmark"),
                    diagnostics: arguments.contains("--diagnostics")
                )
            }
        }
    }
}
