import Foundation

/// Isolated synthetic research comparison of Core ML compute-unit policies.
/// CPU-only remains the reference execution policy; this never changes it.
/// A successfully requested policy is not evidence that an accelerator ran:
/// attribution requires Apple profiling tools on physical hardware.
public struct SyntheticComputeUnitResult: Codable, Sendable, Equatable {
    public let policy: String
    public let precision: String
    public let platform: String
    public let availableComputeDevices: [String]
    public let initialized: Bool
    public let predicted: Bool
    public let cases: Int
    public let maxAbsDiffVsCPUOnly: Double?
    public let maxAbsDiffVsPythonReference: Double?
    public let status: String
    public let acceleratorAttribution: String
    public let error: String?
}

public enum ComputeUnitParityEvaluator {
    public static let knownPolicies = ["cpuOnly", "cpuAndGPU", "cpuAndNeuralEngine", "all"]

    public static func tolerance(for precision: String) -> Double? {
        switch precision {
        case "fp32": return 0.001
        case "fp16": return 0.05
        default: return nil
        }
    }

    /// Numerical failures fail acceptance. Initialization, prediction, and
    /// unsupported-capability results stay distinct and are not a numerical pass.
    public static func overallAcceptance(_ results: [SyntheticComputeUnitResult]) -> String {
        if results.isEmpty { return "EMPTY_RESULT_SET" }
        let numericalFailure: Set<String> = [
            "NUMERICAL_PARITY_FAIL", "NONFINITE_DIFFERENCE", "NONFINITE_OUTPUT",
            "OUTPUT_SHAPE_MISMATCH", "EMPTY_OUTPUT_VECTOR", "EMPTY_RESULT_SET",
        ]
        if results.contains(where: { numericalFailure.contains($0.status) }) {
            return "NUMERICAL_PARITY_FAIL"
        }
        let capability: Set<String> = [
            "INITIALIZATION_FAILED", "PREDICTION_FAILED", "UNSUPPORTED_POLICY",
            "REFERENCE_GENERATION_FAILED",
        ]
        let passes = results.filter { $0.status == "NUMERICAL_PARITY_PASS" }
        let gaps = results.filter { capability.contains($0.status) }
        guard passes.count + gaps.count == results.count else { return "NUMERICAL_PARITY_FAIL" }
        if passes.isEmpty { return "NO_NUMERICAL_RESULT" }
        for result in passes {
            guard result.initialized, result.predicted, result.cases > 0,
                  let cpu = result.maxAbsDiffVsCPUOnly, cpu.isFinite,
                  let python = result.maxAbsDiffVsPythonReference, python.isFinite,
                  let tol = tolerance(for: result.precision),
                  cpu <= tol, python <= tol else {
                return "NUMERICAL_PARITY_FAIL"
            }
        }
        return gaps.isEmpty ? "NUMERICAL_PARITY_PASS" : "NUMERICAL_PASS_WITH_EXPLICIT_CAPABILITY_GAPS"
    }

    public static func evaluate(
        policy: String,
        precision: String,
        platform: String,
        availableComputeDevices: [String],
        outputs: [[Double]],
        cpuReference: [[Double]],
        pythonReference: [[Double]]
    ) -> SyntheticComputeUnitResult {
        func make(
            initialized: Bool,
            predicted: Bool,
            cpu: Double?,
            python: Double?,
            status: String,
            error: String?
        ) -> SyntheticComputeUnitResult {
            SyntheticComputeUnitResult(
                policy: policy,
                precision: precision,
                platform: platform,
                availableComputeDevices: availableComputeDevices,
                initialized: initialized,
                predicted: predicted,
                cases: pythonReference.count,
                maxAbsDiffVsCPUOnly: cpu,
                maxAbsDiffVsPythonReference: python,
                status: status,
                acceleratorAttribution: "ACCELERATOR_EXECUTION_NOT_MEASURED",
                error: error
            )
        }

        guard knownPolicies.contains(policy) else {
            return make(
                initialized: false,
                predicted: false,
                cpu: nil,
                python: nil,
                status: "UNSUPPORTED_POLICY",
                error: "unsupported_policy:\(policy)"
            )
        }
        guard let tol = tolerance(for: precision) else {
            return make(
                initialized: false,
                predicted: false,
                cpu: nil,
                python: nil,
                status: "UNSUPPORTED_POLICY",
                error: "unsupported_precision:\(precision)"
            )
        }
        guard !pythonReference.isEmpty else {
            return make(
                initialized: true,
                predicted: false,
                cpu: nil,
                python: nil,
                status: "EMPTY_RESULT_SET",
                error: "empty_cases"
            )
        }
        guard outputs.count == pythonReference.count,
              cpuReference.count == pythonReference.count else {
            return make(
                initialized: true,
                predicted: true,
                cpu: nil,
                python: nil,
                status: "OUTPUT_SHAPE_MISMATCH",
                error: "case_count_mismatch"
            )
        }

        var maxCPU = 0.0
        var maxPython = 0.0
        for idx in pythonReference.indices {
            let out = outputs[idx]
            let cpuRef = cpuReference[idx]
            let pyRef = pythonReference[idx]
            if out.isEmpty || cpuRef.isEmpty || pyRef.isEmpty {
                return make(
                    initialized: true,
                    predicted: true,
                    cpu: nil,
                    python: nil,
                    status: "EMPTY_OUTPUT_VECTOR",
                    error: "empty_output_vector_at_\(idx)"
                )
            }
            guard out.count == cpuRef.count, out.count == pyRef.count else {
                return make(
                    initialized: true,
                    predicted: true,
                    cpu: nil,
                    python: nil,
                    status: "OUTPUT_SHAPE_MISMATCH",
                    error: "vector_length_mismatch_at_\(idx)"
                )
            }
            guard out.allSatisfy(\.isFinite),
                  cpuRef.allSatisfy(\.isFinite),
                  pyRef.allSatisfy(\.isFinite) else {
                return make(
                    initialized: true,
                    predicted: true,
                    cpu: nil,
                    python: nil,
                    status: "NONFINITE_OUTPUT",
                    error: "nonfinite_value_at_\(idx)"
                )
            }
            for j in out.indices {
                let cpuDelta = abs(out[j] - cpuRef[j])
                let pythonDelta = abs(out[j] - pyRef[j])
                // Finite inputs can still overflow the difference (for example
                // greatestFiniteMagnitude minus its negation). Store no
                // non-finite Double; JSON cannot represent it.
                guard cpuDelta.isFinite, pythonDelta.isFinite else {
                    return make(
                        initialized: true,
                        predicted: true,
                        cpu: nil,
                        python: nil,
                        status: "NONFINITE_DIFFERENCE",
                        error: "nonfinite_difference_at_\(idx)"
                    )
                }
                maxCPU = max(maxCPU, cpuDelta)
                maxPython = max(maxPython, pythonDelta)
            }
        }

        let passed = maxCPU <= tol && maxPython <= tol
        return make(
            initialized: true,
            predicted: true,
            cpu: maxCPU,
            python: maxPython,
            status: passed ? "NUMERICAL_PARITY_PASS" : "NUMERICAL_PARITY_FAIL",
            error: passed ? nil : "tolerance_exceeded:\(tol)"
        )
    }
}

#if canImport(CoreML)
import CoreML

extension SyntheticIntegratedResearch {
    public static let computeUnitPolicies: [(String, MLComputeUnits)] = [
        ("cpuOnly", .cpuOnly), ("cpuAndGPU", .cpuAndGPU), ("cpuAndNeuralEngine", .cpuAndNeuralEngine), ("all", .all),
    ]

    public static func availableComputeDevices() -> [String] {
        if #available(iOS 17.0, macOS 14.0, *) {
            return MLComputeDevice.allComputeDevices.map { device in
                switch device {
                case .cpu: return "cpu"
                case let .gpu(gpu): return "gpu:\(gpu.metalDevice.name)"
                case let .neuralEngine(engine): return "neuralEngine:\(engine.totalCoreCount)"
                @unknown default: return "unknown"
                }
            }
        }
        return []
    }

    static var platformDescription: String {
        let os = ProcessInfo.processInfo.operatingSystemVersionString
        #if targetEnvironment(simulator)
        return "iOS Simulator \(os)"
        #elseif os(iOS)
        return "iOS \(os)"
        #else
        return "macOS \(os)"
        #endif
    }

    /// Runs every synthetic reference case under each policy and compares the
    /// outputs with the CPU-only reference and the independent Python values.
    public func compareComputeUnits(precision: String = "fp32") -> [SyntheticComputeUnitResult] {
        let devices = Self.availableComputeDevices()
        let reference: [[Double]]
        do {
            reference = try examples.map { try predictPreparedContext(Self.pack($0.raw), precision: precision) }
        } catch {
            return Self.computeUnitPolicies.map { name, _ in
                SyntheticComputeUnitResult(
                    policy: name,
                    precision: precision,
                    platform: Self.platformDescription,
                    availableComputeDevices: devices,
                    initialized: false,
                    predicted: false,
                    cases: examples.count,
                    maxAbsDiffVsCPUOnly: nil,
                    maxAbsDiffVsPythonReference: nil,
                    status: "REFERENCE_GENERATION_FAILED",
                    acceleratorAttribution: "ACCELERATOR_EXECUTION_NOT_MEASURED",
                    error: String(describing: error)
                )
            }
        }
        return Self.computeUnitPolicies.map { name, units in
            func failResult(_ initialized: Bool, _ status: String, _ error: String?) -> SyntheticComputeUnitResult {
                SyntheticComputeUnitResult(
                    policy: name,
                    precision: precision,
                    platform: Self.platformDescription,
                    availableComputeDevices: devices,
                    initialized: initialized,
                    predicted: false,
                    cases: examples.count,
                    maxAbsDiffVsCPUOnly: nil,
                    maxAbsDiffVsPythonReference: nil,
                    status: status,
                    acceleratorAttribution: "ACCELERATOR_EXECUTION_NOT_MEASURED",
                    error: error
                )
            }
            let model: MLModel
            do { model = try Self.load(fixtures: fixtures, precision: precision, computeUnits: units) } catch {
                return failResult(false, "INITIALIZATION_FAILED", String(describing: error))
            }
            let outputs: [[Double]]
            do {
                outputs = try examples.map { try Self.predict(model: model, packed: Self.pack($0.raw)) }
            } catch {
                return failResult(true, "PREDICTION_FAILED", String(describing: error))
            }
            return ComputeUnitParityEvaluator.evaluate(
                policy: name,
                precision: precision,
                platform: Self.platformDescription,
                availableComputeDevices: devices,
                outputs: outputs,
                cpuReference: reference,
                pythonReference: examples.map(\.expected)
            )
        }
    }
}
#endif
