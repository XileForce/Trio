#if canImport(CoreML)
import CoreML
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
            return []
        }
        return Self.computeUnitPolicies.map { name, units in
            func result(_ initialized: Bool, _ predicted: Bool, _ cpu: Double?, _ python: Double?,
                        _ status: String, _ error: String?) -> SyntheticComputeUnitResult {
                SyntheticComputeUnitResult(policy: name, precision: precision, platform: Self.platformDescription,
                                           availableComputeDevices: devices, initialized: initialized,
                                           predicted: predicted, cases: examples.count, maxAbsDiffVsCPUOnly: cpu,
                                           maxAbsDiffVsPythonReference: python, status: status,
                                           acceleratorAttribution: "ACCELERATOR_EXECUTION_NOT_MEASURED", error: error)
            }
            let model: MLModel
            do { model = try Self.load(fixtures: fixtures, precision: precision, computeUnits: units) } catch {
                return result(false, false, nil, nil, "INITIALIZATION_FAILED", String(describing: error))
            }
            var cpu = 0.0, python = 0.0
            do {
                for (index, example) in examples.enumerated() {
                    let output = try Self.predict(model: model, packed: Self.pack(example.raw))
                    cpu = max(cpu, zip(output, reference[index]).map { abs($0 - $1) }.max() ?? .infinity)
                    python = max(python, zip(output, example.expected).map { abs($0 - $1) }.max() ?? .infinity)
                }
            } catch {
                return result(true, false, nil, nil, "PREDICTION_FAILED", String(describing: error))
            }
            return result(true, true, cpu, python, "REQUESTED_POLICY_EXECUTED", nil)
        }
    }
}
#endif
