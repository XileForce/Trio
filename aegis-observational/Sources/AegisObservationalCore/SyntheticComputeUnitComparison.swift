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
    public let maxAbsDiffVsCanonicalCPUOnlyFP32: Double?
    public let maxAbsDiffVsPythonReference: Double?
    public let status: String
    public let acceleratorAttribution: String
    public let measurementID: String?
    public let error: String?

    public init(
        policy: String,
        precision: String,
        platform: String,
        availableComputeDevices: [String],
        initialized: Bool,
        predicted: Bool,
        cases: Int,
        maxAbsDiffVsCPUOnly: Double?,
        maxAbsDiffVsCanonicalCPUOnlyFP32: Double? = nil,
        maxAbsDiffVsPythonReference: Double?,
        status: String,
        acceleratorAttribution: String,
        measurementID: String? = nil,
        error: String?
    ) {
        self.policy = policy
        self.precision = precision
        self.platform = platform
        self.availableComputeDevices = availableComputeDevices
        self.initialized = initialized
        self.predicted = predicted
        self.cases = cases
        self.maxAbsDiffVsCPUOnly = maxAbsDiffVsCPUOnly
        self.maxAbsDiffVsCanonicalCPUOnlyFP32 = maxAbsDiffVsCanonicalCPUOnlyFP32
        self.maxAbsDiffVsPythonReference = maxAbsDiffVsPythonReference
        self.status = status
        self.acceleratorAttribution = acceleratorAttribution
        self.measurementID = measurementID
        self.error = error
    }
}

public struct SuiteAcceptanceReport: Codable, Sendable, Equatable {
    public let status: String
    public let expectedPrecision: String
    public let expectedPolicies: [String]
    public let expectedRepetitions: Int
    public let expectedCases: Int?
    public let missingPolicies: [String]
    public let unexpectedPolicies: [String]
    public let wrongPrecisionCount: Int
    public let wrongCaseCount: Int
    public let duplicateOrConflictingCount: Int
    public let missingReferenceCount: Int
    public let numericalFailureCount: Int
    public let capabilityGapCount: Int
    public let comparisonCoverage: [String: Int]
    public let reasons: [String]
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
                  let cpu = result.maxAbsDiffVsCPUOnly, cpu.isFinite, cpu >= 0,
                  let python = result.maxAbsDiffVsPythonReference, python.isFinite, python >= 0,
                  let tol = tolerance(for: result.precision),
                  cpu <= tol, python <= tol else {
                return "NUMERICAL_PARITY_FAIL"
            }
            if let canon = result.maxAbsDiffVsCanonicalCPUOnlyFP32, (!canon.isFinite || canon < 0) {
                return "NUMERICAL_PARITY_FAIL"
            }
        }
        return gaps.isEmpty ? "NUMERICAL_PARITY_PASS" : "NUMERICAL_PASS_WITH_EXPLICIT_CAPABILITY_GAPS"
    }

    /// Strict suite-level acceptance check that validates precision, policy
    /// coverage, repetitions, case counts, comparison coverage, duplicate or
    /// conflicting identities, and missing references. Keeps per-result
    /// numerical classification separate from suite completeness.
    public static func evaluateSuite(
        _ results: [SyntheticComputeUnitResult],
        expectedPrecision: String,
        expectedPolicies: [String] = knownPolicies,
        expectedRepetitions: Int = 1,
        expectedCases: Int? = nil,
        requireCanonicalCPUFP32Comparison: Bool = false
    ) -> SuiteAcceptanceReport {
        var reasons: [String] = []
        let numericalFailureStatuses: Set<String> = [
            "NUMERICAL_PARITY_FAIL", "NONFINITE_DIFFERENCE", "NONFINITE_OUTPUT",
            "OUTPUT_SHAPE_MISMATCH", "EMPTY_OUTPUT_VECTOR", "EMPTY_RESULT_SET",
        ]
        let capabilityStatuses: Set<String> = [
            "INITIALIZATION_FAILED", "PREDICTION_FAILED", "UNSUPPORTED_POLICY",
        ]

        if results.isEmpty {
            return SuiteAcceptanceReport(
                status: "EMPTY_RESULT_SET",
                expectedPrecision: expectedPrecision,
                expectedPolicies: expectedPolicies,
                expectedRepetitions: expectedRepetitions,
                expectedCases: expectedCases,
                missingPolicies: expectedPolicies,
                unexpectedPolicies: [],
                wrongPrecisionCount: 0,
                wrongCaseCount: 0,
                duplicateOrConflictingCount: 0,
                missingReferenceCount: 0,
                numericalFailureCount: 0,
                capabilityGapCount: 0,
                comparisonCoverage: [:],
                reasons: ["empty_result_set"]
            )
        }

        let validPrecision = tolerance(for: expectedPrecision) != nil
        let uniqueExpectedPolicies = Set(expectedPolicies)
        let validPolicies = !expectedPolicies.isEmpty
            && uniqueExpectedPolicies.count == expectedPolicies.count
            && expectedPolicies.allSatisfy { knownPolicies.contains($0) }
        let validRepetitions = expectedRepetitions >= 1
        let validExpectedCases = expectedCases == nil || expectedCases! > 0

        if !validPrecision || !validPolicies || !validRepetitions || !validExpectedCases {
            if !validPrecision { reasons.append("unsupported_expected_precision:\(expectedPrecision)") }
            if !validPolicies { reasons.append("invalid_expected_policies") }
            if !validRepetitions { reasons.append("invalid_expected_repetitions:\(expectedRepetitions)") }
            if !validExpectedCases { reasons.append("invalid_expected_cases") }
            return SuiteAcceptanceReport(
                status: "INVALID_SUITE_CONFIGURATION",
                expectedPrecision: expectedPrecision,
                expectedPolicies: expectedPolicies,
                expectedRepetitions: expectedRepetitions,
                expectedCases: expectedCases,
                missingPolicies: expectedPolicies,
                unexpectedPolicies: [],
                wrongPrecisionCount: 0,
                wrongCaseCount: 0,
                duplicateOrConflictingCount: 0,
                missingReferenceCount: 0,
                numericalFailureCount: 0,
                capabilityGapCount: 0,
                comparisonCoverage: [:],
                reasons: reasons
            )
        }

        var wrongPrecisionCount = 0
        var wrongCaseCount = 0
        var missingReferenceCount = 0
        var numericalFailureCount = 0
        var numericalPassCount = 0
        var capabilityGapCount = 0
        var unexpectedPoliciesSet = Set<String>()
        var policyCounts: [String: Int] = [:]
        var seenIDs = Set<String>()
        var duplicateOrConflictingCount = 0
        var missingIdentityCount = 0
        var vsSamePrecisionCount = 0
        var vsCanonicalFP32Count = 0
        var vsPythonCount = 0

        let referenceCases = expectedCases ?? results.first(where: { $0.cases > 0 })?.cases
        let expectedPolicySet = uniqueExpectedPolicies

        for result in results {
            if result.precision != expectedPrecision {
                wrongPrecisionCount += 1
            }
            if !expectedPolicySet.contains(result.policy) {
                unexpectedPoliciesSet.insert(result.policy)
            }
            policyCounts[result.policy, default: 0] += 1

            if let rawID = result.measurementID?.trimmingCharacters(in: .whitespacesAndNewlines), !rawID.isEmpty {
                if !seenIDs.insert(rawID).inserted {
                    duplicateOrConflictingCount += 1
                }
            } else {
                missingIdentityCount += 1
            }

            if let refCases = referenceCases {
                if result.cases != refCases || result.cases <= 0 {
                    wrongCaseCount += 1
                }
            } else if result.cases <= 0 {
                wrongCaseCount += 1
            }

            if let cpu = result.maxAbsDiffVsCPUOnly, cpu.isFinite, cpu >= 0 {
                vsSamePrecisionCount += 1
            }
            if let canon = result.maxAbsDiffVsCanonicalCPUOnlyFP32, canon.isFinite, canon >= 0 {
                vsCanonicalFP32Count += 1
            }
            if let py = result.maxAbsDiffVsPythonReference, py.isFinite, py >= 0 {
                vsPythonCount += 1
            }

            if result.status == "REFERENCE_GENERATION_FAILED" {
                missingReferenceCount += 1
            } else if numericalFailureStatuses.contains(result.status) {
                numericalFailureCount += 1
            } else if capabilityStatuses.contains(result.status) {
                capabilityGapCount += 1
            } else if result.status == "NUMERICAL_PARITY_PASS" {
                guard result.initialized, result.predicted, result.cases > 0,
                      let cpu = result.maxAbsDiffVsCPUOnly, cpu.isFinite,
                      let python = result.maxAbsDiffVsPythonReference, python.isFinite,
                      let tol = tolerance(for: result.precision) else {
                    missingReferenceCount += 1
                    continue
                }
                if cpu < 0 || python < 0 {
                    numericalFailureCount += 1
                    continue
                }
                if let canon = result.maxAbsDiffVsCanonicalCPUOnlyFP32 {
                    if !canon.isFinite || canon < 0 {
                        numericalFailureCount += 1
                        continue
                    }
                } else if requireCanonicalCPUFP32Comparison {
                    missingReferenceCount += 1
                    continue
                }
                if cpu > tol || python > tol {
                    numericalFailureCount += 1
                } else {
                    numericalPassCount += 1
                }
            } else {
                numericalFailureCount += 1
            }
        }

        var missingPolicies: [String] = []
        for policy in expectedPolicies {
            let count = policyCounts[policy, default: 0]
            if count < expectedRepetitions {
                missingPolicies.append(policy)
            } else if count > expectedRepetitions {
                duplicateOrConflictingCount += (count - expectedRepetitions)
            }
        }

        if wrongPrecisionCount > 0 { reasons.append("wrong_precision:\(wrongPrecisionCount)") }
        if !unexpectedPoliciesSet.isEmpty { reasons.append("unexpected_policies:\(unexpectedPoliciesSet.sorted().joined(separator: ","))") }
        if !missingPolicies.isEmpty { reasons.append("missing_policies:\(missingPolicies.joined(separator: ","))") }
        if wrongCaseCount > 0 { reasons.append("wrong_case_count:\(wrongCaseCount)") }
        if missingIdentityCount > 0 { reasons.append("missing_measurement_id:\(missingIdentityCount)") }
        if duplicateOrConflictingCount > 0 { reasons.append("duplicate_or_conflicting:\(duplicateOrConflictingCount)") }
        if missingReferenceCount > 0 { reasons.append("missing_reference:\(missingReferenceCount)") }
        if numericalFailureCount > 0 { reasons.append("numerical_failures:\(numericalFailureCount)") }
        if capabilityGapCount > 0 { reasons.append("capability_gaps:\(capabilityGapCount)") }

        let status: String
        if numericalFailureCount > 0 {
            status = "NUMERICAL_PARITY_FAIL"
        } else if wrongPrecisionCount > 0 || wrongCaseCount > 0 ||
                    !unexpectedPoliciesSet.isEmpty || missingIdentityCount > 0 ||
                    duplicateOrConflictingCount > 0 || missingReferenceCount > 0 ||
                    !missingPolicies.isEmpty {
            status = "INCOMPLETE_OR_INVALID_SUITE"
        } else if numericalPassCount == 0 {
            status = "NO_NUMERICAL_RESULT"
        } else if capabilityGapCount > 0 {
            status = "NUMERICAL_PASS_WITH_EXPLICIT_CAPABILITY_GAPS"
        } else {
            status = "NUMERICAL_PARITY_PASS"
        }

        return SuiteAcceptanceReport(
            status: status,
            expectedPrecision: expectedPrecision,
            expectedPolicies: expectedPolicies,
            expectedRepetitions: expectedRepetitions,
            expectedCases: referenceCases,
            missingPolicies: missingPolicies,
            unexpectedPolicies: unexpectedPoliciesSet.sorted(),
            wrongPrecisionCount: wrongPrecisionCount,
            wrongCaseCount: wrongCaseCount,
            duplicateOrConflictingCount: duplicateOrConflictingCount + missingIdentityCount,
            missingReferenceCount: missingReferenceCount,
            numericalFailureCount: numericalFailureCount,
            capabilityGapCount: capabilityGapCount,
            comparisonCoverage: [
                "vs_same_precision_cpu_only": vsSamePrecisionCount,
                "vs_canonical_cpu_only_fp32": vsCanonicalFP32Count,
                "vs_python_reference": vsPythonCount,
            ],
            reasons: reasons
        )
    }

    public static func evaluate(
        policy: String,
        precision: String,
        platform: String,
        availableComputeDevices: [String],
        outputs: [[Double]],
        cpuReference: [[Double]],
        pythonReference: [[Double]],
        canonicalCPUFP32Reference: [[Double]]? = nil,
        measurementID: String? = nil
    ) -> SyntheticComputeUnitResult {
        func make(
            initialized: Bool,
            predicted: Bool,
            cpu: Double?,
            canonicalFP32: Double?,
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
                maxAbsDiffVsCanonicalCPUOnlyFP32: canonicalFP32,
                maxAbsDiffVsPythonReference: python,
                status: status,
                acceleratorAttribution: "ACCELERATOR_EXECUTION_NOT_MEASURED",
                measurementID: measurementID,
                error: error
            )
        }

        guard knownPolicies.contains(policy) else {
            return make(
                initialized: false,
                predicted: false,
                cpu: nil,
                canonicalFP32: nil,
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
                canonicalFP32: nil,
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
                canonicalFP32: nil,
                python: nil,
                status: "EMPTY_RESULT_SET",
                error: "empty_cases"
            )
        }
        guard outputs.count == pythonReference.count,
              cpuReference.count == pythonReference.count,
              canonicalCPUFP32Reference == nil || canonicalCPUFP32Reference?.count == pythonReference.count else {
            return make(
                initialized: true,
                predicted: true,
                cpu: nil,
                canonicalFP32: nil,
                python: nil,
                status: "OUTPUT_SHAPE_MISMATCH",
                error: "case_count_mismatch"
            )
        }

        var maxCPU = 0.0
        var maxPython = 0.0
        var maxCanonicalFP32: Double? = (canonicalCPUFP32Reference != nil || precision == "fp32") ? 0.0 : nil
        for idx in pythonReference.indices {
            let out = outputs[idx]
            let cpuRef = cpuReference[idx]
            let pyRef = pythonReference[idx]
            let canonRef = canonicalCPUFP32Reference?[idx]
            if out.isEmpty || cpuRef.isEmpty || pyRef.isEmpty || (canonRef?.isEmpty == true) {
                return make(
                    initialized: true,
                    predicted: true,
                    cpu: nil,
                    canonicalFP32: nil,
                    python: nil,
                    status: "EMPTY_OUTPUT_VECTOR",
                    error: "empty_output_vector_at_\(idx)"
                )
            }
            guard out.count == cpuRef.count, out.count == pyRef.count,
                  canonRef == nil || canonRef?.count == out.count else {
                return make(
                    initialized: true,
                    predicted: true,
                    cpu: nil,
                    canonicalFP32: nil,
                    python: nil,
                    status: "OUTPUT_SHAPE_MISMATCH",
                    error: "vector_length_mismatch_at_\(idx)"
                )
            }
            guard out.allSatisfy(\.isFinite),
                  cpuRef.allSatisfy(\.isFinite),
                  pyRef.allSatisfy(\.isFinite),
                  canonRef == nil || canonRef!.allSatisfy(\.isFinite) else {
                return make(
                    initialized: true,
                    predicted: true,
                    cpu: nil,
                    canonicalFP32: nil,
                    python: nil,
                    status: "NONFINITE_OUTPUT",
                    error: "nonfinite_value_at_\(idx)"
                )
            }
            for j in out.indices {
                let cpuDelta = abs(out[j] - cpuRef[j])
                let pythonDelta = abs(out[j] - pyRef[j])
                let canonDelta = canonRef.map { abs(out[j] - $0[j]) }
                // Finite inputs can still overflow the difference (for example
                // greatestFiniteMagnitude minus its negation). Store no
                // non-finite Double; JSON cannot represent it.
                guard cpuDelta.isFinite, pythonDelta.isFinite,
                      canonDelta == nil || canonDelta!.isFinite else {
                    return make(
                        initialized: true,
                        predicted: true,
                        cpu: nil,
                        canonicalFP32: nil,
                        python: nil,
                        status: "NONFINITE_DIFFERENCE",
                        error: "nonfinite_difference_at_\(idx)"
                    )
                }
                maxCPU = max(maxCPU, cpuDelta)
                maxPython = max(maxPython, pythonDelta)
                if let canonDelta, let current = maxCanonicalFP32 {
                    maxCanonicalFP32 = max(current, canonDelta)
                }
            }
            if canonicalCPUFP32Reference == nil && precision == "fp32" {
                maxCanonicalFP32 = maxCPU
            }
        }

        let passed = maxCPU <= tol && maxPython <= tol
        return make(
            initialized: true,
            predicted: true,
            cpu: maxCPU,
            canonicalFP32: maxCanonicalFP32,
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
