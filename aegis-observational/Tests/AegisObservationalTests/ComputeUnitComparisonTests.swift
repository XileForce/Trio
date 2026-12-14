import Foundation
import XCTest
@testable import AegisObservationalCore

final class ComputeUnitComparisonTests: XCTestCase {
    func testPortableComputeUnitParityEvaluatorAcceptanceAndRejections() throws {
        let ref = [[100.0, 110.0, 120.0]]
        let passFP32 = ComputeUnitParityEvaluator.evaluate(
            policy: "cpuAndNeuralEngine",
            precision: "fp32",
            platform: "Linux",
            availableComputeDevices: [],
            outputs: [[100.0005, 110.0, 119.9995]],
            cpuReference: ref,
            pythonReference: ref
        )
        XCTAssertEqual(passFP32.status, "NUMERICAL_PARITY_PASS")
        XCTAssertEqual(passFP32.acceleratorAttribution, "ACCELERATOR_EXECUTION_NOT_MEASURED")

        let failFP32 = ComputeUnitParityEvaluator.evaluate(
            policy: "cpuAndGPU",
            precision: "fp32",
            platform: "Linux",
            availableComputeDevices: [],
            outputs: [[100.002, 110.0, 120.0]],
            cpuReference: ref,
            pythonReference: ref
        )
        XCTAssertEqual(failFP32.status, "NUMERICAL_PARITY_FAIL")

        let passFP16 = ComputeUnitParityEvaluator.evaluate(
            policy: "all",
            precision: "fp16",
            platform: "Linux",
            availableComputeDevices: [],
            outputs: [[100.02, 110.0, 120.0]],
            cpuReference: ref,
            pythonReference: ref
        )
        XCTAssertEqual(passFP16.status, "NUMERICAL_PARITY_PASS")

        let shapeMismatch = ComputeUnitParityEvaluator.evaluate(
            policy: "all",
            precision: "fp32",
            platform: "Linux",
            availableComputeDevices: [],
            outputs: [[100.0, 110.0]],
            cpuReference: ref,
            pythonReference: ref
        )
        XCTAssertEqual(shapeMismatch.status, "OUTPUT_SHAPE_MISMATCH")

        let nonfinite = ComputeUnitParityEvaluator.evaluate(
            policy: "all",
            precision: "fp32",
            platform: "Linux",
            availableComputeDevices: [],
            outputs: [[100.0, .nan, 120.0]],
            cpuReference: ref,
            pythonReference: ref
        )
        XCTAssertEqual(nonfinite.status, "NONFINITE_OUTPUT")

        let emptyCases = ComputeUnitParityEvaluator.evaluate(
            policy: "cpuOnly",
            precision: "fp32",
            platform: "Linux",
            availableComputeDevices: [],
            outputs: [],
            cpuReference: [],
            pythonReference: []
        )
        XCTAssertEqual(emptyCases.status, "EMPTY_RESULT_SET")

        let unsupported = ComputeUnitParityEvaluator.evaluate(
            policy: "cpuOnly",
            precision: "bf16",
            platform: "Linux",
            availableComputeDevices: [],
            outputs: ref,
            cpuReference: ref,
            pythonReference: ref
        )
        XCTAssertEqual(unsupported.status, "UNSUPPORTED_POLICY")

        let emptyVector = ComputeUnitParityEvaluator.evaluate(
            policy: "cpuOnly",
            precision: "fp32",
            platform: "Linux",
            availableComputeDevices: [],
            outputs: [[]],
            cpuReference: [[]],
            pythonReference: [[]]
        )
        XCTAssertEqual(emptyVector.status, "EMPTY_OUTPUT_VECTOR")
        XCTAssertNil(emptyVector.maxAbsDiffVsCPUOnly)

        let unknownPolicy = ComputeUnitParityEvaluator.evaluate(
            policy: "tpu",
            precision: "fp32",
            platform: "Linux",
            availableComputeDevices: [],
            outputs: ref,
            cpuReference: ref,
            pythonReference: ref
        )
        XCTAssertEqual(unknownPolicy.status, "UNSUPPORTED_POLICY")
        XCTAssertFalse(unknownPolicy.initialized)
        XCTAssertFalse(unknownPolicy.predicted)

        let huge = Double.greatestFiniteMagnitude
        let overflow = ComputeUnitParityEvaluator.evaluate(
            policy: "all",
            precision: "fp32",
            platform: "Linux",
            availableComputeDevices: [],
            outputs: [[huge]],
            cpuReference: [[-huge]],
            pythonReference: [[-huge]]
        )
        XCTAssertEqual(overflow.status, "NONFINITE_DIFFERENCE")
        XCTAssertNil(overflow.maxAbsDiffVsCPUOnly)
        XCTAssertNil(overflow.maxAbsDiffVsPythonReference)
        let encoded = String(decoding: try JSONEncoder().encode(overflow), as: UTF8.self)
        XCTAssertFalse(encoded.contains("inf"))
        XCTAssertFalse(encoded.contains("NaN"))

        XCTAssertEqual(ComputeUnitParityEvaluator.overallAcceptance([passFP32]), "NUMERICAL_PARITY_PASS")
        XCTAssertEqual(
            ComputeUnitParityEvaluator.overallAcceptance([passFP32, failFP32]),
            "NUMERICAL_PARITY_FAIL"
        )
        XCTAssertEqual(
            ComputeUnitParityEvaluator.overallAcceptance([passFP32, unsupported]),
            "NUMERICAL_PASS_WITH_EXPLICIT_CAPABILITY_GAPS"
        )
        XCTAssertNotEqual(
            ComputeUnitParityEvaluator.overallAcceptance([passFP32, failFP32]),
            "NUMERICAL_PARITY_PASS"
        )
    }

    func testSuiteAcceptanceCompletenessAndCrossPrecisionLabeling() throws {
        let fp32Ref = [[100.0, 110.0, 120.0]]
        let fp16CpuRef = [[100.01, 110.0, 120.0]]
        let pyRef = [[100.0, 110.0, 120.0]]

        // Partial successful result set must not produce complete-suite PASS.
        let singlePass = ComputeUnitParityEvaluator.evaluate(
            policy: "cpuOnly",
            precision: "fp32",
            platform: "macOS",
            availableComputeDevices: [],
            outputs: fp32Ref,
            cpuReference: fp32Ref,
            pythonReference: pyRef,
            canonicalCPUFP32Reference: fp32Ref,
            measurementID: "m0"
        )
        let partialSuite = ComputeUnitParityEvaluator.evaluateSuite(
            [singlePass],
            expectedPrecision: "fp32",
            expectedRepetitions: 1,
            expectedCases: 1,
            requireCanonicalCPUFP32Comparison: true
        )
        XCTAssertEqual(partialSuite.status, "INCOMPLETE_OR_INVALID_SUITE")
        XCTAssertEqual(partialSuite.missingPolicies, ["cpuAndGPU", "cpuAndNeuralEngine", "all"])

        // Complete FP32 suite passes.
        let completeFP32 = ComputeUnitParityEvaluator.knownPolicies.map { policy in
            ComputeUnitParityEvaluator.evaluate(
                policy: policy,
                precision: "fp32",
                platform: "macOS",
                availableComputeDevices: [],
                outputs: fp32Ref,
                cpuReference: fp32Ref,
                pythonReference: pyRef,
                canonicalCPUFP32Reference: fp32Ref,
                measurementID: "fp32-\(policy)"
            )
        }
        let passSuite = ComputeUnitParityEvaluator.evaluateSuite(
            completeFP32,
            expectedPrecision: "fp32",
            expectedRepetitions: 1,
            expectedCases: 1,
            requireCanonicalCPUFP32Comparison: true
        )
        XCTAssertEqual(passSuite.status, "NUMERICAL_PARITY_PASS")

        // Duplicate measurement identity is rejected.
        let duplicateSuite = ComputeUnitParityEvaluator.evaluateSuite(
            completeFP32 + [completeFP32[0]],
            expectedPrecision: "fp32",
            expectedRepetitions: 1,
            expectedCases: 1,
            requireCanonicalCPUFP32Comparison: true
        )
        XCTAssertEqual(duplicateSuite.status, "INCOMPLETE_OR_INVALID_SUITE")
        XCTAssertGreaterThan(duplicateSuite.duplicateOrConflictingCount, 0)

        // FP16 vs CPU-only FP16 (0.0) stays distinct from FP16 vs canonical CPU-only FP32 (0.01).
        let fp16Result = ComputeUnitParityEvaluator.evaluate(
            policy: "cpuOnly",
            precision: "fp16",
            platform: "macOS",
            availableComputeDevices: [],
            outputs: fp16CpuRef,
            cpuReference: fp16CpuRef,
            pythonReference: pyRef,
            canonicalCPUFP32Reference: fp32Ref,
            measurementID: "fp16-cpuOnly"
        )
        XCTAssertEqual(try XCTUnwrap(fp16Result.maxAbsDiffVsCPUOnly), 0.0, accuracy: 1e-12)
        XCTAssertEqual(try XCTUnwrap(fp16Result.maxAbsDiffVsCanonicalCPUOnlyFP32), 0.01, accuracy: 1e-9)

        // Without canonical FP32 reference, FP16 must not report 0.0 vs canonical FP32.
        let fp16NoCanonical = ComputeUnitParityEvaluator.evaluate(
            policy: "cpuOnly",
            precision: "fp16",
            platform: "macOS",
            availableComputeDevices: [],
            outputs: fp16CpuRef,
            cpuReference: fp16CpuRef,
            pythonReference: pyRef,
            canonicalCPUFP32Reference: nil,
            measurementID: "fp16-no-canon"
        )
        XCTAssertNil(fp16NoCanonical.maxAbsDiffVsCanonicalCPUOnlyFP32)
        let missingCanonSuite = ComputeUnitParityEvaluator.evaluateSuite(
            [fp16NoCanonical],
            expectedPrecision: "fp16",
            expectedPolicies: ["cpuOnly"],
            expectedRepetitions: 1,
            expectedCases: 1,
            requireCanonicalCPUFP32Comparison: true
        )
        XCTAssertEqual(missingCanonSuite.status, "INCOMPLETE_OR_INVALID_SUITE")
    }

    func testStrictSuiteRejectsMalformedEvidenceAndAllGapSuites() throws {
        let ref = [[100.0, 110.0, 120.0]]
        // Missing measurementID
        let noID = ComputeUnitParityEvaluator.evaluate(
            policy: "cpuOnly",
            precision: "fp32",
            platform: "macOS",
            availableComputeDevices: [],
            outputs: ref,
            cpuReference: ref,
            pythonReference: ref,
            canonicalCPUFP32Reference: ref,
            measurementID: "   "
        )
        let noIDSuite = ComputeUnitParityEvaluator.evaluateSuite(
            [noID],
            expectedPrecision: "fp32",
            expectedPolicies: ["cpuOnly"],
            expectedRepetitions: 1,
            expectedCases: 1
        )
        XCTAssertEqual(noIDSuite.status, "INCOMPLETE_OR_INVALID_SUITE")

        // Invalid expectedPolicies / expectedRepetitions
        let invalidPolicyConfig = ComputeUnitParityEvaluator.evaluateSuite(
            [noID],
            expectedPrecision: "fp32",
            expectedPolicies: ["cpuOnly", "cpuOnly"],
            expectedRepetitions: 1
        )
        XCTAssertEqual(invalidPolicyConfig.status, "INVALID_SUITE_CONFIGURATION")

        let invalidReps = ComputeUnitParityEvaluator.evaluateSuite(
            [noID],
            expectedPrecision: "fp32",
            expectedPolicies: ["cpuOnly"],
            expectedRepetitions: 0
        )
        XCTAssertEqual(invalidReps.status, "INVALID_SUITE_CONFIGURATION")

        // Negative abs-diff value must fail
        let negativeDiff = SyntheticComputeUnitResult(
            policy: "cpuOnly",
            precision: "fp32",
            platform: "macOS",
            availableComputeDevices: [],
            initialized: true,
            predicted: true,
            cases: 1,
            maxAbsDiffVsCPUOnly: -0.0001,
            maxAbsDiffVsCanonicalCPUOnlyFP32: 0,
            maxAbsDiffVsPythonReference: 0,
            status: "NUMERICAL_PARITY_PASS",
            acceleratorAttribution: "ACCELERATOR_EXECUTION_NOT_MEASURED",
            measurementID: "neg-1",
            error: nil
        )
        let negSuite = ComputeUnitParityEvaluator.evaluateSuite(
            [negativeDiff],
            expectedPrecision: "fp32",
            expectedPolicies: ["cpuOnly"],
            expectedRepetitions: 1,
            expectedCases: 1
        )
        XCTAssertEqual(negSuite.status, "NUMERICAL_PARITY_FAIL")
        XCTAssertEqual(ComputeUnitParityEvaluator.overallAcceptance([negativeDiff]), "NUMERICAL_PARITY_FAIL")

        // Entirely unsuccessful suite (all capability gaps, 0 numerical passes) cannot be PASS_WITH_CAPABILITY_GAPS
        let allGaps = ComputeUnitParityEvaluator.knownPolicies.map { policy in
            SyntheticComputeUnitResult(
                policy: policy,
                precision: "fp32",
                platform: "macOS",
                availableComputeDevices: [],
                initialized: false,
                predicted: false,
                cases: 1,
                maxAbsDiffVsCPUOnly: nil,
                maxAbsDiffVsCanonicalCPUOnlyFP32: nil,
                maxAbsDiffVsPythonReference: nil,
                status: "INITIALIZATION_FAILED",
                acceleratorAttribution: "ACCELERATOR_EXECUTION_NOT_MEASURED",
                measurementID: "gap-\(policy)",
                error: "init_failed"
            )
        }
        let allGapSuite = ComputeUnitParityEvaluator.evaluateSuite(
            allGaps,
            expectedPrecision: "fp32",
            expectedRepetitions: 1,
            expectedCases: 1
        )
        XCTAssertEqual(allGapSuite.status, "NO_NUMERICAL_RESULT")
    }

    #if canImport(CoreML)
    func testComputeUnitPoliciesAgainstCPUOnlyReference() throws {
        guard let fixtures = NativeStructuralVerificationTests.stagedFixtures else {
            throw XCTSkip("synthetic Core ML fixtures not staged")
        }
        let research = try SyntheticIntegratedResearch(fixtures: fixtures)
        var all: [SyntheticComputeUnitResult] = []
        for precision in ["fp32", "fp16"] {
            let results = research.compareComputeUnits(precision: precision)
            XCTAssertEqual(results.map(\.policy), ["cpuOnly", "cpuAndGPU", "cpuAndNeuralEngine", "all"])
            let reference = try XCTUnwrap(results.first)
            XCTAssertEqual(reference.policy, "cpuOnly")
            XCTAssertEqual(reference.maxAbsDiffVsCPUOnly, 0, "CPU-only reference is deterministic")
            XCTAssertEqual(reference.status, "NUMERICAL_PARITY_PASS")
            let tolerance = precision == "fp32" ? 0.001 : 0.05
            XCTAssertLessThanOrEqual(try XCTUnwrap(reference.maxAbsDiffVsPythonReference), tolerance)
            for result in results {
                XCTAssertEqual(result.cases, research.examples.count)
                XCTAssertGreaterThan(result.cases, 0)
                XCTAssertEqual(result.acceleratorAttribution, "ACCELERATOR_EXECUTION_NOT_MEASURED")
                #if targetEnvironment(simulator)
                let simulatorComparisonOnly = precision == "fp16" && (result.policy == "cpuAndGPU" || result.policy == "all")
                if simulatorComparisonOnly && result.status == "NUMERICAL_PARITY_FAIL" {
                    XCTAssertTrue(result.initialized)
                    XCTAssertTrue(result.predicted)
                    let cpu = try XCTUnwrap(result.maxAbsDiffVsCPUOnly)
                    let python = try XCTUnwrap(result.maxAbsDiffVsPythonReference)
                    XCTAssertGreaterThan(max(cpu, python), tolerance)
                    continue
                }
                #endif
                XCTAssertEqual(
                    result.status,
                    "NUMERICAL_PARITY_PASS",
                    "\(precision) \(result.policy) \(result.status) \(result.error ?? "")"
                )
                let cpu = try XCTUnwrap(result.maxAbsDiffVsCPUOnly)
                let python = try XCTUnwrap(result.maxAbsDiffVsPythonReference)
                XCTAssertTrue(cpu.isFinite && python.isFinite)
                XCTAssertLessThanOrEqual(cpu, tolerance)
                XCTAssertLessThanOrEqual(python, tolerance)
                XCTAssertTrue(result.initialized)
                XCTAssertTrue(result.predicted)
            }
            let overall = ComputeUnitParityEvaluator.overallAcceptance(results)
            #if targetEnvironment(simulator)
            if precision == "fp16" {
                let anyFailed = results.contains { $0.status == "NUMERICAL_PARITY_FAIL" }
                if anyFailed {
                    XCTAssertEqual(overall, "NUMERICAL_PARITY_FAIL")
                } else {
                    XCTAssertEqual(overall, "NUMERICAL_PARITY_PASS")
                }
                print("OPTIONAL_FP16_SIMULATOR_COMPARISON_STATUS=\(overall)")
            } else {
                XCTAssertEqual(overall, "NUMERICAL_PARITY_PASS")
            }
            #else
            XCTAssertEqual(overall, "NUMERICAL_PARITY_PASS")
            #endif
            all += results
        }
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys]
        print("COMPUTE_UNITS \(String(decoding: try encoder.encode(all), as: UTF8.self))")
    }

    @available(macOS 14.4, iOS 17.4, *)
    func testCyclePublicationClassificationAndUnknownSealingFailures() {
        let report = ArchiveIntegrityReport(
            status: .consistentWithoutIndependentInventory,
            generationCount: 1,
            sealedGenerationCount: 0,
            segmentCount: 0,
            inventory: nil,
            verifiedRecordDigests: ["r1": "sha1"]
        )
        let unknownFailures = PhysicalHardwareProfile.classifyCyclePublication(
            expectedTotal: 1,
            warmupFailures: 0,
            verifiedPublications: 1,
            failedPublications: 0,
            committedRecordIDCount: 1,
            integrity: report,
            expectedDigests: ["r1": "sha1"],
            observedSealingFailures: nil
        )
        XCTAssertNil(unknownFailures.sealingFailureGenerations)
        XCTAssertEqual(unknownFailures.sealingFailureCountStatus, "UNKNOWN_FROM_ARCHIVE_SCAN")
        XCTAssertEqual(unknownFailures.sealingPendingGenerations, 1)
        XCTAssertEqual(unknownFailures.publicationClassification, "COMMITTED_AND_VERIFIED_WITH_NORMAL_UNSEALED")

        let explicitFailure = PhysicalHardwareProfile.classifyCyclePublication(
            expectedTotal: 1,
            warmupFailures: 0,
            verifiedPublications: 1,
            failedPublications: 0,
            committedRecordIDCount: 1,
            integrity: report,
            expectedDigests: ["r1": "sha1"],
            observedSealingFailures: 1
        )
        XCTAssertEqual(explicitFailure.sealingFailureGenerations, 1)
        XCTAssertEqual(explicitFailure.sealingFailureCountStatus, "OBSERVED_EXPLICIT_COUNT")
        XCTAssertEqual(explicitFailure.publicationClassification, "COMMITTED_WITH_EXPLICIT_SEALING_FAILURE")
        XCTAssertNotNil(explicitFailure.error)

        let incompleteExpected = PhysicalHardwareProfile.classifyCyclePublication(
            expectedTotal: 10,
            warmupFailures: 0,
            verifiedPublications: 1,
            failedPublications: 0,
            committedRecordIDCount: 1,
            integrity: report,
            expectedDigests: ["r1": "sha1"],
            observedSealingFailures: 0
        )
        XCTAssertEqual(incompleteExpected.publicationClassification, "PUBLICATION_OR_VERIFICATION_FAILED")
        XCTAssertTrue(incompleteExpected.error?.contains("incomplete_expected_digest_inventory") == true)
    }

    func testReferenceLoaderStaysCPUOnly() throws {
        guard let fixtures = NativeStructuralVerificationTests.stagedFixtures else {
            throw XCTSkip("synthetic Core ML fixtures not staged")
        }
        let model = try SyntheticIntegratedResearch.load(fixtures: fixtures, precision: "fp32")
        XCTAssertEqual(model.configuration.computeUnits, .cpuOnly)
    }
    #endif
}
