import Foundation
import XCTest
@testable import AegisObservationalCore

final class ComputeUnitComparisonTests: XCTestCase {
    func testPortableComputeUnitParityEvaluatorAcceptanceAndRejections() {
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
            XCTAssertEqual(ComputeUnitParityEvaluator.overallAcceptance(results), "NUMERICAL_PARITY_PASS")
            all += results
        }
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys]
        print("COMPUTE_UNITS \(String(decoding: try encoder.encode(all), as: UTF8.self))")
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
