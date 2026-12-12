import Foundation
import XCTest
@testable import AegisObservationalCore

final class ComputeUnitComparisonTests: XCTestCase {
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
            XCTAssertEqual(reference.maxAbsDiffVsCPUOnly, 0, "CPU-only reference is deterministic")
            XCTAssertLessThanOrEqual(try XCTUnwrap(reference.maxAbsDiffVsPythonReference), precision == "fp32" ? 0.001 : 0.05)
            for result in results {
                XCTAssertEqual(result.acceleratorAttribution, "ACCELERATOR_EXECUTION_NOT_MEASURED")
                if result.predicted {
                    XCTAssertTrue(try XCTUnwrap(result.maxAbsDiffVsCPUOnly).isFinite)
                } else {
                    XCTAssertNotEqual(result.status, "REQUESTED_POLICY_EXECUTED")
                }
            }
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
