import XCTest
@testable import AegisObservationalCore

final class NativeStructuralVerificationTests: XCTestCase {
    func testExplicitOrderAndMissingness() throws {
        let schema = try ResearchFeatureSchema(identity: "synthetic", names: ["a", "b"], units: ["count", "seconds"])
        XCTAssertEqual(try schema.validate(names: ["a", "b"], values: [0, nil]), [0, nil])
        XCTAssertThrowsError(try schema.validate(names: ["b", "a"], values: [0, nil]))
        XCTAssertThrowsError(try ResearchFeatureSchema(identity: "bad", names: ["a", "a"], units: ["count", "count"]))
        XCTAssertThrowsError(try ResearchContext288.pack(names: ResearchContext288.names,
            rows: Array(repeating: [], count: 144), stats: []))
        let points = Array<Double?>(repeating: 0, count: 48)
        let absent = Array<Double?>(repeating: nil, count: 48)
        XCTAssertEqual(try ResearchComposition.equal(parent: points, contextual: absent), absent)
        XCTAssertEqual(try ResearchComposition.calibrated(points, offsets: points, pads: absent).point, points)
        XCTAssertEqual(try ResearchComposition.calibrated(points, offsets: points, pads: absent).low, absent)
    }

    #if canImport(CoreML)
    func testPythonReferenceStructuralPipeline() throws {
        guard let fixtures = Self.stagedFixtures else {
            throw XCTSkip("Verified synthetic Core ML packages not staged; standalone simulator runs the same verifier")
        }
        let engine = try SyntheticIntegratedResearch(fixtures: fixtures)
        let reference = URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent()
            .appendingPathComponent("Fixtures/native_contract_phase128_v1.json")
        let report = try NativeStructuralVerification.verify(fixture: reference, coreML: engine)
        XCTAssertEqual(report.maxDifferences["packed"], 0)
        XCTAssertNotNil(report.maxDifferences["method_high"])
        let encoder = JSONEncoder()
        encoder.outputFormatting = .sortedKeys
        print("PHASE128_NATIVE \(String(decoding: try encoder.encode(report), as: UTF8.self))")
    }

    static var stagedFixtures: URL? {
        if let directory = ProcessInfo.processInfo.environment["AEGIS_INTEGRATED_FIXTURES"] {
            return URL(fileURLWithPath: directory)
        }
        return Bundle(for: Self.self).url(forResource: "SyntheticFixtures", withExtension: nil)
    }
    #endif
}
