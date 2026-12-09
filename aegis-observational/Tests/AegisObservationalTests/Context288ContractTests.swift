import XCTest
@testable import AegisObservationalCore

final class Context288ContractTests: XCTestCase {
    func testFixtureLocksThePhase18Context288LSTMContract() throws {
        let bytes = try Data(contentsOf: fixture("context288_lstm_contract_v1.json"))
        let object = try XCTUnwrap(
            JSONSerialization.jsonObject(with: bytes) as? [String: Any]
        )
        XCTAssertEqual(object["schema_version"] as? String, "aegis.context288_lstm_contract.v1")
        XCTAssertEqual(object["architecture_id"] as? String, "lstm_typed_step_v1")
        XCTAssertEqual(object["selected_phase"] as? String, "phase1.8")
        XCTAssertEqual(object["weights"] as? String, "synthetic")
        XCTAssertEqual(object["not_a_trained_checkpoint"] as? Bool, true)
        XCTAssertEqual(object["not_personal_health_data"] as? Bool, true)
        XCTAssertEqual(object["context_steps"] as? Int, 288)
        XCTAssertEqual(object["rejected_context_steps"] as? Int, 144)
        XCTAssertEqual(object["channels"] as? Int, 19)
        XCTAssertEqual(object["observation_masks"] as? Int, 19)
        XCTAssertEqual(object["packed_width"] as? Int, 38)
        XCTAssertEqual(object["hidden"] as? Int, 64)
        XCTAssertEqual(object["n_layers"] as? Int, 1)
        XCTAssertEqual(object["parameters"] as? Int, 31177)
        let input = try XCTUnwrap(object["input_shape"] as? [Any])
        XCTAssertEqual(input[0] as? String, "batch")
        XCTAssertEqual(input[1] as? Int, 288)
        XCTAssertEqual(input[2] as? Int, 38)
        let output = try XCTUnwrap(object["output_shape"] as? [Any])
        XCTAssertEqual(output[0] as? String, "batch")
        XCTAssertEqual(output[1] as? Int, 48)
        XCTAssertEqual(output[2] as? Int, 3)
        let quantiles = try XCTUnwrap(object["quantile_levels"] as? [Double])
        XCTAssertEqual(quantiles, [0.05, 0.5, 0.95])
        XCTAssertNotEqual(object["context_steps"] as? Int, object["rejected_context_steps"] as? Int)
    }

    private func fixture(_ name: String) -> URL {
        URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .appendingPathComponent("Fixtures/\(name)")
    }
}
