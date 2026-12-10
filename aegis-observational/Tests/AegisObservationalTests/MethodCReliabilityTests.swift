import XCTest
@testable import AegisObservationalCore

final class MethodCReliabilityTests: XCTestCase {
    func testSyntheticMethodCArithmeticAndIndependentPointPreservation() throws {
        let model = SyntheticMethodCReliability(
            intercepts: [5.0, 2.0, 0.2],
            disagreementSlopes: [0.5, 0.25, 0.1],
            conformalMultipliers: [1.5, 2.0, 1.2],
            forecastComponentIDs: ["lgbm": "lgbm_parent", "lstm": "contextual_lstm"],
            normalizationID: "sealed_epoch_sidecar"
        )
        let res = try model.predictUncertainty(
            lgbmPred: [120.0, nil, 130.0],
            lstmPred: [110.0, 115.0, 131.0],
            pointForecast: [115.0, 115.0, 130.5],
            forecastComponentIDs: ["lgbm": "lgbm_parent", "lstm": "contextual_lstm"],
            normalizationID: "sealed_epoch_sidecar"
        )
        XCTAssertEqual(res.validMask, [true, false, true])
        XCTAssertEqual(try XCTUnwrap(res.errHat[0]), 10.0, accuracy: 1e-12)
        XCTAssertEqual(try XCTUnwrap(res.halfWidth[0]), 15.0, accuracy: 1e-12)
        XCTAssertEqual(try XCTUnwrap(res.low[0]), 100.0, accuracy: 1e-12)
        XCTAssertEqual(try XCTUnwrap(res.point[0]), 115.0, accuracy: 1e-12)
        XCTAssertEqual(try XCTUnwrap(res.high[0]), 130.0, accuracy: 1e-12)

        // Step 1: nil lgbm -> uncertainty unavailable, valid point preserved
        XCTAssertEqual(try XCTUnwrap(res.point[1]), 115.0, accuracy: 1e-12)
        XCTAssertNil(res.errHat[1])
        XCTAssertNil(res.low[1])
        XCTAssertNil(res.high[1])

        // Step 2: floor max(..., 1.0) clamps 0.2 + 0.1*1 = 0.3 -> 1.0, hw = 1.2
        XCTAssertEqual(try XCTUnwrap(res.errHat[2]), 1.0, accuracy: 1e-12)
        XCTAssertEqual(try XCTUnwrap(res.halfWidth[2]), 1.2, accuracy: 1e-12)
        XCTAssertEqual(try XCTUnwrap(res.point[2]), 130.5, accuracy: 1e-12)
    }

    func testMethodCRejectsInvalidCoefficientsAndNonFiniteOverflow() throws {
        let badCoef = SyntheticMethodCReliability(
            intercepts: [5.0],
            disagreementSlopes: [0.5],
            conformalMultipliers: [-1.0],
            forecastComponentIDs: ["lgbm": "lgbm_parent", "lstm": "contextual_lstm"],
            normalizationID: "sealed_epoch_sidecar"
        )
        XCTAssertThrowsError(
            try badCoef.predictUncertainty(
                lgbmPred: [120.0],
                lstmPred: [110.0],
                pointForecast: [115.0],
                forecastComponentIDs: ["lgbm": "lgbm_parent", "lstm": "contextual_lstm"],
                normalizationID: "sealed_epoch_sidecar"
            )
        )

        let overflowModel = SyntheticMethodCReliability(
            intercepts: [1.0],
            disagreementSlopes: [1e308],
            conformalMultipliers: [10.0],
            forecastComponentIDs: ["lgbm": "lgbm_parent", "lstm": "contextual_lstm"],
            normalizationID: "sealed_epoch_sidecar"
        )
        let res = try overflowModel.predictUncertainty(
            lgbmPred: [130.0],
            lstmPred: [120.0],
            pointForecast: [125.0],
            forecastComponentIDs: ["lgbm": "lgbm_parent", "lstm": "contextual_lstm"],
            normalizationID: "sealed_epoch_sidecar"
        )
        XCTAssertFalse(res.validMask[0])
        XCTAssertEqual(try XCTUnwrap(res.point[0]), 125.0, accuracy: 1e-12)
        XCTAssertNil(res.errHat[0])
        XCTAssertNil(res.halfWidth[0])
    }

    func testMethodCRejectsIdentityMismatchAndTreatmentViolation() {
        let model = SyntheticMethodCReliability(
            intercepts: [5.0],
            disagreementSlopes: [0.5],
            conformalMultipliers: [1.5],
            forecastComponentIDs: ["lgbm": "lgbm_parent", "lstm": "contextual_lstm"],
            normalizationID: "sealed_epoch_sidecar"
        )
        XCTAssertThrowsError(
            try model.predictUncertainty(
                lgbmPred: [120.0],
                lstmPred: [110.0],
                pointForecast: [115.0],
                forecastComponentIDs: ["lgbm": "Arm_B", "lstm": "other"],
                normalizationID: "sealed_epoch_sidecar"
            )
        )
        let unsafeModel = SyntheticMethodCReliability(
            intercepts: [5.0],
            disagreementSlopes: [0.5],
            conformalMultipliers: [1.5],
            forecastComponentIDs: ["lgbm": "lgbm_parent", "lstm": "contextual_lstm"],
            normalizationID: "sealed_epoch_sidecar",
            prohibitedForTreatment: false
        )
        XCTAssertThrowsError(
            try unsafeModel.predictUncertainty(
                lgbmPred: [120.0],
                lstmPred: [110.0],
                pointForecast: [115.0],
                forecastComponentIDs: ["lgbm": "lgbm_parent", "lstm": "contextual_lstm"],
                normalizationID: "sealed_epoch_sidecar"
            )
        )
    }
}
