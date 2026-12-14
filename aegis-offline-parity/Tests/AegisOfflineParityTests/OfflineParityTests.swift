import XCTest
@testable import AegisOfflineParityCore

final class OfflineParityTests: XCTestCase {
    private func makeFixtureRequest(
        actualDelta: Double = 0.0002,
        classification: String = "synthetic_fixture",
        executed: Bool = true
    ) -> ParityRequest {
        let spec = ComponentSpec(
            componentID: "contextual_lstm",
            role: "contextual_sequence",
            artifactID: "lstm_typed_step_v1",
            artifactSHA256: "0cf3db6e2401c2282473f664bae0d9a31a5d592adda976c9a4a642cb5d433cb5",
            dependencyID: "synthetic_affine_context288_v1",
            horizons: [5, 10, 15]
        )
        let contract = ParityInputContract(
            evidenceClassification: classification,
            referenceProvenance: "SYNTHETIC_REFERENCE_FIXTURE",
            precision: "fp32",
            defaultTolerance: 0.001,
            componentTolerances: ["contextual_lstm": 0.001],
            featureSchemaID: "context288_v1",
            featureOrder: ["bg_now", "bg_delta_5m", "hr_latest"],
            expectedHorizons: [5, 10, 15],
            expectedInputShape: [1, 288, 38],
            expectedOutputShape: [1, 48, 3],
            expectedComponents: [spec]
        )
        let obs = ComponentObservation(
            componentID: "contextual_lstm",
            role: "contextual_sequence",
            artifactID: "lstm_typed_step_v1",
            artifactSHA256: "0cf3db6e2401c2282473f664bae0d9a31a5d592adda976c9a4a642cb5d433cb5",
            dependencyID: "synthetic_affine_context288_v1",
            featureSchemaID: "context288_v1",
            featureOrder: ["bg_now", "bg_delta_5m", "hr_latest"],
            inputShape: [1, 288, 38],
            outputShape: [1, 48, 3],
            horizons: [5, 10, 15],
            originIDs: ["orig_1", "orig_2"],
            actualValues: [
                [100.0 + actualDelta, 105.0, 110.0],
                [120.0, 125.0 - actualDelta, 130.0],
            ],
            actualMask: [
                [true, true, true],
                [true, true, false],
            ],
            referenceValues: [
                [100.0, 105.0, 110.0],
                [120.0, 125.0, 130.0],
            ],
            referenceMask: [
                [true, true, true],
                [true, true, false],
            ]
        )
        return ParityRequest(contract: contract, executed: executed, observations: [obs])
    }

    func testSyntheticPositiveParityAndMetrics() {
        let result = OfflineParityEngine.evaluate(makeFixtureRequest(actualDelta: 0.0003))
        XCTAssertEqual(result.status, .numericalParityPass)
        XCTAssertFalse(result.clinicalValidityClaimed)
        XCTAssertEqual(result.maxAbsError ?? -1, 0.0003, accuracy: 1e-12)
        // 5 valid cells: 2 have error 0.0003, 3 have error 0.0 -> MAE = 0.0006/5 = 0.00012
        XCTAssertEqual(result.meanAbsError ?? -1, 0.00012, accuracy: 1e-12)
        XCTAssertEqual(result.componentSummaries.count, 1)
        XCTAssertEqual(result.componentSummaries[0].cellCount, 5)
        XCTAssertEqual(result.componentSummaries[0].horizonSummaries.count, 3)
    }

    func testVerificationNotExecutedAndInvalidTolerances() {
        let notRun = OfflineParityEngine.evaluate(makeFixtureRequest(executed: false))
        XCTAssertEqual(notRun.status, .verificationNotExecuted)

        var badTol = makeFixtureRequest()
        let badContract = ParityInputContract(
            evidenceClassification: "synthetic_fixture",
            referenceProvenance: "SYNTHETIC_REFERENCE_FIXTURE",
            defaultTolerance: 0.05, // > 0.001 canonical FP32 max
            featureSchemaID: "context288_v1",
            featureOrder: ["bg_now", "bg_delta_5m", "hr_latest"],
            expectedHorizons: [5, 10, 15],
            expectedInputShape: [1, 288, 38],
            expectedOutputShape: [1, 48, 3],
            expectedComponents: badTol.contract.expectedComponents
        )
        badTol = ParityRequest(contract: badContract, executed: true, observations: badTol.observations)
        XCTAssertEqual(OfflineParityEngine.evaluate(badTol).status, .inputContractMismatch)
    }

    func testAllTwelveRequiredNegativeRejections() {
        let base = makeFixtureRequest()
        let obs = base.observations[0]

        func replaceObs(_ newObs: ComponentObservation) -> ParityRequest {
            ParityRequest(contract: base.contract, executed: true, observations: [newObs])
        }

        // 1. Incorrect feature ordering
        XCTAssertEqual(
            OfflineParityEngine.evaluate(replaceObs(ComponentObservation(
                componentID: obs.componentID, role: obs.role, artifactID: obs.artifactID,
                artifactSHA256: obs.artifactSHA256, dependencyID: obs.dependencyID,
                featureSchemaID: obs.featureSchemaID, featureOrder: ["bg_delta_5m", "bg_now", "hr_latest"],
                inputShape: obs.inputShape, outputShape: obs.outputShape, horizons: obs.horizons,
                originIDs: obs.originIDs, actualValues: obs.actualValues, actualMask: obs.actualMask,
                referenceValues: obs.referenceValues, referenceMask: obs.referenceMask
            ))).status,
            .inputContractMismatch
        )

        // 2. Incorrect model role
        XCTAssertEqual(
            OfflineParityEngine.evaluate(replaceObs(ComponentObservation(
                componentID: obs.componentID, role: "wrong_role", artifactID: obs.artifactID,
                artifactSHA256: obs.artifactSHA256, dependencyID: obs.dependencyID,
                featureSchemaID: obs.featureSchemaID, featureOrder: obs.featureOrder,
                inputShape: obs.inputShape, outputShape: obs.outputShape, horizons: obs.horizons,
                originIDs: obs.originIDs, actualValues: obs.actualValues, actualMask: obs.actualMask,
                referenceValues: obs.referenceValues, referenceMask: obs.referenceMask
            ))).status,
            .artifactIdentityMismatch
        )

        // 3. Incorrect artifact identity
        XCTAssertEqual(
            OfflineParityEngine.evaluate(replaceObs(ComponentObservation(
                componentID: obs.componentID, role: obs.role, artifactID: "wrong_artifact",
                artifactSHA256: obs.artifactSHA256, dependencyID: obs.dependencyID,
                featureSchemaID: obs.featureSchemaID, featureOrder: obs.featureOrder,
                inputShape: obs.inputShape, outputShape: obs.outputShape, horizons: obs.horizons,
                originIDs: obs.originIDs, actualValues: obs.actualValues, actualMask: obs.actualMask,
                referenceValues: obs.referenceValues, referenceMask: obs.referenceMask
            ))).status,
            .artifactIdentityMismatch
        )

        // 4. Incorrect dependency identity
        XCTAssertEqual(
            OfflineParityEngine.evaluate(replaceObs(ComponentObservation(
                componentID: obs.componentID, role: obs.role, artifactID: obs.artifactID,
                artifactSHA256: obs.artifactSHA256, dependencyID: "wrong_dep",
                featureSchemaID: obs.featureSchemaID, featureOrder: obs.featureOrder,
                inputShape: obs.inputShape, outputShape: obs.outputShape, horizons: obs.horizons,
                originIDs: obs.originIDs, actualValues: obs.actualValues, actualMask: obs.actualMask,
                referenceValues: obs.referenceValues, referenceMask: obs.referenceMask
            ))).status,
            .artifactIdentityMismatch
        )

        // 5. Incorrect horizon association
        XCTAssertEqual(
            OfflineParityEngine.evaluate(replaceObs(ComponentObservation(
                componentID: obs.componentID, role: obs.role, artifactID: obs.artifactID,
                artifactSHA256: obs.artifactSHA256, dependencyID: obs.dependencyID,
                featureSchemaID: obs.featureSchemaID, featureOrder: obs.featureOrder,
                inputShape: obs.inputShape, outputShape: obs.outputShape, horizons: [5, 15, 10],
                originIDs: obs.originIDs, actualValues: obs.actualValues, actualMask: obs.actualMask,
                referenceValues: obs.referenceValues, referenceMask: obs.referenceMask
            ))).status,
            .inputContractMismatch
        )

        // 6. Missing reference arrays
        XCTAssertEqual(
            OfflineParityEngine.evaluate(replaceObs(ComponentObservation(
                componentID: obs.componentID, role: obs.role, artifactID: obs.artifactID,
                artifactSHA256: obs.artifactSHA256, dependencyID: obs.dependencyID,
                featureSchemaID: obs.featureSchemaID, featureOrder: obs.featureOrder,
                inputShape: obs.inputShape, outputShape: obs.outputShape, horizons: obs.horizons,
                originIDs: obs.originIDs, actualValues: obs.actualValues, actualMask: obs.actualMask,
                referenceValues: [], referenceMask: obs.referenceMask
            ))).status,
            .referenceUnavailable
        )

        // 7. Incorrect tensor dimensions
        XCTAssertEqual(
            OfflineParityEngine.evaluate(replaceObs(ComponentObservation(
                componentID: obs.componentID, role: obs.role, artifactID: obs.artifactID,
                artifactSHA256: obs.artifactSHA256, dependencyID: obs.dependencyID,
                featureSchemaID: obs.featureSchemaID, featureOrder: obs.featureOrder,
                inputShape: [1, 288, 37], outputShape: obs.outputShape, horizons: obs.horizons,
                originIDs: obs.originIDs, actualValues: obs.actualValues, actualMask: obs.actualMask,
                referenceValues: obs.referenceValues, referenceMask: obs.referenceMask
            ))).status,
            .outputShapeMismatch
        )

        // 8. Nonfinite predictions
        XCTAssertEqual(
            OfflineParityEngine.evaluate(replaceObs(ComponentObservation(
                componentID: obs.componentID, role: obs.role, artifactID: obs.artifactID,
                artifactSHA256: obs.artifactSHA256, dependencyID: obs.dependencyID,
                featureSchemaID: obs.featureSchemaID, featureOrder: obs.featureOrder,
                inputShape: obs.inputShape, outputShape: obs.outputShape, horizons: obs.horizons,
                originIDs: obs.originIDs,
                actualValues: [[100.0, .nan, 110.0], [120.0, 125.0, 130.0]],
                actualMask: obs.actualMask,
                referenceValues: obs.referenceValues, referenceMask: obs.referenceMask
            ))).status,
            .nonfiniteOutput
        )

        // 9. Missingness mismatches
        XCTAssertEqual(
            OfflineParityEngine.evaluate(replaceObs(ComponentObservation(
                componentID: obs.componentID, role: obs.role, artifactID: obs.artifactID,
                artifactSHA256: obs.artifactSHA256, dependencyID: obs.dependencyID,
                featureSchemaID: obs.featureSchemaID, featureOrder: obs.featureOrder,
                inputShape: obs.inputShape, outputShape: obs.outputShape, horizons: obs.horizons,
                originIDs: obs.originIDs, actualValues: obs.actualValues,
                actualMask: [[true, false, true], [true, true, false]],
                referenceValues: obs.referenceValues, referenceMask: obs.referenceMask
            ))).status,
            .missingnessMaskMismatch
        )

        // 10. Duplicate measurement records
        XCTAssertEqual(
            OfflineParityEngine.evaluate(ParityRequest(
                contract: base.contract, executed: true, observations: [obs, obs]
            )).status,
            .inputContractMismatch
        )

        // 11. Out-of-tolerance numerical differences
        XCTAssertEqual(
            OfflineParityEngine.evaluate(makeFixtureRequest(actualDelta: 0.002)).status,
            .numericalParityFail
        )

        // 12. Unapproved evidence classifications
        XCTAssertEqual(
            OfflineParityEngine.evaluate(makeFixtureRequest(classification: "unapproved_live_clinical")).status,
            .inputContractMismatch
        )
    }
}
