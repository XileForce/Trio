import XCTest
@testable import AegisOfflineParityCore

final class OfflineParityTests: XCTestCase {
    private func makeSpec(
        componentID: String = "contextual_lstm",
        horizons: [Int] = [5, 10, 15],
        originIDs: [String] = ["orig_1", "orig_2"],
        inputShape: [Int] = [1, 288, 38],
        outputShape: [Int] = [1, 48, 3],
        featureOrder: [String] = ["bg_now", "bg_delta_5m", "hr_latest"],
        maxAllowedTolerance: Double = 0.001
    ) -> ComponentSpec {
        ComponentSpec(
            componentID: componentID,
            role: "contextual_sequence",
            artifactID: "lstm_typed_step_v1",
            artifactSHA256: "0cf3db6e2401c2282473f664bae0d9a31a5d592adda976c9a4a642cb5d433cb5",
            dependencyID: "synthetic_affine_context288_v1",
            featureSchemaID: "context288_v1",
            featureOrder: featureOrder,
            expectedInputShape: inputShape,
            expectedOutputShape: outputShape,
            horizons: horizons,
            expectedOriginIDs: originIDs,
            maxAllowedTolerance: maxAllowedTolerance
        )
    }

    private func makeFixtureRequest(
        actualDelta: Double = 0.0002,
        classification: String = "synthetic_fixture",
        executed: Bool = true,
        componentTolerances: [String: Double] = ["contextual_lstm": 0.001]
    ) -> ParityRequest {
        let spec = makeSpec()
        let contract = ParityInputContract(
            evidenceClassification: classification,
            referenceProvenance: "SYNTHETIC_REFERENCE_FIXTURE",
            precision: "fp32",
            defaultTolerance: 0.001,
            componentTolerances: componentTolerances,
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

    func testSyntheticPositiveHeterogeneousComponentsAndProvenanceLabels() throws {
        let lstmSpec = makeSpec()
        let shortSpec = ComponentSpec(
            componentID: "short_30m",
            role: "short_horizon_head",
            artifactID: "short_30m_lgbm",
            artifactSHA256: "abc123",
            dependencyID: "short_schema_v1",
            featureSchemaID: "short_44_v1",
            featureOrder: ["bg_now", "bg_delta_5m"],
            expectedInputShape: [2, 2],
            expectedOutputShape: [2, 1],
            horizons: [30],
            expectedOriginIDs: ["orig_1", "orig_2"],
            maxAllowedTolerance: 0.0005
        )
        let contract = ParityInputContract(
            evidenceClassification: "synthetic_fixture",
            referenceProvenance: "SYNTHETIC_REFERENCE_FIXTURE",
            precision: "fp32",
            defaultTolerance: 0.001,
            expectedComponents: [lstmSpec, shortSpec]
        )
        let baseObs = makeFixtureRequest(actualDelta: 0.0003).observations[0]
        let shortObs = ComponentObservation(
            componentID: "short_30m",
            role: "short_horizon_head",
            artifactID: "short_30m_lgbm",
            artifactSHA256: "abc123",
            dependencyID: "short_schema_v1",
            featureSchemaID: "short_44_v1",
            featureOrder: ["bg_now", "bg_delta_5m"],
            inputShape: [2, 2],
            outputShape: [2, 1],
            horizons: [30],
            originIDs: ["orig_1", "orig_2"],
            actualValues: [[102.0001], [115.0]],
            actualMask: [[true], [true]],
            referenceValues: [[102.0], [115.0]],
            referenceMask: [[true], [true]]
        )

        let result = OfflineParityEngine.evaluate(
            ParityRequest(contract: contract, executed: true, observations: [baseObs, shortObs])
        )
        XCTAssertEqual(result.status, .numericalParityPass)
        XCTAssertFalse(result.clinicalValidityClaimed)
        XCTAssertEqual(result.artifactAuthenticity, "UNVERIFIED_REQUEST_SUPPLIED_IDENTITIES")
        XCTAssertEqual(result.executionProvenance, "NOT_INDEPENDENTLY_VERIFIED")
        XCTAssertEqual(result.comparisonScope, "SYNTHETIC_FIXTURE_COMPARISON")
        XCTAssertEqual(result.componentSummaries.count, 2)
        XCTAssertEqual(result.maxAbsError ?? -1, 0.0003, accuracy: 1e-12)

        // JSON serialization succeeds cleanly
        let encoded = try JSONEncoder().encode(result)
        XCTAssertFalse(encoded.isEmpty)
    }

    func testUntrustedComparisonAndRejectedPrivateAuthorizationString() {
        let untrusted = OfflineParityEngine.evaluate(
            makeFixtureRequest(classification: "untrusted_array_comparison")
        )
        XCTAssertEqual(untrusted.status, .numericalParityPass)
        XCTAssertEqual(untrusted.comparisonScope, "SUPPLIED_ARRAYS_UNTRUSTED")

        let fakePrivateAuth = OfflineParityEngine.evaluate(
            makeFixtureRequest(classification: "authorized_private_offline")
        )
        XCTAssertEqual(fakePrivateAuth.status, .inputContractMismatch)
    }

    func testVerificationNotExecutedAndToleranceGuards() {
        XCTAssertEqual(
            OfflineParityEngine.evaluate(makeFixtureRequest(executed: false)).status,
            .verificationNotExecuted
        )

        // Unknown tolerance component key
        XCTAssertEqual(
            OfflineParityEngine.evaluate(
                makeFixtureRequest(componentTolerances: ["nonexistent_comp": 0.0005])
            ).status,
            .inputContractMismatch
        )

        // Tolerance override looser than component maxAllowedTolerance
        let strictSpec = makeSpec(maxAllowedTolerance: 0.0002)
        let loosenedContract = ParityInputContract(
            evidenceClassification: "synthetic_fixture",
            referenceProvenance: "SYNTHETIC_REFERENCE_FIXTURE",
            defaultTolerance: 0.001,
            componentTolerances: ["contextual_lstm": 0.0005],
            expectedComponents: [strictSpec]
        )
        XCTAssertEqual(
            OfflineParityEngine.evaluate(
                ParityRequest(contract: loosenedContract, executed: true, observations: makeFixtureRequest().observations)
            ).status,
            .inputContractMismatch
        )
    }

    func testOriginAndHorizonCompleteness() {
        let base = makeFixtureRequest()
        let obs = base.observations[0]

        func replaceObs(
            originIDs: [String] = obs.originIDs,
            actualValues: [[Double]] = obs.actualValues,
            actualMask: [[Bool]] = obs.actualMask,
            referenceValues: [[Double]] = obs.referenceValues,
            referenceMask: [[Bool]] = obs.referenceMask
        ) -> ParityRequest {
            ParityRequest(
                contract: base.contract,
                executed: true,
                observations: [
                    ComponentObservation(
                        componentID: obs.componentID, role: obs.role, artifactID: obs.artifactID,
                        artifactSHA256: obs.artifactSHA256, dependencyID: obs.dependencyID,
                        featureSchemaID: obs.featureSchemaID, featureOrder: obs.featureOrder,
                        inputShape: obs.inputShape, outputShape: obs.outputShape, horizons: obs.horizons,
                        originIDs: originIDs, actualValues: actualValues, actualMask: actualMask,
                        referenceValues: referenceValues, referenceMask: referenceMask
                    ),
                ]
            )
        }

        // Reordered origins
        XCTAssertEqual(
            OfflineParityEngine.evaluate(replaceObs(originIDs: ["orig_2", "orig_1"])).status,
            .inputContractMismatch
        )
        // Missing expected origin
        XCTAssertEqual(
            OfflineParityEngine.evaluate(replaceObs(
                originIDs: ["orig_1"],
                actualValues: [obs.actualValues[0]],
                actualMask: [obs.actualMask[0]],
                referenceValues: [obs.referenceValues[0]],
                referenceMask: [obs.referenceMask[0]]
            )).status,
            .referenceUnavailable
        )
        // Unexpected origin
        XCTAssertEqual(
            OfflineParityEngine.evaluate(replaceObs(
                originIDs: ["orig_1", "orig_2", "orig_3"],
                actualValues: obs.actualValues + [[1.0, 2.0, 3.0]],
                actualMask: obs.actualMask + [[true, true, true]],
                referenceValues: obs.referenceValues + [[1.0, 2.0, 3.0]],
                referenceMask: obs.referenceMask + [[true, true, true]]
            )).status,
            .inputContractMismatch
        )
        // Entirely missing horizon (horizon 15m has 0 valid cells across all origins)
        let missingHorizon = OfflineParityEngine.evaluate(replaceObs(
            actualMask: [[true, true, false], [true, true, false]],
            referenceMask: [[true, true, false], [true, true, false]]
        ))
        XCTAssertEqual(missingHorizon.status, .referenceUnavailable)
    }

    func testOverflowRobustnessAndLargeFiniteInputs() throws {
        let base = makeFixtureRequest()
        let obs = base.observations[0]

        // Subtraction overflow -> NONFINITE_OUTPUT
        let huge = Double.greatestFiniteMagnitude
        let subOverflow = ParityRequest(
            contract: base.contract,
            executed: true,
            observations: [
                ComponentObservation(
                    componentID: obs.componentID, role: obs.role, artifactID: obs.artifactID,
                    artifactSHA256: obs.artifactSHA256, dependencyID: obs.dependencyID,
                    featureSchemaID: obs.featureSchemaID, featureOrder: obs.featureOrder,
                    inputShape: obs.inputShape, outputShape: obs.outputShape, horizons: obs.horizons,
                    originIDs: obs.originIDs,
                    actualValues: [[huge, 1.0, 2.0], [3.0, 4.0, 5.0]],
                    actualMask: obs.actualMask,
                    referenceValues: [[-huge, 1.0, 2.0], [3.0, 4.0, 5.0]],
                    referenceMask: obs.referenceMask
                ),
            ]
        )
        XCTAssertEqual(OfflineParityEngine.evaluate(subOverflow).status, .nonfiniteOutput)

        // Large finite diff (1e200) whose square would overflow Double if unscaled:
        // scaled RMSE stays finite and encodes cleanly to JSON.
        let largeDiff = ParityRequest(
            contract: base.contract,
            executed: true,
            observations: [
                ComponentObservation(
                    componentID: obs.componentID, role: obs.role, artifactID: obs.artifactID,
                    artifactSHA256: obs.artifactSHA256, dependencyID: obs.dependencyID,
                    featureSchemaID: obs.featureSchemaID, featureOrder: obs.featureOrder,
                    inputShape: obs.inputShape, outputShape: obs.outputShape, horizons: obs.horizons,
                    originIDs: obs.originIDs,
                    actualValues: [[1e200, 1.0, 2.0], [3.0, 4.0, 5.0]],
                    actualMask: obs.actualMask,
                    referenceValues: [[0.0, 1.0, 2.0], [3.0, 4.0, 5.0]],
                    referenceMask: obs.referenceMask
                ),
            ]
        )
        let largeRes = OfflineParityEngine.evaluate(largeDiff)
        XCTAssertEqual(largeRes.status, .numericalParityFail)
        XCTAssertTrue(largeRes.rmse?.isFinite == true)
        XCTAssertFalse(try JSONEncoder().encode(largeRes).isEmpty)
    }
}
