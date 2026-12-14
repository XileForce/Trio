import Foundation

public enum OfflineParityEngine {
    public static func evaluate(_ request: ParityRequest) -> OfflineParityResult {
        let contract = request.contract

        func fail(
            _ status: ParityStatus,
            maxAbs: Double? = nil,
            meanAbs: Double? = nil,
            rmse: Double? = nil,
            summaries: [ComponentErrorSummary] = [],
            reasons: [String]
        ) -> OfflineParityResult {
            OfflineParityResult(
                verificationSchemaVersion: OfflineParityResult.currentSchemaVersion,
                status: status,
                evidenceClassification: contract.evidenceClassification,
                referenceProvenance: contract.referenceProvenance,
                precision: contract.precision,
                clinicalValidityClaimed: false,
                maxAbsError: maxAbs,
                meanAbsError: meanAbs,
                rmse: rmse,
                componentSummaries: summaries,
                reasons: reasons
            )
        }

        guard request.executed else {
            return fail(.verificationNotExecuted, reasons: ["verification_not_executed"])
        }

        // Validate input contract.
        guard contract.verificationSchemaVersion == ParityInputContract.currentSchemaVersion else {
            return fail(.inputContractMismatch, reasons: ["unsupported_schema_version:\(contract.verificationSchemaVersion)"])
        }
        guard ParityInputContract.approvedClassifications.contains(contract.evidenceClassification) else {
            return fail(.inputContractMismatch, reasons: ["unapproved_evidence_classification:\(contract.evidenceClassification)"])
        }
        guard !contract.referenceProvenance.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
            return fail(.inputContractMismatch, reasons: ["missing_reference_provenance"])
        }
        guard contract.precision == "fp32" else {
            return fail(.inputContractMismatch, reasons: ["unsupported_precision:\(contract.precision)"])
        }
        guard contract.defaultTolerance.isFinite,
              contract.defaultTolerance > 0,
              contract.defaultTolerance <= ParityInputContract.canonicalMaxTolerance else {
            return fail(.inputContractMismatch, reasons: ["invalid_default_tolerance:\(contract.defaultTolerance)"])
        }
        for (cid, tol) in contract.componentTolerances {
            guard tol.isFinite, tol > 0, tol <= ParityInputContract.canonicalMaxTolerance else {
                return fail(.inputContractMismatch, reasons: ["invalid_component_tolerance:\(cid):\(tol)"])
            }
        }
        guard !contract.featureSchemaID.isEmpty,
              !contract.featureOrder.isEmpty,
              Set(contract.featureOrder).count == contract.featureOrder.count else {
            return fail(.inputContractMismatch, reasons: ["invalid_feature_schema"])
        }
        guard !contract.expectedHorizons.isEmpty,
              Set(contract.expectedHorizons).count == contract.expectedHorizons.count,
              contract.expectedHorizons == contract.expectedHorizons.sorted() else {
            return fail(.inputContractMismatch, reasons: ["invalid_expected_horizons"])
        }
        guard !contract.expectedComponents.isEmpty else {
            return fail(.inputContractMismatch, reasons: ["empty_expected_components"])
        }

        var expectedByID: [String: ComponentSpec] = [:]
        for spec in contract.expectedComponents {
            guard expectedByID.updateValue(spec, forKey: spec.componentID) == nil else {
                return fail(.inputContractMismatch, reasons: ["duplicate_expected_component:\(spec.componentID)"])
            }
        }

        var obsByID: [String: ComponentObservation] = [:]
        for obs in request.observations {
            guard obsByID.updateValue(obs, forKey: obs.componentID) == nil else {
                return fail(.inputContractMismatch, reasons: ["duplicate_measurement_record:\(obs.componentID)"])
            }
            guard expectedByID[obs.componentID] != nil else {
                return fail(.inputContractMismatch, reasons: ["unexpected_component:\(obs.componentID)"])
            }
        }

        for spec in contract.expectedComponents where obsByID[spec.componentID] == nil {
            return fail(.referenceUnavailable, reasons: ["missing_component_observation:\(spec.componentID)"])
        }

        var summaries: [ComponentErrorSummary] = []
        var globalMax = 0.0
        var globalAbsSum = 0.0
        var globalSqSum = 0.0
        var globalCells = 0
        var anyFail = false
        var reasons: [String] = []

        for spec in contract.expectedComponents {
            let obs = obsByID[spec.componentID]!

            // Artifact & dependency identity checks.
            guard obs.role == spec.role,
                  obs.artifactID == spec.artifactID,
                  obs.artifactSHA256 == spec.artifactSHA256,
                  obs.dependencyID == spec.dependencyID else {
                return fail(.artifactIdentityMismatch, reasons: ["artifact_identity_mismatch:\(spec.componentID)"])
            }

            // Feature schema & horizon association checks.
            guard obs.featureSchemaID == contract.featureSchemaID,
                  obs.featureOrder == contract.featureOrder else {
                return fail(.inputContractMismatch, reasons: ["feature_contract_mismatch:\(spec.componentID)"])
            }
            guard obs.horizons == spec.horizons else {
                return fail(.inputContractMismatch, reasons: ["horizon_association_mismatch:\(spec.componentID)"])
            }
            guard !obs.originIDs.isEmpty, Set(obs.originIDs).count == obs.originIDs.count else {
                return fail(.inputContractMismatch, reasons: ["duplicate_or_empty_origin_ids:\(spec.componentID)"])
            }

            // Reference availability & cell count checks.
            guard !obs.referenceValues.isEmpty,
                  obs.referenceValues.count == obs.originIDs.count,
                  obs.actualValues.count == obs.referenceValues.count,
                  obs.actualMask.count == obs.originIDs.count,
                  obs.referenceMask.count == obs.originIDs.count else {
                return fail(.referenceUnavailable, reasons: ["missing_or_mismatched_reference_rows:\(spec.componentID)"])
            }

            // Tensor shape checks.
            guard obs.inputShape == contract.expectedInputShape,
                  obs.outputShape == contract.expectedOutputShape else {
                return fail(.outputShapeMismatch, reasons: ["tensor_shape_mismatch:\(spec.componentID)"])
            }
            let hCount = spec.horizons.count
            for rowIdx in obs.originIDs.indices {
                guard obs.actualValues[rowIdx].count == hCount,
                      obs.referenceValues[rowIdx].count == hCount,
                      obs.actualMask[rowIdx].count == hCount,
                      obs.referenceMask[rowIdx].count == hCount else {
                    return fail(.outputShapeMismatch, reasons: ["row_horizon_length_mismatch:\(spec.componentID):\(rowIdx)"])
                }
            }

            // Missingness-mask & finiteness & numerical checks.
            var compMax = 0.0
            var compAbsSum = 0.0
            var compSqSum = 0.0
            var compCells = 0
            var hMax = Array(repeating: 0.0, count: hCount)
            var hAbsSum = Array(repeating: 0.0, count: hCount)
            var hSqSum = Array(repeating: 0.0, count: hCount)
            var hCells = Array(repeating: 0, count: hCount)

            for rowIdx in obs.originIDs.indices {
                guard obs.actualMask[rowIdx] == obs.referenceMask[rowIdx] else {
                    return fail(.missingnessMaskMismatch, reasons: ["missingness_mask_mismatch:\(spec.componentID):\(rowIdx)"])
                }
                for hIdx in 0..<hCount {
                    guard obs.actualMask[rowIdx][hIdx] else { continue }
                    let actual = obs.actualValues[rowIdx][hIdx]
                    let ref = obs.referenceValues[rowIdx][hIdx]
                    guard actual.isFinite, ref.isFinite else {
                        return fail(.nonfiniteOutput, reasons: ["nonfinite_value:\(spec.componentID):\(rowIdx):\(hIdx)"])
                    }
                    let diff = abs(actual - ref)
                    guard diff.isFinite else {
                        return fail(.nonfiniteOutput, reasons: ["nonfinite_difference:\(spec.componentID):\(rowIdx):\(hIdx)"])
                    }
                    compMax = max(compMax, diff)
                    compAbsSum += diff
                    compSqSum += diff * diff
                    compCells += 1

                    hMax[hIdx] = max(hMax[hIdx], diff)
                    hAbsSum[hIdx] += diff
                    hSqSum[hIdx] += diff * diff
                    hCells[hIdx] += 1
                }
            }

            guard compCells > 0 else {
                return fail(.referenceUnavailable, reasons: ["no_valid_reference_cells:\(spec.componentID)"])
            }

            let tol = contract.componentTolerances[spec.componentID] ?? contract.defaultTolerance
            let compPassed = compMax <= tol
            if !compPassed {
                anyFail = true
                reasons.append("tolerance_exceeded:\(spec.componentID):\(compMax)>\(tol)")
            }

            let horizonSummaries = (0..<hCount).map { idx in
                let c = hCells[idx]
                let mae = c > 0 ? hAbsSum[idx] / Double(c) : 0
                let r = c > 0 ? (hSqSum[idx] / Double(c)).squareRoot() : 0
                return HorizonErrorSummary(
                    horizonMinutes: spec.horizons[idx],
                    cellCount: c,
                    maxAbsError: hMax[idx],
                    meanAbsError: mae,
                    rmse: r
                )
            }

            summaries.append(ComponentErrorSummary(
                componentID: spec.componentID,
                role: spec.role,
                tolerance: tol,
                cellCount: compCells,
                maxAbsError: compMax,
                meanAbsError: compAbsSum / Double(compCells),
                rmse: (compSqSum / Double(compCells)).squareRoot(),
                status: compPassed ? .numericalParityPass : .numericalParityFail,
                horizonSummaries: horizonSummaries
            ))

            globalMax = max(globalMax, compMax)
            globalAbsSum += compAbsSum
            globalSqSum += compSqSum
            globalCells += compCells
        }

        let overallMAE = globalCells > 0 ? globalAbsSum / Double(globalCells) : nil
        let overallRMSE = globalCells > 0 ? (globalSqSum / Double(globalCells)).squareRoot() : nil
        return fail(
            anyFail ? .numericalParityFail : .numericalParityPass,
            maxAbs: globalCells > 0 ? globalMax : nil,
            meanAbs: overallMAE,
            rmse: overallRMSE,
            summaries: summaries,
            reasons: reasons
        )
    }
}
