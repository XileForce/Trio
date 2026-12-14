#if !os(macOS)
#error("AegisOfflineParity is macOS desktop-only and must never be compiled for iOS/mobile targets.")
#endif

import Foundation

public enum OfflineParityEngine {
    public static func evaluate(_ request: ParityRequest) -> OfflineParityResult {
        let contract = request.contract
        let authenticity = "UNVERIFIED_REQUEST_SUPPLIED_IDENTITIES"
        let execProvenance = "NOT_INDEPENDENTLY_VERIFIED"
        let scope = contract.evidenceClassification == "synthetic_fixture"
            ? "SYNTHETIC_FIXTURE_COMPARISON"
            : "SUPPLIED_ARRAYS_UNTRUSTED"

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
                artifactAuthenticity: authenticity,
                executionProvenance: execProvenance,
                comparisonScope: scope,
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

        guard contract.verificationSchemaVersion == ParityInputContract.currentSchemaVersion else {
            return fail(.inputContractMismatch, reasons: ["unsupported_schema_version:\(contract.verificationSchemaVersion)"])
        }
        guard ParityInputContract.approvedClassifications.contains(contract.evidenceClassification) else {
            return fail(.inputContractMismatch, reasons: ["unapproved_or_unreviewed_evidence_classification:\(contract.evidenceClassification)"])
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
        guard !contract.expectedComponents.isEmpty else {
            return fail(.inputContractMismatch, reasons: ["empty_expected_components"])
        }

        var expectedByID: [String: ComponentSpec] = [:]
        for spec in contract.expectedComponents {
            let cid = spec.componentID.trimmingCharacters(in: .whitespacesAndNewlines)
            guard !cid.isEmpty, cid == spec.componentID,
                  !spec.role.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty,
                  !spec.artifactID.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty,
                  !spec.artifactSHA256.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty,
                  !spec.dependencyID.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
                return fail(.inputContractMismatch, reasons: ["empty_component_identifier:\(spec.componentID)"])
            }
            guard expectedByID.updateValue(spec, forKey: spec.componentID) == nil else {
                return fail(.inputContractMismatch, reasons: ["duplicate_expected_component:\(spec.componentID)"])
            }
            guard !spec.featureSchemaID.isEmpty,
                  !spec.featureOrder.isEmpty,
                  Set(spec.featureOrder).count == spec.featureOrder.count,
                  !spec.featureOrder.contains(where: { $0.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty }) else {
                return fail(.inputContractMismatch, reasons: ["invalid_component_feature_schema:\(spec.componentID)"])
            }
            guard !spec.expectedInputShape.isEmpty, spec.expectedInputShape.allSatisfy({ $0 > 0 }),
                  !spec.expectedOutputShape.isEmpty, spec.expectedOutputShape.allSatisfy({ $0 > 0 }) else {
                return fail(.inputContractMismatch, reasons: ["invalid_component_shapes:\(spec.componentID)"])
            }
            guard !spec.horizons.isEmpty,
                  spec.horizons.allSatisfy({ $0 > 0 }),
                  Set(spec.horizons).count == spec.horizons.count,
                  spec.horizons == spec.horizons.sorted() else {
                return fail(.inputContractMismatch, reasons: ["invalid_component_horizons:\(spec.componentID)"])
            }
            guard !spec.expectedOriginIDs.isEmpty,
                  Set(spec.expectedOriginIDs).count == spec.expectedOriginIDs.count,
                  !spec.expectedOriginIDs.contains(where: { $0.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty }) else {
                return fail(.inputContractMismatch, reasons: ["invalid_expected_origins:\(spec.componentID)"])
            }
            guard spec.maxAllowedTolerance.isFinite,
                  spec.maxAllowedTolerance > 0,
                  spec.maxAllowedTolerance <= ParityInputContract.canonicalMaxTolerance else {
                return fail(.inputContractMismatch, reasons: ["invalid_component_max_tolerance:\(spec.componentID)"])
            }
        }

        for (cid, tol) in contract.componentTolerances {
            guard let spec = expectedByID[cid] else {
                return fail(.inputContractMismatch, reasons: ["unknown_tolerance_component:\(cid)"])
            }
            guard tol.isFinite, tol > 0, tol <= spec.maxAllowedTolerance else {
                return fail(.inputContractMismatch, reasons: ["tolerance_override_exceeds_limit:\(cid):\(tol)>\(spec.maxAllowedTolerance)"])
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
        var globalMeanAcc = 0.0
        var globalCount = 0
        var allDiffsScaled: [(scale: Double, diffs: [Double])] = []
        var anyFail = false
        var reasons: [String] = []

        for spec in contract.expectedComponents {
            let obs = obsByID[spec.componentID]!

            guard obs.role == spec.role,
                  obs.artifactID == spec.artifactID,
                  obs.artifactSHA256 == spec.artifactSHA256,
                  obs.dependencyID == spec.dependencyID else {
                return fail(.artifactIdentityMismatch, reasons: ["artifact_identity_mismatch:\(spec.componentID)"])
            }

            guard obs.featureSchemaID == spec.featureSchemaID,
                  obs.featureOrder == spec.featureOrder else {
                return fail(.inputContractMismatch, reasons: ["feature_contract_mismatch:\(spec.componentID)"])
            }
            guard obs.horizons == spec.horizons else {
                return fail(.inputContractMismatch, reasons: ["horizon_association_mismatch:\(spec.componentID)"])
            }

            // Origin completeness & ordering checks.
            guard !obs.originIDs.isEmpty, Set(obs.originIDs).count == obs.originIDs.count else {
                return fail(.inputContractMismatch, reasons: ["duplicate_or_empty_origin_ids:\(spec.componentID)"])
            }
            guard obs.originIDs == spec.expectedOriginIDs else {
                let expectedSet = Set(spec.expectedOriginIDs)
                let actualSet = Set(obs.originIDs)
                if !expectedSet.subtracting(actualSet).isEmpty {
                    return fail(.referenceUnavailable, reasons: ["missing_expected_origins:\(spec.componentID)"])
                }
                if !actualSet.subtracting(expectedSet).isEmpty {
                    return fail(.inputContractMismatch, reasons: ["unexpected_origins:\(spec.componentID)"])
                }
                return fail(.inputContractMismatch, reasons: ["reordered_origins:\(spec.componentID)"])
            }

            guard !obs.referenceValues.isEmpty,
                  obs.referenceValues.count == obs.originIDs.count,
                  obs.actualValues.count == obs.referenceValues.count,
                  obs.actualMask.count == obs.originIDs.count,
                  obs.referenceMask.count == obs.originIDs.count else {
                return fail(.referenceUnavailable, reasons: ["missing_or_mismatched_reference_rows:\(spec.componentID)"])
            }

            guard obs.inputShape == spec.expectedInputShape,
                  obs.outputShape == spec.expectedOutputShape else {
                return fail(.outputShapeMismatch, reasons: ["tensor_shape_mismatch:\(spec.componentID)"])
            }
            let hCount = spec.horizons.count
            let chCount = max(1, spec.outputChannels.count)
            let slotCount = hCount * chCount
            for rowIdx in obs.originIDs.indices {
                guard obs.actualValues[rowIdx].count == slotCount,
                      obs.referenceValues[rowIdx].count == slotCount,
                      obs.actualMask[rowIdx].count == slotCount,
                      obs.referenceMask[rowIdx].count == slotCount else {
                    return fail(.outputShapeMismatch, reasons: ["row_horizon_length_mismatch:\(spec.componentID):\(rowIdx)"])
                }
            }

            var compMax = 0.0
            var compDiffs: [Double] = []
            var hDiffs: [[Double]] = Array(repeating: [], count: hCount)

            for rowIdx in obs.originIDs.indices {
                guard obs.actualMask[rowIdx] == obs.referenceMask[rowIdx] else {
                    return fail(.missingnessMaskMismatch, reasons: ["missingness_mask_mismatch:\(spec.componentID):\(rowIdx)"])
                }
                for slotIdx in 0..<slotCount {
                    guard obs.actualMask[rowIdx][slotIdx] else { continue }
                    let actual = obs.actualValues[rowIdx][slotIdx]
                    let ref = obs.referenceValues[rowIdx][slotIdx]
                    guard actual.isFinite, ref.isFinite else {
                        return fail(.nonfiniteOutput, reasons: ["nonfinite_value:\(spec.componentID):\(rowIdx):\(slotIdx)"])
                    }
                    let diff = abs(actual - ref)
                    guard diff.isFinite else {
                        return fail(.nonfiniteOutput, reasons: ["nonfinite_difference:\(spec.componentID):\(rowIdx):\(slotIdx)"])
                    }
                    compMax = max(compMax, diff)
                    compDiffs.append(diff)
                    hDiffs[slotIdx / chCount].append(diff)
                }
            }

            guard !compDiffs.isEmpty else {
                return fail(.referenceUnavailable, reasons: ["no_valid_reference_cells:\(spec.componentID)"])
            }

            // Every required horizon must have at least one valid comparison cell.
            var horizonSummaries: [HorizonErrorSummary] = []
            for hIdx in 0..<hCount {
                let diffs = hDiffs[hIdx]
                if diffs.isEmpty {
                    horizonSummaries.append(HorizonErrorSummary(
                        horizonMinutes: spec.horizons[hIdx],
                        cellCount: 0,
                        maxAbsError: nil,
                        meanAbsError: nil,
                        rmse: nil
                    ))
                    return fail(.referenceUnavailable, summaries: summaries, reasons: ["missing_valid_cells_for_horizon:\(spec.componentID):\(spec.horizons[hIdx])"])
                }
                guard let stats = stableStats(diffs) else {
                    return fail(.nonfiniteOutput, reasons: ["nonfinite_horizon_aggregate:\(spec.componentID):\(spec.horizons[hIdx])"])
                }
                horizonSummaries.append(HorizonErrorSummary(
                    horizonMinutes: spec.horizons[hIdx],
                    cellCount: diffs.count,
                    maxAbsError: stats.maxAbs,
                    meanAbsError: stats.mae,
                    rmse: stats.rmse
                ))
            }

            guard let compStats = stableStats(compDiffs) else {
                return fail(.nonfiniteOutput, reasons: ["nonfinite_component_aggregate:\(spec.componentID)"])
            }

            let tol = contract.componentTolerances[spec.componentID] ?? min(contract.defaultTolerance, spec.maxAllowedTolerance)
            let compPassed = compStats.maxAbs <= tol
            if !compPassed {
                anyFail = true
                reasons.append("tolerance_exceeded:\(spec.componentID):\(compStats.maxAbs)>\(tol)")
            }

            summaries.append(ComponentErrorSummary(
                componentID: spec.componentID,
                role: spec.role,
                tolerance: tol,
                cellCount: compDiffs.count,
                maxAbsError: compStats.maxAbs,
                meanAbsError: compStats.mae,
                rmse: compStats.rmse,
                status: compPassed ? .numericalParityPass : .numericalParityFail,
                horizonSummaries: horizonSummaries
            ))

            globalMax = max(globalMax, compStats.maxAbs)
            globalMeanAcc += compStats.mae * Double(compDiffs.count)
            globalCount += compDiffs.count
            allDiffsScaled.append((compStats.maxAbs, compDiffs))
        }

        let overallMAE = globalCount > 0 ? globalMeanAcc / Double(globalCount) : nil
        let overallRMSE = stableRMSEFromDiffs(allDiffsScaled.flatMap(\.diffs), maxVal: globalMax)
        if let overallMAE, !overallMAE.isFinite {
            return fail(.nonfiniteOutput, reasons: ["nonfinite_global_mae"])
        }
        if let overallRMSE, !overallRMSE.isFinite {
            return fail(.nonfiniteOutput, reasons: ["nonfinite_global_rmse"])
        }
        if overallRMSE == nil && globalCount > 0 {
            return fail(.nonfiniteOutput, reasons: ["nonfinite_global_rmse"])
        }

        return fail(
            anyFail ? .numericalParityFail : .numericalParityPass,
            maxAbs: globalCount > 0 ? globalMax : nil,
            meanAbs: overallMAE,
            rmse: overallRMSE,
            summaries: summaries,
            reasons: reasons
        )
    }

    private static func stableStats(_ diffs: [Double]) -> (maxAbs: Double, mae: Double, rmse: Double)? {
        guard !diffs.isEmpty, let maxVal = diffs.max(), maxVal.isFinite else { return nil }
        var mean = 0.0
        for (idx, val) in diffs.enumerated() {
            mean += (val - mean) / Double(idx + 1)
            guard mean.isFinite else { return nil }
        }
        guard let rmse = stableRMSEFromDiffs(diffs, maxVal: maxVal), rmse.isFinite else { return nil }
        return (maxVal, mean, rmse)
    }

    private static func stableRMSEFromDiffs(_ diffs: [Double], maxVal: Double) -> Double? {
        guard !diffs.isEmpty, maxVal.isFinite else { return nil }
        if maxVal == 0 { return 0 }
        var scaledSqMean = 0.0
        for (idx, val) in diffs.enumerated() {
            let scaled = val / maxVal
            let sq = scaled * scaled
            guard sq.isFinite else { return nil }
            scaledSqMean += (sq - scaledSqMean) / Double(idx + 1)
            guard scaledSqMean.isFinite else { return nil }
        }
        let rmse = maxVal * scaledSqMean.squareRoot()
        return rmse.isFinite ? rmse : nil
    }
}
