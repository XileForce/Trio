import Foundation

public struct ModelProvenance: Codable, Equatable, Sendable {
    public let modelID: String
    public let modelVersion: String
    public let artifactHash: FieldPresence<String>
    public let intendedUse: String
    public let prohibitedForTreatment: Bool

    public init(
        modelID: String,
        modelVersion: String,
        artifactHash: FieldPresence<String>,
        intendedUse: String = ResearchSchema.requiredModelUse,
        prohibitedForTreatment: Bool = true
    ) throws {
        guard intendedUse == ResearchSchema.requiredModelUse, prohibitedForTreatment else {
            throw SchemaDecodeError.modelNotPermittedForResearch
        }
        self.modelID = modelID
        self.modelVersion = modelVersion
        self.artifactHash = artifactHash
        self.intendedUse = intendedUse
        self.prohibitedForTreatment = prohibitedForTreatment
    }
}

public struct HorizonComparison: Codable, Equatable, Sendable {
    public let seriesKind: String
    public let horizonMinutes: Int
    public let predictedMgdl: FieldPresence<Int>
    public let observedMgdl: FieldPresence<Int>
    public let absoluteErrorMgdl: FieldPresence<Int>
    public let outcome: String

    public init(
        seriesKind: String,
        horizonMinutes: Int,
        predictedMgdl: FieldPresence<Int>,
        observedMgdl: FieldPresence<Int>,
        absoluteErrorMgdl: FieldPresence<Int>,
        outcome: String
    ) {
        self.seriesKind = seriesKind
        self.horizonMinutes = horizonMinutes
        self.predictedMgdl = predictedMgdl
        self.observedMgdl = observedMgdl
        self.absoluteErrorMgdl = absoluteErrorMgdl
        self.outcome = outcome
    }
}

public struct RetrospectiveEvaluation: Codable, Equatable, Sendable {
    public let schemaVersion: String
    public let recordID: String
    public let modelID: String
    public let abstained: Bool
    public let abstentionReasons: [String]
    public let horizonComparisons: [HorizonComparison]
    public let liveForecastEmitted: Bool
    public let alarmEmitted: Bool
    public let dosingAdviceEmitted: Bool

    public init(
        recordID: String,
        modelID: String,
        abstained: Bool,
        abstentionReasons: [String],
        horizonComparisons: [HorizonComparison]
    ) {
        self.schemaVersion = ResearchSchema.currentVersion
        self.recordID = recordID
        self.modelID = modelID
        self.abstained = abstained
        self.abstentionReasons = abstentionReasons
        self.horizonComparisons = horizonComparisons
        self.liveForecastEmitted = false
        self.alarmEmitted = false
        self.dosingAdviceEmitted = false
    }
}

public protocol ResearchModel: Sendable {
    var provenance: ModelProvenance { get }
    func evaluate(record: ObservationalResearchRecord) -> RetrospectiveEvaluation
}

/// Compares archived native prediction trajectories with later archived CGM.
/// Missing timestamps, missing step size, or missing outcomes abstain.
/// The step size is never assumed to be five minutes.
public struct ArchivedNativeTrajectoryEvaluator: ResearchModel {
    public let provenance: ModelProvenance
    public let matchToleranceSeconds: Int64

    public init(provenance: ModelProvenance, matchToleranceSeconds: Int64 = 150) {
        self.provenance = provenance
        self.matchToleranceSeconds = matchToleranceSeconds
    }

    public func evaluate(record: ObservationalResearchRecord) -> RetrospectiveEvaluation {
        var reasons: [String] = []
        guard case .known(let cgm) = record.cgmHistory else {
            reasons.append(record.cgmHistory == .unsupported ? "cgm_history_unsupported" : "cgm_history_unknown")
            return finish(record: record, reasons: reasons, comparisons: [])
        }
        guard case .known(let trajectories) = record.nativePredictionTrajectories else {
            let reason = record.nativePredictionTrajectories == .unsupported
                ? "native_predictions_unsupported"
                : "native_predictions_unknown"
            reasons.append(reason)
            return finish(record: record, reasons: reasons, comparisons: [])
        }

        let observed = cgm.compactMap { sample -> (Int64, Int)? in
            guard case .known(let time) = sample.timestampUTC,
                  case .known(let glucose) = sample.glucoseMgdl
            else {
                return nil
            }
            return (time, glucose)
        }
        if observed.count != cgm.count {
            reasons.append("cgm_points_with_unknown_timestamp_or_value")
        }

        var comparisons: [HorizonComparison] = []
        for trajectory in trajectories {
            guard case .known(let anchor) = trajectory.timestampUTC else {
                reasons.append("trajectory_timestamp_not_known")
                continue
            }
            guard case .known(let step) = trajectory.stepMinutes else {
                reasons.append("step_minutes_not_known")
                continue
            }
            guard case .known(let seriesList) = trajectory.series else {
                reasons.append("prediction_series_not_known")
                continue
            }
            for series in seriesList {
                guard case .known(let kind) = series.kind else {
                    reasons.append("series_kind_not_known")
                    continue
                }
                guard case .known(let values) = series.valuesMgdl else {
                    reasons.append("series_values_not_known")
                    continue
                }
                for (index, predicted) in values.enumerated() {
                    let horizon = index * step
                    let target = anchor + Int64(horizon * 60)
                    let match = observed.min { lhs, rhs in
                        abs(lhs.0 - target) < abs(rhs.0 - target)
                    }
                    if let match, abs(match.0 - target) <= matchToleranceSeconds {
                        comparisons.append(
                            HorizonComparison(
                                seriesKind: kind,
                                horizonMinutes: horizon,
                                predictedMgdl: .known(predicted),
                                observedMgdl: .known(match.1),
                                absoluteErrorMgdl: .known(abs(predicted - match.1)),
                                outcome: "compared"
                            )
                        )
                    } else {
                        reasons.append("outcome_missing_h\(horizon)")
                        comparisons.append(
                            HorizonComparison(
                                seriesKind: kind,
                                horizonMinutes: horizon,
                                predictedMgdl: .known(predicted),
                                observedMgdl: .unknown,
                                absoluteErrorMgdl: .unknown,
                                outcome: "abstained"
                            )
                        )
                    }
                }
            }
        }
        return finish(record: record, reasons: reasons, comparisons: comparisons)
    }

    private func finish(
        record: ObservationalResearchRecord,
        reasons: [String],
        comparisons: [HorizonComparison]
    ) -> RetrospectiveEvaluation {
        let compared = comparisons.filter { $0.outcome == "compared" }
        return RetrospectiveEvaluation(
            recordID: record.recordID,
            modelID: provenance.modelID,
            abstained: compared.isEmpty,
            abstentionReasons: reasons,
            horizonComparisons: comparisons
        )
    }
}
