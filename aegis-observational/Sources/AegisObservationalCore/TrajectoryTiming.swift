import Foundation

public enum ResearchResourceLimits {
    public static let maxArtifactBytes = LightweightModelLimits.maxArtifactBytes
    public static let maxArchiveBytes = 16 * 1024 * 1024
    public static let maxRecordsPerEvaluationBatch = 64
    public static let maxRetainedEvaluations = 256
    public static let maxChartPoints = 512
    /// Actor isolation does not establish process-level noninterference.
    public static let actorIsolationEstablishesProcessNoninterference = false
}

public struct StreamingEvaluationAggregate: Equatable, Sendable {
    public var evaluatedCount = 0
    public var retainedCount = 0
    public var abstainedCount = 0
    public var comparedPairs = 0
    public var absoluteErrorSum = 0.0
    public var squaredErrorSum = 0.0
    public var truncated = false

    public init() {}

    public mutating func absorb(_ evaluation: RetrospectiveEvaluation, retained: Bool) {
        evaluatedCount += 1
        if retained {
            retainedCount += 1
        } else {
            truncated = true
        }
        if evaluation.abstained {
            abstainedCount += 1
        }
        for comparison in evaluation.horizonComparisons {
            if case .known(let error) = comparison.absoluteErrorMgdl {
                comparedPairs += 1
                let value = Double(error)
                absoluteErrorSum += value
                squaredErrorSum += value * value
            }
        }
    }
}

/// `aegis.trajectory_timing.v1`. Chart, horizon, error, and calibration all use `resolve`.
public struct TrajectoryTiming: Codable, Equatable, Sendable {
    public static let schema = "aegis.trajectory_timing.v1"

    public var schemaVersion: String
    public var originUTC: String
    public var convention: String
    public var firstPredictedUTC: String?
    public var firstStepOffsetSeconds: Int?
    public var stepSeconds: Int?
    public var pointCount: Int
    public var explicitTimestampsUTC: [String]?

    public init(
        schemaVersion: String = TrajectoryTiming.schema,
        originUTC: String,
        convention: String,
        firstPredictedUTC: String? = nil,
        firstStepOffsetSeconds: Int? = nil,
        stepSeconds: Int? = nil,
        pointCount: Int,
        explicitTimestampsUTC: [String]? = nil
    ) {
        self.schemaVersion = schemaVersion
        self.originUTC = originUTC
        self.convention = convention
        self.firstPredictedUTC = firstPredictedUTC
        self.firstStepOffsetSeconds = firstStepOffsetSeconds
        self.stepSeconds = stepSeconds
        self.pointCount = pointCount
        self.explicitTimestampsUTC = explicitTimestampsUTC
    }

    private enum CodingKeys: String, CodingKey {
        case schemaVersion = "schema_version"
        case originUTC = "origin_utc"
        case convention
        case firstPredictedUTC = "first_predicted_utc"
        case firstStepOffsetSeconds = "first_step_offset_seconds"
        case stepSeconds = "step_seconds"
        case pointCount = "point_count"
        case explicitTimestampsUTC = "explicit_timestamps_utc"
    }
}

public enum ResolvedTrajectory: Equatable, Sendable {
    case unavailable
    case timestamps([String], TimestampSource)
}

public enum TrajectoryTimingResolver {
    public static func resolve(_ timing: TrajectoryTiming) -> ResolvedTrajectory {
        guard timing.schemaVersion == TrajectoryTiming.schema else { return .unavailable }
        guard UTCTimestamp.validate(timing.originUTC), timing.pointCount >= 0 else { return .unavailable }
        if let first = timing.firstPredictedUTC, let offset = timing.firstStepOffsetSeconds {
            guard UTCTimestamp.addSeconds(timing.originUTC, seconds: offset) == first else { return .unavailable }
        }
        switch timing.convention {
        case "unknown":
            guard timing.firstPredictedUTC == nil, timing.stepSeconds == nil else { return .unavailable }
            return .unavailable
        case "origin_inclusive":
            guard timing.firstStepOffsetSeconds == 0,
                  let step = timing.stepSeconds, step > 0, timing.pointCount > 0
            else { return .unavailable }
            return stamps(origin: timing.originUTC, offset: 0, step: step, count: timing.pointCount)
        case "future_only":
            guard let offset = timing.firstStepOffsetSeconds, offset > 0,
                  let step = timing.stepSeconds, step > 0, timing.pointCount > 0
            else { return .unavailable }
            return stamps(origin: timing.originUTC, offset: offset, step: step, count: timing.pointCount)
        case "explicit_timestamps":
            guard let explicit = timing.explicitTimestampsUTC, explicit.count == timing.pointCount, explicit.isEmpty == false else {
                return .unavailable
            }
            guard explicit.allSatisfy(UTCTimestamp.validate) else { return .unavailable }
            for pair in zip(explicit, explicit.dropFirst()) {
                guard UTCTimestamp.compare(pair.0, pair.1) == .orderedAscending else { return .unavailable }
            }
            return .timestamps(explicit, .original)
        default:
            return .unavailable
        }
    }

    private static func stamps(origin: String, offset: Int, step: Int, count: Int) -> ResolvedTrajectory {
        var values: [String] = []
        values.reserveCapacity(count)
        for index in 0..<count {
            guard let stamp = UTCTimestamp.addSeconds(origin, seconds: offset + index * step) else {
                return .unavailable
            }
            values.append(stamp)
        }
        return .timestamps(values, .trajectoryTiming)
    }
}

public struct ChronologyFinding: Equatable, Sendable {
    public var code: String
    public var detail: String

    public init(code: String, detail: String) {
        self.code = code
        self.detail = detail
    }
}

public struct ArchiveChronologyReport: Equatable, Sendable {
    public var findings: [ChronologyFinding]
    public var byteIntegrityCaveat: String
}

/// Evaluation integrity for `aegis.archive.v1`.
/// SHA-256 proves byte integrity of the payload only. It does not prove causal availability
/// or that a forecast was generated prospectively.
public enum ArchiveChronology {
    public static let byteIntegrityCaveat = "SHA-256 proves byte integrity of the archive payload only. It does not prove causal input availability or that a forecast was generated prospectively."

    public static func assess(_ archive: AegisArchiveV1) -> ArchiveChronologyReport {
        var findings: [ChronologyFinding] = []
        var recordIDs: Set<String> = []
        for record in archive.records {
            if recordIDs.insert(record.recordID).inserted == false {
                findings.append(ChronologyFinding(code: "duplicate_record_id", detail: record.recordID))
            }
            if let order = UTCTimestamp.compare(record.availabilityTimestampUTC, record.originTimestampUTC),
               order == .orderedDescending
            {
                findings.append(ChronologyFinding(code: "data_availability_after_origin", detail: record.recordID))
            }
            for forecast in record.nativeForecasts {
                findings.append(contentsOf: nativeTimingFindings(forecast))
            }
            for forecast in record.experimentalForecasts {
                findings.append(contentsOf: forecastGenerationFindings(forecast))
                findings.append(contentsOf: quantileFindings(forecast))
            }
        }
        var seenOutcomeKeys: Set<String> = []
        for outcome in archive.maturedOutcomes {
            if outcome.retracted {
                findings.append(ChronologyFinding(code: "retracted_outcome", detail: outcome.outcomeID))
            }
            for observation in outcome.observations {
                if let order = UTCTimestamp.compare(outcome.linkedAtUTC, observation.timestampUTC),
                   order == .orderedAscending
                {
                    findings.append(ChronologyFinding(code: "outcome_linked_before_observation", detail: outcome.outcomeID))
                }
                let key = outcome.recordID + "|" + observation.timestampUTC
                if seenOutcomeKeys.insert(key).inserted == false {
                    findings.append(ChronologyFinding(code: "duplicate_observation", detail: key))
                }
            }
        }
        findings.append(ChronologyFinding(code: "byte_integrity_only", detail: byteIntegrityCaveat))
        return ArchiveChronologyReport(findings: findings, byteIntegrityCaveat: byteIntegrityCaveat)
    }

    public static func validate(_ archive: AegisArchiveV1) throws {
        let report = assess(archive)
        let blocking = report.findings.filter { $0.code != "byte_integrity_only" }
        if let first = blocking.first {
            throw ArchiveContractError.chronological(first.code)
        }
    }

    /// Completed evidence keeps the winning non-retracted `matured` revision and one observation per timestamp.
    public static func completedOutcomes(_ archive: AegisArchiveV1) -> [MaturedOutcome] {
        let grouped = Dictionary(grouping: archive.maturedOutcomes.filter { $0.maturityStatus == "matured" && $0.retracted == false }, by: \.recordID)
        var selected: [MaturedOutcome] = []
        for recordID in grouped.keys.sorted() {
            guard let winner = grouped[recordID]?.max(by: { rank($0) < rank($1) }) else { continue }
            var seen: Set<String> = []
            var observations: [MaturedObservation] = []
            for observation in winner.observations {
                guard seen.insert(observation.timestampUTC).inserted else { continue }
                if let order = UTCTimestamp.compare(winner.linkedAtUTC, observation.timestampUTC), order == .orderedAscending {
                    continue
                }
                observations.append(observation)
            }
            var copy = winner
            copy.observations = observations
            selected.append(copy)
        }
        return selected
    }

    public static func prospectivePairAllowed(
        forecast: ArchiveExperimentalForecast,
        observationTimestamp: String
    ) -> Bool {
        let mode = forecast.evaluationMode ?? "historical_replay"
        guard mode == "prospective_live_shadow" else { return true }
        guard let order = UTCTimestamp.compare(forecast.generatedAtUTC, observationTimestamp) else { return false }
        return order == .orderedAscending
    }

    private static func rank(_ outcome: MaturedOutcome) -> (Int, String, String) {
        (outcome.revisionNumber, outcome.recordedAtUTC ?? outcome.linkedAtUTC, outcome.outcomeID)
    }

    private static func nativeTimingFindings(_ forecast: ArchiveNativeForecast) -> [ChronologyFinding] {
        guard let timing = forecast.trajectoryTiming else { return [] }
        switch TrajectoryTimingResolver.resolve(timing) {
        case .unavailable where timing.convention != "unknown":
            return [ChronologyFinding(code: "native_timing_misaligned", detail: forecast.forecastID)]
        case .timestamps(let stamps, _):
            guard stamps.count == forecast.valuesMgDl.count || forecast.available == false else {
                return [ChronologyFinding(code: "native_timing_misaligned", detail: forecast.forecastID)]
            }
            return []
        default:
            return []
        }
    }

    private static func forecastGenerationFindings(_ forecast: ArchiveExperimentalForecast) -> [ChronologyFinding] {
        var findings: [ChronologyFinding] = []
        if let order = UTCTimestamp.compare(forecast.generatedAtUTC, forecast.originTimestampUTC),
           order == .orderedAscending
        {
            findings.append(ChronologyFinding(code: "forecast_generated_before_origin", detail: forecast.modelID))
        }
        if let timing = forecast.trajectoryTiming, timing.convention != "unknown" {
            if case .unavailable = TrajectoryTimingResolver.resolve(timing) {
                findings.append(ChronologyFinding(code: "experimental_timing_misaligned", detail: forecast.modelID))
            }
        }
        return findings
    }

    private static func quantileFindings(_ forecast: ArchiveExperimentalForecast) -> [ChronologyFinding] {
        let keys = forecast.quantiles.keys.sorted {
            (Double($0) ?? -1) < (Double($1) ?? -1)
        }
        var seen: Set<String> = []
        for key in keys {
            guard seen.insert(key).inserted else {
                return [ChronologyFinding(code: "quantile_duplicate", detail: forecast.modelID)]
            }
            guard let probability = Double(key), probability.isFinite, probability > 0, probability < 1 else {
                return [ChronologyFinding(code: "quantile_probability", detail: forecast.modelID)]
            }
        }
        let count = forecast.pointMgDl.count
        guard count > 0, keys.count >= 2 else { return [] }
        for index in 0..<count {
            var previous: Double?
            for key in keys {
                guard let values = forecast.quantiles[key], index < values.count else { continue }
                let value = values[index]
                guard value.isFinite else {
                    return [ChronologyFinding(code: "quantile_non_finite", detail: forecast.modelID)]
                }
                if let previous, value < previous {
                    return [ChronologyFinding(code: "quantile_not_monotonic", detail: forecast.modelID)]
                }
                previous = value
            }
        }
        return []
    }
}
