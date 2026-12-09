import Foundation

public enum ResearchEpochRole: String, Equatable, Sendable {
    case training
    case independentEvaluation = "independent_evaluation"
}

public enum MultiEpochArchiveError: Error, Equatable, Sendable {
    case malformed(String)
    case framing(String)
    case periodOverlap(String)
    case forecastMutated(String)
    case outcomeAttachedToForecastBody(String)
    case versionLeak(String)
    case duplicatedEvidence(String)
    case chronology(String)
    case notOffline(String)
}

/// One chronological research epoch, stored twice: forecasts alone, then the same
/// forecast records with matured outcomes linked beside them.
public struct EpochArchivePair: Equatable, Sendable {
    public var epochID: String
    public var role: ResearchEpochRole
    public var periodStartUTC: String
    public var periodEndUTC: String
    public var storedForecasts: AegisArchiveV1
    public var withLinkedOutcomes: AegisArchiveV1

    public init(
        epochID: String,
        role: ResearchEpochRole,
        periodStartUTC: String,
        periodEndUTC: String,
        storedForecasts: AegisArchiveV1,
        withLinkedOutcomes: AegisArchiveV1
    ) {
        self.epochID = epochID
        self.role = role
        self.periodStartUTC = periodStartUTC
        self.periodEndUTC = periodEndUTC
        self.storedForecasts = storedForecasts
        self.withLinkedOutcomes = withLinkedOutcomes
    }
}

public struct EpochRetrospectiveView: Equatable, Sendable {
    public var epochID: String
    public var role: ResearchEpochRole
    public var periodStartUTC: String
    public var periodEndUTC: String
    public var forecastRecordSHA256: String
    public var linkedRecordSHA256: String
    public var framing: String
    public var chart: ForecastComparisonChartModel
    public var dashboard: HistoricalPerformanceDashboard
    public var completedOutcomeIDs: [String]
    public var excludedRevisionOutcomeIDs: [String]
    public var completedObservationCount: Int
    public var comparedPairs: Int
    public var offlineReadOnly: Bool

    public init(
        epochID: String,
        role: ResearchEpochRole,
        periodStartUTC: String,
        periodEndUTC: String,
        forecastRecordSHA256: String,
        linkedRecordSHA256: String,
        framing: String,
        chart: ForecastComparisonChartModel,
        dashboard: HistoricalPerformanceDashboard,
        completedOutcomeIDs: [String],
        excludedRevisionOutcomeIDs: [String],
        completedObservationCount: Int,
        comparedPairs: Int,
        offlineReadOnly: Bool
    ) {
        self.epochID = epochID
        self.role = role
        self.periodStartUTC = periodStartUTC
        self.periodEndUTC = periodEndUTC
        self.forecastRecordSHA256 = forecastRecordSHA256
        self.linkedRecordSHA256 = linkedRecordSHA256
        self.framing = framing
        self.chart = chart
        self.dashboard = dashboard
        self.completedOutcomeIDs = completedOutcomeIDs
        self.excludedRevisionOutcomeIDs = excludedRevisionOutcomeIDs
        self.completedObservationCount = completedObservationCount
        self.comparedPairs = comparedPairs
        self.offlineReadOnly = offlineReadOnly
    }
}

/// Offline retrospective state for several sealed synthetic epochs.
/// Each epoch keeps its own chart and dashboard. Evidence is not pooled.
public struct MultiEpochRetrospectiveState: Equatable, Sendable {
    public static let requiredFraming = "paired_alternative_forecast_under_trio_policy_not_counterfactual"

    public var epochs: [EpochRetrospectiveView]
    public var offlineReadOnly: Bool
    public var liveOverlayAuthorized: Bool
    public var dosingAdviceAuthorized: Bool
    public var readsLiveObserver: Bool
    public var activeDeviceInstallationAuthorized: Bool
    public var poolsEvidenceAcrossEpochs: Bool
    public var periodsDisjoint: Bool
    public var forecastsImmutable: Bool
    public var outcomesLinkedSeparately: Bool
    public var modelVersionsIsolated: Bool
    public var revisionsDoNotDuplicateEvidence: Bool
    public var framingIsNonCounterfactual: Bool

    public init(
        epochs: [EpochRetrospectiveView],
        offlineReadOnly: Bool,
        liveOverlayAuthorized: Bool,
        dosingAdviceAuthorized: Bool,
        readsLiveObserver: Bool,
        activeDeviceInstallationAuthorized: Bool,
        poolsEvidenceAcrossEpochs: Bool,
        periodsDisjoint: Bool,
        forecastsImmutable: Bool,
        outcomesLinkedSeparately: Bool,
        modelVersionsIsolated: Bool,
        revisionsDoNotDuplicateEvidence: Bool,
        framingIsNonCounterfactual: Bool
    ) {
        self.epochs = epochs
        self.offlineReadOnly = offlineReadOnly
        self.liveOverlayAuthorized = liveOverlayAuthorized
        self.dosingAdviceAuthorized = dosingAdviceAuthorized
        self.readsLiveObserver = readsLiveObserver
        self.activeDeviceInstallationAuthorized = activeDeviceInstallationAuthorized
        self.poolsEvidenceAcrossEpochs = poolsEvidenceAcrossEpochs
        self.periodsDisjoint = periodsDisjoint
        self.forecastsImmutable = forecastsImmutable
        self.outcomesLinkedSeparately = outcomesLinkedSeparately
        self.modelVersionsIsolated = modelVersionsIsolated
        self.revisionsDoNotDuplicateEvidence = revisionsDoNotDuplicateEvidence
        self.framingIsNonCounterfactual = framingIsNonCounterfactual
    }

    public static func recordSHA256(_ archive: AegisArchiveV1) throws -> String {
        let encoded: Data
        do {
            encoded = try CanonicalJSON.encode(archive.records)
        } catch {
            throw MultiEpochArchiveError.malformed("record_digest")
        }
        return SHA256Digest.hex(encoded)
    }

    /// Accepts sealed synthetic epochs in chronological order.
    /// Forecast records must be byte-identical before and after outcome linking.
    public static func validate(_ epochs: [EpochArchivePair]) throws -> MultiEpochRetrospectiveState {
        guard epochs.count >= 2 else { throw MultiEpochArchiveError.malformed("epoch_count") }
        var seenEpochIDs: Set<String> = []
        var seenRecordIDs: Set<String> = []
        var seenOrigins: Set<String> = []
        var views: [EpochRetrospectiveView] = []
        let roles = Set(epochs.map(\.role))
        guard roles.contains(.training), roles.contains(.independentEvaluation) else {
            throw MultiEpochArchiveError.malformed("epoch_roles")
        }

        for index in epochs.indices {
            let epoch = epochs[index]
            guard seenEpochIDs.insert(epoch.epochID).inserted, epoch.epochID.isEmpty == false else {
                throw MultiEpochArchiveError.malformed("epoch_id")
            }
            guard UTCTimestamp.validate(epoch.periodStartUTC), UTCTimestamp.validate(epoch.periodEndUTC) else {
                throw MultiEpochArchiveError.malformed("period")
            }
            guard let inside = UTCTimestamp.compare(epoch.periodStartUTC, epoch.periodEndUTC),
                  inside != .orderedDescending
            else { throw MultiEpochArchiveError.malformed("period") }
            if index > 0 {
                let previous = epochs[index - 1]
                guard UTCTimestamp.compare(previous.periodEndUTC, epoch.periodStartUTC) == .orderedAscending else {
                    throw MultiEpochArchiveError.periodOverlap(epoch.epochID)
                }
            }
            try validatePair(epoch)
            let completed = ArchiveChronology.completedOutcomes(epoch.withLinkedOutcomes)
            try acceptChronology(epoch.storedForecasts, completed: [], epochID: epoch.epochID)
            try acceptChronology(epoch.withLinkedOutcomes, completed: completed, epochID: epoch.epochID)

            for record in epoch.withLinkedOutcomes.records {
                guard seenRecordIDs.insert(record.recordID).inserted else {
                    throw MultiEpochArchiveError.malformed("duplicate_record_id")
                }
                guard seenOrigins.insert(record.originTimestampUTC).inserted else {
                    throw MultiEpochArchiveError.periodOverlap(record.originTimestampUTC)
                }
                guard contains(record.originTimestampUTC, start: epoch.periodStartUTC, end: epoch.periodEndUTC) else {
                    throw MultiEpochArchiveError.periodOverlap(record.recordID)
                }
                for forecast in record.experimentalForecasts {
                    guard forecast.evaluationMode == epoch.role.rawValue else {
                        throw MultiEpochArchiveError.versionLeak(epoch.epochID)
                    }
                }
            }

            let storedDigest = try recordSHA256(epoch.storedForecasts)
            let linkedDigest = try recordSHA256(epoch.withLinkedOutcomes)
            guard storedDigest == linkedDigest, epoch.storedForecasts.records == epoch.withLinkedOutcomes.records else {
                throw MultiEpochArchiveError.forecastMutated(epoch.epochID)
            }
            guard let createdOrder = UTCTimestamp.compare(
                epoch.storedForecasts.createdAtUTC,
                epoch.withLinkedOutcomes.createdAtUTC
            ), createdOrder != .orderedDescending else {
                throw MultiEpochArchiveError.malformed("link_time")
            }

            let dashboard = HistoricalPerformanceDashboard.build(archive: epoch.withLinkedOutcomes)
            try requireOfflineDashboard(dashboard, framing: Self.requiredFraming, epochID: epoch.epochID)
            let forecastKeys = Set(epoch.withLinkedOutcomes.records.flatMap(\.experimentalForecasts).map(ModelVersionKey.from))
            let rowKeys = Set(dashboard.rows.map(\.versionKey))
            guard forecastKeys == rowKeys, forecastKeys.isEmpty == false else {
                throw MultiEpochArchiveError.versionLeak(epoch.epochID)
            }
            for row in dashboard.rows {
                guard row.versionKey.evaluationProtocol == epoch.role.rawValue else {
                    throw MultiEpochArchiveError.versionLeak(row.versionKey.modelID)
                }
            }
            let completedIDs = Set(completed.map(\.outcomeID))
            let excluded = epoch.withLinkedOutcomes.maturedOutcomes.map(\.outcomeID).filter {
                completedIDs.contains($0) == false
            }.sorted()
            let observationCount = completed.reduce(0) { $0 + $1.observations.count }
            try requireUnduplicatedEvidence(
                archive: epoch.withLinkedOutcomes,
                dashboard: dashboard,
                completed: completed
            )
            let chart = try chart(for: epoch)
            let pairs = dashboard.rows.reduce(0) { partial, row in
                partial + row.horizons.reduce(0) { $0 + $1.comparedPairs }
            }
            views.append(
                EpochRetrospectiveView(
                    epochID: epoch.epochID,
                    role: epoch.role,
                    periodStartUTC: epoch.periodStartUTC,
                    periodEndUTC: epoch.periodEndUTC,
                    forecastRecordSHA256: storedDigest,
                    linkedRecordSHA256: linkedDigest,
                    framing: Self.requiredFraming,
                    chart: chart,
                    dashboard: dashboard,
                    completedOutcomeIDs: completed.map(\.outcomeID),
                    excludedRevisionOutcomeIDs: excluded,
                    completedObservationCount: observationCount,
                    comparedPairs: pairs,
                    offlineReadOnly: true
                )
            )
        }

        return MultiEpochRetrospectiveState(
            epochs: views,
            offlineReadOnly: true,
            liveOverlayAuthorized: false,
            dosingAdviceAuthorized: false,
            readsLiveObserver: false,
            activeDeviceInstallationAuthorized: false,
            poolsEvidenceAcrossEpochs: false,
            periodsDisjoint: true,
            forecastsImmutable: true,
            outcomesLinkedSeparately: true,
            modelVersionsIsolated: true,
            revisionsDoNotDuplicateEvidence: true,
            framingIsNonCounterfactual: true
        )
    }

    private static func validatePair(_ epoch: EpochArchivePair) throws {
        try epoch.storedForecasts.validate()
        try epoch.withLinkedOutcomes.validate()
        guard epoch.storedForecasts.sourceProvenance.synthetic,
              epoch.withLinkedOutcomes.sourceProvenance.synthetic
        else { throw MultiEpochArchiveError.framing(epoch.epochID) }
        guard epoch.storedForecasts.shadowPredictionMeaning == requiredFraming,
              epoch.withLinkedOutcomes.shadowPredictionMeaning == requiredFraming
        else { throw MultiEpochArchiveError.framing(epoch.epochID) }
        guard epoch.storedForecasts.maturedOutcomes.isEmpty else {
            throw MultiEpochArchiveError.outcomeAttachedToForecastBody(epoch.epochID)
        }
        guard epoch.withLinkedOutcomes.maturedOutcomes.contains(where: { $0.maturityStatus == "matured" }) else {
            throw MultiEpochArchiveError.malformed("missing_matured_outcome")
        }
        guard epoch.storedForecasts.records.isEmpty == false else {
            throw MultiEpochArchiveError.malformed("records")
        }
    }

    private static func acceptChronology(
        _ archive: AegisArchiveV1,
        completed: [MaturedOutcome],
        epochID: String
    ) throws {
        let blocking = ArchiveChronology.assess(archive).findings.filter { $0.code != "byte_integrity_only" }
        for finding in blocking {
            switch finding.code {
            case "duplicate_observation":
                guard revisionExplainsDuplicate(finding.detail, archive: archive, completed: completed) else {
                    throw MultiEpochArchiveError.duplicatedEvidence(finding.detail)
                }
            case "retracted_outcome":
                guard completed.contains(where: { $0.outcomeID == finding.detail }) == false else {
                    throw MultiEpochArchiveError.duplicatedEvidence(finding.detail)
                }
            default:
                throw MultiEpochArchiveError.chronology(epochID + ":" + finding.code)
            }
        }
    }

    private static func revisionExplainsDuplicate(
        _ detail: String,
        archive: AegisArchiveV1,
        completed: [MaturedOutcome]
    ) -> Bool {
        let parts = detail.split(separator: "|", maxSplits: 1, omittingEmptySubsequences: false).map(String.init)
        guard parts.count == 2 else { return false }
        let recordID = parts[0]
        let stamp = parts[1]
        let matching = archive.maturedOutcomes.filter { outcome in
            outcome.recordID == recordID && outcome.observations.contains { $0.timestampUTC == stamp }
        }
        let completedForRecord = completed.filter { $0.recordID == recordID }
        guard matching.count >= 2, completedForRecord.count == 1 else { return false }
        let winner = completedForRecord[0]
        guard winner.observations.filter({ $0.timestampUTC == stamp }).count == 1 else { return false }
        for other in matching where other.outcomeID != winner.outcomeID {
            if other.retracted { continue }
            guard other.maturityStatus == "matured", other.revisionNumber < winner.revisionNumber else {
                return false
            }
        }
        return true
    }

    private static func requireUnduplicatedEvidence(
        archive: AegisArchiveV1,
        dashboard: HistoricalPerformanceDashboard,
        completed: [MaturedOutcome]
    ) throws {
        var completedByRecord: [String: Int] = [:]
        for outcome in completed {
            completedByRecord[outcome.recordID, default: 0] += 1
            let stamps = outcome.observations.map(\.timestampUTC)
            guard Set(stamps).count == stamps.count else {
                throw MultiEpochArchiveError.duplicatedEvidence(outcome.outcomeID)
            }
        }
        guard completedByRecord.values.allSatisfy({ $0 == 1 }) else {
            throw MultiEpochArchiveError.duplicatedEvidence("completed_outcome")
        }
        let maturedRecords = Set(archive.maturedOutcomes.filter { $0.maturityStatus == "matured" }.map(\.recordID))
        for recordID in maturedRecords {
            guard completedByRecord[recordID] == 1 else {
                throw MultiEpochArchiveError.duplicatedEvidence(recordID)
            }
            let revisions = archive.maturedOutcomes.filter {
                $0.recordID == recordID && $0.maturityStatus == "matured" && $0.retracted == false
            }
            guard let winner = completed.first(where: { $0.recordID == recordID }),
                  winner.revisionNumber == revisions.map(\.revisionNumber).max()
            else { throw MultiEpochArchiveError.duplicatedEvidence(recordID) }
        }
        for row in dashboard.rows {
            let recordIDs = Set(archive.records.filter { record in
                record.experimentalForecasts.contains { ModelVersionKey.from($0) == row.versionKey }
            }.map(\.recordID))
            let observations = completed.filter { recordIDs.contains($0.recordID) }.reduce(0) {
                $0 + $1.observations.count
            }
            let pairs = row.horizons.reduce(0) { $0 + $1.comparedPairs }
            guard pairs <= observations else {
                throw MultiEpochArchiveError.duplicatedEvidence(row.versionKey.modelID)
            }
        }
    }

    private static func requireOfflineDashboard(
        _ dashboard: HistoricalPerformanceDashboard,
        framing: String,
        epochID: String
    ) throws {
        guard dashboard.offlineReadOnly,
              dashboard.dosingAdviceAuthorized == false,
              dashboard.configuresMLHyperparameters == false,
              dashboard.observationalFraming == framing
        else { throw MultiEpochArchiveError.notOffline(epochID) }
    }

    private static func chart(for epoch: EpochArchivePair) throws -> ForecastComparisonChartModel {
        let archive = epoch.withLinkedOutcomes
        guard let record = archive.records.first,
              let selected = record.experimentalForecasts.first(where: \.eligible)
        else { throw MultiEpochArchiveError.malformed("chart_record") }
        let chart = ForecastComparisonChartModel.build(
            archive: archive,
            exploration: ComparisonExploration(
                originTimestampUTC: record.originTimestampUTC,
                modelID: selected.modelID,
                artifactVersion: selected.artifactVersion
            )
        )
        guard chart.selectedRecordID == record.recordID,
              chart.offlineReadOnly,
              chart.observationalFraming == requiredFraming,
              chart.liveOverlayAuthorized == false,
              chart.alertsAuthorized == false,
              chart.widgetsAuthorized == false,
              chart.liveActivitiesAuthorized == false,
              chart.dosingAdviceAuthorized == false
        else { throw MultiEpochArchiveError.notOffline(epoch.epochID) }
        let available = chart.curves.filter { $0.kind == "aegis_point" && $0.availability == .available }
        guard available.count == 1,
              available[0].points.isEmpty == false,
              available[0].timestampSource == .trajectoryTiming,
              available[0].id.contains(selected.modelID),
              available[0].id.contains(selected.artifactVersion)
        else { throw MultiEpochArchiveError.versionLeak(epoch.epochID) }
        guard let matured = chart.curves.first(where: { $0.kind == "matured" }), matured.points.isEmpty == false else {
            throw MultiEpochArchiveError.malformed("matured_curve")
        }
        let observationCount = ArchiveChronology.completedOutcomes(archive)
            .filter { $0.recordID == record.recordID }
            .reduce(0) { $0 + $1.observations.count }
        guard chart.errorSummary.matchedPairs <= observationCount else {
            throw MultiEpochArchiveError.duplicatedEvidence(epoch.epochID)
        }
        return chart
    }

    private static func contains(_ stamp: String, start: String, end: String) -> Bool {
        guard let lower = UTCTimestamp.compare(start, stamp), let upper = UTCTimestamp.compare(stamp, end) else {
            return false
        }
        return lower != .orderedDescending && upper != .orderedDescending
    }
}
