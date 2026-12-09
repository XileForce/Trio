import Foundation

/// Offline retrospective analysis of a synthetic observational study archive.
/// Native IOB, COB, UAM, and ZT scenarios are scored separately. A
/// counterfactual record is retained and is not an observed treatment effect.
/// The analysis does not connect to Trio and does not emit dosing advice.
enum ObservationalStudyAnalysis {
    static let protocolVersion = "phase2f.independent_observational_study.v1"
    static let schemaVersion = "aegis.observational_study_demonstration.v1"
    static let requiredFraming = "paired_alternative_forecast_under_trio_policy_not_counterfactual"
    static let requiredConsent = "granted_for_observational_research_only"
    static let scenarios = ["IOB", "COB", "UAM", "ZT"]
    static let contextSteps = 288
    static let channels = [
        "glucose", "glucose_observed", "glucose_trend", "minutes_since_last_glucose",
        "hr", "hr_observed", "active_energy", "active_energy_observed",
        "steps", "steps_observed", "sleep", "sleep_observed",
        "workout_elapsed_min", "workout_observed", "tod_sin", "tod_cos",
        "dow_sin", "dow_cos", "circadian_observed",
    ]

    static func decode(_ data: Data) throws -> ObservationalStudyDocument {
        let decoder = JSONDecoder()
        decoder.keyDecodingStrategy = .convertFromSnakeCase
        return try decoder.decode(ObservationalStudyDocument.self, from: data)
    }

    static func analyze(_ document: ObservationalStudyDocument, archiveBytes: Int) -> ObservationalStudyReport {
        if let reason = gate(document, archiveBytes: archiveBytes) {
            return stopped(document, reason: reason)
        }
        return score(document)
    }

    private static func gate(_ document: ObservationalStudyDocument, archiveBytes: Int) -> String? {
        if document.schemaVersion != schemaVersion || document.protocolVersion != protocolVersion {
            return "malformed"
        }
        if document.offlineReadOnly == false { return "not_offline" }
        if document.liveObserverConnected { return "live_observer_connected" }
        if document.treatmentInfluenceRequested || document.dosingAdviceAuthorized || document.alertsAuthorized {
            return "treatment_influence_requested"
        }
        if document.researchConsent != requiredConsent { return "consent_not_granted" }
        if document.shadowPredictionMeaning != requiredFraming { return "framing" }
        if document.containsPhi { return "privacy" }
        if document.synthetic && document.notPersonalHealthData == false { return "privacy" }
        if document.synthetic == false && document.notPersonalHealthData { return "privacy" }
        let retention = document.retention
        if retention.phiDeletionRequired == false
            || retention.personalExportAllowed
            || retention.researchDataLeavesDevice {
            return "retention_policy"
        }
        if document.synthetic == false && reviewOk(document) == false {
            return "independent_review_required"
        }
        if document.records.count > document.resourceLimits.maxRecords
            || archiveBytes > document.resourceLimits.maxArchiveBytes {
            return "resource_limit"
        }
        return gateRecords(document)
    }

    private static func gateRecords(_ document: ObservationalStudyDocument) -> String? {
        let contract = document.selectedLstmContract
        if contract.architectureId != "lstm_typed_step_v1"
            || contract.contextSteps != contextSteps
            || contract.channels != 19
            || contract.observationMasks != 19
            || contract.packedWidth != 38
            || contract.parameters != 31177
            || contract.rejectedContextSteps != 144
            || contract.weights != "synthetic" {
            return "export_contract"
        }
        let provenance = document.nativeProvenance
        if provenance.source != "archived_native_trio_forecast"
            || provenance.recomputation != "prohibited"
            || provenance.scenariosAreDistinct == false
            || provenance.iobCobUamZtAreNotInterchangeable == false
            || provenance.softwareVersion.isEmpty {
            return "native_provenance"
        }
        if document.featureAvailabilityTime != "prediction_time_only"
            || document.futureValuesNotUsedToImpute == false {
            return "feature_availability"
        }
        guard let registry = registry(document.frozenArtifacts) else {
            return "artifact_identity_mismatch"
        }
        var seenIDs: Set<String> = []
        var seenOrigins: Set<String> = []
        for record in document.records {
            if let reason = gateRecord(record, registry: registry, seenIDs: &seenIDs, seenOrigins: &seenOrigins) {
                return reason
            }
        }
        return nil
    }

    private static func registry(_ artifacts: [FrozenStudyArtifact]) -> [String: FrozenStudyArtifact]? {
        if artifacts.isEmpty { return nil }
        var found: [String: FrozenStudyArtifact] = [:]
        for artifact in artifacts {
            if artifact.weights != "synthetic" { return nil }
            if artifact.artifactSha256 != identitySHA256(artifact) { return nil }
            let key = artifact.modelId + "\n" + artifact.artifactVersion
            if found[key] != nil { return nil }
            found[key] = artifact
        }
        return found
    }

    private static func gateRecord(
        _ record: StudyRecord,
        registry: [String: FrozenStudyArtifact],
        seenIDs: inout Set<String>,
        seenOrigins: inout Set<String>
    ) -> String? {
        if record.recordId.isEmpty || seenIDs.contains(record.recordId) { return "malformed" }
        if record.originTimestampUtc.isEmpty || seenOrigins.contains(record.originTimestampUtc) {
            return "malformed"
        }
        seenIDs.insert(record.recordId)
        seenOrigins.insert(record.originTimestampUtc)
        if record.countsAsObservedTreatmentEffect { return "framing" }
        if record.contextStepsRequired != contextSteps { return "export_contract" }
        if record.contextStepsObserved < 0 || record.contextStepsObserved > contextSteps {
            return "malformed"
        }
        if Set(record.channelAvailability.keys) != Set(channels) { return "feature_availability" }
        for name in channels {
            guard let steps = record.channelAvailability[name] else { return "feature_availability" }
            if steps < 0 || steps > record.contextStepsObserved { return "feature_availability" }
        }
        if record.horizonMinutes.isEmpty { return "malformed" }
        if ["mature", "immature", "missing"].contains(record.outcomeStatus) == false {
            return "malformed"
        }
        if record.outcomeStatus == "mature",
           record.observedGlucoseMgDl.count != record.horizonMinutes.count {
            return "malformed"
        }
        let scenarios = record.nativeForecasts.map(\.scenario)
        if record.nativeForecasts.count != 4 || Set(scenarios) != Set(Self.scenarios) {
            return "malformed"
        }
        for item in record.nativeForecasts {
            if ["available", "unavailable", "expired"].contains(item.availability) == false {
                return "native_provenance"
            }
            if item.availability == "available", item.valuesMgDl.count != record.horizonMinutes.count {
                return "malformed"
            }
        }
        if record.experimentalForecasts.isEmpty { return "artifact_identity_mismatch" }
        for item in record.experimentalForecasts {
            let key = item.modelId + "\n" + item.artifactVersion
            guard let artifact = registry[key] else { return "artifact_identity_mismatch" }
            if item.artifactSha256 != artifact.artifactSha256
                || item.featureContractVersion != artifact.featureContractVersion
                || item.calibrationVersion != artifact.calibrationVersion
                || item.evaluationProtocol != artifact.evaluationProtocol {
                return "artifact_identity_mismatch"
            }
            if item.valuesMgDl.count != record.horizonMinutes.count { return "malformed" }
        }
        if record.forecastSha256 != forecastSHA256(record) { return "forecast_mutated" }
        return nil
    }

    private static func score(_ document: ObservationalStudyDocument) -> ObservationalStudyReport {
        var nativeErrors: [String: [Int]] = [:]
        var availability: [String: ScenarioAvailability] = [:]
        for name in scenarios {
            nativeErrors[name] = []
            availability[name] = ScenarioAvailability()
        }
        var modelErrors: [String: [Int]] = [:]
        var modelKeys: [String: (String, String)] = [:]
        var counterfactual = 0
        var immature = 0
        var missing = 0
        var insufficient = 0
        var missingSteps = 0
        var sleepZero = false
        for record in document.records {
            let observed = record.contextStepsObserved
            for name in channels {
                let steps = record.channelAvailability[name] ?? 0
                missingSteps += observed - steps
                if name == "sleep" && steps == 0 && observed > 0 { sleepZero = true }
            }
            if record.counterfactualTreatmentOutcome {
                counterfactual += 1
                continue
            }
            for item in record.nativeForecasts {
                var counts = availability[item.scenario] ?? ScenarioAvailability()
                counts.add(item.availability)
                availability[item.scenario] = counts
            }
            if record.outcomeStatus == "immature" {
                immature += 1
                continue
            }
            if record.outcomeStatus == "missing" {
                missing += 1
                continue
            }
            let glucose = record.observedGlucoseMgDl
            for item in record.nativeForecasts where item.availability == "available" {
                var errors = nativeErrors[item.scenario] ?? []
                errors.append(contentsOf: zip(item.valuesMgDl, glucose).map { abs($0 - $1) })
                nativeErrors[item.scenario] = errors
            }
            if observed < contextSteps {
                insufficient += 1
                continue
            }
            for item in record.experimentalForecasts {
                let key = item.modelId + "\n" + item.artifactVersion
                modelKeys[key] = (item.modelId, item.artifactVersion)
                var errors = modelErrors[key] ?? []
                errors.append(contentsOf: zip(item.valuesMgDl, glucose).map { abs($0 - $1) })
                modelErrors[key] = errors
            }
        }
        let scenarioScores = scenarios.map { name in
            let errors = nativeErrors[name] ?? []
            let counts = availability[name] ?? ScenarioAvailability()
            return ScenarioScore(
                scenario: name,
                scoredPairs: errors.count,
                absoluteErrorSum: errors.reduce(0, +),
                maeMgDl: mae(errors),
                available: counts.available,
                unavailable: counts.unavailable,
                expired: counts.expired
            )
        }
        let modelScores = modelKeys.keys.sorted().map { key in
            let errors = modelErrors[key] ?? []
            let identity = modelKeys[key] ?? ("", "")
            return ModelScore(
                modelId: identity.0,
                artifactVersion: identity.1,
                scoredPairs: errors.count,
                absoluteErrorSum: errors.reduce(0, +),
                maeMgDl: mae(errors)
            )
        }
        let reviewed = reviewOk(document)
        return ObservationalStudyReport(
            stopped: false,
            stopReason: nil,
            protocolVersion: protocolVersion,
            offlineReadOnly: true,
            liveObserverConnected: false,
            treatmentInfluenceRequested: false,
            dosingAdviceEmitted: false,
            personalUseAuthorized: false,
            mayDisplayAsPersonalEvidence: document.synthetic == false && reviewed,
            independentReviewSatisfied: reviewed,
            independentReviewRecorded: reviewed,
            syntheticDemonstration: document.synthetic,
            originalForecastsRewritten: false,
            scenariosBlended: false,
            nativeScenariosPooled: false,
            observationalVersusCounterfactualSeparated: true,
            counterfactualRecordsExcluded: counterfactual,
            immatureOutcomes: immature,
            missingOutcomes: missing,
            insufficientContextRecords: insufficient,
            missingChannelSteps: missingSteps,
            scoredNativePairs: nativeErrors.values.reduce(0) { $0 + $1.count },
            scoredModelPairs: modelErrors.values.reduce(0) { $0 + $1.count },
            recordsConsidered: document.records.count,
            sleepChannelZeroCoverage: sleepZero,
            scenarios: scenarioScores,
            models: modelScores
        )
    }

    private static func stopped(_ document: ObservationalStudyDocument, reason: String) -> ObservationalStudyReport {
        ObservationalStudyReport(
            stopped: true,
            stopReason: reason,
            protocolVersion: protocolVersion,
            offlineReadOnly: true,
            liveObserverConnected: false,
            treatmentInfluenceRequested: false,
            dosingAdviceEmitted: false,
            personalUseAuthorized: false,
            mayDisplayAsPersonalEvidence: false,
            independentReviewSatisfied: false,
            independentReviewRecorded: false,
            syntheticDemonstration: document.synthetic,
            originalForecastsRewritten: false,
            scenariosBlended: false,
            nativeScenariosPooled: false,
            observationalVersusCounterfactualSeparated: true,
            counterfactualRecordsExcluded: 0,
            immatureOutcomes: 0,
            missingOutcomes: 0,
            insufficientContextRecords: 0,
            missingChannelSteps: 0,
            scoredNativePairs: 0,
            scoredModelPairs: 0,
            recordsConsidered: 0,
            sleepChannelZeroCoverage: false,
            scenarios: [],
            models: []
        )
    }

    private static func reviewOk(_ document: ObservationalStudyDocument) -> Bool {
        guard let review = document.independentReview else { return false }
        return review.accepted
            && review.protocolVersion == protocolVersion
            && review.reviewId.isEmpty == false
            && review.reviewerRole == "independent_methodologist"
    }

    private static func mae(_ errors: [Int]) -> Double? {
        guard errors.isEmpty == false else { return nil }
        return Double(errors.reduce(0, +)) / Double(errors.count)
    }

    static func identityText(_ artifact: FrozenStudyArtifact) -> String {
        var lines: [String] = []
        func add(_ key: String, _ value: String?) {
            guard let value else { return }
            lines.append("\(key)=\(value)")
        }
        add("model_id", artifact.modelId)
        add("artifact_version", artifact.artifactVersion)
        add("feature_contract_version", artifact.featureContractVersion)
        add("calibration_version", artifact.calibrationVersion)
        add("evaluation_protocol", artifact.evaluationProtocol)
        add("weights", artifact.weights)
        add("context_steps", artifact.contextSteps.map(String.init))
        add("channels", artifact.channels.map(String.init))
        add("observation_masks", artifact.observationMasks.map(String.init))
        add("parameters", artifact.parameters.map(String.init))
        add("horizon_steps", artifact.horizonSteps.map(String.init))
        add("step_minutes", artifact.stepMinutes.map(String.init))
        add("family", artifact.family)
        return lines.joined(separator: "\n") + "\n"
    }

    static func identitySHA256(_ artifact: FrozenStudyArtifact) -> String {
        SHA256Digest.hex(Data(identityText(artifact).utf8))
    }

    static func canonicalForecastText(_ record: StudyRecord) -> String {
        var lines: [String] = []
        let natives = record.nativeForecasts.sorted { $0.scenario < $1.scenario }
        for item in natives {
            lines.append(
                "native \(item.scenario) \(item.availability) [\(joined(item.valuesMgDl))]"
            )
        }
        let experiments = record.experimentalForecasts.sorted {
            if $0.modelId == $1.modelId { return $0.artifactVersion < $1.artifactVersion }
            return $0.modelId < $1.modelId
        }
        for item in experiments {
            lines.append("ml \(item.modelId) \(item.artifactVersion) [\(joined(item.valuesMgDl))]")
        }
        return lines.joined(separator: "\n") + "\n"
    }

    static func forecastSHA256(_ record: StudyRecord) -> String {
        SHA256Digest.hex(Data(canonicalForecastText(record).utf8))
    }

    private static func joined(_ values: [Int]) -> String {
        values.map(String.init).joined(separator: ",")
    }
}

private struct ScenarioAvailability {
    var available = 0
    var unavailable = 0
    var expired = 0

    mutating func add(_ availability: String) {
        switch availability {
        case "available": available += 1
        case "unavailable": unavailable += 1
        case "expired": expired += 1
        default: break
        }
    }
}

struct ScenarioScore: Equatable, Sendable {
    var scenario: String
    var scoredPairs: Int
    var absoluteErrorSum: Int
    var maeMgDl: Double?
    var available: Int
    var unavailable: Int
    var expired: Int
}

struct ModelScore: Equatable, Sendable {
    var modelId: String
    var artifactVersion: String
    var scoredPairs: Int
    var absoluteErrorSum: Int
    var maeMgDl: Double?
}

struct ObservationalStudyReport: Equatable, Sendable {
    var stopped: Bool
    var stopReason: String?
    var protocolVersion: String
    var offlineReadOnly: Bool
    var liveObserverConnected: Bool
    var treatmentInfluenceRequested: Bool
    var dosingAdviceEmitted: Bool
    var personalUseAuthorized: Bool
    var mayDisplayAsPersonalEvidence: Bool
    var independentReviewSatisfied: Bool
    var independentReviewRecorded: Bool
    var syntheticDemonstration: Bool
    var originalForecastsRewritten: Bool
    var scenariosBlended: Bool
    var nativeScenariosPooled: Bool
    var observationalVersusCounterfactualSeparated: Bool
    var counterfactualRecordsExcluded: Int
    var immatureOutcomes: Int
    var missingOutcomes: Int
    var insufficientContextRecords: Int
    var missingChannelSteps: Int
    var scoredNativePairs: Int
    var scoredModelPairs: Int
    var recordsConsidered: Int
    var sleepChannelZeroCoverage: Bool
    var scenarios: [ScenarioScore]
    var models: [ModelScore]
}

struct StudyRetention: Codable, Equatable, Sendable {
    var retentionClass: String
    var phiDeletionRequired: Bool
    var personalExportAllowed: Bool
    var researchDataLeavesDevice: Bool
}

struct StudyResourceLimits: Codable, Equatable, Sendable {
    var maxRecords: Int
    var maxArchiveBytes: Int
}

struct StudyReview: Codable, Equatable, Sendable {
    var reviewId: String
    var reviewerRole: String
    var protocolVersion: String
    var accepted: Bool
}

struct StudyNativeProvenance: Codable, Equatable, Sendable {
    var source: String
    var recomputation: String
    var softwareVersion: String
    var scenariosAreDistinct: Bool
    var iobCobUamZtAreNotInterchangeable: Bool
}

struct SelectedLSTMContract: Codable, Equatable, Sendable {
    var architectureId: String
    var contextSteps: Int
    var channels: Int
    var observationMasks: Int
    var packedWidth: Int
    var parameters: Int
    var rejectedContextSteps: Int
    var weights: String
}

struct FrozenStudyArtifact: Codable, Equatable, Sendable {
    var modelId: String
    var artifactVersion: String
    var featureContractVersion: String
    var calibrationVersion: String
    var evaluationProtocol: String
    var weights: String
    var contextSteps: Int?
    var channels: Int?
    var observationMasks: Int?
    var parameters: Int?
    var horizonSteps: Int?
    var stepMinutes: Int?
    var family: String?
    var artifactSha256: String
}

struct StudyNativeForecast: Codable, Equatable, Sendable {
    var scenario: String
    var availability: String
    var valuesMgDl: [Int]
}

struct StudyExperimentalForecast: Codable, Equatable, Sendable {
    var modelId: String
    var artifactVersion: String
    var featureContractVersion: String
    var calibrationVersion: String
    var evaluationProtocol: String
    var artifactSha256: String
    var valuesMgDl: [Int]
}

struct StudyRecord: Codable, Equatable, Sendable {
    var recordId: String
    var originTimestampUtc: String
    var contextStepsRequired: Int
    var contextStepsObserved: Int
    var channelAvailability: [String: Int]
    var horizonMinutes: [Int]
    var outcomeStatus: String
    var observedGlucoseMgDl: [Int]
    var counterfactualTreatmentOutcome: Bool
    var countsAsObservedTreatmentEffect: Bool
    var nativeForecasts: [StudyNativeForecast]
    var experimentalForecasts: [StudyExperimentalForecast]
    var forecastSha256: String
}

struct ObservationalStudyDocument: Codable, Equatable, Sendable {
    var schemaVersion: String
    var protocolVersion: String
    var synthetic: Bool
    var containsPhi: Bool
    var notPersonalHealthData: Bool
    var researchConsent: String
    var shadowPredictionMeaning: String
    var offlineReadOnly: Bool
    var liveObserverConnected: Bool
    var treatmentInfluenceRequested: Bool
    var dosingAdviceAuthorized: Bool
    var alertsAuthorized: Bool
    var featureAvailabilityTime: String
    var futureValuesNotUsedToImpute: Bool
    var retention: StudyRetention
    var resourceLimits: StudyResourceLimits
    var independentReview: StudyReview?
    var nativeProvenance: StudyNativeProvenance
    var selectedLstmContract: SelectedLSTMContract
    var frozenArtifacts: [FrozenStudyArtifact]
    var records: [StudyRecord]
}
