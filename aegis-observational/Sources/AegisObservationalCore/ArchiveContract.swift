import Foundation

private struct ExperimentalForecastSlot: Hashable {
    var version: ModelVersionKey
    var originTimestampUTC: String
}

public enum ArchiveContractError: Error, Equatable, Sendable {
    case malformed(String)
    case unsupportedSchema(String)
    case integrityMismatch
    case duplicate(String)
    case chronological(String)
    case missingness(String)
    case unit(String)
    case treatmentCommand(String)
    case unknownValue(String)
}

public enum UTCTimestamp {
    public struct Parts: Equatable, Sendable {
        public var year: Int
        public var month: Int
        public var day: Int
        public var hour: Int
        public var minute: Int
        public var second: Int
        public var fraction: String
    }

    public static func parse(_ value: String) -> Parts? {
        guard value.count >= 20, value.hasSuffix("Z") else { return nil }
        let core = value.dropLast()
        let pieces = core.split(separator: "T", maxSplits: 1, omittingEmptySubsequences: false)
        guard pieces.count == 2 else { return nil }
        let date = pieces[0].split(separator: "-", omittingEmptySubsequences: false)
        guard date.count == 3,
              date[0].count == 4, let year = Int(date[0]),
              date[1].count == 2, let month = Int(date[1]),
              date[2].count == 2, let day = Int(date[2])
        else { return nil }
        let timeAndFraction = pieces[1].split(separator: ".", maxSplits: 1, omittingEmptySubsequences: false)
        let clock = timeAndFraction[0].split(separator: ":", omittingEmptySubsequences: false)
        guard clock.count == 3,
              clock[0].count == 2, let hour = Int(clock[0]),
              clock[1].count == 2, let minute = Int(clock[1]),
              clock[2].count == 2, let second = Int(clock[2])
        else { return nil }
        var fraction = ""
        if timeAndFraction.count == 2 {
            let digits = timeAndFraction[1]
            guard (1...9).contains(digits.count), digits.allSatisfy(\.isNumber) else { return nil }
            fraction = "." + digits
        }
        guard (1...12).contains(month), (1...31).contains(day), (0...23).contains(hour),
              (0...59).contains(minute), (0...60).contains(second)
        else { return nil }
        guard day <= daysInMonth(year: year, month: month) else { return nil }
        return Parts(
            year: year, month: month, day: day,
            hour: hour, minute: minute, second: second, fraction: fraction
        )
    }

    public static func format(_ parts: Parts) -> String {
        String(
            format: "%04d-%02d-%02dT%02d:%02d:%02d%@Z",
            parts.year, parts.month, parts.day, parts.hour, parts.minute, parts.second, parts.fraction
        )
    }

    public static func validate(_ value: String) -> Bool {
        guard let parts = parse(value) else { return false }
        return format(parts) == value
    }

    public static func compare(_ lhs: String, _ rhs: String) -> ComparisonResult? {
        guard let left = parse(lhs), let right = parse(rhs) else { return nil }
        let leftKey = key(left)
        let rightKey = key(right)
        if leftKey < rightKey { return .orderedAscending }
        if leftKey > rightKey { return .orderedDescending }
        return .orderedSame
    }

    public static func fromUnixSeconds(_ seconds: Int64) -> String? {
        let dayLength: Int64 = 86_400
        var days = seconds / dayLength
        var remainder = seconds % dayLength
        if remainder < 0 {
            remainder += dayLength
            days -= 1
        }
        guard let dayCount = Int(exactly: days) else { return nil }
        let civil = civilFromDays(dayCount)
        let parts = Parts(
            year: civil.0,
            month: civil.1,
            day: civil.2,
            hour: Int(remainder / 3600),
            minute: Int((remainder % 3600) / 60),
            second: Int(remainder % 60),
            fraction: ""
        )
        let formatted = format(parts)
        guard validate(formatted) else { return nil }
        return formatted
    }

    public static func unixSeconds(_ value: String) -> Int64? {
        guard let parts = parse(value) else { return nil }
        let days = daysFromCivil(year: parts.year, month: parts.month, day: parts.day)
        return Int64(days) * 86_400 + Int64(parts.hour) * 3_600 + Int64(parts.minute) * 60 + Int64(parts.second)
    }

    public static func addSeconds(_ value: String, seconds: Int) -> String? {
        guard let base = unixSeconds(value) else { return nil }
        return fromUnixSeconds(base + Int64(seconds))
    }

    public static func minutesBetween(_ start: String, _ end: String) -> Int? {
        guard let earlier = unixSeconds(start), let later = unixSeconds(end), later >= earlier else { return nil }
        return Int((later - earlier) / 60)
    }

    public static func calendarDay(_ value: String) -> (Int, Int, Int)? {
        guard let parts = parse(value) else { return nil }
        return (parts.year, parts.month, parts.day)
    }

    public static func addMinutes(_ value: String, minutes: Int) -> String? {
        guard var parts = parse(value) else { return nil }
        var total = parts.hour * 60 + parts.minute + minutes
        var dayDelta = 0
        let dayMinutes = 24 * 60
        if total >= 0 {
            dayDelta = total / dayMinutes
            total = total % dayMinutes
        } else {
            dayDelta = -(((-total) + dayMinutes - 1) / dayMinutes)
            total -= dayDelta * dayMinutes
            while total < 0 {
                total += dayMinutes
                dayDelta -= 1
            }
        }
        parts.hour = total / 60
        parts.minute = total % 60
        let serial = daysFromCivil(year: parts.year, month: parts.month, day: parts.day) + dayDelta
        let civil = civilFromDays(serial)
        parts.year = civil.0
        parts.month = civil.1
        parts.day = civil.2
        let formatted = format(parts)
        guard validate(formatted) else { return nil }
        return formatted
    }

    private static func key(_ parts: Parts) -> (Int, Int, Int, Int, Int, String) {
        let padded = parts.fraction.dropFirst()
        let width = padded.isEmpty ? "0" : String(padded) + String(repeating: "0", count: max(0, 9 - padded.count))
        return (daysFromCivil(year: parts.year, month: parts.month, day: parts.day), parts.hour, parts.minute, parts.second, 0, width)
    }

    private static func daysInMonth(year: Int, month: Int) -> Int {
        switch month {
        case 1, 3, 5, 7, 8, 10, 12: return 31
        case 4, 6, 9, 11: return 30
        case 2: return isLeap(year) ? 29 : 28
        default: return 0
        }
    }

    private static func isLeap(_ year: Int) -> Bool {
        (year % 4 == 0 && year % 100 != 0) || year % 400 == 0
    }

    /// Howard Hinnant's civil-from-days conversion. UTC date arithmetic stays off `Date` and local zones.
    private static func daysFromCivil(year: Int, month: Int, day: Int) -> Int {
        var year = year
        year -= month <= 2 ? 1 : 0
        let era = (year >= 0 ? year : year - 399) / 400
        let yearOfEra = year - era * 400
        let dayOfYear = (153 * (month + (month > 2 ? -3 : 9)) + 2) / 5 + day - 1
        let dayOfEra = yearOfEra * 365 + yearOfEra / 4 - yearOfEra / 100 + dayOfYear
        return era * 146097 + dayOfEra - 719468
    }

    private static func civilFromDays(_ z: Int) -> (Int, Int, Int) {
        let shifted = z + 719468
        let era = (shifted >= 0 ? shifted : shifted - 146096) / 146097
        let dayOfEra = shifted - era * 146097
        let yearOfEra = (dayOfEra - dayOfEra / 1460 + dayOfEra / 36524 - dayOfEra / 146096) / 365
        let year = yearOfEra + era * 400
        let dayOfYear = dayOfEra - (365 * yearOfEra + yearOfEra / 4 - yearOfEra / 100)
        let monthPart = (5 * dayOfYear + 2) / 153
        let day = dayOfYear - (153 * monthPart + 2) / 5 + 1
        let month = monthPart + (monthPart < 10 ? 3 : -9)
        return (year + (month <= 2 ? 1 : 0), month, day)
    }
}

public struct ArchiveSourceProvenance: Codable, Equatable, Sendable {
    public var appVersion: String
    public var controllerVersion: String
    public var deviceClass: String
    public var synthetic: Bool

    public init(appVersion: String, controllerVersion: String, deviceClass: String, synthetic: Bool) {
        self.appVersion = appVersion
        self.controllerVersion = controllerVersion
        self.deviceClass = deviceClass
        self.synthetic = synthetic
    }

    private enum CodingKeys: String, CodingKey {
        case appVersion = "app_version"
        case controllerVersion = "controller_version"
        case deviceClass = "device_class"
        case synthetic
    }
}

public struct ArchiveGlucosePoint: Codable, Equatable, Sendable {
    public var timestampUTC: String
    public var valueMgDl: Double?
    public var status: String

    public init(timestampUTC: String, valueMgDl: Double?, status: String) {
        self.timestampUTC = timestampUTC
        self.valueMgDl = valueMgDl
        self.status = status
    }

    private enum CodingKeys: String, CodingKey {
        case timestampUTC = "timestamp_utc"
        case valueMgDl = "value_mg_dl"
        case status
    }
}

public struct ArchiveNativeForecast: Codable, Equatable, Sendable {
    public var forecastID: String
    public var scenario: String
    public var originTimestampUTC: String
    public var stepMinutes: Int?
    public var valuesMgDl: [Double]
    public var available: Bool
    public var metadata: [String: String]
    public var trajectoryTiming: TrajectoryTiming?

    public init(
        forecastID: String,
        scenario: String,
        originTimestampUTC: String,
        stepMinutes: Int?,
        valuesMgDl: [Double],
        available: Bool,
        metadata: [String: String] = [:],
        trajectoryTiming: TrajectoryTiming? = nil
    ) {
        self.forecastID = forecastID
        self.scenario = scenario
        self.originTimestampUTC = originTimestampUTC
        self.stepMinutes = stepMinutes
        self.valuesMgDl = valuesMgDl
        self.available = available
        self.metadata = metadata
        self.trajectoryTiming = trajectoryTiming
    }

    private enum CodingKeys: String, CodingKey {
        case forecastID = "forecast_id"
        case scenario
        case originTimestampUTC = "origin_timestamp_utc"
        case stepMinutes = "step_minutes"
        case valuesMgDl = "values_mg_dl"
        case available
        case metadata
        case trajectoryTiming = "trajectory_timing"
    }
}

public struct ArchiveExperimentalForecast: Codable, Equatable, Sendable {
    public var modelID: String
    public var artifactVersion: String
    public var featureContractVersion: String
    public var originTimestampUTC: String
    public var generatedAtUTC: String
    public var stepMinutes: Int?
    public var pointMgDl: [Double]
    public var quantiles: [String: [Double]]
    public var eligible: Bool
    public var abstentionReason: String?
    public var resourceMetrics: [String: String]
    public var trajectoryTiming: TrajectoryTiming?
    public var evaluationMode: String?
    public var calibrationVersion: String?

    public init(
        modelID: String,
        artifactVersion: String,
        featureContractVersion: String,
        originTimestampUTC: String,
        generatedAtUTC: String,
        stepMinutes: Int?,
        pointMgDl: [Double],
        quantiles: [String: [Double]] = [:],
        eligible: Bool,
        abstentionReason: String? = nil,
        resourceMetrics: [String: String] = [:],
        trajectoryTiming: TrajectoryTiming? = nil,
        evaluationMode: String? = nil,
        calibrationVersion: String? = nil
    ) {
        self.modelID = modelID
        self.artifactVersion = artifactVersion
        self.featureContractVersion = featureContractVersion
        self.originTimestampUTC = originTimestampUTC
        self.generatedAtUTC = generatedAtUTC
        self.stepMinutes = stepMinutes
        self.pointMgDl = pointMgDl
        self.quantiles = quantiles
        self.eligible = eligible
        self.abstentionReason = abstentionReason
        self.resourceMetrics = resourceMetrics
        self.trajectoryTiming = trajectoryTiming
        self.evaluationMode = evaluationMode
        self.calibrationVersion = calibrationVersion
    }

    private enum CodingKeys: String, CodingKey {
        case modelID = "model_id"
        case artifactVersion = "artifact_version"
        case featureContractVersion = "feature_contract_version"
        case originTimestampUTC = "origin_timestamp_utc"
        case generatedAtUTC = "generated_at_utc"
        case stepMinutes = "step_minutes"
        case pointMgDl = "point_mg_dl"
        case quantiles
        case eligible
        case abstentionReason = "abstention_reason"
        case resourceMetrics = "resource_metrics"
        case trajectoryTiming = "trajectory_timing"
        case evaluationMode = "evaluation_mode"
        case calibrationVersion = "calibration_version"
    }
}

public struct ArchiveRecord: Codable, Equatable, Sendable {
    public var recordID: String
    public var originTimestampUTC: String
    public var availabilityTimestampUTC: String
    public var cgmHistory: [ArchiveGlucosePoint]
    public var nativeForecasts: [ArchiveNativeForecast]
    public var experimentalForecasts: [ArchiveExperimentalForecast]

    public init(
        recordID: String,
        originTimestampUTC: String,
        availabilityTimestampUTC: String,
        cgmHistory: [ArchiveGlucosePoint],
        nativeForecasts: [ArchiveNativeForecast],
        experimentalForecasts: [ArchiveExperimentalForecast]
    ) {
        self.recordID = recordID
        self.originTimestampUTC = originTimestampUTC
        self.availabilityTimestampUTC = availabilityTimestampUTC
        self.cgmHistory = cgmHistory
        self.nativeForecasts = nativeForecasts
        self.experimentalForecasts = experimentalForecasts
    }

    private enum CodingKeys: String, CodingKey {
        case recordID = "record_id"
        case originTimestampUTC = "origin_timestamp_utc"
        case availabilityTimestampUTC = "availability_timestamp_utc"
        case cgmHistory = "cgm_history"
        case nativeForecasts = "native_forecasts"
        case experimentalForecasts = "experimental_forecasts"
    }
}

public struct MaturedObservation: Codable, Equatable, Sendable {
    public var timestampUTC: String
    public var valueMgDl: Double?
    public var status: String

    public init(timestampUTC: String, valueMgDl: Double?, status: String) {
        self.timestampUTC = timestampUTC
        self.valueMgDl = valueMgDl
        self.status = status
    }

    private enum CodingKeys: String, CodingKey {
        case timestampUTC = "timestamp_utc"
        case valueMgDl = "value_mg_dl"
        case status
    }
}

public struct MaturedOutcome: Codable, Equatable, Sendable {
    public var outcomeID: String
    public var recordID: String
    public var linkedAtUTC: String
    public var observations: [MaturedObservation]
    public var maturityStatus: String
    public var treatmentRegimeProvenance: [String: String]
    /// Present when the export stored the regime as a single label rather than a field map.
    public var treatmentRegimeLabel: String?
    public var revisionNumber: Int
    public var recordedAtUTC: String?
    public var retracted: Bool

    public init(
        outcomeID: String,
        recordID: String,
        linkedAtUTC: String,
        observations: [MaturedObservation],
        maturityStatus: String,
        treatmentRegimeProvenance: [String: String] = [:],
        treatmentRegimeLabel: String? = nil,
        revisionNumber: Int = 0,
        recordedAtUTC: String? = nil,
        retracted: Bool = false
    ) {
        self.outcomeID = outcomeID
        self.recordID = recordID
        self.linkedAtUTC = linkedAtUTC
        self.observations = observations
        self.maturityStatus = maturityStatus
        self.treatmentRegimeProvenance = treatmentRegimeProvenance
        self.treatmentRegimeLabel = treatmentRegimeLabel
        self.revisionNumber = revisionNumber
        self.recordedAtUTC = recordedAtUTC
        self.retracted = retracted
    }

    private enum CodingKeys: String, CodingKey {
        case outcomeID = "outcome_id"
        case recordID = "record_id"
        case linkedAtUTC = "linked_at_utc"
        case observations
        case maturityStatus = "maturity_status"
        case treatmentRegimeProvenance = "treatment_regime_provenance"
        case revisionNumber = "revision_number"
        case recordedAtUTC = "recorded_at_utc"
        case retracted
    }

    public init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        outcomeID = try container.decode(String.self, forKey: .outcomeID)
        recordID = try container.decode(String.self, forKey: .recordID)
        linkedAtUTC = try container.decode(String.self, forKey: .linkedAtUTC)
        observations = try container.decode([MaturedObservation].self, forKey: .observations)
        maturityStatus = try container.decode(String.self, forKey: .maturityStatus)
        revisionNumber = try container.decodeIfPresent(Int.self, forKey: .revisionNumber) ?? 0
        recordedAtUTC = try container.decodeIfPresent(String.self, forKey: .recordedAtUTC)
        retracted = try container.decodeIfPresent(Bool.self, forKey: .retracted) ?? false
        if let label = try? container.decode(String.self, forKey: .treatmentRegimeProvenance) {
            treatmentRegimeLabel = label
            treatmentRegimeProvenance = [:]
        } else {
            treatmentRegimeProvenance = try container.decode([String: String].self, forKey: .treatmentRegimeProvenance)
            treatmentRegimeLabel = nil
        }
    }

    public func encode(to encoder: Encoder) throws {
        var container = encoder.container(keyedBy: CodingKeys.self)
        try container.encode(outcomeID, forKey: .outcomeID)
        try container.encode(recordID, forKey: .recordID)
        try container.encode(linkedAtUTC, forKey: .linkedAtUTC)
        try container.encode(observations, forKey: .observations)
        try container.encode(maturityStatus, forKey: .maturityStatus)
        if revisionNumber != 0 {
            try container.encode(revisionNumber, forKey: .revisionNumber)
        }
        if let recordedAtUTC {
            try container.encode(recordedAtUTC, forKey: .recordedAtUTC)
        }
        if retracted {
            try container.encode(retracted, forKey: .retracted)
        }
        if let treatmentRegimeLabel, treatmentRegimeProvenance.isEmpty {
            try container.encode(treatmentRegimeLabel, forKey: .treatmentRegimeProvenance)
        } else {
            try container.encode(treatmentRegimeProvenance, forKey: .treatmentRegimeProvenance)
        }
    }
}

public struct ArchiveRevision: Codable, Equatable, Sendable {
    public var revisionID: String
    public var createdAtUTC: String
    public var summary: String

    public init(revisionID: String, createdAtUTC: String, summary: String) {
        self.revisionID = revisionID
        self.createdAtUTC = createdAtUTC
        self.summary = summary
    }

    private enum CodingKeys: String, CodingKey {
        case revisionID = "revision_id"
        case createdAtUTC = "created_at_utc"
        case summary
    }
}

public struct AegisArchiveV1: Codable, Equatable, Sendable {
    public static let schema = "aegis.archive.v1"
    public var schemaVersion: String
    public var archiveID: String
    public var createdAtUTC: String
    public var sourceProvenance: ArchiveSourceProvenance
    public var records: [ArchiveRecord]
    public var maturedOutcomes: [MaturedOutcome]
    public var revisions: [ArchiveRevision]
    /// Annotation carried beside the hashed contract. It is not part of `integrity_sha256`.
    public var shadowPredictionMeaning: String?
    public var integritySHA256: String

    public init(
        schemaVersion: String = AegisArchiveV1.schema,
        archiveID: String,
        createdAtUTC: String,
        sourceProvenance: ArchiveSourceProvenance,
        records: [ArchiveRecord],
        maturedOutcomes: [MaturedOutcome],
        revisions: [ArchiveRevision] = [],
        shadowPredictionMeaning: String? = nil,
        integritySHA256: String = ""
    ) {
        self.schemaVersion = schemaVersion
        self.archiveID = archiveID
        self.createdAtUTC = createdAtUTC
        self.sourceProvenance = sourceProvenance
        self.records = records
        self.maturedOutcomes = maturedOutcomes
        self.revisions = revisions
        self.shadowPredictionMeaning = shadowPredictionMeaning
        self.integritySHA256 = integritySHA256
    }

    public func sealed() throws -> AegisArchiveV1 {
        try validateStructure()
        var copy = self
        copy.integritySHA256 = ""
        let encoded = try CanonicalJSON.encode(copy)
        copy.integritySHA256 = try Self.integrityDigest(ofJSON: encoded)
        return copy
    }

    public func validate() throws {
        try validateStructure()
        let encoded = try CanonicalJSON.encode(self)
        let actual = try Self.integrityDigest(ofJSON: encoded)
        guard integritySHA256 == actual, integritySHA256.isEmpty == false else {
            throw ArchiveContractError.integrityMismatch
        }
    }

    public static let byteIntegrityCaveat = ArchiveChronology.byteIntegrityCaveat

    public static func decodeValidated(from data: Data) throws -> AegisArchiveV1 {
        if data.count > ResearchResourceLimits.maxArchiveBytes {
            throw ArchiveContractError.malformed("archive_bytes")
        }
        try rejectBannedKeys(in: data)
        let digest = try integrityDigest(ofJSON: data)
        guard let object = try JSONSerialization.jsonObject(with: data) as? [String: Any],
              let claimed = object["integrity_sha256"] as? String,
              claimed == digest,
              claimed.isEmpty == false
        else {
            throw ArchiveContractError.integrityMismatch
        }
        let normalized = try JSONSerialization.data(withJSONObject: normalizeImportedJSON(object))
        let archive: AegisArchiveV1
        do {
            archive = try JSONDecoder().decode(AegisArchiveV1.self, from: normalized)
        } catch let error as ArchiveContractError {
            throw error
        } catch {
            throw ArchiveContractError.malformed("undecodable")
        }
        try archive.validateStructure()
        return archive
    }

    /// SHA-256 of the compact sorted JSON object with `integrity_sha256` and the
    /// unhashed `shadow_prediction_meaning` annotation removed.
    static func integrityDigest(ofJSON data: Data) throws -> String {
        let object: Any
        do {
            object = try JSONSerialization.jsonObject(with: data)
        } catch {
            throw ArchiveContractError.malformed("json")
        }
        guard var root = object as? [String: Any] else {
            throw ArchiveContractError.malformed("json")
        }
        root.removeValue(forKey: "integrity_sha256")
        root.removeValue(forKey: "shadow_prediction_meaning")
        let canonical: String
        do {
            canonical = try PythonCanonicalJSON.renderFoundation(root)
        } catch {
            throw ArchiveContractError.malformed("canonical")
        }
        return SHA256Digest.hex(Data(canonical.utf8))
    }

    public func canonicalData() throws -> Data {
        try CanonicalJSON.encode(self)
    }

    private func validateStructure() throws {
        guard schemaVersion == Self.schema else {
            throw ArchiveContractError.unsupportedSchema(schemaVersion)
        }
        guard archiveID.isEmpty == false else { throw ArchiveContractError.malformed("archive_id") }
        guard UTCTimestamp.validate(createdAtUTC) else { throw ArchiveContractError.malformed("created_at_utc") }
        guard sourceProvenance.appVersion.isEmpty == false,
              sourceProvenance.controllerVersion.isEmpty == false,
              sourceProvenance.deviceClass.isEmpty == false
        else { throw ArchiveContractError.malformed("source_provenance") }

        var recordIDs: Set<String> = []
        var previousOrigin: String?
        for record in records {
            guard record.recordID.isEmpty == false else { throw ArchiveContractError.malformed("record_id") }
            guard recordIDs.insert(record.recordID).inserted else {
                throw ArchiveContractError.duplicate("record_id")
            }
            guard UTCTimestamp.validate(record.originTimestampUTC),
                  UTCTimestamp.validate(record.availabilityTimestampUTC)
            else { throw ArchiveContractError.malformed("record_timestamp") }
            if let previousOrigin {
                guard let order = UTCTimestamp.compare(previousOrigin, record.originTimestampUTC),
                      order != .orderedDescending
                else { throw ArchiveContractError.chronological("records") }
            }
            previousOrigin = record.originTimestampUTC
            try validateGlucose(record.cgmHistory, label: "cgm")
            var forecastIDs: Set<String> = []
            var experimentalSlots: Set<ExperimentalForecastSlot> = []
            for forecast in record.nativeForecasts {
                guard forecast.forecastID.isEmpty == false else {
                    throw ArchiveContractError.malformed("forecast_id")
                }
                guard forecastIDs.insert(forecast.forecastID).inserted else {
                    throw ArchiveContractError.duplicate("forecast_id")
                }
                guard forecast.scenario.isEmpty == false else { throw ArchiveContractError.malformed("scenario") }
                guard UTCTimestamp.validate(forecast.originTimestampUTC) else {
                    throw ArchiveContractError.malformed("forecast_origin")
                }
                try validateSeries(
                    values: forecast.valuesMgDl,
                    available: forecast.available,
                    step: forecast.stepMinutes
                )
                if let stamps = forecast.metadata["timestamps_utc"] {
                    let parts = stamps.split(separator: "|").map(String.init)
                    guard parts.count == forecast.valuesMgDl.count || forecast.available == false else {
                        throw ArchiveContractError.malformed("timestamps_utc")
                    }
                    for stamp in parts where UTCTimestamp.validate(stamp) == false {
                        throw ArchiveContractError.malformed("timestamps_utc")
                    }
                }
            }
            for forecast in record.experimentalForecasts {
                let slot = ExperimentalForecastSlot(
                    version: ModelVersionKey.from(forecast),
                    originTimestampUTC: forecast.originTimestampUTC
                )
                guard experimentalSlots.insert(slot).inserted else {
                    throw ArchiveContractError.duplicate("experimental_forecast")
                }
                guard forecast.modelID.isEmpty == false,
                      forecast.artifactVersion.isEmpty == false,
                      forecast.featureContractVersion.isEmpty == false
                else { throw ArchiveContractError.malformed("experimental_identity") }
                guard UTCTimestamp.validate(forecast.originTimestampUTC),
                      UTCTimestamp.validate(forecast.generatedAtUTC)
                else { throw ArchiveContractError.malformed("experimental_timestamp") }
                if forecast.eligible {
                    guard forecast.abstentionReason == nil else {
                        throw ArchiveContractError.missingness("abstention_on_eligible")
                    }
                    guard forecast.pointMgDl.isEmpty == false, forecast.pointMgDl.allSatisfy(\.isFinite) else {
                        throw ArchiveContractError.malformed("point")
                    }
                    guard let step = forecast.stepMinutes, step > 0 else {
                        throw ArchiveContractError.missingness("step_minutes")
                    }
                } else {
                    guard let reason = forecast.abstentionReason, reason.isEmpty == false else {
                        throw ArchiveContractError.missingness("abstention_reason")
                    }
                }
                for (key, values) in forecast.quantiles {
                    guard Double(key) != nil else { throw ArchiveContractError.malformed("quantile_key") }
                    guard values.allSatisfy(\.isFinite) else { throw ArchiveContractError.malformed("quantile_value") }
                    if forecast.eligible {
                        guard values.count == forecast.pointMgDl.count else {
                            throw ArchiveContractError.malformed("quantile_length")
                        }
                    }
                }
            }
        }

        var outcomeIDs: Set<String> = []
        for outcome in maturedOutcomes {
            guard outcomeIDs.insert(outcome.outcomeID).inserted else {
                throw ArchiveContractError.duplicate("outcome_id")
            }
            guard recordIDs.contains(outcome.recordID) else {
                throw ArchiveContractError.malformed("outcome_record")
            }
            guard UTCTimestamp.validate(outcome.linkedAtUTC) else {
                throw ArchiveContractError.malformed("linked_at")
            }
            guard ["pending", "mature", "matured", "incomplete", "unknown"].contains(outcome.maturityStatus) else {
                throw ArchiveContractError.unknownValue("maturity_status")
            }
            try validateGlucose(
                outcome.observations.map {
                    ArchiveGlucosePoint(timestampUTC: $0.timestampUTC, valueMgDl: $0.valueMgDl, status: $0.status)
                },
                label: "outcome"
            )
        }
        var revisionIDs: Set<String> = []
        var previousRevision: String?
        for revision in revisions {
            guard revisionIDs.insert(revision.revisionID).inserted else {
                throw ArchiveContractError.duplicate("revision_id")
            }
            guard UTCTimestamp.validate(revision.createdAtUTC), revision.summary.isEmpty == false else {
                throw ArchiveContractError.malformed("revision")
            }
            if let previousRevision {
                guard let order = UTCTimestamp.compare(previousRevision, revision.createdAtUTC),
                      order != .orderedDescending
                else { throw ArchiveContractError.chronological("revisions") }
            }
            previousRevision = revision.createdAtUTC
        }
    }

    private func validateGlucose(_ points: [ArchiveGlucosePoint], label: String) throws {
        let allowed = ["ok", "missing", "unknown", "invalid", "unavailable", "expired"]
        var previous: String?
        var seen: Set<String> = []
        for point in points {
            guard allowed.contains(point.status) else {
                throw ArchiveContractError.unknownValue(label + "_status")
            }
            guard UTCTimestamp.validate(point.timestampUTC) else {
                throw ArchiveContractError.malformed(label + "_timestamp")
            }
            if let previous {
                guard let order = UTCTimestamp.compare(previous, point.timestampUTC), order == .orderedAscending else {
                    throw ArchiveContractError.chronological(label)
                }
            }
            previous = point.timestampUTC
            let identity = point.timestampUTC + "|" + point.status + "|" + String(describing: point.valueMgDl)
            guard seen.insert(identity).inserted else { throw ArchiveContractError.duplicate(label) }
            switch point.status {
            case "ok":
                guard let value = point.valueMgDl, value.isFinite else {
                    throw ArchiveContractError.missingness(label + "_value")
                }
            default:
                if point.valueMgDl != nil {
                    throw ArchiveContractError.unknownValue(label + "_status_carries_value")
                }
            }
        }
    }

    private func validateSeries(values: [Double], available: Bool, step: Int?) throws {
        if available {
            guard let step, step > 0 else { throw ArchiveContractError.missingness("step_minutes") }
            guard values.isEmpty == false, values.allSatisfy(\.isFinite) else {
                throw ArchiveContractError.malformed("forecast_values")
            }
        } else if let step, step <= 0 {
            throw ArchiveContractError.malformed("step_minutes")
        }
    }

    private static let bannedKeys: Set<String> = [
        "recommendedBolusUnits",
        "recommended_bolus",
        "recommended_bolus_units",
        "deliver_bolus",
        "enact",
        "temp_basal",
        "set_temp_basal",
        "dose",
        "dose_units",
        "bolus",
        "value_mmol",
        "value_mmol_l",
    ]

    private static func rejectBannedKeys(in data: Data) throws {
        let object: Any
        do {
            object = try JSONSerialization.jsonObject(with: data)
        } catch {
            throw ArchiveContractError.malformed("json")
        }
        try walk(object)
    }

    private static func walk(_ value: Any) throws {
        if let dictionary = value as? [String: Any] {
            for (key, child) in dictionary {
                if bannedKeys.contains(key) {
                    throw ArchiveContractError.treatmentCommand(key)
                }
                if key == "unit", let unit = child as? String, unit.lowercased().contains("mmol") {
                    throw ArchiveContractError.unit(unit)
                }
                try walk(child)
            }
        } else if let array = value as? [Any] {
            for child in array { try walk(child) }
        }
    }

    private enum CodingKeys: String, CodingKey {
        case schemaVersion = "schema_version"
        case archiveID = "archive_id"
        case createdAtUTC = "created_at_utc"
        case sourceProvenance = "source_provenance"
        case records
        case maturedOutcomes = "matured_outcomes"
        case revisions
        case shadowPredictionMeaning = "shadow_prediction_meaning"
        case integritySHA256 = "integrity_sha256"
    }

    private static let timestampKeys: Set<String> = [
        "created_at_utc",
        "origin_timestamp_utc",
        "availability_timestamp_utc",
        "timestamp_utc",
        "generated_at_utc",
        "linked_at_utc",
    ]

    private static func normalizeImportedJSON(_ value: Any) -> Any {
        if let dictionary = value as? [String: Any] {
            var copy: [String: Any] = [:]
            for (key, child) in dictionary {
                if key == "resource_metrics", let metrics = child as? [String: Any] {
                    copy[key] = metrics.mapValues { metricText($0) }
                } else if timestampKeys.contains(key), let seconds = unixSeconds(child) {
                    copy[key] = UTCTimestamp.fromUnixSeconds(seconds) ?? child
                } else {
                    copy[key] = normalizeImportedJSON(child)
                }
            }
            return copy
        }
        if let array = value as? [Any] {
            return array.map { normalizeImportedJSON($0) }
        }
        return value
    }

    private static func unixSeconds(_ value: Any) -> Int64? {
        guard let number = value as? NSNumber else { return nil }
        let type = String(cString: number.objCType)
        guard type != "d", type != "f", type != "c", type != "B" else { return nil }
        return number.int64Value
    }

    private static func metricText(_ value: Any) -> Any {
        guard let number = value as? NSNumber else { return value }
        let type = String(cString: number.objCType)
        if type == "c" || type == "B" {
            return number.boolValue ? "true" : "false"
        }
        if type == "d" || type == "f" {
            return String(number.doubleValue)
        }
        return String(number.int64Value)
    }
}
