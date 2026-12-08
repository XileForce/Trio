import Foundation

public enum DataOrigin: String, Codable, Equatable, Sendable {
    case synthetic
    case prerecorded
    case archivedTrioExport = "archived_trio_export"
}

public struct DataProvenance: Codable, Equatable, Sendable {
    public let schemaVersion: String
    public let origin: DataOrigin
    public let producer: String
    public let producerVersion: String
    public let trioSoftwareVersion: FieldPresence<String>
    public let sourceArtifactName: FieldPresence<String>
    public let capturedAtUTC: FieldPresence<Int64>
    /// Module invariant. Always false. A true payload is refused at decode.
    public let livePumpAttached: Bool
    /// Module invariant. Always false. A true payload is refused at decode.
    public let treatmentControlLinked: Bool
    /// Historical description only. Never a live attachment.
    public let archiveDescribesHistoricalPumpUse: FieldPresence<Bool>

    public init(
        origin: DataOrigin,
        producer: String,
        producerVersion: String,
        trioSoftwareVersion: FieldPresence<String>,
        sourceArtifactName: FieldPresence<String>,
        capturedAtUTC: FieldPresence<Int64>,
        archiveDescribesHistoricalPumpUse: FieldPresence<Bool>
    ) {
        self.schemaVersion = ResearchSchema.currentVersion
        self.origin = origin
        self.producer = producer
        self.producerVersion = producerVersion
        self.trioSoftwareVersion = trioSoftwareVersion
        self.sourceArtifactName = sourceArtifactName
        self.capturedAtUTC = capturedAtUTC
        self.livePumpAttached = false
        self.treatmentControlLinked = false
        self.archiveDescribesHistoricalPumpUse = archiveDescribesHistoricalPumpUse
    }

    private enum CodingKeys: String, CodingKey {
        case schemaVersion
        case origin
        case producer
        case producerVersion
        case trioSoftwareVersion
        case sourceArtifactName
        case capturedAtUTC
        case livePumpAttached
        case treatmentControlLinked
        case archiveDescribesHistoricalPumpUse
    }

    public init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        let version = try container.decodeIfPresent(String.self, forKey: .schemaVersion)
        guard version == ResearchSchema.currentVersion else {
            throw SchemaDecodeError.unsupportedSchemaVersion(version ?? "missing")
        }
        guard let origin = try? container.decode(DataOrigin.self, forKey: .origin),
              let producer = try? container.decode(String.self, forKey: .producer),
              let producerVersion = try? container.decode(String.self, forKey: .producerVersion)
        else {
            throw SchemaDecodeError.incompleteProvenance
        }
        if container.contains(.livePumpAttached) {
            guard (try? container.decode(Bool.self, forKey: .livePumpAttached)) == false else {
                throw SchemaDecodeError.livePumpAttachmentRefused
            }
        }
        if container.contains(.treatmentControlLinked) {
            guard (try? container.decode(Bool.self, forKey: .treatmentControlLinked)) == false else {
                throw SchemaDecodeError.treatmentControlLinkageRefused
            }
        }
        self.schemaVersion = ResearchSchema.currentVersion
        self.origin = origin
        self.producer = producer
        self.producerVersion = producerVersion
        self.trioSoftwareVersion = PresenceDecoding.field(String.self, from: container, forKey: .trioSoftwareVersion)
        self.sourceArtifactName = PresenceDecoding.field(String.self, from: container, forKey: .sourceArtifactName)
        self.capturedAtUTC = PresenceDecoding.field(Int64.self, from: container, forKey: .capturedAtUTC)
        self.livePumpAttached = false
        self.treatmentControlLinked = false
        self.archiveDescribesHistoricalPumpUse = PresenceDecoding.field(
            Bool.self,
            from: container,
            forKey: .archiveDescribesHistoricalPumpUse
        )
    }

    public func encode(to encoder: Encoder) throws {
        var container = encoder.container(keyedBy: CodingKeys.self)
        try container.encode(schemaVersion, forKey: .schemaVersion)
        try container.encode(origin, forKey: .origin)
        try container.encode(producer, forKey: .producer)
        try container.encode(producerVersion, forKey: .producerVersion)
        try container.encode(trioSoftwareVersion, forKey: .trioSoftwareVersion)
        try container.encode(sourceArtifactName, forKey: .sourceArtifactName)
        try container.encode(capturedAtUTC, forKey: .capturedAtUTC)
        try container.encode(livePumpAttached, forKey: .livePumpAttached)
        try container.encode(treatmentControlLinked, forKey: .treatmentControlLinked)
        try container.encode(archiveDescribesHistoricalPumpUse, forKey: .archiveDescribesHistoricalPumpUse)
    }
}

public struct CGMSample: Codable, Equatable, Sendable {
    public let timestampUTC: FieldPresence<Int64>
    public let glucoseMgdl: FieldPresence<Int>
    public let direction: FieldPresence<String>
    public let sourceIdentifier: FieldPresence<String>
    public let isManual: FieldPresence<Bool>

    public init(
        timestampUTC: FieldPresence<Int64>,
        glucoseMgdl: FieldPresence<Int>,
        direction: FieldPresence<String>,
        sourceIdentifier: FieldPresence<String>,
        isManual: FieldPresence<Bool>
    ) {
        self.timestampUTC = timestampUTC
        self.glucoseMgdl = glucoseMgdl
        self.direction = direction
        self.sourceIdentifier = sourceIdentifier
        self.isManual = isManual
    }

    private enum CodingKeys: String, CodingKey {
        case timestampUTC, glucoseMgdl, direction, sourceIdentifier, isManual
    }

    public init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        timestampUTC = PresenceDecoding.field(Int64.self, from: container, forKey: .timestampUTC)
        glucoseMgdl = PresenceDecoding.field(Int.self, from: container, forKey: .glucoseMgdl)
        direction = PresenceDecoding.field(String.self, from: container, forKey: .direction)
        sourceIdentifier = PresenceDecoding.field(String.self, from: container, forKey: .sourceIdentifier)
        isManual = PresenceDecoding.field(Bool.self, from: container, forKey: .isManual)
    }

    public func encode(to encoder: Encoder) throws {
        var container = encoder.container(keyedBy: CodingKeys.self)
        try container.encode(timestampUTC, forKey: .timestampUTC)
        try container.encode(glucoseMgdl, forKey: .glucoseMgdl)
        try container.encode(direction, forKey: .direction)
        try container.encode(sourceIdentifier, forKey: .sourceIdentifier)
        try container.encode(isManual, forKey: .isManual)
    }
}

/// Archived insulin that was already confirmed in a source record.
/// The event type string is historical metadata, not a delivery command.
public struct ConfirmedInsulinSample: Codable, Equatable, Sendable {
    public let timestampUTC: FieldPresence<Int64>
    public let archivedEventType: FieldPresence<String>
    public let units: FieldPresence<Double>
    public let durationMinutes: FieldPresence<Int>
    public let sourceIdentifier: FieldPresence<String>

    public init(
        timestampUTC: FieldPresence<Int64>,
        archivedEventType: FieldPresence<String>,
        units: FieldPresence<Double>,
        durationMinutes: FieldPresence<Int>,
        sourceIdentifier: FieldPresence<String>
    ) {
        self.timestampUTC = timestampUTC
        self.archivedEventType = archivedEventType
        self.units = units
        self.durationMinutes = durationMinutes
        self.sourceIdentifier = sourceIdentifier
    }

    private enum CodingKeys: String, CodingKey {
        case timestampUTC, archivedEventType, units, durationMinutes, sourceIdentifier
    }

    public init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        timestampUTC = PresenceDecoding.field(Int64.self, from: container, forKey: .timestampUTC)
        archivedEventType = PresenceDecoding.field(String.self, from: container, forKey: .archivedEventType)
        units = PresenceDecoding.field(Double.self, from: container, forKey: .units)
        durationMinutes = PresenceDecoding.field(Int.self, from: container, forKey: .durationMinutes)
        sourceIdentifier = PresenceDecoding.field(String.self, from: container, forKey: .sourceIdentifier)
    }

    public func encode(to encoder: Encoder) throws {
        var container = encoder.container(keyedBy: CodingKeys.self)
        try container.encode(timestampUTC, forKey: .timestampUTC)
        try container.encode(archivedEventType, forKey: .archivedEventType)
        try container.encode(units, forKey: .units)
        try container.encode(durationMinutes, forKey: .durationMinutes)
        try container.encode(sourceIdentifier, forKey: .sourceIdentifier)
    }
}

public struct IOBEstimate: Codable, Equatable, Sendable {
    public let timestampUTC: FieldPresence<Int64>
    public let iobUnits: FieldPresence<Double>
    public let activity: FieldPresence<Double>
    public let basalIOBUnits: FieldPresence<Double>
    public let bolusIOBUnits: FieldPresence<Double>

    public init(
        timestampUTC: FieldPresence<Int64>,
        iobUnits: FieldPresence<Double>,
        activity: FieldPresence<Double>,
        basalIOBUnits: FieldPresence<Double>,
        bolusIOBUnits: FieldPresence<Double>
    ) {
        self.timestampUTC = timestampUTC
        self.iobUnits = iobUnits
        self.activity = activity
        self.basalIOBUnits = basalIOBUnits
        self.bolusIOBUnits = bolusIOBUnits
    }

    private enum CodingKeys: String, CodingKey {
        case timestampUTC, iobUnits, activity, basalIOBUnits, bolusIOBUnits
    }

    public init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        timestampUTC = PresenceDecoding.field(Int64.self, from: container, forKey: .timestampUTC)
        iobUnits = PresenceDecoding.field(Double.self, from: container, forKey: .iobUnits)
        activity = PresenceDecoding.field(Double.self, from: container, forKey: .activity)
        basalIOBUnits = PresenceDecoding.field(Double.self, from: container, forKey: .basalIOBUnits)
        bolusIOBUnits = PresenceDecoding.field(Double.self, from: container, forKey: .bolusIOBUnits)
    }

    public func encode(to encoder: Encoder) throws {
        var container = encoder.container(keyedBy: CodingKeys.self)
        try container.encode(timestampUTC, forKey: .timestampUTC)
        try container.encode(iobUnits, forKey: .iobUnits)
        try container.encode(activity, forKey: .activity)
        try container.encode(basalIOBUnits, forKey: .basalIOBUnits)
        try container.encode(bolusIOBUnits, forKey: .bolusIOBUnits)
    }
}

public struct COBEstimate: Codable, Equatable, Sendable {
    public let timestampUTC: FieldPresence<Int64>
    public let cobGrams: FieldPresence<Double>

    public init(timestampUTC: FieldPresence<Int64>, cobGrams: FieldPresence<Double>) {
        self.timestampUTC = timestampUTC
        self.cobGrams = cobGrams
    }

    private enum CodingKeys: String, CodingKey {
        case timestampUTC, cobGrams
    }

    public init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        timestampUTC = PresenceDecoding.field(Int64.self, from: container, forKey: .timestampUTC)
        cobGrams = PresenceDecoding.field(Double.self, from: container, forKey: .cobGrams)
    }

    public func encode(to encoder: Encoder) throws {
        var container = encoder.container(keyedBy: CodingKeys.self)
        try container.encode(timestampUTC, forKey: .timestampUTC)
        try container.encode(cobGrams, forKey: .cobGrams)
    }
}

public struct PredictionSeries: Codable, Equatable, Sendable {
    public let kind: FieldPresence<String>
    public let valuesMgdl: FieldPresence<[Int]>

    public init(kind: FieldPresence<String>, valuesMgdl: FieldPresence<[Int]>) {
        self.kind = kind
        self.valuesMgdl = valuesMgdl
    }

    private enum CodingKeys: String, CodingKey {
        case kind, valuesMgdl
    }

    public init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        kind = PresenceDecoding.field(String.self, from: container, forKey: .kind)
        valuesMgdl = PresenceDecoding.field([Int].self, from: container, forKey: .valuesMgdl)
    }

    public func encode(to encoder: Encoder) throws {
        var container = encoder.container(keyedBy: CodingKeys.self)
        try container.encode(kind, forKey: .kind)
        try container.encode(valuesMgdl, forKey: .valuesMgdl)
    }
}

public struct NativePredictionTrajectory: Codable, Equatable, Sendable {
    public let timestampUTC: FieldPresence<Int64>
    public let stepMinutes: FieldPresence<Int>
    public let series: FieldPresence<[PredictionSeries]>

    public init(
        timestampUTC: FieldPresence<Int64>,
        stepMinutes: FieldPresence<Int>,
        series: FieldPresence<[PredictionSeries]>
    ) {
        self.timestampUTC = timestampUTC
        self.stepMinutes = stepMinutes
        self.series = series
    }

    private enum CodingKeys: String, CodingKey {
        case timestampUTC, stepMinutes, series
    }

    public init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        timestampUTC = PresenceDecoding.field(Int64.self, from: container, forKey: .timestampUTC)
        stepMinutes = PresenceDecoding.field(Int.self, from: container, forKey: .stepMinutes)
        series = PresenceDecoding.field([PredictionSeries].self, from: container, forKey: .series)
    }

    public func encode(to encoder: Encoder) throws {
        var container = encoder.container(keyedBy: CodingKeys.self)
        try container.encode(timestampUTC, forKey: .timestampUTC)
        try container.encode(stepMinutes, forKey: .stepMinutes)
        try container.encode(series, forKey: .series)
    }
}

/// Archived algorithm determination metadata. Fields are observations of a past
/// record. This type has no delivery method.
public struct AlgorithmDeterminationRecord: Codable, Equatable, Sendable {
    public let timestampUTC: FieldPresence<Int64>
    public let deliverAtUTC: FieldPresence<Int64>
    public let reason: FieldPresence<String>
    public let enacted: FieldPresence<Bool>
    public let glucoseMgdl: FieldPresence<Double>
    public let iobUnits: FieldPresence<Double>
    public let cobGrams: FieldPresence<Double>
    public let insulinSensitivity: FieldPresence<Double>
    public let sensitivityRatio: FieldPresence<Double>
    public let eventualBGMgdl: FieldPresence<Double>
    public let archivedInsulinRequirementUnits: FieldPresence<Double>
    public let archivedRateUnitsPerHour: FieldPresence<Double>
    public let predictions: FieldPresence<[PredictionSeries]>

    public init(
        timestampUTC: FieldPresence<Int64>,
        deliverAtUTC: FieldPresence<Int64>,
        reason: FieldPresence<String>,
        enacted: FieldPresence<Bool>,
        glucoseMgdl: FieldPresence<Double>,
        iobUnits: FieldPresence<Double>,
        cobGrams: FieldPresence<Double>,
        insulinSensitivity: FieldPresence<Double>,
        sensitivityRatio: FieldPresence<Double>,
        eventualBGMgdl: FieldPresence<Double>,
        archivedInsulinRequirementUnits: FieldPresence<Double>,
        archivedRateUnitsPerHour: FieldPresence<Double>,
        predictions: FieldPresence<[PredictionSeries]>
    ) {
        self.timestampUTC = timestampUTC
        self.deliverAtUTC = deliverAtUTC
        self.reason = reason
        self.enacted = enacted
        self.glucoseMgdl = glucoseMgdl
        self.iobUnits = iobUnits
        self.cobGrams = cobGrams
        self.insulinSensitivity = insulinSensitivity
        self.sensitivityRatio = sensitivityRatio
        self.eventualBGMgdl = eventualBGMgdl
        self.archivedInsulinRequirementUnits = archivedInsulinRequirementUnits
        self.archivedRateUnitsPerHour = archivedRateUnitsPerHour
        self.predictions = predictions
    }

    private enum CodingKeys: String, CodingKey {
        case timestampUTC
        case deliverAtUTC
        case reason
        case enacted
        case glucoseMgdl
        case iobUnits
        case cobGrams
        case insulinSensitivity
        case sensitivityRatio
        case eventualBGMgdl
        case archivedInsulinRequirementUnits
        case archivedRateUnitsPerHour
        case predictions
    }

    public init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        timestampUTC = PresenceDecoding.field(Int64.self, from: container, forKey: .timestampUTC)
        deliverAtUTC = PresenceDecoding.field(Int64.self, from: container, forKey: .deliverAtUTC)
        reason = PresenceDecoding.field(String.self, from: container, forKey: .reason)
        enacted = PresenceDecoding.field(Bool.self, from: container, forKey: .enacted)
        glucoseMgdl = PresenceDecoding.field(Double.self, from: container, forKey: .glucoseMgdl)
        iobUnits = PresenceDecoding.field(Double.self, from: container, forKey: .iobUnits)
        cobGrams = PresenceDecoding.field(Double.self, from: container, forKey: .cobGrams)
        insulinSensitivity = PresenceDecoding.field(Double.self, from: container, forKey: .insulinSensitivity)
        sensitivityRatio = PresenceDecoding.field(Double.self, from: container, forKey: .sensitivityRatio)
        eventualBGMgdl = PresenceDecoding.field(Double.self, from: container, forKey: .eventualBGMgdl)
        archivedInsulinRequirementUnits = PresenceDecoding.field(
            Double.self,
            from: container,
            forKey: .archivedInsulinRequirementUnits
        )
        archivedRateUnitsPerHour = PresenceDecoding.field(
            Double.self,
            from: container,
            forKey: .archivedRateUnitsPerHour
        )
        predictions = PresenceDecoding.field([PredictionSeries].self, from: container, forKey: .predictions)
    }

    public func encode(to encoder: Encoder) throws {
        var container = encoder.container(keyedBy: CodingKeys.self)
        try container.encode(timestampUTC, forKey: .timestampUTC)
        try container.encode(deliverAtUTC, forKey: .deliverAtUTC)
        try container.encode(reason, forKey: .reason)
        try container.encode(enacted, forKey: .enacted)
        try container.encode(glucoseMgdl, forKey: .glucoseMgdl)
        try container.encode(iobUnits, forKey: .iobUnits)
        try container.encode(cobGrams, forKey: .cobGrams)
        try container.encode(insulinSensitivity, forKey: .insulinSensitivity)
        try container.encode(sensitivityRatio, forKey: .sensitivityRatio)
        try container.encode(eventualBGMgdl, forKey: .eventualBGMgdl)
        try container.encode(archivedInsulinRequirementUnits, forKey: .archivedInsulinRequirementUnits)
        try container.encode(archivedRateUnitsPerHour, forKey: .archivedRateUnitsPerHour)
        try container.encode(predictions, forKey: .predictions)
    }
}

public struct SensitivityCalculation: Codable, Equatable, Sendable {
    public let timestampUTC: FieldPresence<Int64>
    public let ratio: FieldPresence<Double>
    public let newISFMgdlPerUnit: FieldPresence<Double>
    public let error: FieldPresence<String>

    public init(
        timestampUTC: FieldPresence<Int64>,
        ratio: FieldPresence<Double>,
        newISFMgdlPerUnit: FieldPresence<Double>,
        error: FieldPresence<String>
    ) {
        self.timestampUTC = timestampUTC
        self.ratio = ratio
        self.newISFMgdlPerUnit = newISFMgdlPerUnit
        self.error = error
    }

    private enum CodingKeys: String, CodingKey {
        case timestampUTC, ratio, newISFMgdlPerUnit, error
    }

    public init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        timestampUTC = PresenceDecoding.field(Int64.self, from: container, forKey: .timestampUTC)
        ratio = PresenceDecoding.field(Double.self, from: container, forKey: .ratio)
        newISFMgdlPerUnit = PresenceDecoding.field(Double.self, from: container, forKey: .newISFMgdlPerUnit)
        error = PresenceDecoding.field(String.self, from: container, forKey: .error)
    }

    public func encode(to encoder: Encoder) throws {
        var container = encoder.container(keyedBy: CodingKeys.self)
        try container.encode(timestampUTC, forKey: .timestampUTC)
        try container.encode(ratio, forKey: .ratio)
        try container.encode(newISFMgdlPerUnit, forKey: .newISFMgdlPerUnit)
        try container.encode(error, forKey: .error)
    }
}

public struct TimestampedQuantity: Codable, Equatable, Sendable {
    public let timestampUTC: FieldPresence<Int64>
    public let value: FieldPresence<Double>
    public let unit: FieldPresence<String>

    public init(
        timestampUTC: FieldPresence<Int64>,
        value: FieldPresence<Double>,
        unit: FieldPresence<String>
    ) {
        self.timestampUTC = timestampUTC
        self.value = value
        self.unit = unit
    }

    private enum CodingKeys: String, CodingKey {
        case timestampUTC, value, unit
    }

    public init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        timestampUTC = PresenceDecoding.field(Int64.self, from: container, forKey: .timestampUTC)
        value = PresenceDecoding.field(Double.self, from: container, forKey: .value)
        unit = PresenceDecoding.field(String.self, from: container, forKey: .unit)
    }

    public func encode(to encoder: Encoder) throws {
        var container = encoder.container(keyedBy: CodingKeys.self)
        try container.encode(timestampUTC, forKey: .timestampUTC)
        try container.encode(value, forKey: .value)
        try container.encode(unit, forKey: .unit)
    }
}

public struct WearableInterval: Codable, Equatable, Sendable {
    public let startUTC: FieldPresence<Int64>
    public let endUTC: FieldPresence<Int64>
    public let label: FieldPresence<String>

    public init(
        startUTC: FieldPresence<Int64>,
        endUTC: FieldPresence<Int64>,
        label: FieldPresence<String>
    ) {
        self.startUTC = startUTC
        self.endUTC = endUTC
        self.label = label
    }

    private enum CodingKeys: String, CodingKey {
        case startUTC, endUTC, label
    }

    public init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        startUTC = PresenceDecoding.field(Int64.self, from: container, forKey: .startUTC)
        endUTC = PresenceDecoding.field(Int64.self, from: container, forKey: .endUTC)
        label = PresenceDecoding.field(String.self, from: container, forKey: .label)
    }

    public func encode(to encoder: Encoder) throws {
        var container = encoder.container(keyedBy: CodingKeys.self)
        try container.encode(startUTC, forKey: .startUTC)
        try container.encode(endUTC, forKey: .endUTC)
        try container.encode(label, forKey: .label)
    }
}

/// Supplementary read-only context. Heart rate, exercise, activity, and sleep
/// are independently consented and are never required for a record to be valid.
public struct WearableContext: Codable, Equatable, Sendable {
    public let heartRateBPM: FieldPresence<[TimestampedQuantity]>
    public let exercise: FieldPresence<[WearableInterval]>
    public let activity: FieldPresence<[TimestampedQuantity]>
    public let sleep: FieldPresence<[WearableInterval]>

    public init(
        heartRateBPM: FieldPresence<[TimestampedQuantity]>,
        exercise: FieldPresence<[WearableInterval]>,
        activity: FieldPresence<[TimestampedQuantity]>,
        sleep: FieldPresence<[WearableInterval]>
    ) {
        self.heartRateBPM = heartRateBPM
        self.exercise = exercise
        self.activity = activity
        self.sleep = sleep
    }

    private enum CodingKeys: String, CodingKey {
        case heartRateBPM, exercise, activity, sleep
    }

    public init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        heartRateBPM = PresenceDecoding.field([TimestampedQuantity].self, from: container, forKey: .heartRateBPM)
        exercise = PresenceDecoding.field([WearableInterval].self, from: container, forKey: .exercise)
        activity = PresenceDecoding.field([TimestampedQuantity].self, from: container, forKey: .activity)
        sleep = PresenceDecoding.field([WearableInterval].self, from: container, forKey: .sleep)
    }

    public func encode(to encoder: Encoder) throws {
        var container = encoder.container(keyedBy: CodingKeys.self)
        try container.encode(heartRateBPM, forKey: .heartRateBPM)
        try container.encode(exercise, forKey: .exercise)
        try container.encode(activity, forKey: .activity)
        try container.encode(sleep, forKey: .sleep)
    }
}

public struct ObservationalResearchRecord: Codable, Equatable, Sendable {
    public let schemaVersion: String
    public let recordID: String
    public let archivedAtUTC: Int64
    public let provenance: DataProvenance
    public let cgmHistory: FieldPresence<[CGMSample]>
    public let confirmedInsulinHistory: FieldPresence<[ConfirmedInsulinSample]>
    public let iobEstimates: FieldPresence<[IOBEstimate]>
    public let cobEstimates: FieldPresence<[COBEstimate]>
    public let nativePredictionTrajectories: FieldPresence<[NativePredictionTrajectory]>
    public let algorithmDeterminations: FieldPresence<[AlgorithmDeterminationRecord]>
    public let sensitivityCalculations: FieldPresence<[SensitivityCalculation]>
    public let wearableContext: FieldPresence<WearableContext>

    public init(
        recordID: String,
        archivedAtUTC: Int64,
        provenance: DataProvenance,
        cgmHistory: FieldPresence<[CGMSample]>,
        confirmedInsulinHistory: FieldPresence<[ConfirmedInsulinSample]>,
        iobEstimates: FieldPresence<[IOBEstimate]>,
        cobEstimates: FieldPresence<[COBEstimate]>,
        nativePredictionTrajectories: FieldPresence<[NativePredictionTrajectory]>,
        algorithmDeterminations: FieldPresence<[AlgorithmDeterminationRecord]>,
        sensitivityCalculations: FieldPresence<[SensitivityCalculation]>,
        wearableContext: FieldPresence<WearableContext>
    ) {
        self.schemaVersion = ResearchSchema.currentVersion
        self.recordID = recordID
        self.archivedAtUTC = archivedAtUTC
        self.provenance = provenance
        self.cgmHistory = cgmHistory
        self.confirmedInsulinHistory = confirmedInsulinHistory
        self.iobEstimates = iobEstimates
        self.cobEstimates = cobEstimates
        self.nativePredictionTrajectories = nativePredictionTrajectories
        self.algorithmDeterminations = algorithmDeterminations
        self.sensitivityCalculations = sensitivityCalculations
        self.wearableContext = wearableContext
    }

    public func withholdingWearableContext() -> ObservationalResearchRecord {
        let wearable: FieldPresence<WearableContext>
        if case .known = wearableContext {
            wearable = .withheld
        } else {
            wearable = wearableContext
        }
        return ObservationalResearchRecord(
            recordID: recordID,
            archivedAtUTC: archivedAtUTC,
            provenance: provenance,
            cgmHistory: cgmHistory,
            confirmedInsulinHistory: confirmedInsulinHistory,
            iobEstimates: iobEstimates,
            cobEstimates: cobEstimates,
            nativePredictionTrajectories: nativePredictionTrajectories,
            algorithmDeterminations: algorithmDeterminations,
            sensitivityCalculations: sensitivityCalculations,
            wearableContext: wearable
        )
    }

    private enum CodingKeys: String, CodingKey {
        case schemaVersion
        case recordID
        case archivedAtUTC
        case provenance
        case cgmHistory
        case confirmedInsulinHistory
        case iobEstimates
        case cobEstimates
        case nativePredictionTrajectories
        case algorithmDeterminations
        case sensitivityCalculations
        case wearableContext
    }

    public init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        guard container.contains(.schemaVersion) else {
            throw SchemaDecodeError.missingSchemaVersion
        }
        guard let version = try? container.decode(String.self, forKey: .schemaVersion) else {
            throw SchemaDecodeError.unsupportedSchemaVersion("unreadable")
        }
        guard version == ResearchSchema.currentVersion else {
            throw SchemaDecodeError.unsupportedSchemaVersion(version)
        }
        guard let recordID = try? container.decode(String.self, forKey: .recordID) else {
            throw SchemaDecodeError.missingRecordID
        }
        guard let archivedAtUTC = try? container.decode(Int64.self, forKey: .archivedAtUTC) else {
            throw SchemaDecodeError.missingArchiveTimestamp
        }
        guard container.contains(.provenance) else {
            throw SchemaDecodeError.missingProvenance
        }
        let provenance = try container.decode(DataProvenance.self, forKey: .provenance)
        self.schemaVersion = version
        self.recordID = recordID
        self.archivedAtUTC = archivedAtUTC
        self.provenance = provenance
        self.cgmHistory = PresenceDecoding.field([CGMSample].self, from: container, forKey: .cgmHistory)
        self.confirmedInsulinHistory = PresenceDecoding.field(
            [ConfirmedInsulinSample].self,
            from: container,
            forKey: .confirmedInsulinHistory
        )
        self.iobEstimates = PresenceDecoding.field([IOBEstimate].self, from: container, forKey: .iobEstimates)
        self.cobEstimates = PresenceDecoding.field([COBEstimate].self, from: container, forKey: .cobEstimates)
        self.nativePredictionTrajectories = PresenceDecoding.field(
            [NativePredictionTrajectory].self,
            from: container,
            forKey: .nativePredictionTrajectories
        )
        self.algorithmDeterminations = PresenceDecoding.field(
            [AlgorithmDeterminationRecord].self,
            from: container,
            forKey: .algorithmDeterminations
        )
        self.sensitivityCalculations = PresenceDecoding.field(
            [SensitivityCalculation].self,
            from: container,
            forKey: .sensitivityCalculations
        )
        self.wearableContext = PresenceDecoding.field(
            WearableContext.self,
            from: container,
            forKey: .wearableContext
        )
    }

    public func encode(to encoder: Encoder) throws {
        var container = encoder.container(keyedBy: CodingKeys.self)
        try container.encode(schemaVersion, forKey: .schemaVersion)
        try container.encode(recordID, forKey: .recordID)
        try container.encode(archivedAtUTC, forKey: .archivedAtUTC)
        try container.encode(provenance, forKey: .provenance)
        try container.encode(cgmHistory, forKey: .cgmHistory)
        try container.encode(confirmedInsulinHistory, forKey: .confirmedInsulinHistory)
        try container.encode(iobEstimates, forKey: .iobEstimates)
        try container.encode(cobEstimates, forKey: .cobEstimates)
        try container.encode(nativePredictionTrajectories, forKey: .nativePredictionTrajectories)
        try container.encode(algorithmDeterminations, forKey: .algorithmDeterminations)
        try container.encode(sensitivityCalculations, forKey: .sensitivityCalculations)
        try container.encode(wearableContext, forKey: .wearableContext)
    }
}
