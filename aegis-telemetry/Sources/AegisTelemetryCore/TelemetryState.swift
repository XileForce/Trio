import Foundation

public enum TelemetryOperatingState: String, Codable, Sendable {
    case disabled = "DISABLED"
    case telemetryOnly = "TELEMETRY_ONLY"
    case suspended = "SUSPENDED"
    case error = "ERROR"
}

public enum TelemetryScope: String, CaseIterable, Codable, Sendable {
    case bloodGlucose = "HKQuantityTypeIdentifierBloodGlucose"
    case insulinDelivery = "HKQuantityTypeIdentifierInsulinDelivery"
    case heartRate = "HKQuantityTypeIdentifierHeartRate"
    case activeEnergy = "HKQuantityTypeIdentifierActiveEnergyBurned"
    case stepCount = "HKQuantityTypeIdentifierStepCount"
    case workouts = "HKWorkoutTypeIdentifier"
    case sleep = "HKCategoryTypeIdentifierSleepAnalysis"
}

public enum CollectorLifecycleState: String, Codable, Sendable {
    case foreground = "FOREGROUND"
    case background = "BACKGROUND"
}

public struct TelemetrySampleRecord: Codable, Equatable, Sendable {
    public let schemaVersion: String
    public let sampleUUID: String
    public let scope: TelemetryScope
    public let sourceIdentifier: String
    public let sourceRevision: String
    public let startTimestampUTC: Int64
    public let endTimestampUTC: Int64
    public let syncIdentifier: String?
    public let syncVersion: Int?
    public let firstObservedUTC: Int64
    public var lastObservedUTC: Int64
    public var revisionCount: Int
    public var isDeleted: Bool
    public let isHistoricalBackfill: Bool
    public var lifecycleState: CollectorLifecycleState
    public var protectedDataAvailable: Bool

    public init(
        schemaVersion: String = "1.0",
        sampleUUID: String,
        scope: TelemetryScope,
        sourceIdentifier: String,
        sourceRevision: String,
        startTimestampUTC: Int64,
        endTimestampUTC: Int64,
        syncIdentifier: String?,
        syncVersion: Int?,
        firstObservedUTC: Int64,
        lastObservedUTC: Int64,
        revisionCount: Int = 1,
        isDeleted: Bool = false,
        isHistoricalBackfill: Bool,
        lifecycleState: CollectorLifecycleState,
        protectedDataAvailable: Bool
    ) {
        self.schemaVersion = schemaVersion
        self.sampleUUID = sampleUUID
        self.scope = scope
        self.sourceIdentifier = sourceIdentifier
        self.sourceRevision = sourceRevision
        self.startTimestampUTC = startTimestampUTC
        self.endTimestampUTC = endTimestampUTC
        self.syncIdentifier = syncIdentifier
        self.syncVersion = syncVersion
        self.firstObservedUTC = firstObservedUTC
        self.lastObservedUTC = lastObservedUTC
        self.revisionCount = revisionCount
        self.isDeleted = isDeleted
        self.isHistoricalBackfill = isHistoricalBackfill
        self.lifecycleState = lifecycleState
        self.protectedDataAvailable = protectedDataAvailable
    }

    public var arrivalDelaySec: Int64 {
        firstObservedUTC - startTimestampUTC
    }
}

public struct TelemetryDiagnosticsSummary: Codable, Equatable, Sendable {
    public let operatingState: TelemetryOperatingState
    public let hasUserConsent: Bool
    public let writeShareSetCount: Int
    public let totalRecords: Int
    public let liveRecords: Int
    public let backfillRecords: Int
    public let revisedRecords: Int
    public let deletedRecords: Int
    public let backgroundWakeCount: Int
    public let lastErrorMessage: String?
}
