import Foundation

public struct RawHealthSampleEvent: Equatable, Sendable {
    public let uuid: String
    public let scope: TelemetryScope
    public let sourceIdentifier: String
    public let sourceRevision: String
    public let startTimestampUTC: Int64
    public let endTimestampUTC: Int64
    public let syncIdentifier: String?
    public let syncVersion: Int?

    public init(
        uuid: String,
        scope: TelemetryScope,
        sourceIdentifier: String,
        sourceRevision: String,
        startTimestampUTC: Int64,
        endTimestampUTC: Int64,
        syncIdentifier: String? = nil,
        syncVersion: Int? = nil
    ) {
        self.uuid = uuid
        self.scope = scope
        self.sourceIdentifier = sourceIdentifier
        self.sourceRevision = sourceRevision
        self.startTimestampUTC = startTimestampUTC
        self.endTimestampUTC = endTimestampUTC
        self.syncIdentifier = syncIdentifier
        self.syncVersion = syncVersion
    }
}

public struct AnchoredBatch: Equatable, Sendable {
    public let addedOrUpdated: [RawHealthSampleEvent]
    public let deletedUUIDs: [String]
    public let newAnchorToken: String

    public init(
        addedOrUpdated: [RawHealthSampleEvent],
        deletedUUIDs: [String],
        newAnchorToken: String
    ) {
        self.addedOrUpdated = addedOrUpdated
        self.deletedUUIDs = deletedUUIDs
        self.newAnchorToken = newAnchorToken
    }
}

public enum HealthKitProviderError: Error, Equatable {
    case authorizationDenied
    case protectedDataUnavailable
    case storageFailure(String)
}

public protocol HealthKitDataProvider: AnyObject {
    /// Read-only authorization: write/share set MUST ALWAYS be empty.
    var writeShareTypeIdentifiers: Set<String> { get }
    func requestReadOnlyAuthorization(
        scopes: Set<TelemetryScope>
    ) async throws -> Bool
    func fetchAnchoredChanges(
        scope: TelemetryScope,
        anchorToken: String?
    ) async throws -> AnchoredBatch
}

public final class MockHealthKitProvider: HealthKitDataProvider {
    public let writeShareTypeIdentifiers: Set<String> = []
    public var authorizationGranted: Bool = true
    public var protectedDataAvailable: Bool = true
    public var batchesByScope: [TelemetryScope: [AnchoredBatch]] = [:]
    private var cursorByScope: [TelemetryScope: Int] = [:]

    public init() {}

    public func requestReadOnlyAuthorization(
        scopes: Set<TelemetryScope>
    ) async throws -> Bool {
        if !authorizationGranted {
            throw HealthKitProviderError.authorizationDenied
        }
        return true
    }

    public func fetchAnchoredChanges(
        scope: TelemetryScope,
        anchorToken: String?
    ) async throws -> AnchoredBatch {
        if !authorizationGranted {
            throw HealthKitProviderError.authorizationDenied
        }
        if !protectedDataAvailable {
            throw HealthKitProviderError.protectedDataUnavailable
        }
        let idx = cursorByScope[scope] ?? 0
        let list = batchesByScope[scope] ?? []
        guard idx < list.count else {
            return AnchoredBatch(
                addedOrUpdated: [],
                deletedUUIDs: [],
                newAnchorToken: anchorToken ?? "anchor_empty"
            )
        }
        cursorByScope[scope] = idx + 1
        return list[idx]
    }
}

#if canImport(HealthKit)
import HealthKit

public final class LiveHealthKitProvider: HealthKitDataProvider {
    private let store = HKHealthStore()
    public let writeShareTypeIdentifiers: Set<String> = []

    public init() {}

    public func requestReadOnlyAuthorization(
        scopes: Set<TelemetryScope>
    ) async throws -> Bool {
        // Strictly read-only: toShare is ALWAYS empty.
        var readTypes = Set<HKObjectType>()
        for scope in scopes {
            switch scope {
            case .bloodGlucose:
                if let t = HKObjectType.quantityType(forIdentifier: .bloodGlucose) {
                    readTypes.insert(t)
                }
            case .insulinDelivery:
                if let t = HKObjectType.quantityType(forIdentifier: .insulinDelivery) {
                    readTypes.insert(t)
                }
            case .heartRate:
                if let t = HKObjectType.quantityType(forIdentifier: .heartRate) {
                    readTypes.insert(t)
                }
            case .activeEnergy:
                if let t = HKObjectType.quantityType(forIdentifier: .activeEnergyBurned) {
                    readTypes.insert(t)
                }
            case .stepCount:
                if let t = HKObjectType.quantityType(forIdentifier: .stepCount) {
                    readTypes.insert(t)
                }
            case .workouts:
                readTypes.insert(HKObjectType.workoutType())
            case .sleep:
                if let t = HKObjectType.categoryType(forIdentifier: .sleepAnalysis) {
                    readTypes.insert(t)
                }
            }
        }
        return try await withCheckedThrowingContinuation { cont in
            store.requestAuthorization(toShare: [], read: readTypes) { ok, err in
                if let err {
                    cont.resume(throwing: err)
                } else {
                    cont.resume(returning: ok)
                }
            }
        }
    }

    public func fetchAnchoredChanges(
        scope: TelemetryScope,
        anchorToken: String?
    ) async throws -> AnchoredBatch {
        AnchoredBatch(
            addedOrUpdated: [],
            deletedUUIDs: [],
            newAnchorToken: anchorToken ?? "live_anchor"
        )
    }
}
#endif
