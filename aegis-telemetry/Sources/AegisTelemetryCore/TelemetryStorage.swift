import Foundation

public struct TelemetryStoreSnapshot: Codable, Sendable {
    public let schemaVersion: String
    public var recordsByKey: [String: TelemetrySampleRecord]
    public var anchorsByScope: [String: String]
    public var backgroundWakeCount: Int

    public init(
        schemaVersion: String = "1.0",
        recordsByKey: [String: TelemetrySampleRecord] = [:],
        anchorsByScope: [String: String] = [:],
        backgroundWakeCount: Int = 0
    ) {
        self.schemaVersion = schemaVersion
        self.recordsByKey = recordsByKey
        self.anchorsByScope = anchorsByScope
        self.backgroundWakeCount = backgroundWakeCount
    }
}

public final class TelemetryStorage {
    private let fileURL: URL
    private let maxRecords: Int
    public var simulateWriteFailure: Bool = false

    public init(directoryURL: URL, maxRecords: Int = 50_000) {
        self.fileURL = directoryURL.appendingPathComponent("aegis_telemetry_store.json")
        self.maxRecords = maxRecords
    }

    public func loadSnapshot() -> TelemetryStoreSnapshot {
        guard FileManager.default.fileExists(atPath: fileURL.path) else {
            return TelemetryStoreSnapshot()
        }
        do {
            let data = try Data(contentsOf: fileURL)
            return try JSONDecoder().decode(TelemetryStoreSnapshot.self, from: data)
        } catch {
            // Corruption recovery: preserve clean empty state rather than crashing
            return TelemetryStoreSnapshot()
        }
    }

    public func saveSnapshot(_ snapshot: TelemetryStoreSnapshot) throws {
        if simulateWriteFailure {
            throw HealthKitProviderError.storageFailure("Simulated disk write error")
        }
        var bounded = snapshot
        if bounded.recordsByKey.count > maxRecords {
            let sortedKeys = bounded.recordsByKey
                .sorted { $0.value.firstObservedUTC < $1.value.firstObservedUTC }
                .suffix(maxRecords)
                .map(\.key)
            let keepSet = Set(sortedKeys)
            bounded.recordsByKey = bounded.recordsByKey.filter { keepSet.contains($0.key) }
        }
        let dir = fileURL.deletingLastPathComponent()
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        let data = try JSONEncoder().encode(bounded)
        try data.write(to: fileURL, options: [.atomic])
    }

    public func exportJSON() throws -> Data {
        let snap = loadSnapshot()
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        return try encoder.encode(snap)
    }

    public func deleteAllResearchData() throws {
        if FileManager.default.fileExists(atPath: fileURL.path) {
            try FileManager.default.removeItem(at: fileURL)
        }
    }
}
