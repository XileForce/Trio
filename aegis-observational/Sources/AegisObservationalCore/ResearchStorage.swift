import Foundation

public enum StoreIntegrity: String, Codable, Equatable, Sendable {
    case empty
    case ok
    case corrupt
}

public struct RetentionPolicy: Equatable, Sendable {
    public var enabled: Bool
    public var maxRecords: Int
    public var maxAgeSeconds: Int64?

    public init(enabled: Bool, maxRecords: Int, maxAgeSeconds: Int64? = nil) {
        self.enabled = enabled
        self.maxRecords = maxRecords
        self.maxAgeSeconds = maxAgeSeconds
    }

    public static let disabled = RetentionPolicy(enabled: false, maxRecords: 500, maxAgeSeconds: nil)
}

public struct ResearchStoreSnapshot: Codable, Equatable, Sendable {
    public let schemaVersion: String
    public let records: [ObservationalResearchRecord]
    public let integrity: StoreIntegrity

    public init(
        schemaVersion: String = ResearchSchema.currentVersion,
        records: [ObservationalResearchRecord],
        integrity: StoreIntegrity
    ) {
        self.schemaVersion = schemaVersion
        self.records = records
        self.integrity = integrity
    }
}

public enum ResearchStorageError: Error, Equatable, Sendable {
    case corrupt(String)
    case writeFailure(String)
    case ceilingReached(Int)
    case refusedLiveControlLinkage
}

public final class ResearchStorage {
    private let fileURL: URL
    public let hardRecordCeiling: Int
    public var simulateWriteFailure = false

    public init(directoryURL: URL, hardRecordCeiling: Int = 10_000) {
        self.fileURL = directoryURL.appendingPathComponent("aegis_observational_store.json")
        self.hardRecordCeiling = hardRecordCeiling
    }

    public func loadSnapshot() throws -> ResearchStoreSnapshot {
        guard FileManager.default.fileExists(atPath: fileURL.path) else {
            return ResearchStoreSnapshot(records: [], integrity: .empty)
        }
        let data: Data
        do {
            data = try Data(contentsOf: fileURL)
        } catch {
            throw ResearchStorageError.corrupt("unreadable")
        }
        let decoded: ResearchStoreSnapshot
        do {
            decoded = try JSONDecoder().decode(ResearchStoreSnapshot.self, from: data)
        } catch {
            throw ResearchStorageError.corrupt("undecodable")
        }
        guard decoded.schemaVersion == ResearchSchema.currentVersion else {
            throw ResearchStorageError.corrupt("unsupported_store_schema")
        }
        if decoded.integrity == .corrupt {
            throw ResearchStorageError.corrupt("marked_corrupt")
        }
        return decoded
    }

    @discardableResult
    public func append(
        _ record: ObservationalResearchRecord,
        retention: RetentionPolicy
    ) throws -> Int {
        guard record.provenance.livePumpAttached == false,
              record.provenance.treatmentControlLinked == false
        else {
            throw ResearchStorageError.refusedLiveControlLinkage
        }
        var snapshot = try loadSnapshot()
        var records = snapshot.records
        var evicted = 0
        if retention.enabled {
            records.append(record)
            if let maxAge = retention.maxAgeSeconds {
                let cutoff = record.archivedAtUTC - maxAge
                let before = records.count
                records.removeAll { $0.archivedAtUTC < cutoff }
                evicted += before - records.count
            }
            let bound = max(retention.maxRecords, 1)
            if records.count > bound {
                let overflow = records.count - bound
                records.removeFirst(overflow)
                evicted += overflow
            }
        } else {
            if records.count + 1 > hardRecordCeiling {
                throw ResearchStorageError.ceilingReached(hardRecordCeiling)
            }
            records.append(record)
        }
        snapshot = ResearchStoreSnapshot(
            records: records,
            integrity: records.isEmpty ? .empty : .ok
        )
        try write(snapshot)
        return evicted
    }

    public func exportJSON() throws -> Data {
        let snapshot = try loadSnapshot()
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        return try encoder.encode(snapshot)
    }

    public func deleteAll() throws {
        if simulateWriteFailure {
            throw ResearchStorageError.writeFailure("simulated")
        }
        if FileManager.default.fileExists(atPath: fileURL.path) {
            do {
                try FileManager.default.removeItem(at: fileURL)
            } catch {
                throw ResearchStorageError.writeFailure("delete_failed")
            }
        }
    }

    private func write(_ snapshot: ResearchStoreSnapshot) throws {
        if simulateWriteFailure {
            throw ResearchStorageError.writeFailure("simulated")
        }
        let directory = fileURL.deletingLastPathComponent()
        do {
            try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
            let data = try JSONEncoder().encode(snapshot)
            try data.write(to: fileURL, options: [.atomic])
        } catch let error as ResearchStorageError {
            throw error
        } catch {
            throw ResearchStorageError.writeFailure("write_failed")
        }
    }
}
