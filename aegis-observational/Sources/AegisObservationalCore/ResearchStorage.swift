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

public struct RecordLocator: Equatable, Sendable {
    public let sequence: Int
    public let recordID: String
    public let archivedAtUTC: Int64
}

public enum ResearchStorageError: Error, Equatable, Sendable {
    case corrupt(String)
    case writeFailure(String)
    case ceilingReached(Int)
    case byteCeilingReached(Int)
    case refusedLiveControlLinkage
    case notPermitted
}

public enum StorageFaultPoint: String, Sendable {
    case beforeProvenanceWrite
    case beforeRecordWrite
    case beforeManifestRename
    case afterManifestCommit
    case beforeEvictionCleanup
    case beforeLegacyRemoval
}

public struct StorageFootprint: Equatable, Sendable {
    public var logicalPayloadBytes: Int
    public var physicalBytes: Int
    public var manifestBytes: Int
    public var recordBytes: Int
    public var provenanceBytes: Int
    public var migrationBytes: Int
    public var temporaryBytes: Int
}

public enum ResearchFileProtection {
    public static let policyName = "completeUntilFirstUserAuthentication"
    public static var appliedOnThisPlatform: Bool {
        #if os(iOS)
        true
        #else
        false
        #endif
    }
}

private struct ProvenanceRecord: Codable, Equatable {
    var hash: String
    var bytes: Int
}

private struct StoreEntry: Codable, Equatable {
    var sequence: Int
    var recordID: String
    var archivedAtUTC: Int64
    var payloadBytes: Int
    var sha256: String
    var provenanceHash: String
}

private struct StoreManifest: Codable, Equatable {
    var schemaVersion: Int
    var nextSequence: Int
    var entries: [StoreEntry]
    var provenances: [ProvenanceRecord]
    var logicalBytes: Int

    static let currentSchemaVersion = 2

    static let empty = StoreManifest(
        schemaVersion: currentSchemaVersion,
        nextSequence: 1,
        entries: [],
        provenances: [],
        logicalBytes: 0
    )
}

private struct DiskRecord: Codable {
    var schemaVersion: String
    var recordID: String
    var archivedAtUTC: Int64
    var provenanceHash: String
    var cgmHistory: FieldPresence<[CGMSample]>
    var confirmedInsulinHistory: FieldPresence<[ConfirmedInsulinSample]>
    var iobEstimates: FieldPresence<[IOBEstimate]>
    var cobEstimates: FieldPresence<[COBEstimate]>
    var nativePredictionTrajectories: FieldPresence<[NativePredictionTrajectory]>
    var algorithmDeterminations: FieldPresence<[AlgorithmDeterminationRecord]>
    var sensitivityCalculations: FieldPresence<[SensitivityCalculation]>
    var wearableContext: FieldPresence<WearableContext>
}

/// Bounded observational store. Each record is its own file. A manifest is the
/// commit point and is replaced with an atomic rename. Provenance objects are
/// stored once per distinct encoded value. The actor is the only writer for a
/// directory in-process. Init does not read or create files.
public actor ResearchStorage {
    public let hardRecordCeiling: Int
    public let hardByteCeiling: Int
    public private(set) var simulateWriteFailure = false

    public func setSimulateWriteFailure(_ enabled: Bool) {
        simulateWriteFailure = enabled
    }
    public private(set) var contentReadCount = 0
    public private(set) var bodyReadCount = 0
    public private(set) var fileProtectionApplied = false
    public private(set) var logicalByteCount = 0
    public private(set) var writerGeneration: UInt64 = 0

    private let directoryURL: URL
    private var manifest: StoreManifest?
    private var faultPoint: StorageFaultPoint?
    private var deleteBeforeManifestCommit = false
    private let legacyName = "aegis_observational_store.json"

    public func setFaultPoint(_ point: StorageFaultPoint?) {
        faultPoint = point
    }

    public func setDeleteBeforeManifestCommit(_ enabled: Bool) {
        deleteBeforeManifestCommit = enabled
    }

    public func footprint() -> StorageFootprint {
        var result = StorageFootprint(
            logicalPayloadBytes: logicalByteCount,
            physicalBytes: 0,
            manifestBytes: byteCount(manifestURL()),
            recordBytes: directoryByteCount(directoryURL.appendingPathComponent("records"), temporary: false),
            provenanceBytes: directoryByteCount(directoryURL.appendingPathComponent("provenance"), temporary: false),
            migrationBytes: byteCount(directoryURL.appendingPathComponent(legacyName))
                + byteCount(directoryURL.appendingPathComponent(legacyName + ".migrated")),
            temporaryBytes: directoryByteCount(directoryURL, temporary: true)
                + directoryByteCount(directoryURL.appendingPathComponent("records"), temporary: true)
                + directoryByteCount(directoryURL.appendingPathComponent("provenance"), temporary: true)
        )
        result.physicalBytes = result.manifestBytes + result.recordBytes + result.provenanceBytes
            + result.migrationBytes + result.temporaryBytes
        return result
    }

    public init(
        directoryURL: URL,
        hardRecordCeiling: Int = 10_000,
        hardByteCeiling: Int = 32 * 1024 * 1024
    ) {
        self.directoryURL = directoryURL
        self.hardRecordCeiling = hardRecordCeiling
        self.hardByteCeiling = hardByteCeiling
    }

    public func locators(archivedFrom: Int64, archivedThrough: Int64) throws -> [RecordLocator] {
        let current = try loadManifest()
        return current.entries.compactMap { entry in
            guard entry.archivedAtUTC >= archivedFrom, entry.archivedAtUTC <= archivedThrough else {
                return nil
            }
            return RecordLocator(
                sequence: entry.sequence,
                recordID: entry.recordID,
                archivedAtUTC: entry.archivedAtUTC
            )
        }
    }

    public func loadRecord(sequence: Int) throws -> ObservationalResearchRecord {
        let current = try loadManifest()
        guard let entry = current.entries.first(where: { $0.sequence == sequence }) else {
            throw ResearchStorageError.corrupt("missing_record")
        }
        return try readRecord(entry)
    }

    public func loadSnapshot() throws -> ResearchStoreSnapshot {
        let current = try loadManifest()
        if current.entries.isEmpty {
            return ResearchStoreSnapshot(records: [], integrity: .empty)
        }
        let records = try current.entries.map { try readRecord($0) }
        return ResearchStoreSnapshot(records: records, integrity: .ok)
    }

    public func inspect() throws -> (integrity: StoreIntegrity, count: Int) {
        let current = try loadManifest()
        if current.entries.isEmpty {
            return (.empty, 0)
        }
        return (.ok, current.entries.count)
    }

    @discardableResult
    public func append(_ record: ObservationalResearchRecord, retention: RetentionPolicy) throws -> Int {
        try append(record, retention: retention, permit: nil, permitToken: nil)
    }

    @discardableResult
    func append(
        _ record: ObservationalResearchRecord,
        retention: RetentionPolicy,
        permit: ActivityGate?,
        permitToken: UInt64?
    ) throws -> Int {
        guard record.provenance.livePumpAttached == false,
              record.provenance.treatmentControlLinked == false
        else {
            throw ResearchStorageError.refusedLiveControlLinkage
        }
        let prepared = try prepare(record)
        if prepared.payloadBytes > hardByteCeiling {
            throw ResearchStorageError.byteCeilingReached(hardByteCeiling)
        }
        let current = try loadManifest()
        var entries = current.entries
        var provenances = current.provenances
        let sequence = current.nextSequence
        let entry = StoreEntry(
            sequence: sequence,
            recordID: record.recordID,
            archivedAtUTC: record.archivedAtUTC,
            payloadBytes: prepared.payloadBytes,
            sha256: prepared.sha256,
            provenanceHash: prepared.provenanceHash
        )
        entries.append(entry)
        if !provenances.contains(where: { $0.hash == prepared.provenanceHash }) {
            provenances.append(ProvenanceRecord(hash: prepared.provenanceHash, bytes: prepared.provenanceBytes))
        }
        var evicted: [StoreEntry] = []
        if retention.enabled {
            if let maxAge = retention.maxAgeSeconds {
                let cutoff = record.archivedAtUTC - maxAge
                let removed = entries.filter { $0.archivedAtUTC < cutoff }
                evicted.append(contentsOf: removed)
                entries.removeAll { $0.archivedAtUTC < cutoff }
            }
            let recordLimit = min(max(retention.maxRecords, 1), max(hardRecordCeiling, 1))
            while entries.count > recordLimit {
                let index = oldestIndex(in: entries)
                evicted.append(entries.remove(at: index))
            }
            while logicalSize(entries: entries, provenances: &provenances) > hardByteCeiling && !entries.isEmpty {
                let index = oldestIndex(in: entries)
                evicted.append(entries.remove(at: index))
            }
            guard entries.contains(where: { $0.sequence == sequence }),
                  entries.count <= recordLimit,
                  logicalSize(entries: entries, provenances: &provenances) <= hardByteCeiling
            else {
                throw ResearchStorageError.byteCeilingReached(hardByteCeiling)
            }
        } else {
            if entries.count > hardRecordCeiling {
                throw ResearchStorageError.ceilingReached(hardRecordCeiling)
            }
            if logicalSize(entries: entries, provenances: &provenances) > hardByteCeiling {
                throw ResearchStorageError.byteCeilingReached(hardByteCeiling)
            }
        }
        provenances = provenances.filter { provenance in
            entries.contains(where: { $0.provenanceHash == provenance.hash })
        }
        let committed = StoreManifest(
            schemaVersion: StoreManifest.currentSchemaVersion,
            nextSequence: sequence + 1,
            entries: entries,
            provenances: provenances,
            logicalBytes: logicalSize(entries: entries, provenances: &provenances)
        )
        let evictedCount = evicted.count
        try commit(
            manifest: committed,
            provenanceHash: prepared.provenanceHash,
            provenanceData: prepared.provenanceData,
            sequence: sequence,
            payload: prepared.payload,
            removing: evicted,
            permit: permit,
            permitToken: permitToken
        )
        return evictedCount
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
        writerGeneration &+= 1
        manifest = nil
        logicalByteCount = 0
        if FileManager.default.fileExists(atPath: directoryURL.path) == false {
            manifest = .empty
            return
        }
        let names = try FileManager.default.contentsOfDirectory(at: directoryURL, includingPropertiesForKeys: nil)
        for url in names {
            do {
                try FileManager.default.removeItem(at: url)
            } catch {
                throw ResearchStorageError.writeFailure("delete_failed")
            }
        }
        manifest = .empty
    }

    private struct PreparedRecord {
        var payload: Data
        var payloadBytes: Int
        var sha256: String
        var provenanceHash: String
        var provenanceData: Data
        var provenanceBytes: Int
    }

    private func prepare(_ record: ObservationalResearchRecord) throws -> PreparedRecord {
        let provenanceData = try CanonicalJSON.encode(record.provenance)
        let provenanceHash = SHA256Digest.hex(provenanceData)
        let disk = DiskRecord(
            schemaVersion: record.schemaVersion,
            recordID: record.recordID,
            archivedAtUTC: record.archivedAtUTC,
            provenanceHash: provenanceHash,
            cgmHistory: record.cgmHistory,
            confirmedInsulinHistory: record.confirmedInsulinHistory,
            iobEstimates: record.iobEstimates,
            cobEstimates: record.cobEstimates,
            nativePredictionTrajectories: record.nativePredictionTrajectories,
            algorithmDeterminations: record.algorithmDeterminations,
            sensitivityCalculations: record.sensitivityCalculations,
            wearableContext: record.wearableContext
        )
        let payload = try CanonicalJSON.encode(disk)
        return PreparedRecord(
            payload: payload,
            payloadBytes: payload.count,
            sha256: SHA256Digest.hex(payload),
            provenanceHash: provenanceHash,
            provenanceData: provenanceData,
            provenanceBytes: provenanceData.count
        )
    }

    private func loadManifest() throws -> StoreManifest {
        if let manifest {
            try reconcileOrphans(manifest)
            return manifest
        }
        try migrateLegacyIfNeeded()
        let url = manifestURL()
        guard FileManager.default.fileExists(atPath: url.path) else {
            try reconcileOrphans(.empty)
            manifest = .empty
            logicalByteCount = 0
            try removeLegacyAfterVerification()
            return .empty
        }
        let manifestBytes = byteCount(url)
        if manifestBytes > hardByteCeiling {
            throw ResearchStorageError.byteCeilingReached(hardByteCeiling)
        }
        let data: Data
        do {
            data = try Data(contentsOf: url)
        } catch {
            throw ResearchStorageError.corrupt("unreadable_manifest")
        }
        contentReadCount += 1
        let decoded: StoreManifest
        do {
            decoded = try JSONDecoder().decode(StoreManifest.self, from: data)
        } catch {
            throw ResearchStorageError.corrupt("undecodable_manifest")
        }
        guard decoded.schemaVersion == StoreManifest.currentSchemaVersion else {
            throw ResearchStorageError.corrupt("unsupported_store_schema")
        }
        if decoded.entries.count > hardRecordCeiling {
            throw ResearchStorageError.ceilingReached(hardRecordCeiling)
        }
        if decoded.logicalBytes > hardByteCeiling {
            throw ResearchStorageError.byteCeilingReached(hardByteCeiling)
        }
        for entry in decoded.entries {
            _ = try readRecord(entry)
        }
        try reconcileOrphans(decoded)
        try removeLegacyAfterVerification()
        manifest = decoded
        logicalByteCount = decoded.logicalBytes
        return decoded
    }

    private func migrateLegacyIfNeeded() throws {
        let legacy = directoryURL.appendingPathComponent(legacyName)
        if FileManager.default.fileExists(atPath: manifestURL().path) {
            return
        }
        guard FileManager.default.fileExists(atPath: legacy.path) else { return }
        if byteCount(legacy) > hardByteCeiling {
            throw ResearchStorageError.byteCeilingReached(hardByteCeiling)
        }
        let data: Data
        do {
            data = try Data(contentsOf: legacy)
        } catch {
            throw ResearchStorageError.corrupt("unreadable_legacy")
        }
        contentReadCount += 1
        let snapshot: ResearchStoreSnapshot
        do {
            snapshot = try JSONDecoder().decode(ResearchStoreSnapshot.self, from: data)
        } catch {
            throw ResearchStorageError.corrupt("undecodable_legacy")
        }
        guard snapshot.schemaVersion == ResearchSchema.currentVersion else {
            throw ResearchStorageError.corrupt("unsupported_store_schema")
        }
        if snapshot.integrity == .corrupt {
            throw ResearchStorageError.corrupt("marked_corrupt")
        }
        var entries: [StoreEntry] = []
        var provenances: [ProvenanceRecord] = []
        var next = 1
        var pending: [(Int, Data, String, Data)] = []
        for record in snapshot.records {
            let prepared = try prepare(record)
            let entry = StoreEntry(
                sequence: next,
                recordID: record.recordID,
                archivedAtUTC: record.archivedAtUTC,
                payloadBytes: prepared.payloadBytes,
                sha256: prepared.sha256,
                provenanceHash: prepared.provenanceHash
            )
            entries.append(entry)
            if !provenances.contains(where: { $0.hash == prepared.provenanceHash }) {
                provenances.append(ProvenanceRecord(hash: prepared.provenanceHash, bytes: prepared.provenanceBytes))
            }
            pending.append((next, prepared.payload, prepared.provenanceHash, prepared.provenanceData))
            next += 1
        }
        if entries.count > hardRecordCeiling {
            throw ResearchStorageError.ceilingReached(hardRecordCeiling)
        }
        var scratch = provenances
        if logicalSize(entries: entries, provenances: &scratch) > hardByteCeiling {
            throw ResearchStorageError.byteCeilingReached(hardByteCeiling)
        }
        let committed = StoreManifest(
            schemaVersion: StoreManifest.currentSchemaVersion,
            nextSequence: next,
            entries: entries,
            provenances: provenances,
            logicalBytes: logicalSize(entries: entries, provenances: &scratch)
        )
        if simulateWriteFailure {
            throw ResearchStorageError.writeFailure("simulated")
        }
        try ensureDirectory()
        for item in pending {
            try trip(.beforeProvenanceWrite)
            try writeProvenanceIfNeeded(hash: item.2, data: item.3)
            try trip(.beforeRecordWrite)
            try writeAtomic(item.1, to: recordURL(item.0))
        }
        try trip(.beforeManifestRename)
        try writeAtomic(try CanonicalJSON.encode(committed), to: manifestURL())
        try trip(.afterManifestCommit)
    }

    private func commit(
        manifest committed: StoreManifest,
        provenanceHash: String,
        provenanceData: Data,
        sequence: Int,
        payload: Data,
        removing: [StoreEntry],
        permit: ActivityGate?,
        permitToken: UInt64?
    ) throws {
        let generation = writerGeneration
        if let permit, let permitToken, permit.isCurrent(permitToken) == false {
            throw ResearchStorageError.notPermitted
        }
        if simulateWriteFailure {
            throw ResearchStorageError.writeFailure("simulated")
        }
        let previousProvenances = manifest?.provenances ?? []
        do {
            try ensureDirectory()
            try trip(.beforeProvenanceWrite)
            try writeProvenanceIfNeeded(hash: provenanceHash, data: provenanceData)
            try trip(.beforeRecordWrite)
            try writeAtomic(payload, to: recordURL(sequence))
            if deleteBeforeManifestCommit {
                deleteBeforeManifestCommit = false
                try deleteAll()
            }
            try trip(.beforeManifestRename)
            guard writerGeneration == generation else {
                throw ResearchStorageError.notPermitted
            }
            if let permit, let permitToken, permit.isCurrent(permitToken) == false {
                throw ResearchStorageError.notPermitted
            }
            try writeAtomic(try CanonicalJSON.encode(committed), to: manifestURL())
        } catch let error as ResearchStorageError {
            throw error
        } catch {
            throw ResearchStorageError.writeFailure("write_failed")
        }
        manifest = committed
        logicalByteCount = committed.logicalBytes
        try trip(.afterManifestCommit)
        try trip(.beforeEvictionCleanup)
        for entry in removing where !committed.entries.contains(where: { $0.sequence == entry.sequence }) {
            do {
                if FileManager.default.fileExists(atPath: recordURL(entry.sequence).path) {
                    try FileManager.default.removeItem(at: recordURL(entry.sequence))
                }
            } catch {
                throw ResearchStorageError.writeFailure("eviction_cleanup_failed")
            }
        }
        let liveHashes = Set(committed.provenances.map(\.hash))
        for provenance in previousProvenances where !liveHashes.contains(provenance.hash) {
            do {
                let url = provenanceURL(provenance.hash)
                if FileManager.default.fileExists(atPath: url.path) {
                    try FileManager.default.removeItem(at: url)
                }
            } catch {
                throw ResearchStorageError.writeFailure("eviction_cleanup_failed")
            }
        }
    }

    private func trip(_ point: StorageFaultPoint) throws {
        if faultPoint == point {
            faultPoint = nil
            throw ResearchStorageError.writeFailure("fault_\(point.rawValue)")
        }
    }

    private func readRecord(_ entry: StoreEntry) throws -> ObservationalResearchRecord {
        let url = recordURL(entry.sequence)
        let size = byteCount(url)
        if size > hardByteCeiling {
            throw ResearchStorageError.byteCeilingReached(hardByteCeiling)
        }
        let data: Data
        do {
            data = try Data(contentsOf: url)
        } catch {
            throw ResearchStorageError.corrupt("missing_payload")
        }
        bodyReadCount += 1
        guard SHA256Digest.hex(data) == entry.sha256 else {
            throw ResearchStorageError.corrupt("checksum_mismatch")
        }
        let disk: DiskRecord
        do {
            disk = try JSONDecoder().decode(DiskRecord.self, from: data)
        } catch {
            throw ResearchStorageError.corrupt("undecodable_record")
        }
        guard disk.schemaVersion == ResearchSchema.currentVersion else {
            throw ResearchStorageError.corrupt("unsupported_record_schema")
        }
        guard disk.recordID == entry.recordID, disk.archivedAtUTC == entry.archivedAtUTC else {
            throw ResearchStorageError.corrupt("identity_mismatch")
        }
        guard disk.provenanceHash == entry.provenanceHash else {
            throw ResearchStorageError.corrupt("provenance_mismatch")
        }
        let provenanceData: Data
        do {
            provenanceData = try Data(contentsOf: provenanceURL(disk.provenanceHash))
        } catch {
            throw ResearchStorageError.corrupt("missing_provenance")
        }
        guard SHA256Digest.hex(provenanceData) == disk.provenanceHash else {
            throw ResearchStorageError.corrupt("provenance_checksum")
        }
        let provenance: DataProvenance
        do {
            provenance = try JSONDecoder().decode(DataProvenance.self, from: provenanceData)
        } catch {
            throw ResearchStorageError.corrupt("undecodable_provenance")
        }
        return ObservationalResearchRecord(
            recordID: disk.recordID,
            archivedAtUTC: disk.archivedAtUTC,
            provenance: provenance,
            cgmHistory: disk.cgmHistory,
            confirmedInsulinHistory: disk.confirmedInsulinHistory,
            iobEstimates: disk.iobEstimates,
            cobEstimates: disk.cobEstimates,
            nativePredictionTrajectories: disk.nativePredictionTrajectories,
            algorithmDeterminations: disk.algorithmDeterminations,
            sensitivityCalculations: disk.sensitivityCalculations,
            wearableContext: disk.wearableContext
        )
    }

    private func logicalSize(entries: [StoreEntry], provenances: inout [ProvenanceRecord]) -> Int {
        let live = Set(entries.map(\.provenanceHash))
        provenances = provenances.filter { live.contains($0.hash) }
        let payloads = entries.reduce(0) { $0 + $1.payloadBytes }
        let provenanceBytes = provenances.reduce(0) { $0 + $1.bytes }
        return payloads + provenanceBytes
    }

    private func oldestIndex(in entries: [StoreEntry]) -> Int {
        entries.indices.min { lhs, rhs in
            let left = entries[lhs]
            let right = entries[rhs]
            if left.archivedAtUTC != right.archivedAtUTC {
                return left.archivedAtUTC < right.archivedAtUTC
            }
            return left.sequence < right.sequence
        } ?? 0
    }

    private func ensureDirectory() throws {
        try FileManager.default.createDirectory(at: directoryURL, withIntermediateDirectories: true)
        let records = directoryURL.appendingPathComponent("records")
        let provenance = directoryURL.appendingPathComponent("provenance")
        try FileManager.default.createDirectory(at: records, withIntermediateDirectories: true)
        try FileManager.default.createDirectory(at: provenance, withIntermediateDirectories: true)
        applyFileProtection(directoryURL)
        applyFileProtection(records)
        applyFileProtection(provenance)
    }

    private func applyFileProtection(_ url: URL) {
        #if os(iOS)
        var values = URLResourceValues()
        values.fileProtection = .completeUntilFirstUserAuthentication
        var mutable = url
        if (try? mutable.setResourceValues(values)) != nil {
            fileProtectionApplied = true
        }
        #endif
    }

    private func writeProvenanceIfNeeded(hash: String, data: Data) throws {
        let url = provenanceURL(hash)
        if FileManager.default.fileExists(atPath: url.path) {
            return
        }
        try writeAtomic(data, to: url)
    }

    private func writeAtomic(_ data: Data, to url: URL) throws {
        let temporary = url.deletingLastPathComponent().appendingPathComponent(url.lastPathComponent + ".tmp")
        try data.write(to: temporary, options: [.atomic])
        if FileManager.default.fileExists(atPath: url.path) {
            try FileManager.default.removeItem(at: url)
        }
        try FileManager.default.moveItem(at: temporary, to: url)
        applyFileProtection(url)
    }

    private func manifestURL() -> URL {
        directoryURL.appendingPathComponent("manifest.json")
    }

    private func recordURL(_ sequence: Int) -> URL {
        directoryURL.appendingPathComponent("records").appendingPathComponent("\(sequence).json")
    }

    private func provenanceURL(_ hash: String) -> URL {
        directoryURL.appendingPathComponent("provenance").appendingPathComponent(hash + ".json")
    }

    private func reconcileOrphans(_ committed: StoreManifest) throws {
        let expectedRecords = Set(committed.entries.map { "\($0.sequence).json" })
        try removeUnexpected(
            in: directoryURL.appendingPathComponent("records"),
            keeping: expectedRecords
        )
        let expectedProvenance = Set(committed.provenances.map { $0.hash + ".json" })
        try removeUnexpected(
            in: directoryURL.appendingPathComponent("provenance"),
            keeping: expectedProvenance
        )
    }

    private func removeUnexpected(in directory: URL, keeping expected: Set<String>) throws {
        guard FileManager.default.fileExists(atPath: directory.path) else { return }
        let names = try FileManager.default.contentsOfDirectory(atPath: directory.path)
        for name in names where expected.contains(name) == false {
            do {
                try FileManager.default.removeItem(at: directory.appendingPathComponent(name))
            } catch {
                throw ResearchStorageError.writeFailure("orphan_cleanup_failed")
            }
        }
    }

    private func removeLegacyAfterVerification() throws {
        try trip(.beforeLegacyRemoval)
        for name in [legacyName, legacyName + ".migrated"] {
            let url = directoryURL.appendingPathComponent(name)
            guard FileManager.default.fileExists(atPath: url.path) else { continue }
            do {
                try FileManager.default.removeItem(at: url)
            } catch {
                throw ResearchStorageError.writeFailure("legacy_cleanup_failed")
            }
        }
    }

    private func byteCount(_ url: URL) -> Int {
        let values = try? url.resourceValues(forKeys: [.fileSizeKey, .isDirectoryKey])
        if values?.isDirectory == true { return 0 }
        return values?.fileSize ?? 0
    }

    private func directoryByteCount(_ directory: URL, temporary: Bool) -> Int {
        guard let names = try? FileManager.default.contentsOfDirectory(atPath: directory.path) else { return 0 }
        var total = 0
        for name in names {
            let isTemporary = name.hasSuffix(".tmp")
            guard isTemporary == temporary else { continue }
            total += byteCount(directory.appendingPathComponent(name))
        }
        return total
    }
}
