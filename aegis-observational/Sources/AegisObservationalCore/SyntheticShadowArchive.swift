import Foundation
#if canImport(Darwin)
import Darwin
#elseif canImport(Glibc)
import Glibc
#elseif canImport(Musl)
import Musl
#endif

public enum ArchiveFilesystemError: Error, Sendable, Equatable {
    case unsupportedPlatform
}

public enum SyntheticShadowArchive {
    private static let publicationLock = NSLock()

    private static func withAutoreleasePool<T>(_ body: () throws -> T) rethrows -> T {
        #if canImport(ObjectiveC)
        return try autoreleasepool(invoking: body)
        #else
        return try body()
        #endif
    }

    static func publish(record: [String: Any], id: String, root: URL, writer: Writer? = nil,
                        profile: (String, Double) -> Void = { _, _ in },
                        beforeCommit: () -> Void = {}) throws -> String {
        let start = ContinuousClock.now
        let options: JSONSerialization.WritingOptions = [.sortedKeys, .withoutEscapingSlashes]
        let line = try JSONSerialization.data(withJSONObject: record, options: options)
        profile("serialization", OfflineResearchVerification.elapsed(start))
        return try publish(line: line, id: id, root: root, writer: writer, profile: profile, beforeCommit: beforeCommit)
    }

    public static func republish(snapshot: URL, root: URL) throws -> String {
        let payload = try Data(contentsOf: snapshot.appendingPathComponent("shadow_forecasts.jsonl"))
        let manifestData = try Data(contentsOf: snapshot.appendingPathComponent("archive_manifest.json"))
        guard payload.last == 0x0A, !payload.dropLast().contains(0x0A),
              let record = try JSONSerialization.jsonObject(with: payload) as? [String: Any],
              let identity = record["record_id"] as? String,
              let manifest = try JSONSerialization.jsonObject(with: manifestData) as? [String: Any],
              manifest["schema_version"] as? String == "aegis_shadow_archive_v2",
              manifest["record_count"] as? Int == 1,
              manifest["healthkit_write_prohibited"] as? Bool == true,
              manifest["treatment_authority"] as? Bool == false,
              manifest["archive_sha256"] as? String == SHA256Digest.hex(payload),
              manifest["record_digests"] as? [String: String] == [identity: SHA256Digest.hex(Data(payload.dropLast()))],
              record["evidence_classification"] as? String == "synthetic_fixture" else {
            throw CocoaError(.fileReadCorruptFile)
        }
        return try publish(line: Data(payload.dropLast()), id: identity, root: root)
    }

    private static func publish(line: Data, id: String, root: URL, writer: Writer? = nil,
                                profile: (String, Double) -> Void = { _, _ in },
                                beforeCommit: () -> Void = {}) throws -> String {
        publicationLock.lock()
        defer { publicationLock.unlock() }
        let fm = FileManager.default
        try Task.checkCancellation()
        try fm.createDirectory(at: root, withIntermediateDirectories: true)
        #if canImport(Darwin) || canImport(Glibc) || canImport(Musl)
        let rootDirectory = open(root.path, O_RDONLY | O_DIRECTORY | O_NOFOLLOW)
        guard rootDirectory >= 0 else { throw CocoaError(.fileWriteUnknown) }
        defer { close(rootDirectory) }
        guard flock(rootDirectory, LOCK_EX | LOCK_NB) == 0 else { throw CocoaError(.fileWriteFileExists) }
        #else
        throw ArchiveFilesystemError.unsupportedPlatform
        #endif
        let recordDigest = SHA256Digest.hex(line)
        var tick = ContinuousClock.now
        let generations = try fm.contentsOfDirectory(atPath: root.path).filter {
            !$0.hasPrefix(".") && UUID(uuidString: $0) != nil
        }
        profile("enumeration", OfflineResearchVerification.elapsed(tick))
        if let writer {
            guard writer.root.standardizedFileURL == root.standardizedFileURL else { throw CocoaError(.fileWriteInvalidFileName) }
            try writer.check(generations, id: id, digest: recordDigest, profile: profile)
        } else {
            // Unified with the cached writer's historical verification: payloads and
            // manifests are fully validated, not merely scanned.
            for generation in generations {
                try withAutoreleasePool {
                    tick = .now
                    let (existingID, existingDigest) = try Writer.verifyStatic(root: root, name: generation)
                    profile("historical_integrity", OfflineResearchVerification.elapsed(tick))
                    tick = .now
                    if existingID == id, existingDigest != recordDigest { throw CocoaError(.fileWriteFileExists) }
                    profile("conflict", OfflineResearchVerification.elapsed(tick))
                }
            }
        }
        if writer != nil {
            guard let record = try JSONSerialization.jsonObject(with: line) as? [String: Any],
                  record["record_id"] as? String == id, !id.isEmpty else {
                throw CocoaError(.fileWriteInvalidFileName)
            }
        }
        tick = .now
        let snapshot = UUID().uuidString
        let partial = root.appendingPathComponent(".\(snapshot).pending", isDirectory: true)
        let published = root.appendingPathComponent(snapshot, isDirectory: true)
        try fm.createDirectory(at: partial, withIntermediateDirectories: false)
        defer { try? fm.removeItem(at: partial) }
        profile("publication", OfflineResearchVerification.elapsed(tick))
        tick = .now
        let options: JSONSerialization.WritingOptions = [.sortedKeys, .withoutEscapingSlashes]
        let payload = line + Data([0x0A])
        let archiveDigest = SHA256Digest.hex(payload)
        let manifest = try JSONSerialization.data(withJSONObject: [
            "schema_version": "aegis_shadow_archive_v2",
            "snapshot_id": snapshot,
            "record_count": 1,
            "record_digests": [id: recordDigest],
            "archive_sha256": archiveDigest,
            "healthkit_write_prohibited": true,
            "treatment_authority": false,
            "provenance_note": "self_generated_checksum_integrity_only",
        ], options: options)
        profile("serialization", OfflineResearchVerification.elapsed(tick))
        let recordsURL = partial.appendingPathComponent("shadow_forecasts.jsonl")
        let manifestURL = partial.appendingPathComponent("archive_manifest.json")
        tick = .now
        try payload.write(to: recordsURL, options: .atomic)
        try manifest.write(to: manifestURL, options: .atomic)
        profile("publication", OfflineResearchVerification.elapsed(tick))
        tick = .now
        guard try Data(contentsOf: recordsURL) == payload, try Data(contentsOf: manifestURL) == manifest else {
            throw CocoaError(.fileReadCorruptFile)
        }
        profile("integrity_readback", OfflineResearchVerification.elapsed(tick))
        tick = .now
        #if os(iOS)
        for file in [recordsURL, manifestURL] {
            try fm.setAttributes([.protectionKey: FileProtectionType.complete], ofItemAtPath: file.path)
        }
        #endif
        beforeCommit()
        try Task.checkCancellation()
        try fm.moveItem(at: partial, to: published)
        writer?.register(snapshot, id: id, digest: recordDigest)
        profile("publication", OfflineResearchVerification.elapsed(tick))
        if let writer {
            tick = .now
            do {
                try writer.sealIfNeeded()
            } catch {
                // The immutable record is already committed; it is never removed.
                // Sealing stays pending and is retried idempotently on the next publish.
                writer.enforceCapacity()
                throw ArchivePublicationError.recordCommittedSealingPending(
                    archiveSHA256: archiveDigest, generation: snapshot, reason: String(describing: error))
            }
            writer.enforceCapacity()
            profile("sealing", OfflineResearchVerification.elapsed(tick))
        }
        return archiveDigest
    }

    /// Segment manifest schema: aegis_shadow_segment_v1.
    /// Segments are immutable additive metadata. Constituent generations keep
    /// the flat archive v2 layout, so existing readers are unaffected.
    /// A manifest becomes authoritative only because every constituent record
    /// and manifest is fully validated during sealing under the single-writer
    /// contract — never because it carries a self-generated checksum.
    static let segmentSchemaVersion = "aegis_shadow_segment_v1"
    public static let defaultSegmentSize = 512

    static func segmentFileName(_ index: Int) -> String {
        String(format: "segment_%04d.json", index)
    }

    /// Canonical segment manifest bytes for the given verified contents.
    /// Deterministic: re-sealing identical input produces identical bytes,
    /// which makes interrupted-sealing recovery idempotent.
    static func segmentManifestBytes(index: Int, previousSegmentSHA256: String,
                                     generations: [String: [String: String]]) throws -> Data {
        let body: [String: Any] = [
            "schema_version": segmentSchemaVersion,
            "segment_index": index,
            "generation_count": generations.count,
            "generations": generations,
            "previous_segment_sha256": previousSegmentSHA256,
        ]
        let canonicalText = try PythonCanonicalJSON.renderFoundation(body)
        let canonical = Data(canonicalText.utf8)
        var complete = body
        complete["segment_sha256"] = SHA256Digest.hex(canonical)
        return try JSONSerialization.data(withJSONObject: complete, options: [.sortedKeys, .withoutEscapingSlashes])
    }

    struct ParsedSegment {
        let index: Int
        let sha256: String
        let previousSHA256: String
        let generations: [String: (recordID: String, recordDigest: String, archiveSHA256: String)]
        let rawBytesSHA256: String
    }

    /// Validates a segment manifest's structure, self-consistency and chain linkage.
    /// Does not by itself establish constituent integrity; callers validate the
    /// referenced generations separately.
    static func parseSegment(_ data: Data, expectedIndex: Int, previousSHA256: String) throws -> ParsedSegment {
        guard let object = try JSONSerialization.jsonObject(with: data) as? [String: Any],
              object["schema_version"] as? String == segmentSchemaVersion,
              object["segment_index"] as? Int == expectedIndex,
              object["previous_segment_sha256"] as? String == previousSHA256,
              let generations = object["generations"] as? [String: [String: String]],
              object["generation_count"] as? Int == generations.count,
              let digest = object["segment_sha256"] as? String,
              generations.keys.allSatisfy({ UUID(uuidString: $0) != nil }) else {
            throw CocoaError(.fileReadCorruptFile)
        }
        var body = object
        body.removeValue(forKey: "segment_sha256")
        let canonicalText = (try? PythonCanonicalJSON.renderFoundation(body)) ?? ""
        guard SHA256Digest.hex(Data(canonicalText.utf8)) == digest else { throw CocoaError(.fileReadCorruptFile) }
        var mapped: [String: (String, String, String)] = [:]
        for (name, entry) in generations {
            guard let recordID = entry["record_id"], !recordID.isEmpty,
                  let recordDigest = entry["record_digest"], recordDigest.count == 64,
                  let archiveSHA256 = entry["archive_sha256"], archiveSHA256.count == 64 else {
                throw CocoaError(.fileReadCorruptFile)
            }
            mapped[name] = (recordID, recordDigest, archiveSHA256)
        }
        return ParsedSegment(index: expectedIndex, sha256: digest, previousSHA256: previousSHA256,
                             generations: mapped, rawBytesSHA256: SHA256Digest.hex(data))
    }

    final class Writer {
        struct Stamp: Equatable {
            let inode: UInt64
            let device: Int64
            let size: Int64
            let changedSeconds: Int64
            let changedNanoseconds: Int64
        }

        struct GenerationStamp: Equatable {
            let manifest: Stamp
            let records: Stamp
        }

        let root: URL
        let cacheLimit: Int
        let segmentSize: Int
        private var stamps: [String: GenerationStamp] = [:]
        private var digests: [String: String] = [:]
        private var claims: [String: (String, String)] = [:]
        private var sealedClaims: [String: Int] = [:]
        private var segmentStamps: [Int: Stamp] = [:]
        private var segments: [Int: ParsedSegment] = [:]
        private(set) var rebuilds = 0
        private(set) var seals = 0
        /// Segment history this writer has observed or was given independently.
        /// Survives cache invalidation, so deletion of known segments is never
        /// silently reconstructed as an unsegmented history.
        private var knownSegmentCount = 0
        private var knownLastSegmentSHA256 = ""
        /// Test hook: invoked after a pending segment is written, before it is published.
        var sealFault: (() throws -> Void)?
        var inventory: SegmentInventory {
            SegmentInventory(segmentCount: knownSegmentCount, lastSegmentSHA256: knownLastSegmentSHA256,
                             sealedGenerationCount: knownSegmentCount * segmentSize)
        }
        var cacheEntries: Int { stamps.count }
        var sealedGenerationCount: Int { sealedClaims.count }
        var estimatedCachePayloadBytes: Int {
            stamps.keys.reduce(0) { $0 + $1.utf8.count + MemoryLayout<GenerationStamp>.stride } +
                digests.reduce(0) { $0 + $1.key.utf8.count + $1.value.utf8.count } +
                claims.reduce(0) { $0 + $1.key.utf8.count + $1.value.0.utf8.count + $1.value.1.utf8.count } +
                sealedClaims.keys.reduce(0) { $0 + $1.utf8.count + MemoryLayout<Int>.stride }
        }

        // One owner per synthetic root. External edits to the active working set or to
        // segment manifests between transactions are detected. External edits inside
        // already sealed generations are detected at cold reconstruction or on any full
        // verification pass, not on every publish; concurrent out-of-process mutation
        // during a transaction is unsupported.
        init(root: URL, cacheLimit: Int = 1024, segmentSize: Int = SyntheticShadowArchive.defaultSegmentSize,
             expectedInventory: SegmentInventory? = nil) {
            self.root = root
            self.cacheLimit = max(0, min(cacheLimit, 1024))
            self.segmentSize = max(1, segmentSize)
            if let expectedInventory {
                knownSegmentCount = expectedInventory.segmentCount
                knownLastSegmentSHA256 = expectedInventory.lastSegmentSHA256
            }
        }

        private func stamp(_ path: String) -> Stamp? {
            #if canImport(Darwin)
            var info = stat()
            guard lstat(path, &info) == 0, (info.st_mode & S_IFMT) == S_IFREG else { return nil }
            return Stamp(inode: UInt64(info.st_ino), device: Int64(info.st_dev), size: info.st_size,
                         changedSeconds: Int64(info.st_ctimespec.tv_sec), changedNanoseconds: Int64(info.st_ctimespec.tv_nsec))
            #elseif canImport(Glibc) || canImport(Musl)
            // POSIX equivalent: non-following lstat, regular file only, inode/device
            // identity, size and nanosecond status-change time (st_ctim).
            var info = stat()
            guard lstat(path, &info) == 0, (UInt32(info.st_mode) & 0o170000) == 0o100000 else { return nil }
            return Stamp(inode: UInt64(truncatingIfNeeded: info.st_ino), device: Int64(truncatingIfNeeded: info.st_dev),
                         size: Int64(info.st_size), changedSeconds: Int64(info.st_ctim.tv_sec),
                         changedNanoseconds: Int64(info.st_ctim.tv_nsec))
            #else
            // Unsupported platform fails closed before reconstruction in publish().
            return nil
            #endif
        }

        private func stampGeneration(_ name: String) -> GenerationStamp? {
            let base = root.path + "/" + name
            #if canImport(Darwin)
            var info = stat()
            guard lstat(base, &info) == 0, (info.st_mode & S_IFMT) == S_IFDIR else { return nil }
            #elseif canImport(Glibc) || canImport(Musl)
            var info = stat()
            guard lstat(base, &info) == 0, (UInt32(info.st_mode) & 0o170000) == 0o040000 else { return nil }
            #endif
            guard let manifest = stamp(base + "/archive_manifest.json"),
                  let records = stamp(base + "/shadow_forecasts.jsonl") else { return nil }
            return GenerationStamp(manifest: manifest, records: records)
        }

        private func birthtimeThenName(_ names: [String]) -> [String] {
            #if canImport(Darwin)
            func birth(_ name: String) -> Int64 {
                var info = stat()
                guard lstat(root.path + "/" + name, &info) == 0 else { return 0 }
                return Int64(info.st_birthtimespec.tv_sec) &* 1_000_000_000 &+ Int64(info.st_birthtimespec.tv_nsec)
            }
            return names.sorted { (birth($0), $0) < (birth($1), $1) }
            #elseif canImport(Glibc) || canImport(Musl)
            // Linux stat exposes no birth time; the generation directory's status-change
            // time is set when it is renamed into place (publication) and its contents are
            // immutable afterwards. Ties and missing entries order by name.
            func published(_ name: String) -> Int64 {
                var info = stat()
                guard lstat(root.path + "/" + name, &info) == 0 else { return 0 }
                return Int64(info.st_ctim.tv_sec) &* 1_000_000_000 &+ Int64(info.st_ctim.tv_nsec)
            }
            return names.sorted { (published($0), $0) < (published($1), $1) }
            #else
            return names.sorted()
            #endif
        }

        private func segmentFiles() throws -> [Int: String] {
            let entries = try FileManager.default.contentsOfDirectory(atPath: root.path)
            var files: [Int: String] = [:]
            for entry in entries where entry.hasPrefix("segment_") && entry.hasSuffix(".json") {
                let digits = entry.dropFirst("segment_".count).dropLast(".json".count)
                guard let index = Int(digits), index >= 1 else { continue }
                files[index] = entry
            }
            return files
        }

        /// Loads segment manifests, reusing the validated parse cache when file
        /// stamps are unchanged. Immutable manifests are only re-read and
        /// re-validated when missing or externally modified. Chain linkage is
        /// re-confirmed on every load without I/O.
        private func loadSegments(files: [Int: String], stamps: [Int: Stamp]) throws -> [Int: ParsedSegment] {
            var parsed: [Int: ParsedSegment] = [:]
            var previous = ""
            for index in files.keys.sorted() {
                guard index == (parsed.count + 1), let path = files[index] else { throw CocoaError(.fileReadCorruptFile) }
                if let cached = segments[index], let currentStamp = stamps[index],
                   currentStamp == segmentStamps[index] {
                    guard cached.previousSHA256 == previous else { throw CocoaError(.fileReadCorruptFile) }
                    previous = cached.sha256
                    parsed[index] = cached
                    continue
                }
                let data = try Data(contentsOf: root.appendingPathComponent(path))
                let segment = try SyntheticShadowArchive.parseSegment(data, expectedIndex: index, previousSHA256: previous)
                previous = segment.sha256
                parsed[index] = segment
            }
            return parsed
        }

        static func verifyStatic(root: URL, name: String) throws -> (String, String) {
            let generation = root.appendingPathComponent(name, isDirectory: true)
            let raw = try Data(contentsOf: generation.appendingPathComponent("archive_manifest.json"))
            let body = try JSONSerialization.jsonObject(with: raw) as? [String: Any]
            let payload = try Data(contentsOf: generation.appendingPathComponent("shadow_forecasts.jsonl"))
            guard let body, UUID(uuidString: name) != nil,
                  body["schema_version"] as? String == "aegis_shadow_archive_v2",
                  body["snapshot_id"] as? String == name, body["record_count"] as? Int == 1,
                  body["healthkit_write_prohibited"] as? Bool == true, body["treatment_authority"] as? Bool == false,
                  body["archive_sha256"] as? String == SHA256Digest.hex(payload),
                  payload.last == 0x0A, !payload.dropLast().contains(0x0A),
                  let record = try JSONSerialization.jsonObject(with: payload) as? [String: Any],
                  let id = record["record_id"] as? String, !id.isEmpty else { throw CocoaError(.fileReadCorruptFile) }
            let digest = SHA256Digest.hex(Data(payload.dropLast()))
            guard body["record_digests"] as? [String: String] == [id: digest] else { throw CocoaError(.fileReadCorruptFile) }
            return (id, digest)
        }

        private func verifyFull(_ name: String) throws -> (recordID: String, recordDigest: String, archiveSHA256: String) {
            let generation = root.appendingPathComponent(name, isDirectory: true)
            let payload = try Data(contentsOf: generation.appendingPathComponent("shadow_forecasts.jsonl"))
            let (id, digest) = try Self.verifyStatic(root: root, name: name)
            return (id, digest, SHA256Digest.hex(payload))
        }

        fileprivate func check(_ generations: [String], id: String, digest: String,
                               profile: (String, Double) -> Void) throws {
            let tick = ContinuousClock.now
            let names = Set(generations)
            let files = (try? segmentFiles()) ?? [:]
            var parsed: [Int: ParsedSegment] = [:]
            var membership: [String: Int] = [:]
            var validLayout = true
            var currentSegmentStamps: [Int: Stamp] = [:]
            for (index, path) in files {
                currentSegmentStamps[index] = stamp(root.path + "/" + path)
            }
            if files.count < knownSegmentCount {
                throw ArchiveIntegrityError.segmentHistoryIncomplete(expectedSegments: knownSegmentCount, foundSegments: files.count)
            }
            do {
                parsed = try loadSegments(files: files, stamps: currentSegmentStamps)
                for segment in parsed.values {
                    for name in segment.generations.keys {
                        if membership[name] != nil { validLayout = false }
                        membership[name] = segment.index
                    }
                }
                // Every sealed generation must still exist on disk.
                if !membership.keys.allSatisfy({ names.contains($0) }) { validLayout = false }
            } catch {
                validLayout = false
            }
            if validLayout, knownSegmentCount > 0, parsed[knownSegmentCount]?.sha256 != knownLastSegmentSHA256 {
                throw ArchiveIntegrityError.segmentInventoryMismatch
            }
            let active = names.subtracting(membership.keys)
            var currentStamps: [String: GenerationStamp] = [:]
            if validLayout {
                for name in active { currentStamps[name] = stampGeneration(name) }
            }
            profile("cache_external_check", OfflineResearchVerification.elapsed(tick))
            let layoutUnchanged = validLayout
                && membership == sealedClaims
                && currentStamps.count == active.count && currentStamps == stamps
                && currentSegmentStamps.count == files.count && currentSegmentStamps == segmentStamps
                && claims.count == names.count
                && claims.keys.allSatisfy(names.contains)
            if !layoutUnchanged {
                let start = ContinuousClock.now
                guard validLayout else {
                    // Detect inconsistent archive histories: an unparseable or
                    // non-contiguous segment layout is corruption, not a rebuild cause.
                    if !files.isEmpty { throw CocoaError(.fileReadCorruptFile) }
                    // No segment files at all: fall through to a plain full rebuild below.
                    try rebuild(generations: generations, membership: [:], segments: [:],
                                files: files, id: id, digest: digest, profile: profile)
                    profile("cache_rebuild", OfflineResearchVerification.elapsed(start))
                    if let previous = digests[id], previous != digest { throw CocoaError(.fileWriteFileExists) }
                    return
                }
                try rebuild(generations: generations, membership: membership, segments: parsed,
                            files: files, id: id, digest: digest, profile: profile)
                profile("cache_rebuild", OfflineResearchVerification.elapsed(start))
            }
            let lookup = ContinuousClock.now
            if let previous = digests[id], previous != digest {
                throw CocoaError(.fileWriteFileExists)
            }
            profile("conflict", OfflineResearchVerification.elapsed(lookup))
        }

        private func rebuild(generations: [String], membership: [String: Int], segments: [Int: ParsedSegment],
                             files: [Int: String], id: String, digest: String,
                             profile: (String, Double) -> Void) throws {
            var verified: [String: String] = [:]
            var verifiedClaims: [String: (String, String)] = [:]
            for name in generations {
                let full = try verifyFull(name)
                if let segmentIndex = membership[name], let segment = segments[segmentIndex],
                   let entry = segment.generations[name] {
                    // Sealed constituents are re-validated against their records and
                    // manifests on every full verification; the segment manifest never
                    // substitutes for them.
                    guard entry.recordID == full.recordID && entry.recordDigest == full.recordDigest
                            && entry.archiveSHA256 == full.archiveSHA256 else {
                        throw CocoaError(.fileReadCorruptFile)
                    }
                }
                if let prior = claims[name], prior.0 != full.recordID || prior.1 != full.recordDigest {
                    throw CocoaError(.fileReadCorruptFile)
                }
                verifiedClaims[name] = (full.recordID, full.recordDigest)
                if let prior = verified.updateValue(full.recordDigest, forKey: full.recordID), prior != full.recordDigest {
                    throw CocoaError(.fileReadCorruptFile)
                }
                profile("historical_integrity", OfflineResearchVerification.elapsed(ContinuousClock.now))
            }
            rebuilds += 1
            var activeStamps: [String: GenerationStamp] = [:]
            let active = generations.filter { membership[$0] == nil }
            if active.count <= cacheLimit {
                for name in active { activeStamps[name] = stampGeneration(name) }
                guard activeStamps.count == active.count else { throw CocoaError(.fileReadCorruptFile) }
            }
            var newSegmentStamps: [Int: Stamp] = [:]
            for (index, path) in files {
                guard let fileStamp = stamp(root.path + "/" + path) else { throw CocoaError(.fileReadCorruptFile) }
                newSegmentStamps[index] = fileStamp
            }
            stamps = activeStamps
            digests = verified
            claims = verifiedClaims
            sealedClaims = membership
            self.segments = segments
            segmentStamps = newSegmentStamps
            if let last = segments.keys.max(), let segment = segments[last] {
                knownSegmentCount = last
                knownLastSegmentSHA256 = segment.sha256
            }
        }

        fileprivate func register(_ name: String, id: String, digest: String) {
            guard let stamp = stampGeneration(name) else {
                invalidate()
                return
            }
            stamps[name] = stamp
            digests[id] = digest
            claims[name] = (id, digest)
        }

        /// Applied after sealing, so a working set that sealing is about to shrink
        /// below the limit (e.g. exactly cacheLimit unsealed generations) is not discarded.
        fileprivate func enforceCapacity() {
            if stamps.count > cacheLimit { invalidate() }
        }

        private func invalidate() {
            stamps = [:]
            digests = [:]
            claims = [:]
            sealedClaims = [:]
            segmentStamps = [:]
            segments = [:]
        }

        /// Seals the oldest unsealed generations once the active working set reaches
        /// the segment size. Every constituent is fully re-verified at seal time.
        /// Deterministic content makes interrupted sealing idempotently recoverable.
        fileprivate func sealIfNeeded() throws {
            // Seal repeatedly: bulk-populated archives can require several
            // segments in one pass, keeping the active working set bounded.
            while try sealOnce() {}
        }

        @discardableResult
        private func sealOnce() throws -> Bool {
            let unsealed = claims.keys.filter { sealedClaims[$0] == nil }
            guard unsealed.count >= segmentSize else { return false }
            let oldest = birthtimeThenName(Array(unsealed))
            let selected = Array(oldest.prefix(segmentSize))
            guard selected.count == segmentSize else { return false }
            var contents: [String: [String: String]] = [:]
            var identities: [String: String] = [:]
            for name in selected {
                let full = try verifyFull(name)
                contents[name] = [
                    "record_id": full.recordID,
                    "record_digest": full.recordDigest,
                    "archive_sha256": full.archiveSHA256,
                ]
                // Exact replays legitimately share a record identity across
                // generations; the same identity with different content is a conflict.
                if let prior = identities.updateValue(full.recordDigest, forKey: full.recordID), prior != full.recordDigest {
                    throw CocoaError(.fileReadCorruptFile)
                }
            }
            let nextIndex = (segments.keys.max() ?? 0) + 1
            let previousSHA = segments[nextIndex - 1].map { $0.sha256 } ?? ""
            let bytes = try SyntheticShadowArchive.segmentManifestBytes(
                index: nextIndex, previousSegmentSHA256: previousSHA, generations: contents)
            // Validate the bytes we are about to publish against the parsed contract.
            let parsed = try SyntheticShadowArchive.parseSegment(bytes, expectedIndex: nextIndex, previousSHA256: previousSHA)
            guard parsed.generations.count == segmentSize else { throw CocoaError(.fileReadCorruptFile) }
            let finalName = SyntheticShadowArchive.segmentFileName(nextIndex)
            let pending = root.appendingPathComponent("." + finalName + ".pending")
            let final = root.appendingPathComponent(finalName)
            try bytes.write(to: pending, options: .atomic)
            guard (try? Data(contentsOf: pending)) == bytes else {
                try? FileManager.default.removeItem(at: pending)
                throw CocoaError(.fileWriteUnknown)
            }
            try sealFault?()
            try FileManager.default.moveItem(at: pending, to: final)
            guard let fileStamp = stamp(final.path) else { throw CocoaError(.fileReadCorruptFile) }
            for name in selected {
                sealedClaims[name] = nextIndex
                stamps.removeValue(forKey: name)
            }
            segments[nextIndex] = parsed
            segmentStamps[nextIndex] = fileStamp
            knownSegmentCount = nextIndex
            knownLastSegmentSHA256 = parsed.sha256
            seals += 1
            return true
        }
    }
}

/// Independently retained synthetic receipt of a segmented archive's history.
/// A caller that keeps this value outside the archive can detect deletion of
/// trailing segments or of the entire segment history; without it, such
/// deletion is indistinguishable from a shorter or legacy unsegmented history.
public struct SegmentInventory: Codable, Equatable, Sendable {
    public let segmentCount: Int
    public let lastSegmentSHA256: String
    public let sealedGenerationCount: Int

    public init(segmentCount: Int, lastSegmentSHA256: String, sealedGenerationCount: Int) {
        self.segmentCount = segmentCount
        self.lastSegmentSHA256 = lastSegmentSHA256
        self.sealedGenerationCount = sealedGenerationCount
    }
}

public enum ArchiveIntegrityError: Error, Equatable, Sendable {
    case segmentHistoryIncomplete(expectedSegments: Int, foundSegments: Int)
    case segmentInventoryMismatch
    case segmentLayout(String)
    case segmentSizeOutOfBounds(index: Int, count: Int)
    case duplicateSegmentMembership(String)
    case missingSealedGeneration(String)
    case sealedConstituentMismatch(String)
    case conflictingRecordIdentity(String)
    case corruptGeneration(String)
    case unexpectedLink(String)
}

public enum ArchivePublicationError: Error, Equatable, Sendable {
    /// The immutable record was committed at `generation`; segment sealing did
    /// not complete and remains pending. Nothing was rolled back or deleted.
    case recordCommittedSealingPending(archiveSHA256: String, generation: String, reason: String)
}

public struct ArchiveIntegrityReport: Equatable, Sendable {
    public enum Status: String, Sendable {
        /// Every record, manifest and segment verified, and the segment history
        /// matches an independently retained inventory.
        case verifiedAgainstIndependentInventory
        /// Every record, manifest and segment verified; no independent inventory
        /// was supplied, so deletion of trailing segments cannot be excluded.
        case consistentWithoutIndependentInventory
        /// No segment manifests and no inventory: a legacy unsegmented archive
        /// cannot be distinguished from one whose entire segment history was
        /// removed. Records verified; history completeness UNVERIFIED.
        case unsegmentedHistoryUnverified
    }

    public let status: Status
    public let generationCount: Int
    public let sealedGenerationCount: Int
    public let segmentCount: Int
    public let inventory: SegmentInventory?
    public let verifiedRecordDigests: [String: String]

    public init(status: Status, generationCount: Int, sealedGenerationCount: Int,
                segmentCount: Int, inventory: SegmentInventory?,
                verifiedRecordDigests: [String: String] = [:]) {
        self.status = status
        self.generationCount = generationCount
        self.sealedGenerationCount = sealedGenerationCount
        self.segmentCount = segmentCount
        self.inventory = inventory
        self.verifiedRecordDigests = verifiedRecordDigests
    }
}

extension SyntheticShadowArchive {
    /// Bounded, read-only full-integrity verification of a synthetic research
    /// archive: one pass over every generation and segment manifest. Any
    /// corruption throws; nothing is regenerated, rewritten or deleted.
    public static func verifyIntegrity(root: URL, expectedInventory: SegmentInventory? = nil,
                                       maxSegmentSize: Int = defaultSegmentSize) throws -> ArchiveIntegrityReport {
        let fm = FileManager.default
        let entries = try fm.contentsOfDirectory(atPath: root.path)
        func isLink(_ name: String) -> Bool {
            ((try? fm.attributesOfItem(atPath: root.appendingPathComponent(name).path)[.type]) as? FileAttributeType) == .typeSymbolicLink
        }
        var generations: [String: (recordID: String, recordDigest: String, archiveSHA256: String)] = [:]
        var identities: [String: String] = [:]
        for name in entries where !name.hasPrefix(".") && UUID(uuidString: name) != nil {
            guard !isLink(name) else { throw ArchiveIntegrityError.unexpectedLink(name) }
            for file in ["archive_manifest.json", "shadow_forecasts.jsonl"] where isLink(name + "/" + file) {
                throw ArchiveIntegrityError.unexpectedLink(name + "/" + file)
            }
            let id: String, digest: String
            do { (id, digest) = try Writer.verifyStatic(root: root, name: name) } catch {
                throw ArchiveIntegrityError.corruptGeneration(name)
            }
            let payload = try Data(contentsOf: root.appendingPathComponent(name).appendingPathComponent("shadow_forecasts.jsonl"))
            if let prior = identities.updateValue(digest, forKey: id), prior != digest {
                throw ArchiveIntegrityError.conflictingRecordIdentity(id)
            }
            generations[name] = (id, digest, SHA256Digest.hex(payload))
        }
        var segmentFiles: [Int: String] = [:]
        for name in entries where name.hasPrefix("segment_") && name.hasSuffix(".json") {
            guard !isLink(name) else { throw ArchiveIntegrityError.unexpectedLink(name) }
            guard let index = Int(name.dropFirst("segment_".count).dropLast(".json".count)), index >= 1,
                  segmentFileName(index) == name else { throw ArchiveIntegrityError.segmentLayout(name) }
            segmentFiles[index] = name
        }
        var previous = ""
        var members = Set<String>()
        var lastSHA = ""
        let ordered = segmentFiles.keys.sorted()
        guard ordered == Array(stride(from: 1, through: ordered.count, by: 1)) else {
            throw ArchiveIntegrityError.segmentLayout("non_contiguous")
        }
        for index in ordered {
            let data = try Data(contentsOf: root.appendingPathComponent(segmentFiles[index]!))
            let segment: ParsedSegment
            do { segment = try parseSegment(data, expectedIndex: index, previousSHA256: previous) } catch {
                throw ArchiveIntegrityError.segmentLayout(segmentFiles[index]!)
            }
            guard (1...maxSegmentSize).contains(segment.generations.count) else {
                throw ArchiveIntegrityError.segmentSizeOutOfBounds(index: index, count: segment.generations.count)
            }
            for (name, entry) in segment.generations {
                guard members.insert(name).inserted else { throw ArchiveIntegrityError.duplicateSegmentMembership(name) }
                guard let actual = generations[name] else { throw ArchiveIntegrityError.missingSealedGeneration(name) }
                guard actual.recordID == entry.recordID, actual.recordDigest == entry.recordDigest,
                      actual.archiveSHA256 == entry.archiveSHA256 else {
                    throw ArchiveIntegrityError.sealedConstituentMismatch(name)
                }
            }
            previous = segment.sha256
            lastSHA = segment.sha256
        }
        let observed = SegmentInventory(segmentCount: ordered.count, lastSegmentSHA256: lastSHA,
                                        sealedGenerationCount: members.count)
        let status: ArchiveIntegrityReport.Status
        if let expectedInventory {
            guard ordered.count >= expectedInventory.segmentCount else {
                throw ArchiveIntegrityError.segmentHistoryIncomplete(expectedSegments: expectedInventory.segmentCount,
                                                                    foundSegments: ordered.count)
            }
            guard observed == expectedInventory else { throw ArchiveIntegrityError.segmentInventoryMismatch }
            status = .verifiedAgainstIndependentInventory
        } else {
            status = ordered.isEmpty ? .unsegmentedHistoryUnverified : .consistentWithoutIndependentInventory
        }
        let verifiedDigests = Dictionary(generations.values.map { ($0.recordID, $0.archiveSHA256) },
                                         uniquingKeysWith: { _, latest in latest })
        return ArchiveIntegrityReport(status: status, generationCount: generations.count,
                                      sealedGenerationCount: members.count, segmentCount: ordered.count,
                                      inventory: observed, verifiedRecordDigests: verifiedDigests)
    }
}
