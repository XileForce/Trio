import Foundation
#if canImport(Darwin)
import Darwin
#endif

public enum SyntheticShadowArchive {
    private static let publicationLock = NSLock()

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
        #if canImport(Darwin)
        let rootDirectory = open(root.path, O_RDONLY | O_DIRECTORY | O_NOFOLLOW)
        guard rootDirectory >= 0 else { throw CocoaError(.fileWriteUnknown) }
        defer { close(rootDirectory) }
        guard flock(rootDirectory, LOCK_EX | LOCK_NB) == 0 else { throw CocoaError(.fileWriteFileExists) }
        #endif
        let recordDigest = SHA256Digest.hex(line)
        var tick = ContinuousClock.now
        let generations = try fm.contentsOfDirectory(atPath: root.path).filter { !$0.hasPrefix(".") }
        profile("enumeration", OfflineResearchVerification.elapsed(tick))
        if let writer {
            guard writer.root.standardizedFileURL == root.standardizedFileURL else { throw CocoaError(.fileWriteInvalidFileName) }
            try writer.check(generations, id: id, digest: recordDigest, profile: profile)
        } else {
            for generation in generations {
                let manifest = root.appendingPathComponent(generation).appendingPathComponent("archive_manifest.json")
                tick = .now
                let raw = fm.fileExists(atPath: manifest.path) ? try Data(contentsOf: manifest) : nil
                profile("manifest_read", OfflineResearchVerification.elapsed(tick))
                tick = .now
                let body = try raw.flatMap { try JSONSerialization.jsonObject(with: $0) as? [String: Any] }
                profile("manifest_parse", OfflineResearchVerification.elapsed(tick))
                tick = .now
                let previous = (body?["record_digests"] as? [String: String])?[id]
                profile("conflict", OfflineResearchVerification.elapsed(tick))
                if let previous, previous != recordDigest { throw CocoaError(.fileWriteFileExists) }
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
        return archiveDigest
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
        private var stamps: [String: GenerationStamp] = [:]
        private var digests: [String: String] = [:]
        private var claims: [String: (String, String)] = [:]
        private(set) var rebuilds = 0
        var cacheEntries: Int { stamps.count }
        var estimatedCachePayloadBytes: Int {
            stamps.keys.reduce(0) { $0 + $1.utf8.count + MemoryLayout<GenerationStamp>.stride } +
                digests.reduce(0) { $0 + $1.key.utf8.count + $1.value.utf8.count } +
                claims.reduce(0) { $0 + $1.key.utf8.count + $1.value.0.utf8.count + $1.value.1.utf8.count }
        }

        // One owner per synthetic root. External edits between transactions are detected;
        // concurrent out-of-process mutation during a transaction is unsupported.
        init(root: URL, cacheLimit: Int = 1024) {
            self.root = root
            self.cacheLimit = max(0, min(cacheLimit, 1024))
        }

        private func stamp(_ path: String) -> Stamp? {
            #if canImport(Darwin)
            var info = stat()
            guard lstat(path, &info) == 0, (info.st_mode & S_IFMT) == S_IFREG else { return nil }
            return Stamp(inode: UInt64(info.st_ino), device: Int64(info.st_dev), size: info.st_size,
                         changedSeconds: Int64(info.st_ctimespec.tv_sec), changedNanoseconds: Int64(info.st_ctimespec.tv_nsec))
            #else
            return nil
            #endif
        }

        private func stampGeneration(_ name: String) -> GenerationStamp? {
            let base = root.path + "/" + name
            #if canImport(Darwin)
            var info = stat()
            guard lstat(base, &info) == 0, (info.st_mode & S_IFMT) == S_IFDIR else { return nil }
            #endif
            guard let manifest = stamp(base + "/archive_manifest.json"),
                  let records = stamp(base + "/shadow_forecasts.jsonl") else { return nil }
            return GenerationStamp(manifest: manifest, records: records)
        }

        fileprivate func check(_ generations: [String], id: String, digest: String,
                               profile: (String, Double) -> Void) throws {
            let tick = ContinuousClock.now
            let names = Set(generations)
            guard claims.keys.allSatisfy(names.contains) else { throw CocoaError(.fileReadCorruptFile) }
            var current: [String: GenerationStamp] = [:]
            if generations.count <= cacheLimit {
                for name in generations { current[name] = stampGeneration(name) }
            }
            profile("cache_external_check", OfflineResearchVerification.elapsed(tick))
            if current.count != generations.count || current != stamps || claims.count != names.count {
                let start = ContinuousClock.now
                var verified: [String: String] = [:]
                var verifiedClaims: [String: (String, String)] = [:]
                for name in generations {
                    let (identity, hash) = try verify(name, profile: profile)
                    if let prior = claims[name], prior.0 != identity || prior.1 != hash {
                        throw CocoaError(.fileReadCorruptFile)
                    }
                    if names.count <= cacheLimit { verifiedClaims[name] = (identity, hash) }
                    if let prior = verified.updateValue(hash, forKey: identity), prior != hash {
                        throw CocoaError(.fileReadCorruptFile)
                    }
                }
                rebuilds += 1
                if current.count == generations.count, names.count <= cacheLimit {
                    stamps = current
                    digests = verified
                    claims = verifiedClaims
                } else {
                    stamps = [:]
                    digests = [:]
                    claims = [:]
                }
                profile("cache_rebuild", OfflineResearchVerification.elapsed(start))
                if let previous = verified[id], previous != digest { throw CocoaError(.fileWriteFileExists) }
                return
            }
            let lookup = ContinuousClock.now
            if let previous = digests[id], previous != digest {
                throw CocoaError(.fileWriteFileExists)
            }
            profile("conflict", OfflineResearchVerification.elapsed(lookup))
        }

        fileprivate func register(_ name: String, id: String, digest: String) {
            guard stamps.count < cacheLimit, let stamp = stampGeneration(name) else {
                stamps = [:]
                digests = [:]
                claims = [:]
                return
            }
            stamps[name] = stamp
            digests[id] = digest
            claims[name] = (id, digest)
        }

        private func verify(_ name: String, profile: (String, Double) -> Void) throws -> (String, String) {
            let generation = root.appendingPathComponent(name, isDirectory: true)
            var tick = ContinuousClock.now
            let raw = try Data(contentsOf: generation.appendingPathComponent("archive_manifest.json"))
            profile("manifest_read", OfflineResearchVerification.elapsed(tick))
            tick = .now
            let body = try JSONSerialization.jsonObject(with: raw) as? [String: Any]
            profile("manifest_parse", OfflineResearchVerification.elapsed(tick))
            tick = .now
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
            profile("historical_integrity", OfflineResearchVerification.elapsed(tick))
            return (id, digest)
        }
    }
}
