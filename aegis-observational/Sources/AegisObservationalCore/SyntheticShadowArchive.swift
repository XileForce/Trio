import Foundation

public enum SyntheticShadowArchive {
    private static let publicationLock = NSLock()

    static func publish(record: [String: Any], id: String, root: URL) throws -> String {
        let options: JSONSerialization.WritingOptions = [.sortedKeys, .withoutEscapingSlashes]
        let line = try JSONSerialization.data(withJSONObject: record, options: options)
        return try publish(line: line, id: id, root: root)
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

    private static func publish(line: Data, id: String, root: URL) throws -> String {
        publicationLock.lock()
        defer { publicationLock.unlock() }
        let fm = FileManager.default
        try Task.checkCancellation()
        try fm.createDirectory(at: root, withIntermediateDirectories: true)
        let recordDigest = SHA256Digest.hex(line)
        for existing in try fm.contentsOfDirectory(at: root, includingPropertiesForKeys: nil, options: .skipsHiddenFiles) {
            let manifest = existing.appendingPathComponent("archive_manifest.json")
            if fm.fileExists(atPath: manifest.path),
               let body = try JSONSerialization.jsonObject(with: Data(contentsOf: manifest)) as? [String: Any],
               let digests = body["record_digests"] as? [String: String], let previous = digests[id],
               previous != recordDigest {
                throw CocoaError(.fileWriteFileExists)
            }
        }
        let snapshot = UUID().uuidString
        let partial = root.appendingPathComponent(".\(snapshot).pending", isDirectory: true)
        let published = root.appendingPathComponent(snapshot, isDirectory: true)
        try fm.createDirectory(at: partial, withIntermediateDirectories: false)
        defer { try? fm.removeItem(at: partial) }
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
        let recordsURL = partial.appendingPathComponent("shadow_forecasts.jsonl")
        let manifestURL = partial.appendingPathComponent("archive_manifest.json")
        try payload.write(to: recordsURL, options: .atomic)
        try manifest.write(to: manifestURL, options: .atomic)
        guard try Data(contentsOf: recordsURL) == payload, try Data(contentsOf: manifestURL) == manifest else {
            throw CocoaError(.fileReadCorruptFile)
        }
        #if os(iOS)
        for file in [recordsURL, manifestURL] {
            try fm.setAttributes([.protectionKey: FileProtectionType.complete], ofItemAtPath: file.path)
        }
        #endif
        try Task.checkCancellation()
        try fm.moveItem(at: partial, to: published)
        return archiveDigest
    }
}
