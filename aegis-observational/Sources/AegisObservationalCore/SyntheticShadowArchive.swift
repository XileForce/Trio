import Foundation

enum SyntheticShadowArchive {
    static func publish(record: [String: Any], id: String, root: URL) throws -> String {
        let fm = FileManager.default
        try Task.checkCancellation()
        try fm.createDirectory(at: root, withIntermediateDirectories: true)
        let snapshot = UUID().uuidString
        let partial = root.appendingPathComponent(".\(snapshot).pending", isDirectory: true)
        let published = root.appendingPathComponent(snapshot, isDirectory: true)
        try fm.createDirectory(at: partial, withIntermediateDirectories: false)
        defer { try? fm.removeItem(at: partial) }
        let options: JSONSerialization.WritingOptions = [.sortedKeys, .withoutEscapingSlashes]
        let line = try JSONSerialization.data(withJSONObject: record, options: options)
        let payload = line + Data([0x0A])
        let archiveDigest = SHA256Digest.hex(payload)
        let manifest = try JSONSerialization.data(withJSONObject: [
            "schema_version": "aegis_shadow_archive_v2",
            "snapshot_id": snapshot,
            "record_count": 1,
            "record_digests": [id: SHA256Digest.hex(line)],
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
