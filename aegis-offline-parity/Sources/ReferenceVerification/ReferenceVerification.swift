#if !os(macOS)
#error("ReferenceVerification is macOS desktop-only and must never be compiled for iOS/mobile targets.")
#endif

import CryptoKit
import Foundation

public enum ReferenceVerificationStatus: String, Codable, Sendable, Equatable {
    case verified = "REFERENCE_BUNDLE_VERIFIED"
    case missingFile = "REFERENCE_BUNDLE_MISSING"
    case invalidManifest = "REFERENCE_MANIFEST_INVALID"
    case freezeReceiptMismatch = "REFERENCE_FREEZE_RECEIPT_MISMATCH"
    case archiveDigestMismatch = "REFERENCE_ARCHIVE_DIGEST_MISMATCH"
    case originMismatch = "REFERENCE_ORIGIN_MISMATCH"
    case horizonMismatch = "REFERENCE_HORIZON_MISMATCH"
    case componentCoverageMismatch = "REFERENCE_COMPONENT_COVERAGE_MISMATCH"
    case validityMaskMismatch = "REFERENCE_VALIDITY_MASK_MISMATCH"
}

public struct ReferenceManifestDocument: Codable, Sendable, Equatable {
    public static let expectedSchemaVersion = "aegis.phase142_reference_manifest.v1"

    public let schemaVersion: String
    public let provenance: String
    public let freezeReceiptSHA256: String
    public let sampleID: String
    public let nOrigins: Int
    public let originIDs: [String]
    public let originBindingSHA256: String
    public let componentIdentities: [String]
    public let horizonOrdering: [String: [Int]]
    public let referenceArchiveSHA256: String
    public let validityMaskSHA256: String

    public init(
        schemaVersion: String = expectedSchemaVersion,
        provenance: String,
        freezeReceiptSHA256: String,
        sampleID: String,
        nOrigins: Int,
        originIDs: [String],
        originBindingSHA256: String,
        componentIdentities: [String],
        horizonOrdering: [String: [Int]],
        referenceArchiveSHA256: String,
        validityMaskSHA256: String
    ) {
        self.schemaVersion = schemaVersion
        self.provenance = provenance
        self.freezeReceiptSHA256 = freezeReceiptSHA256
        self.sampleID = sampleID
        self.nOrigins = nOrigins
        self.originIDs = originIDs
        self.originBindingSHA256 = originBindingSHA256
        self.componentIdentities = componentIdentities
        self.horizonOrdering = horizonOrdering
        self.referenceArchiveSHA256 = referenceArchiveSHA256
        self.validityMaskSHA256 = validityMaskSHA256
    }
}

public struct ReferenceBundleExpectation: Sendable, Equatable {
    public let expectedFreezeReceiptSHA256: String
    public let expectedOriginIDs: [String]
    public let expectedComponents: [String]
    public let expectedHorizonOrdering: [String: [Int]]
    public let expectedValidityMaskSHA256: String
    public let approvedProvenances: Set<String>

    public init(
        expectedFreezeReceiptSHA256: String,
        expectedOriginIDs: [String],
        expectedComponents: [String],
        expectedHorizonOrdering: [String: [Int]],
        expectedValidityMaskSHA256: String,
        approvedProvenances: Set<String> = [
            "SYNTHETIC_REFERENCE_FIXTURE",
            "NEWLY_GENERATED_FROZEN_PYTHON_REFERENCE",
        ]
    ) {
        self.expectedFreezeReceiptSHA256 = expectedFreezeReceiptSHA256
        self.expectedOriginIDs = expectedOriginIDs
        self.expectedComponents = expectedComponents
        self.expectedHorizonOrdering = expectedHorizonOrdering
        self.expectedValidityMaskSHA256 = expectedValidityMaskSHA256
        self.approvedProvenances = approvedProvenances
    }
}

public struct ReferenceVerificationReport: Codable, Sendable, Equatable {
    public let status: ReferenceVerificationStatus
    public let verified: Bool
    public let computedArchiveSHA256: String?
    public let reasons: [String]

    public init(
        status: ReferenceVerificationStatus,
        verified: Bool,
        computedArchiveSHA256: String?,
        reasons: [String]
    ) {
        self.status = status
        self.verified = verified
        self.computedArchiveSHA256 = computedArchiveSHA256
        self.reasons = reasons
    }
}

public enum ReferenceBundleVerifier {
    public static func sha256Hex(data: Data) -> String {
        let digest = SHA256.hash(data: data)
        return digest.map { String(format: "%02x", $0) }.joined()
    }

    public static func originBindingSHA256(_ originIDs: [String]) -> String {
        let joined = originIDs.joined(separator: "\n")
        return sha256Hex(data: Data(joined.utf8))
    }

    public static func verify(
        archiveURL: URL,
        manifestURL: URL,
        expectation: ReferenceBundleExpectation
    ) -> ReferenceVerificationReport {
        func fail(
            _ status: ReferenceVerificationStatus,
            archiveSHA: String? = nil,
            _ reason: String
        ) -> ReferenceVerificationReport {
            ReferenceVerificationReport(
                status: status,
                verified: false,
                computedArchiveSHA256: archiveSHA,
                reasons: [reason]
            )
        }

        guard FileManager.default.fileExists(atPath: archiveURL.path),
              FileManager.default.fileExists(atPath: manifestURL.path) else {
            return fail(.missingFile, "missing_reference_archive_or_manifest")
        }

        let archiveData: Data
        let manifest: ReferenceManifestDocument
        do {
            archiveData = try Data(contentsOf: archiveURL)
            let manifestData = try Data(contentsOf: manifestURL)
            manifest = try JSONDecoder().decode(ReferenceManifestDocument.self, from: manifestData)
        } catch {
            return fail(.invalidManifest, "invalid_reference_manifest_or_archive:\(error)")
        }

        let actualArchiveSHA = sha256Hex(data: archiveData)
        guard manifest.schemaVersion == ReferenceManifestDocument.expectedSchemaVersion else {
            return fail(.invalidManifest, archiveSHA: actualArchiveSHA, "unexpected_manifest_schema")
        }
        guard expectation.approvedProvenances.contains(manifest.provenance) else {
            return fail(.invalidManifest, archiveSHA: actualArchiveSHA, "unapproved_reference_provenance")
        }
        guard manifest.freezeReceiptSHA256 == expectation.expectedFreezeReceiptSHA256 else {
            return fail(.freezeReceiptMismatch, archiveSHA: actualArchiveSHA, "freeze_receipt_mismatch")
        }
        guard manifest.referenceArchiveSHA256 == actualArchiveSHA else {
            return fail(.archiveDigestMismatch, archiveSHA: actualArchiveSHA, "reference_archive_sha256_mismatch")
        }
        guard manifest.nOrigins == expectation.expectedOriginIDs.count,
              manifest.originIDs == expectation.expectedOriginIDs,
              manifest.originBindingSHA256 == originBindingSHA256(expectation.expectedOriginIDs) else {
            return fail(.originMismatch, archiveSHA: actualArchiveSHA, "origin_ids_or_binding_mismatch")
        }
        guard Set(manifest.componentIdentities) == Set(expectation.expectedComponents),
              manifest.componentIdentities.count == expectation.expectedComponents.count else {
            return fail(.componentCoverageMismatch, archiveSHA: actualArchiveSHA, "component_coverage_mismatch")
        }
        guard manifest.horizonOrdering == expectation.expectedHorizonOrdering else {
            return fail(.horizonMismatch, archiveSHA: actualArchiveSHA, "horizon_ordering_mismatch")
        }
        guard manifest.validityMaskSHA256 == expectation.expectedValidityMaskSHA256 else {
            return fail(.validityMaskMismatch, archiveSHA: actualArchiveSHA, "validity_mask_sha256_mismatch")
        }

        return ReferenceVerificationReport(
            status: .verified,
            verified: true,
            computedArchiveSHA256: actualArchiveSHA,
            reasons: []
        )
    }
}
