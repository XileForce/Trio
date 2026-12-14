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
    case featureContractMismatch = "REFERENCE_FEATURE_CONTRACT_MISMATCH"
    case outputChannelMismatch = "REFERENCE_OUTPUT_CHANNEL_MISMATCH"
    case validityMaskMismatch = "REFERENCE_VALIDITY_MASK_MISMATCH"
}

public struct ReferenceComponentPayload: Codable, Sendable, Equatable {
    public let horizons: [Int]
    public let outputChannels: [String]?
    public let shape: [Int]
    public let dtype: String
    public let values: [[Double]]
    public let validMask: [[Bool]]

    enum CodingKeys: String, CodingKey {
        case horizons
        case outputChannels = "output_channels"
        case shape
        case dtype
        case values
        case validMask = "valid_mask"
    }

    public init(
        horizons: [Int],
        outputChannels: [String]? = nil,
        shape: [Int],
        dtype: String = "float64",
        values: [[Double]],
        validMask: [[Bool]]
    ) {
        self.horizons = horizons
        self.outputChannels = outputChannels
        self.shape = shape
        self.dtype = dtype
        self.values = values
        self.validMask = validMask
    }
}

public struct CrossLanguageReferenceArchive: Codable, Sendable, Equatable {
    public let schemaVersion: String
    public let originIDs: [String]
    public let components: [String: ReferenceComponentPayload]

    enum CodingKeys: String, CodingKey {
        case schemaVersion = "schema_version"
        case originIDs = "origin_ids"
        case components
    }

    public init(
        schemaVersion: String = ReferenceManifestDocument.expectedSchemaVersion,
        originIDs: [String],
        components: [String: ReferenceComponentPayload]
    ) {
        self.schemaVersion = schemaVersion
        self.originIDs = originIDs
        self.components = components
    }
}

public struct ReferenceManifestDocument: Codable, Sendable, Equatable {
    public static let expectedSchemaVersion = "aegis.phase143_reference_bundle.v1"

    public let schemaVersion: String
    public let provenance: String
    public let freezeReceiptSHA256: String
    public let sampleID: String
    public let nOrigins: Int
    public let originIDs: [String]
    public let originBindingSHA256: String
    public let componentIdentities: [String]
    public let horizonOrdering: [String: [Int]]
    public let outputChannels: [String: [String]]?
    public let featureContracts: [String: [String]]
    public let referenceArchiveSHA256: String
    public let validityMaskSHA256: String

    enum CodingKeys: String, CodingKey {
        case schemaVersion = "schema_version"
        case provenance
        case freezeReceiptSHA256 = "freeze_receipt_sha256"
        case sampleID = "sample_id"
        case nOrigins = "n_origins"
        case originIDs = "origin_ids"
        case originBindingSHA256 = "origin_binding_sha256"
        case componentIdentities = "component_identities"
        case horizonOrdering = "horizon_ordering"
        case outputChannels = "output_channels"
        case featureContracts = "feature_contracts"
        case referenceArchiveSHA256 = "reference_archive_sha256"
        case validityMaskSHA256 = "validity_mask_sha256"
    }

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
        outputChannels: [String: [String]]? = nil,
        featureContracts: [String: [String]] = [:],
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
        self.outputChannels = outputChannels
        self.featureContracts = featureContracts
        self.referenceArchiveSHA256 = referenceArchiveSHA256
        self.validityMaskSHA256 = validityMaskSHA256
    }
}

public struct ReferenceBundleExpectation: Sendable, Equatable {
    public let expectedFreezeReceiptSHA256: String
    public let expectedOriginIDs: [String]
    public let expectedComponents: [String]
    public let expectedHorizonOrdering: [String: [Int]]
    public let expectedOutputChannels: [String: [String]]?
    public let expectedFeatureContracts: [String: [String]]?
    public let expectedValidityMaskSHA256: String?
    public let approvedProvenances: Set<String>

    public init(
        expectedFreezeReceiptSHA256: String,
        expectedOriginIDs: [String],
        expectedComponents: [String],
        expectedHorizonOrdering: [String: [Int]],
        expectedOutputChannels: [String: [String]]? = nil,
        expectedFeatureContracts: [String: [String]]? = nil,
        expectedValidityMaskSHA256: String? = nil,
        approvedProvenances: Set<String> = [
            "SYNTHETIC_REFERENCE_FIXTURE",
            "NEWLY_GENERATED_FROZEN_PYTHON_REFERENCE",
        ]
    ) {
        self.expectedFreezeReceiptSHA256 = expectedFreezeReceiptSHA256
        self.expectedOriginIDs = expectedOriginIDs
        self.expectedComponents = expectedComponents
        self.expectedHorizonOrdering = expectedHorizonOrdering
        self.expectedOutputChannels = expectedOutputChannels
        self.expectedFeatureContracts = expectedFeatureContracts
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

public struct VerifiedReferenceBundle: Sendable, Equatable {
    public let report: ReferenceVerificationReport
    public let manifest: ReferenceManifestDocument?
    public let archive: CrossLanguageReferenceArchive?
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

    public static func validityMaskSHA256(
        components: [String: ReferenceComponentPayload]
    ) -> String {
        var buffer = ""
        for cid in components.keys.sorted() {
            let mask = components[cid]?.validMask ?? []
            let bits = mask.flatMap { $0 }.map { $0 ? "1" : "0" }.joined()
            buffer += "\(cid):\(bits)\n"
        }
        return sha256Hex(data: Data(buffer.utf8))
    }

    public static func verifyAndLoad(
        archiveURL: URL,
        manifestURL: URL,
        expectation: ReferenceBundleExpectation
    ) -> VerifiedReferenceBundle {
        func fail(
            _ status: ReferenceVerificationStatus,
            archiveSHA: String? = nil,
            _ reason: String
        ) -> VerifiedReferenceBundle {
            VerifiedReferenceBundle(
                report: ReferenceVerificationReport(
                    status: status,
                    verified: false,
                    computedArchiveSHA256: archiveSHA,
                    reasons: [reason]
                ),
                manifest: nil,
                archive: nil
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

        let archive: CrossLanguageReferenceArchive
        do {
            archive = try JSONDecoder().decode(CrossLanguageReferenceArchive.self, from: archiveData)
        } catch {
            return fail(.invalidManifest, archiveSHA: actualArchiveSHA, "invalid_reference_archive_json:\(error)")
        }
        guard archive.schemaVersion == ReferenceManifestDocument.expectedSchemaVersion else {
            return fail(.invalidManifest, archiveSHA: actualArchiveSHA, "unexpected_archive_schema")
        }
        guard manifest.nOrigins == expectation.expectedOriginIDs.count,
              manifest.originIDs == expectation.expectedOriginIDs,
              archive.originIDs == expectation.expectedOriginIDs,
              manifest.originBindingSHA256 == originBindingSHA256(expectation.expectedOriginIDs) else {
            return fail(.originMismatch, archiveSHA: actualArchiveSHA, "origin_ids_or_binding_mismatch")
        }
        guard Set(manifest.componentIdentities) == Set(expectation.expectedComponents),
              manifest.componentIdentities.count == expectation.expectedComponents.count,
              Set(archive.components.keys) == Set(expectation.expectedComponents) else {
            return fail(.componentCoverageMismatch, archiveSHA: actualArchiveSHA, "component_coverage_mismatch")
        }
        guard manifest.horizonOrdering == expectation.expectedHorizonOrdering else {
            return fail(.horizonMismatch, archiveSHA: actualArchiveSHA, "horizon_ordering_mismatch")
        }
        for (cid, expectedHorizons) in expectation.expectedHorizonOrdering {
            guard archive.components[cid]?.horizons == expectedHorizons else {
                return fail(.horizonMismatch, archiveSHA: actualArchiveSHA, "archive_horizon_mismatch:\(cid)")
            }
        }
        if let expChannels = expectation.expectedOutputChannels {
            guard manifest.outputChannels == expChannels else {
                return fail(.outputChannelMismatch, archiveSHA: actualArchiveSHA, "manifest_output_channel_mismatch")
            }
            for (cid, expectedCh) in expChannels {
                guard archive.components[cid]?.outputChannels == expectedCh else {
                    return fail(.outputChannelMismatch, archiveSHA: actualArchiveSHA, "archive_output_channel_mismatch:\(cid)")
                }
            }
        }
        if let expFeatures = expectation.expectedFeatureContracts,
           manifest.featureContracts != expFeatures {
            return fail(.featureContractMismatch, archiveSHA: actualArchiveSHA, "feature_contract_mismatch")
        }

        let computedMaskSHA = validityMaskSHA256(components: archive.components)
        guard manifest.validityMaskSHA256 == computedMaskSHA else {
            return fail(.validityMaskMismatch, archiveSHA: actualArchiveSHA, "validity_mask_sha256_mismatch")
        }
        if let expMaskSHA = expectation.expectedValidityMaskSHA256,
           computedMaskSHA != expMaskSHA {
            return fail(.validityMaskMismatch, archiveSHA: actualArchiveSHA, "expected_validity_mask_sha256_mismatch")
        }

        return VerifiedReferenceBundle(
            report: ReferenceVerificationReport(
                status: .verified,
                verified: true,
                computedArchiveSHA256: actualArchiveSHA,
                reasons: []
            ),
            manifest: manifest,
            archive: archive
        )
    }

    public static func verify(
        archiveURL: URL,
        manifestURL: URL,
        expectation: ReferenceBundleExpectation
    ) -> ReferenceVerificationReport {
        verifyAndLoad(
            archiveURL: archiveURL,
            manifestURL: manifestURL,
            expectation: expectation
        ).report
    }
}
