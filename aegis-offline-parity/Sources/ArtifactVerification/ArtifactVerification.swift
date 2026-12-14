#if !os(macOS)
#error("ArtifactVerification is macOS desktop-only and must never be compiled for iOS/mobile targets.")
#endif

import CryptoKit
import Foundation

public enum PinnedFreezeInventory {
    public static let freezeReceiptSHA256 =
        "94afb3a35848ae8c92d1bd5972509ae3330697245d7c27e9457f3f8636429ec4"
    public static let boundFileCount = 41
    public static let sealedEpochFileCount = 302
    public static let lightgbmBoosters = 206
    public static let lightgbmTrees = 8240
    public static let lightgbmNodes = 502640
    public static let lstmParameters = 31177
}

public enum ArtifactTrustPolicy: Sendable, Equatable {
    case syntheticOnly
    case ownerAuthorizedOfflineResearch(expectedFreezeReceiptSHA256: String)
    case privateOffline(reviewApproved: Bool, reviewerID: String?)
}

public enum ArtifactAuthenticationStatus: String, Codable, Sendable, Equatable {
    case authenticatedSynthetic = "AUTHENTICATED_SYNTHETIC"
    case authenticatedOwnerAuthorizedPrivate = "AUTHENTICATED_OWNER_AUTHORIZED_PRIVATE"
    case authenticatedReviewedPrivate = "AUTHENTICATED_REVIEWED_PRIVATE"
    case awaitingIndependentReview = "PRIVATE_EXECUTION_AWAITING_INDEPENDENT_REVIEW"
    case unsafeArtifactPath = "UNSAFE_ARTIFACT_PATH"
    case duplicateComponent = "DUPLICATE_AUTHENTICATED_COMPONENT"
    case freezeReceiptMismatch = "FREEZE_RECEIPT_MISMATCH"
    case artifactDigestMismatch = "ARTIFACT_DIGEST_MISMATCH"
    case packageContentsMismatch = "PACKAGE_CONTENTS_MISMATCH"
    case manifestDigestMismatch = "MANIFEST_DIGEST_MISMATCH"
    case roleMismatch = "COMPONENT_OR_GRAPH_ROLE_MISMATCH"
    case dependencyMismatch = "DEPENDENCY_OR_CALIBRATION_MISMATCH"
    case preprocessingMismatch = "PREPROCESSING_IDENTITY_MISMATCH"
    case featureContractMismatch = "FEATURE_SCHEMA_OR_ORDER_MISMATCH"
    case horizonMismatch = "HORIZON_ASSOCIATION_MISMATCH"
    case referenceSampleMismatch = "REFERENCE_SAMPLE_MISMATCH"
    case syntheticLoaderRejectedPrivate = "SYNTHETIC_LOADER_REJECTED_PRIVATE_ARTIFACT"
    case missingArtifact = "MISSING_ARTIFACT"
}

public struct ExpectedArtifactContract: Sendable, Equatable {
    public let componentID: String
    public let expectedFreezeReceiptSHA256: String
    public let expectedManifestSHA256: String
    public let expectedManifestIdentity: String
    public let expectedArtifactSHA256: String
    /// Optional relative-path -> SHA-256 map for directory/package artifacts (e.g. `.mlpackage`).
    public let expectedPackageFilesSHA256: [String: String]?
    public let expectedComponentRole: String
    public let expectedGraphRole: String
    public let expectedFeatureSchemaID: String
    public let expectedFeatureOrder: [String]
    public let expectedNumericalDependencyID: String
    public let expectedHorizonAssociation: [Int]
    public let expectedPreprocessingID: String
    public let expectedCalibrationID: String
    public let expectedResidualDependencyID: String
    public let expectedReferenceSampleID: String
    public let isSyntheticFixture: Bool

    public init(
        componentID: String,
        expectedFreezeReceiptSHA256: String,
        expectedManifestSHA256: String,
        expectedManifestIdentity: String,
        expectedArtifactSHA256: String,
        expectedPackageFilesSHA256: [String: String]? = nil,
        expectedComponentRole: String,
        expectedGraphRole: String,
        expectedFeatureSchemaID: String,
        expectedFeatureOrder: [String],
        expectedNumericalDependencyID: String,
        expectedHorizonAssociation: [Int],
        expectedPreprocessingID: String,
        expectedCalibrationID: String,
        expectedResidualDependencyID: String,
        expectedReferenceSampleID: String,
        isSyntheticFixture: Bool
    ) {
        self.componentID = componentID
        self.expectedFreezeReceiptSHA256 = expectedFreezeReceiptSHA256
        self.expectedManifestSHA256 = expectedManifestSHA256
        self.expectedManifestIdentity = expectedManifestIdentity
        self.expectedArtifactSHA256 = expectedArtifactSHA256
        self.expectedPackageFilesSHA256 = expectedPackageFilesSHA256
        self.expectedComponentRole = expectedComponentRole
        self.expectedGraphRole = expectedGraphRole
        self.expectedFeatureSchemaID = expectedFeatureSchemaID
        self.expectedFeatureOrder = expectedFeatureOrder
        self.expectedNumericalDependencyID = expectedNumericalDependencyID
        self.expectedHorizonAssociation = expectedHorizonAssociation
        self.expectedPreprocessingID = expectedPreprocessingID
        self.expectedCalibrationID = expectedCalibrationID
        self.expectedResidualDependencyID = expectedResidualDependencyID
        self.expectedReferenceSampleID = expectedReferenceSampleID
        self.isSyntheticFixture = isSyntheticFixture
    }
}

public struct DiskArtifactManifest: Codable, Sendable, Equatable {
    public let freezeReceiptSHA256: String
    public let manifestIdentity: String
    public let componentRole: String
    public let graphRole: String
    public let featureSchemaID: String
    public let featureOrder: [String]
    public let numericalDependencyID: String
    public let horizonAssociation: [Int]
    public let preprocessingID: String
    public let calibrationID: String
    public let residualDependencyID: String
    public let referenceSampleID: String
    public let isSyntheticFixture: Bool

    public init(
        freezeReceiptSHA256: String,
        manifestIdentity: String,
        componentRole: String,
        graphRole: String,
        featureSchemaID: String,
        featureOrder: [String],
        numericalDependencyID: String,
        horizonAssociation: [Int],
        preprocessingID: String,
        calibrationID: String,
        residualDependencyID: String,
        referenceSampleID: String,
        isSyntheticFixture: Bool
    ) {
        self.freezeReceiptSHA256 = freezeReceiptSHA256
        self.manifestIdentity = manifestIdentity
        self.componentRole = componentRole
        self.graphRole = graphRole
        self.featureSchemaID = featureSchemaID
        self.featureOrder = featureOrder
        self.numericalDependencyID = numericalDependencyID
        self.horizonAssociation = horizonAssociation
        self.preprocessingID = preprocessingID
        self.calibrationID = calibrationID
        self.residualDependencyID = residualDependencyID
        self.referenceSampleID = referenceSampleID
        self.isSyntheticFixture = isSyntheticFixture
    }
}

public struct DiskArtifactSubmission: Sendable {
    public let artifactURL: URL
    public let manifestURL: URL
    public let allowedRootURL: URL?
    public let expected: ExpectedArtifactContract

    public init(
        artifactURL: URL,
        manifestURL: URL,
        allowedRootURL: URL? = nil,
        expected: ExpectedArtifactContract
    ) {
        self.artifactURL = artifactURL
        self.manifestURL = manifestURL
        self.allowedRootURL = allowedRootURL
        self.expected = expected
    }
}

public struct ArtifactAuthenticationReport: Codable, Sendable, Equatable {
    public let status: ArtifactAuthenticationStatus
    public let authenticated: Bool
    public let componentID: String
    public let authenticatedArtifactPath: String?
    public let computedArtifactSHA256: String?
    public let computedManifestSHA256: String?
    public let reasons: [String]
}

public enum ArtifactAuthenticator {
    public static func sha256Hex(fileURL: URL) throws -> String {
        let data = try Data(contentsOf: fileURL)
        let digest = SHA256.hash(data: data)
        return digest.map { String(format: "%02x", $0) }.joined()
    }

    public static func isSafePath(_ url: URL, under rootURL: URL?) -> Bool {
        let path = url.path
        if path.contains("\0") || path.split(separator: "/").contains("..") {
            return false
        }
        let fm = FileManager.default
        if let attrs = try? fm.attributesOfItem(atPath: path),
           let ftype = attrs[.type] as? FileAttributeType,
           ftype == .typeSymbolicLink {
            return false
        }
        if let rootURL {
            let resolvedRoot = rootURL.resolvingSymlinksInPath().standardizedFileURL.path
            let resolvedPath = url.resolvingSymlinksInPath().standardizedFileURL.path
            if resolvedPath != resolvedRoot && !resolvedPath.hasPrefix(resolvedRoot + "/") {
                return false
            }
        }
        return true
    }

    public static func packageFilesSHA256(packageURL: URL) throws -> [String: String] {
        let fm = FileManager.default
        let resolvedPkg = packageURL.resolvingSymlinksInPath().standardizedFileURL
        guard let enumerator = fm.enumerator(
            at: resolvedPkg,
            includingPropertiesForKeys: [.isRegularFileKey, .isSymbolicLinkKey],
            options: [.skipsHiddenFiles]
        ) else {
            throw NSError(domain: "ArtifactVerification", code: 1)
        }
        var result: [String: String] = [:]
        let basePrefix = resolvedPkg.path.hasSuffix("/") ? resolvedPkg.path : resolvedPkg.path + "/"
        while let item = enumerator.nextObject() as? URL {
            let vals = try item.resourceValues(forKeys: [.isRegularFileKey, .isSymbolicLinkKey])
            if vals.isSymbolicLink == true {
                throw NSError(domain: "ArtifactVerification", code: 2)
            }
            if vals.isRegularFile == true {
                let full = item.resolvingSymlinksInPath().standardizedFileURL.path
                guard full.hasPrefix(basePrefix) else {
                    throw NSError(domain: "ArtifactVerification", code: 3)
                }
                let rel = String(full.dropFirst(basePrefix.count))
                result[rel] = try sha256Hex(fileURL: item)
            }
        }
        return result
    }

    /// Rejects any attempt to load a non-synthetic artifact through the
    /// synthetic-only admission path (preserving existing provenance guards).
    public static func enforceSyntheticOnlyLoaderGuard(
        manifest: DiskArtifactManifest
    ) -> ArtifactAuthenticationStatus? {
        guard manifest.isSyntheticFixture else {
            return .syntheticLoaderRejectedPrivate
        }
        return nil
    }

    public static func authenticateBatch(
        _ submissions: [DiskArtifactSubmission],
        policy: ArtifactTrustPolicy
    ) -> [ArtifactAuthenticationReport] {
        var seenIDs = Set<String>()
        return submissions.map { sub in
            if !seenIDs.insert(sub.expected.componentID).inserted {
                return ArtifactAuthenticationReport(
                    status: .duplicateComponent,
                    authenticated: false,
                    componentID: sub.expected.componentID,
                    authenticatedArtifactPath: nil,
                    computedArtifactSHA256: nil,
                    computedManifestSHA256: nil,
                    reasons: ["duplicate_component_submission:\(sub.expected.componentID)"]
                )
            }
            return authenticate(sub, policy: policy)
        }
    }

    public static func authenticate(
        _ submission: DiskArtifactSubmission,
        policy: ArtifactTrustPolicy
    ) -> ArtifactAuthenticationReport {
        let exp = submission.expected
        func fail(
            _ status: ArtifactAuthenticationStatus,
            artifactSHA: String? = nil,
            manifestSHA: String? = nil,
            _ reason: String
        ) -> ArtifactAuthenticationReport {
            ArtifactAuthenticationReport(
                status: status,
                authenticated: false,
                componentID: exp.componentID,
                authenticatedArtifactPath: nil,
                computedArtifactSHA256: artifactSHA,
                computedManifestSHA256: manifestSHA,
                reasons: [reason]
            )
        }

        guard isSafePath(submission.artifactURL, under: submission.allowedRootURL),
              isSafePath(submission.manifestURL, under: submission.allowedRootURL) else {
            return fail(.unsafeArtifactPath, "unsafe_or_escaping_artifact_path")
        }

        let fm = FileManager.default
        var isDir: ObjCBool = false
        guard fm.fileExists(atPath: submission.artifactURL.path, isDirectory: &isDir),
              fm.fileExists(atPath: submission.manifestURL.path) else {
            return fail(.missingArtifact, "missing_artifact_or_manifest_file")
        }

        let actualManifestSHA: String
        let actualArtifactSHA: String
        let manifest: DiskArtifactManifest
        do {
            actualManifestSHA = try sha256Hex(fileURL: submission.manifestURL)
            let data = try Data(contentsOf: submission.manifestURL)
            manifest = try JSONDecoder().decode(DiskArtifactManifest.self, from: data)

            if isDir.boolValue {
                let pkgMap = try packageFilesSHA256(packageURL: submission.artifactURL)
                guard let expectedPkgMap = exp.expectedPackageFilesSHA256,
                      pkgMap == expectedPkgMap else {
                    return fail(
                        .packageContentsMismatch,
                        manifestSHA: actualManifestSHA,
                        "package_contents_sha256_mismatch"
                    )
                }
                let canonicalPkgString = pkgMap.keys.sorted()
                    .map { "\($0):\(pkgMap[$0] ?? "")" }
                    .joined(separator: "\n")
                let digest = SHA256.hash(data: Data(canonicalPkgString.utf8))
                actualArtifactSHA = digest.map { String(format: "%02x", $0) }.joined()
            } else {
                actualArtifactSHA = try sha256Hex(fileURL: submission.artifactURL)
            }
        } catch {
            return fail(.missingArtifact, "unreadable_artifact_or_manifest:\(error)")
        }

        switch policy {
        case .syntheticOnly:
            if let guardFailure = enforceSyntheticOnlyLoaderGuard(manifest: manifest) {
                return fail(
                    guardFailure,
                    artifactSHA: actualArtifactSHA,
                    manifestSHA: actualManifestSHA,
                    "synthetic_loader_refused_personalized_artifact"
                )
            }
            if !exp.isSyntheticFixture {
                return fail(
                    .awaitingIndependentReview,
                    artifactSHA: actualArtifactSHA,
                    manifestSHA: actualManifestSHA,
                    "private_execution_awaiting_independent_review"
                )
            }
        case let .ownerAuthorizedOfflineResearch(expectedReceipt):
            guard expectedReceipt == PinnedFreezeInventory.freezeReceiptSHA256,
                  manifest.freezeReceiptSHA256 == PinnedFreezeInventory.freezeReceiptSHA256 else {
                return fail(
                    .freezeReceiptMismatch,
                    artifactSHA: actualArtifactSHA,
                    manifestSHA: actualManifestSHA,
                    "owner_authorized_pinned_freeze_receipt_mismatch"
                )
            }
            guard !manifest.isSyntheticFixture, !exp.isSyntheticFixture else {
                return fail(
                    .roleMismatch,
                    artifactSHA: actualArtifactSHA,
                    manifestSHA: actualManifestSHA,
                    "private_artifact_must_not_be_labeled_synthetic"
                )
            }
        case let .privateOffline(reviewApproved, reviewerID):
            guard reviewApproved,
                  let reviewerID,
                  !reviewerID.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
                return fail(
                    .awaitingIndependentReview,
                    artifactSHA: actualArtifactSHA,
                    manifestSHA: actualManifestSHA,
                    "private_execution_awaiting_independent_review"
                )
            }
            if !manifest.isSyntheticFixture,
               manifest.freezeReceiptSHA256 != PinnedFreezeInventory.freezeReceiptSHA256 {
                return fail(
                    .freezeReceiptMismatch,
                    artifactSHA: actualArtifactSHA,
                    manifestSHA: actualManifestSHA,
                    "pinned_freeze_receipt_mismatch"
                )
            }
        }

        guard actualManifestSHA == exp.expectedManifestSHA256,
              manifest.manifestIdentity == exp.expectedManifestIdentity else {
            return fail(
                .manifestDigestMismatch,
                artifactSHA: actualArtifactSHA,
                manifestSHA: actualManifestSHA,
                "manifest_digest_or_identity_mismatch"
            )
        }
        guard manifest.freezeReceiptSHA256 == exp.expectedFreezeReceiptSHA256 else {
            return fail(
                .freezeReceiptMismatch,
                artifactSHA: actualArtifactSHA,
                manifestSHA: actualManifestSHA,
                "freeze_receipt_mismatch"
            )
        }
        guard actualArtifactSHA == exp.expectedArtifactSHA256 else {
            return fail(
                .artifactDigestMismatch,
                artifactSHA: actualArtifactSHA,
                manifestSHA: actualManifestSHA,
                "artifact_sha256_mismatch"
            )
        }
        guard manifest.componentRole == exp.expectedComponentRole,
              manifest.graphRole == exp.expectedGraphRole else {
            return fail(
                .roleMismatch,
                artifactSHA: actualArtifactSHA,
                manifestSHA: actualManifestSHA,
                "component_or_graph_role_mismatch"
            )
        }
        guard manifest.residualDependencyID == exp.expectedResidualDependencyID,
              manifest.calibrationID == exp.expectedCalibrationID,
              manifest.numericalDependencyID == exp.expectedNumericalDependencyID else {
            return fail(
                .dependencyMismatch,
                artifactSHA: actualArtifactSHA,
                manifestSHA: actualManifestSHA,
                "dependency_or_calibration_mismatch"
            )
        }
        guard manifest.preprocessingID == exp.expectedPreprocessingID else {
            return fail(
                .preprocessingMismatch,
                artifactSHA: actualArtifactSHA,
                manifestSHA: actualManifestSHA,
                "preprocessing_identity_mismatch"
            )
        }
        guard manifest.featureSchemaID == exp.expectedFeatureSchemaID,
              manifest.featureOrder == exp.expectedFeatureOrder else {
            return fail(
                .featureContractMismatch,
                artifactSHA: actualArtifactSHA,
                manifestSHA: actualManifestSHA,
                "feature_schema_or_order_mismatch"
            )
        }
        guard manifest.horizonAssociation == exp.expectedHorizonAssociation else {
            return fail(
                .horizonMismatch,
                artifactSHA: actualArtifactSHA,
                manifestSHA: actualManifestSHA,
                "horizon_association_mismatch"
            )
        }
        guard manifest.referenceSampleID == exp.expectedReferenceSampleID else {
            return fail(
                .referenceSampleMismatch,
                artifactSHA: actualArtifactSHA,
                manifestSHA: actualManifestSHA,
                "reference_sample_mismatch"
            )
        }

        let status: ArtifactAuthenticationStatus
        if manifest.isSyntheticFixture {
            status = .authenticatedSynthetic
        } else if case .ownerAuthorizedOfflineResearch = policy {
            status = .authenticatedOwnerAuthorizedPrivate
        } else {
            status = .authenticatedReviewedPrivate
        }
        return ArtifactAuthenticationReport(
            status: status,
            authenticated: true,
            componentID: exp.componentID,
            authenticatedArtifactPath: submission.artifactURL.resolvingSymlinksInPath().standardizedFileURL.path,
            computedArtifactSHA256: actualArtifactSHA,
            computedManifestSHA256: actualManifestSHA,
            reasons: []
        )
    }
}
