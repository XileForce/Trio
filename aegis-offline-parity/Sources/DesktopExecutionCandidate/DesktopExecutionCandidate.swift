#if !os(macOS)
#error("DesktopExecutionCandidate is macOS desktop-only and must never be compiled for iOS/mobile targets.")
#endif

import AegisOfflineParityCore
import ArtifactVerification
import CoreML
import Foundation
import ReferenceVerification

public enum PortfolioFeatureDimensions {
    public static let dedicatedShortHorizon = 44
    public static let extended = 72
    public static let horizonConditioned = 73
    public static let residualProjection = 46
    public static let contextualRawChannels = 19
    public static let contextualMissingnessChannels = 19
    public static let contextualInputShape = [1, 288, 38]
    public static let contextualOutputShape = [1, 48, 3]
}

public enum DesktopExecutionDisposition: String, Codable, Sendable, Equatable {
    case syntheticExecutionPassed = "SYNTHETIC_EXECUTION_PASSED"
    case awaitingIndependentReview = "PRIVATE_EXECUTION_AWAITING_INDEPENDENT_REVIEW"
    case artifactAuthenticationFailed = "ARTIFACT_AUTHENTICATION_FAILED"
    case referenceIntegrityFailed = "REFERENCE_INTEGRITY_FAILED"
    case featureContractFailed = "FEATURE_CONTRACT_FAILED"
    case numericalParityFailed = "NUMERICAL_PARITY_FAILED"
}

public struct ComponentPreparedArrays: Sendable, Equatable {
    public let horizons: [Int]
    public let originIDs: [String]
    public let outputShape: [Int]
    public let actualValues: [[Double]]
    public let actualMask: [[Bool]]
    public let referenceValues: [[Double]]
    public let referenceMask: [[Bool]]

    public init(
        horizons: [Int],
        originIDs: [String],
        outputShape: [Int],
        actualValues: [[Double]],
        actualMask: [[Bool]],
        referenceValues: [[Double]],
        referenceMask: [[Bool]]
    ) {
        self.horizons = horizons
        self.originIDs = originIDs
        self.outputShape = outputShape
        self.actualValues = actualValues
        self.actualMask = actualMask
        self.referenceValues = referenceValues
        self.referenceMask = referenceMask
    }
}

public struct PreparedPortfolioInputs: Sendable {
    public let componentInputs: [String: [[Double]]]
    public let componentFeatureOrders: [String: [String]]
    public let componentInputShapes: [String: [Int]]
    public let componentArrays: [String: ComponentPreparedArrays]

    public init(
        componentInputs: [String: [[Double]]] = [:],
        componentFeatureOrders: [String: [String]],
        componentInputShapes: [String: [Int]],
        componentArrays: [String: ComponentPreparedArrays]
    ) {
        self.componentInputs = componentInputs
        self.componentFeatureOrders = componentFeatureOrders
        self.componentInputShapes = componentInputShapes
        self.componentArrays = componentArrays
    }
}

public struct DesktopExecutionRequest: Sendable {
    public let trustPolicy: ArtifactTrustPolicy
    public let evidenceClassification: String
    public let referenceProvenance: String
    public let artifactSubmissions: [DiskArtifactSubmission]
    public let referenceArchiveURL: URL
    public let referenceManifestURL: URL
    public let referenceExpectation: ReferenceBundleExpectation
    public let componentSpecs: [ComponentSpec]
    public let preparedInputs: PreparedPortfolioInputs

    public init(
        trustPolicy: ArtifactTrustPolicy,
        evidenceClassification: String,
        referenceProvenance: String,
        artifactSubmissions: [DiskArtifactSubmission],
        referenceArchiveURL: URL,
        referenceManifestURL: URL,
        referenceExpectation: ReferenceBundleExpectation,
        componentSpecs: [ComponentSpec],
        preparedInputs: PreparedPortfolioInputs
    ) {
        self.trustPolicy = trustPolicy
        self.evidenceClassification = evidenceClassification
        self.referenceProvenance = referenceProvenance
        self.artifactSubmissions = artifactSubmissions
        self.referenceArchiveURL = referenceArchiveURL
        self.referenceManifestURL = referenceManifestURL
        self.referenceExpectation = referenceExpectation
        self.componentSpecs = componentSpecs
        self.preparedInputs = preparedInputs
    }
}

public struct DesktopExecutionReport: Codable, Sendable, Equatable {
    public let disposition: DesktopExecutionDisposition
    public let artifactReports: [ArtifactAuthenticationReport]
    public let referenceReport: ReferenceVerificationReport
    public let parityResult: OfflineParityResult?
    public let canonicalPolicy: String
    public let clinicalValidityClaimed: Bool
    public let reasons: [String]
}

public enum DesktopExecutionCoordinator {
    /// Canonical policy is always CPU-only FP32.
    public static func canonicalMLConfiguration() -> MLModelConfiguration {
        let cfg = MLModelConfiguration()
        cfg.computeUnits = .cpuOnly
        return cfg
    }

    public static func execute(_ request: DesktopExecutionRequest) -> DesktopExecutionReport {
        // 1. Fail closed if unauthorized private execution is requested
        if case let .privateOffline(approved, reviewer) = request.trustPolicy {
            guard approved,
                  let reviewer,
                  !reviewer.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
                return DesktopExecutionReport(
                    disposition: .awaitingIndependentReview,
                    artifactReports: [],
                    referenceReport: ReferenceVerificationReport(
                        status: .missingFile,
                        verified: false,
                        computedArchiveSHA256: nil,
                        reasons: ["skipped_due_to_missing_review_authorization"]
                    ),
                    parityResult: nil,
                    canonicalPolicy: "cpuOnly_fp32",
                    clinicalValidityClaimed: false,
                    reasons: [
                        "NATIVE_EXECUTION_CANDIDATE_IMPLEMENTED",
                        "PRIVATE_EXECUTION_AWAITING_INDEPENDENT_REVIEW",
                        "PERSONALIZED_NATIVE_PARITY_NOT_EXECUTED",
                    ]
                )
            }
        }

        if request.evidenceClassification == "authorized_private_offline" {
            return DesktopExecutionReport(
                disposition: .awaitingIndependentReview,
                artifactReports: [],
                referenceReport: ReferenceVerificationReport(
                    status: .missingFile,
                    verified: false,
                    computedArchiveSHA256: nil,
                    reasons: ["unreviewed_private_evidence_classification"]
                ),
                parityResult: nil,
                canonicalPolicy: "cpuOnly_fp32",
                clinicalValidityClaimed: false,
                reasons: ["unreviewed_private_evidence_classification"]
            )
        }

        // 2. Authenticate all required disk artifacts
        let artifactReports = request.artifactSubmissions.map {
            ArtifactAuthenticator.authenticate($0, policy: request.trustPolicy)
        }
        guard !artifactReports.isEmpty, artifactReports.allSatisfy({ $0.authenticated }) else {
            let awaiting = artifactReports.contains { $0.status == .awaitingIndependentReview }
            let reasons = artifactReports.flatMap { $0.reasons }
            return DesktopExecutionReport(
                disposition: awaiting ? .awaitingIndependentReview : .artifactAuthenticationFailed,
                artifactReports: artifactReports,
                referenceReport: ReferenceVerificationReport(
                    status: .missingFile,
                    verified: false,
                    computedArchiveSHA256: nil,
                    reasons: ["skipped_due_to_artifact_authentication_failure"]
                ),
                parityResult: nil,
                canonicalPolicy: "cpuOnly_fp32",
                clinicalValidityClaimed: false,
                reasons: reasons.isEmpty ? ["missing_artifact_submissions"] : reasons
            )
        }

        // 3. Verify reference archive and manifest integrity
        let refReport = ReferenceBundleVerifier.verify(
            archiveURL: request.referenceArchiveURL,
            manifestURL: request.referenceManifestURL,
            expectation: request.referenceExpectation
        )
        guard refReport.verified else {
            return DesktopExecutionReport(
                disposition: .referenceIntegrityFailed,
                artifactReports: artifactReports,
                referenceReport: refReport,
                parityResult: nil,
                canonicalPolicy: "cpuOnly_fp32",
                clinicalValidityClaimed: false,
                reasons: refReport.reasons
            )
        }

        // 4. Verify input tensor shapes and feature ordering against ComponentSpecs
        var observations: [ComponentObservation] = []
        for spec in request.componentSpecs {
            guard let actualOrder = request.preparedInputs.componentFeatureOrders[spec.componentID],
                  actualOrder == spec.featureOrder else {
                return DesktopExecutionReport(
                    disposition: .featureContractFailed,
                    artifactReports: artifactReports,
                    referenceReport: refReport,
                    parityResult: nil,
                    canonicalPolicy: "cpuOnly_fp32",
                    clinicalValidityClaimed: false,
                    reasons: ["feature_order_mismatch:\(spec.componentID)"]
                )
            }
            guard let actualInputShape = request.preparedInputs.componentInputShapes[spec.componentID],
                  actualInputShape == spec.expectedInputShape else {
                return DesktopExecutionReport(
                    disposition: .featureContractFailed,
                    artifactReports: artifactReports,
                    referenceReport: refReport,
                    parityResult: nil,
                    canonicalPolicy: "cpuOnly_fp32",
                    clinicalValidityClaimed: false,
                    reasons: ["input_tensor_shape_mismatch:\(spec.componentID)"]
                )
            }
            guard let arrays = request.preparedInputs.componentArrays[spec.componentID] else {
                return DesktopExecutionReport(
                    disposition: .numericalParityFailed,
                    artifactReports: artifactReports,
                    referenceReport: refReport,
                    parityResult: nil,
                    canonicalPolicy: "cpuOnly_fp32",
                    clinicalValidityClaimed: false,
                    reasons: ["missing_component_arrays:\(spec.componentID)"]
                )
            }
            observations.append(
                ComponentObservation(
                    componentID: spec.componentID,
                    role: spec.role,
                    artifactID: spec.artifactID,
                    artifactSHA256: spec.artifactSHA256,
                    dependencyID: spec.dependencyID,
                    featureSchemaID: spec.featureSchemaID,
                    featureOrder: actualOrder,
                    inputShape: actualInputShape,
                    outputShape: arrays.outputShape,
                    horizons: arrays.horizons,
                    originIDs: arrays.originIDs,
                    actualValues: arrays.actualValues,
                    actualMask: arrays.actualMask,
                    referenceValues: arrays.referenceValues,
                    referenceMask: arrays.referenceMask
                )
            )
        }

        // 5. Run hardened OfflineParityEngine
        let contract = ParityInputContract(
            evidenceClassification: request.evidenceClassification,
            referenceProvenance: request.referenceProvenance,
            precision: "fp32",
            defaultTolerance: ParityInputContract.canonicalMaxTolerance,
            expectedComponents: request.componentSpecs
        )
        let parityResult = OfflineParityEngine.evaluate(
            ParityRequest(contract: contract, executed: true, observations: observations)
        )

        let disposition: DesktopExecutionDisposition = parityResult.status == .numericalParityPass
            ? .syntheticExecutionPassed
            : .numericalParityFailed

        return DesktopExecutionReport(
            disposition: disposition,
            artifactReports: artifactReports,
            referenceReport: refReport,
            parityResult: parityResult,
            canonicalPolicy: "cpuOnly_fp32",
            clinicalValidityClaimed: false,
            reasons: parityResult.reasons
        )
    }
}
