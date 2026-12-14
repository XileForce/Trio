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
    case nativeExecutionFailed = "NATIVE_EXECUTION_FAILED"
    case numericalParityFailed = "NUMERICAL_PARITY_FAILED"
}

public enum NativeComponentExecutable: Sendable {
    /// Genuine Core ML FP32 cpuOnly execution on [N][288][38] windows.
    case coreMLLSTM(mlpackageURL: URL, windows: [[[Double]]])
    /// Genuine LightGBM JSON tree execution on [N][F] feature rows.
    case lightGBMJSON(artifactURL: URL, featureRows: [[Double?]])
    /// Genuine native portfolio math (parent blend, 50/50 ensemble, calibration, Method C).
    case portfolioCombiner(
        compute: @Sendable () throws -> [[Double]]
    )
    /// Explicitly labeled orchestration-only test mode (NOT model inference).
    case orchestrationOnlyArrays(values: [[Double]], mask: [[Bool]])
}

public struct PreparedComponentExecution: Sendable {
    public let componentID: String
    public let featureOrder: [String]
    public let inputShape: [Int]
    public let outputShape: [Int]
    public let executable: NativeComponentExecutable

    public init(
        componentID: String,
        featureOrder: [String],
        inputShape: [Int],
        outputShape: [Int],
        executable: NativeComponentExecutable
    ) {
        self.componentID = componentID
        self.featureOrder = featureOrder
        self.inputShape = inputShape
        self.outputShape = outputShape
        self.executable = executable
    }
}

public struct ExecutedComponentEvidence: Codable, Sendable, Equatable {
    public let componentID: String
    public let executionMode: String
    public let executedArtifactSHA256: String
    public let computePolicy: String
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
    public let executions: [String: PreparedComponentExecution]

    public init(
        trustPolicy: ArtifactTrustPolicy,
        evidenceClassification: String,
        referenceProvenance: String,
        artifactSubmissions: [DiskArtifactSubmission],
        referenceArchiveURL: URL,
        referenceManifestURL: URL,
        referenceExpectation: ReferenceBundleExpectation,
        componentSpecs: [ComponentSpec],
        executions: [String: PreparedComponentExecution]
    ) {
        self.trustPolicy = trustPolicy
        self.evidenceClassification = evidenceClassification
        self.referenceProvenance = referenceProvenance
        self.artifactSubmissions = artifactSubmissions
        self.referenceArchiveURL = referenceArchiveURL
        self.referenceManifestURL = referenceManifestURL
        self.referenceExpectation = referenceExpectation
        self.componentSpecs = componentSpecs
        self.executions = executions
    }
}

public struct DesktopExecutionReport: Codable, Sendable, Equatable {
    public let disposition: DesktopExecutionDisposition
    public let artifactReports: [ArtifactAuthenticationReport]
    public let referenceReport: ReferenceVerificationReport
    public let executedComponents: [ExecutedComponentEvidence]
    public let parityResult: OfflineParityResult?
    public let canonicalPolicy: String
    public let clinicalValidityClaimed: Bool
    public let reasons: [String]
}

public enum DesktopExecutionCoordinator {
    public static func canonicalMLConfiguration() -> MLModelConfiguration {
        CoreMLLSTMExecutor.canonicalConfiguration()
    }

    public static func execute(_ request: DesktopExecutionRequest) -> DesktopExecutionReport {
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
                    executedComponents: [],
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
                executedComponents: [],
                parityResult: nil,
                canonicalPolicy: "cpuOnly_fp32",
                clinicalValidityClaimed: false,
                reasons: ["unreviewed_private_evidence_classification"]
            )
        }

        // 1. Authenticate all disk artifacts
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
                executedComponents: [],
                parityResult: nil,
                canonicalPolicy: "cpuOnly_fp32",
                clinicalValidityClaimed: false,
                reasons: reasons.isEmpty ? ["missing_artifact_submissions"] : reasons
            )
        }

        // 2. Verify & load cross-language reference bundle (references originate ONLY from here)
        let verifiedRef = ReferenceBundleVerifier.verifyAndLoad(
            archiveURL: request.referenceArchiveURL,
            manifestURL: request.referenceManifestURL,
            expectation: request.referenceExpectation
        )
        guard verifiedRef.report.verified, let refArchive = verifiedRef.archive else {
            return DesktopExecutionReport(
                disposition: .referenceIntegrityFailed,
                artifactReports: artifactReports,
                referenceReport: verifiedRef.report,
                executedComponents: [],
                parityResult: nil,
                canonicalPolicy: "cpuOnly_fp32",
                clinicalValidityClaimed: false,
                reasons: verifiedRef.report.reasons
            )
        }

        // 3. Execute each component natively & pair with verified reference arrays
        var observations: [ComponentObservation] = []
        var executedEvidence: [ExecutedComponentEvidence] = []

        for spec in request.componentSpecs {
            guard let exec = request.executions[spec.componentID] else {
                return DesktopExecutionReport(
                    disposition: .nativeExecutionFailed,
                    artifactReports: artifactReports,
                    referenceReport: verifiedRef.report,
                    executedComponents: executedEvidence,
                    parityResult: nil,
                    canonicalPolicy: "cpuOnly_fp32",
                    clinicalValidityClaimed: false,
                    reasons: ["missing_execution_spec:\(spec.componentID)"]
                )
            }
            guard exec.featureOrder == spec.featureOrder else {
                return DesktopExecutionReport(
                    disposition: .featureContractFailed,
                    artifactReports: artifactReports,
                    referenceReport: verifiedRef.report,
                    executedComponents: executedEvidence,
                    parityResult: nil,
                    canonicalPolicy: "cpuOnly_fp32",
                    clinicalValidityClaimed: false,
                    reasons: ["feature_order_mismatch:\(spec.componentID)"]
                )
            }
            guard exec.inputShape == spec.expectedInputShape else {
                return DesktopExecutionReport(
                    disposition: .featureContractFailed,
                    artifactReports: artifactReports,
                    referenceReport: verifiedRef.report,
                    executedComponents: executedEvidence,
                    parityResult: nil,
                    canonicalPolicy: "cpuOnly_fp32",
                    clinicalValidityClaimed: false,
                    reasons: ["input_tensor_shape_mismatch:\(spec.componentID)"]
                )
            }
            guard let refPayload = refArchive.components[spec.componentID] else {
                return DesktopExecutionReport(
                    disposition: .referenceIntegrityFailed,
                    artifactReports: artifactReports,
                    referenceReport: verifiedRef.report,
                    executedComponents: executedEvidence,
                    parityResult: nil,
                    canonicalPolicy: "cpuOnly_fp32",
                    clinicalValidityClaimed: false,
                    reasons: ["missing_verified_reference_component:\(spec.componentID)"]
                )
            }

            let actualValues: [[Double]]
            let actualMask: [[Bool]]
            let executionMode: String
            let computePolicy: String
            do {
                switch exec.executable {
                case let .coreMLLSTM(mlpackageURL, windows):
                    let res = try CoreMLLSTMExecutor.executeFP32(
                        mlpackageURL: mlpackageURL,
                        inputs: windows
                    )
                    actualValues = res.point48
                    actualMask = res.point48.map { Array(repeating: true, count: $0.count) }
                    executionMode = "GENUINE_COREML_FP32_EXECUTION"
                    computePolicy = res.computePolicy
                case let .lightGBMJSON(artifactURL, featureRows):
                    let vals = try NativeLightGBMScorer.execute(
                        artifactURL: artifactURL,
                        inputs: featureRows,
                        expectedFeatureOrder: spec.featureOrder,
                        expectedHorizons: spec.horizons
                    )
                    actualValues = vals
                    actualMask = vals.map { Array(repeating: true, count: $0.count) }
                    executionMode = "GENUINE_LIGHTGBM_TREE_EXECUTION"
                    computePolicy = "cpuOnly_fp32"
                case let .portfolioCombiner(compute):
                    let vals = try compute()
                    actualValues = vals
                    actualMask = refPayload.validMask
                    executionMode = "GENUINE_NATIVE_COMBINER_EXECUTION"
                    computePolicy = "cpuOnly_fp32"
                case let .orchestrationOnlyArrays(values, mask):
                    actualValues = values
                    actualMask = mask
                    executionMode = "ORCHESTRATION_ONLY_SUPPLIED_ARRAYS"
                    computePolicy = "cpuOnly_fp32"
                }
            } catch {
                return DesktopExecutionReport(
                    disposition: .nativeExecutionFailed,
                    artifactReports: artifactReports,
                    referenceReport: verifiedRef.report,
                    executedComponents: executedEvidence,
                    parityResult: nil,
                    canonicalPolicy: "cpuOnly_fp32",
                    clinicalValidityClaimed: false,
                    reasons: ["native_execution_error:\(spec.componentID):\(error)"]
                )
            }

            let authSHA = artifactReports.first { $0.componentID == spec.componentID }?.computedArtifactSHA256
                ?? spec.artifactSHA256
            executedEvidence.append(
                ExecutedComponentEvidence(
                    componentID: spec.componentID,
                    executionMode: executionMode,
                    executedArtifactSHA256: authSHA,
                    computePolicy: computePolicy
                )
            )

            observations.append(
                ComponentObservation(
                    componentID: spec.componentID,
                    role: spec.role,
                    artifactID: spec.artifactID,
                    artifactSHA256: authSHA,
                    dependencyID: spec.dependencyID,
                    featureSchemaID: spec.featureSchemaID,
                    featureOrder: exec.featureOrder,
                    inputShape: exec.inputShape,
                    outputShape: exec.outputShape,
                    horizons: refPayload.horizons,
                    originIDs: refArchive.originIDs,
                    actualValues: actualValues,
                    actualMask: actualMask,
                    referenceValues: refPayload.values,
                    referenceMask: refPayload.validMask
                )
            )
        }

        // 4. Evaluate numerical parity against verified reference bundle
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
            referenceReport: verifiedRef.report,
            executedComponents: executedEvidence,
            parityResult: parityResult,
            canonicalPolicy: "cpuOnly_fp32",
            clinicalValidityClaimed: false,
            reasons: parityResult.reasons
        )
    }
}
