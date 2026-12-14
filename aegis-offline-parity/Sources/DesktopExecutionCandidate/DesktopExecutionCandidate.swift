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
    case syntheticNativeExecutionPass = "SYNTHETIC_NATIVE_EXECUTION_PASS"
    case ownerAuthorizedNativeExecutionPass = "OWNER_AUTHORIZED_NATIVE_EXECUTION_PASS"
    case orchestrationOnlyPass = "ORCHESTRATION_ONLY_PASS"
    case incompleteNativeComponentCoverage = "INCOMPLETE_NATIVE_COMPONENT_COVERAGE"
    case nativeNumericalParityFail = "NATIVE_NUMERICAL_PARITY_FAIL"
    case referenceUnavailable = "REFERENCE_UNAVAILABLE"
    case privateExecutionNotAuthorized = "PRIVATE_EXECUTION_NOT_AUTHORIZED"
    case artifactAuthenticationFailed = "ARTIFACT_AUTHENTICATION_FAILED"
    case featureContractFailed = "FEATURE_CONTRACT_FAILED"
    case nativeExecutionFailed = "NATIVE_EXECUTION_FAILED"
}

public enum NativeComponentExecutable: Sendable {
    /// Genuine Core ML FP32 cpuOnly execution on [N][288][38] windows using the authenticated package path.
    case coreMLLSTM(
        inputFeatureName: String,
        outputFeatureName: String,
        targetScale: Double = 1.0,
        targetCenter: Double = 0.0,
        compareAllThreeChannels: Bool,
        windows: [[[Double]]]
    )
    /// Genuine LightGBM JSON tree execution on [N][F] feature rows using the authenticated artifact path.
    case lightGBMJSON(featureRows: [[Double?]])
    /// Genuine 3-branch extended LightGBM graph (72 independent + 73 conditioned + 46 residual).
    case extendedGraphJSON(featureRows72: [[Double?]])
    /// Genuine native portfolio graph node derived from upstream native outputs + authenticated parameter file.
    case derivedPortfolioNode(
        dependencies: [String],
        outputChannels: Int = 1,
        compute: @Sendable (URL, [String: NativeMaskedOutput]) throws -> NativeMaskedOutput
    )
    /// Explicitly labeled orchestration-only test mode (NEVER produces SYNTHETIC_NATIVE_EXECUTION_PASS).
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
    public let authenticatedArtifactPath: String
    public let executedArtifactSHA256: String
    public let computePolicy: String
    public let invocationCount: Int
    public let outputChannels: Int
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
        func earlyFail(
            _ disposition: DesktopExecutionDisposition,
            artifactReports: [ArtifactAuthenticationReport] = [],
            referenceReport: ReferenceVerificationReport = ReferenceVerificationReport(
                status: .missingFile,
                verified: false,
                computedArchiveSHA256: nil,
                reasons: ["not_evaluated"]
            ),
            executed: [ExecutedComponentEvidence] = [],
            reasons: [String]
        ) -> DesktopExecutionReport {
            DesktopExecutionReport(
                disposition: disposition,
                artifactReports: artifactReports,
                referenceReport: referenceReport,
                executedComponents: executed,
                parityResult: nil,
                canonicalPolicy: "cpuOnly_fp32",
                clinicalValidityClaimed: false,
                reasons: reasons
            )
        }

        // 1. Trust boundary check
        switch request.trustPolicy {
        case .syntheticOnly:
            break
        case let .ownerAuthorizedOfflineResearch(pinned):
            guard pinned == PinnedFreezeInventory.freezeReceiptSHA256,
                  request.evidenceClassification == "owner_authorized_private_offline" else {
                return earlyFail(
                    .privateExecutionNotAuthorized,
                    reasons: ["owner_authorized_policy_or_classification_mismatch"]
                )
            }
        case let .privateOffline(approved, reviewer):
            guard approved,
                  let reviewer,
                  !reviewer.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
                return earlyFail(
                    .privateExecutionNotAuthorized,
                    reasons: [
                        "NATIVE_EXECUTION_CANDIDATE_IMPLEMENTED",
                        "PRIVATE_EXECUTION_AWAITING_INDEPENDENT_REVIEW",
                        "PERSONALIZED_NATIVE_PARITY_NOT_EXECUTED",
                    ]
                )
            }
        }
        if request.evidenceClassification == "authorized_private_offline" {
            return earlyFail(
                .privateExecutionNotAuthorized,
                reasons: ["unreviewed_private_evidence_classification"]
            )
        }

        // 2. Authenticate all disk artifacts (no duplicates, no missing components, no fallbacks)
        let artifactReports = ArtifactAuthenticator.authenticateBatch(
            request.artifactSubmissions,
            policy: request.trustPolicy
        )
        guard !artifactReports.isEmpty, artifactReports.allSatisfy({ $0.authenticated }) else {
            let awaiting = artifactReports.contains { $0.status == .awaitingIndependentReview }
            let reasons = artifactReports.flatMap { $0.reasons }
            return earlyFail(
                awaiting ? .privateExecutionNotAuthorized : .artifactAuthenticationFailed,
                artifactReports: artifactReports,
                reasons: reasons.isEmpty ? ["missing_artifact_submissions"] : reasons
            )
        }

        var authByComponent: [String: ArtifactAuthenticationReport] = [:]
        for report in artifactReports {
            authByComponent[report.componentID] = report
        }

        // 3. Verify & load cross-language reference bundle (references originate ONLY from here)
        let verifiedRef = ReferenceBundleVerifier.verifyAndLoad(
            archiveURL: request.referenceArchiveURL,
            manifestURL: request.referenceManifestURL,
            expectation: request.referenceExpectation
        )
        guard verifiedRef.report.verified, let refArchive = verifiedRef.archive else {
            return earlyFail(
                .referenceUnavailable,
                artifactReports: artifactReports,
                referenceReport: verifiedRef.report,
                reasons: verifiedRef.report.reasons
            )
        }

        // 4. Execute each component in dependency order using ONLY authenticated paths & upstream outputs
        var observations: [ComponentObservation] = []
        var executedEvidence: [ExecutedComponentEvidence] = []
        var upstreamOutputs: [String: NativeMaskedOutput] = [:]
        var usedOrchestrationOnly = false

        for spec in request.componentSpecs {
            guard let authReport = authByComponent[spec.componentID],
                  let authPath = authReport.authenticatedArtifactPath,
                  let authSHA = authReport.computedArtifactSHA256 else {
                return earlyFail(
                    .artifactAuthenticationFailed,
                    artifactReports: artifactReports,
                    referenceReport: verifiedRef.report,
                    executed: executedEvidence,
                    reasons: ["missing_authenticated_artifact:\(spec.componentID)"]
                )
            }
            guard let exec = request.executions[spec.componentID] else {
                return earlyFail(
                    .incompleteNativeComponentCoverage,
                    artifactReports: artifactReports,
                    referenceReport: verifiedRef.report,
                    executed: executedEvidence,
                    reasons: ["missing_execution_spec:\(spec.componentID)"]
                )
            }
            guard exec.featureOrder == spec.featureOrder else {
                return earlyFail(
                    .featureContractFailed,
                    artifactReports: artifactReports,
                    referenceReport: verifiedRef.report,
                    executed: executedEvidence,
                    reasons: ["feature_order_mismatch:\(spec.componentID)"]
                )
            }
            guard exec.inputShape == spec.expectedInputShape else {
                return earlyFail(
                    .featureContractFailed,
                    artifactReports: artifactReports,
                    referenceReport: verifiedRef.report,
                    executed: executedEvidence,
                    reasons: ["input_tensor_shape_mismatch:\(spec.componentID)"]
                )
            }
            guard let refPayload = refArchive.components[spec.componentID] else {
                return earlyFail(
                    .referenceUnavailable,
                    artifactReports: artifactReports,
                    referenceReport: verifiedRef.report,
                    executed: executedEvidence,
                    reasons: ["missing_verified_reference_component:\(spec.componentID)"]
                )
            }

            let authenticatedURL = URL(fileURLWithPath: authPath)
            let nativeOut: NativeMaskedOutput
            let executionMode: String
            let computePolicy: String
            let invocationCount: Int
            let outputChannels: Int

            do {
                switch exec.executable {
                case let .coreMLLSTM(inName, outName, tScale, tCenter, compareAllThreeChannels, windows):
                    let res = try CoreMLLSTMExecutor.executeFP32(
                        authenticatedPackageURL: authenticatedURL,
                        inputFeatureName: inName,
                        outputFeatureName: outName,
                        targetScale: tScale,
                        targetCenter: tCenter,
                        inputs: windows
                    )
                    upstreamOutputs["\(spec.componentID)_q50"] = NativeMaskedOutput(
                        values: res.point48,
                        validMask: res.pointValidMask48
                    )
                    if compareAllThreeChannels {
                        nativeOut = NativeMaskedOutput(
                            values: res.allChannels144,
                            validMask: res.allChannelsValidMask144
                        )
                        outputChannels = 3
                    } else {
                        nativeOut = NativeMaskedOutput(
                            values: res.point48,
                            validMask: res.pointValidMask48
                        )
                        outputChannels = 1
                    }
                    executionMode = "GENUINE_COREML_FP32_EXECUTION"
                    computePolicy = res.computePolicy
                    invocationCount = windows.count
                case let .lightGBMJSON(featureRows):
                    let expectedSlots = refPayload.values.first?.count ?? spec.horizons.count
                    let res = try NativeLightGBMScorer.execute(
                        authenticatedArtifactURL: authenticatedURL,
                        inputs: featureRows,
                        expectedFeatureOrder: spec.featureOrder,
                        expectedHorizons: spec.horizons,
                        expectedOutputSlots: expectedSlots
                    )
                    nativeOut = NativeMaskedOutput(values: res.values, validMask: res.validMask)
                    executionMode = "GENUINE_LIGHTGBM_TREE_EXECUTION"
                    computePolicy = "cpuOnly_fp32"
                    invocationCount = featureRows.count
                    outputChannels = refPayload.outputChannels?.count ?? 1
                case let .extendedGraphJSON(featureRows72):
                    nativeOut = try NativeExtendedGraphExecutor.execute(
                        authenticatedArtifactURL: authenticatedURL,
                        inputs72: featureRows72,
                        expectedFeatureOrder72: spec.featureOrder,
                        expectedHorizons: spec.horizons
                    )
                    executionMode = "GENUINE_EXTENDED_3BRANCH_GRAPH"
                    computePolicy = "cpuOnly_fp32"
                    invocationCount = featureRows72.count
                    outputChannels = refPayload.outputChannels?.count ?? 1
                case let .derivedPortfolioNode(dependencies, chCount, compute):
                    for dep in dependencies {
                        guard upstreamOutputs[dep] != nil else {
                            return earlyFail(
                                .incompleteNativeComponentCoverage,
                                artifactReports: artifactReports,
                                referenceReport: verifiedRef.report,
                                executed: executedEvidence,
                                reasons: ["missing_upstream_native_output:\(dep)_for_\(spec.componentID)"]
                            )
                        }
                    }
                    nativeOut = try compute(authenticatedURL, upstreamOutputs)
                    executionMode = "GENUINE_NATIVE_PORTFOLIO_GRAPH"
                    computePolicy = "cpuOnly_fp32"
                    invocationCount = nativeOut.values.count
                    outputChannels = chCount
                case let .orchestrationOnlyArrays(values, mask):
                    usedOrchestrationOnly = true
                    nativeOut = NativeMaskedOutput(values: values, validMask: mask)
                    executionMode = "ORCHESTRATION_ONLY_SUPPLIED_ARRAYS"
                    computePolicy = "cpuOnly_fp32"
                    invocationCount = values.count
                    outputChannels = 1
                }
            } catch {
                return earlyFail(
                    .nativeExecutionFailed,
                    artifactReports: artifactReports,
                    referenceReport: verifiedRef.report,
                    executed: executedEvidence,
                    reasons: ["native_execution_error:\(spec.componentID):\(error)"]
                )
            }

            upstreamOutputs[spec.componentID] = nativeOut
            executedEvidence.append(
                ExecutedComponentEvidence(
                    componentID: spec.componentID,
                    executionMode: executionMode,
                    authenticatedArtifactPath: authPath,
                    executedArtifactSHA256: authSHA,
                    computePolicy: computePolicy,
                    invocationCount: invocationCount,
                    outputChannels: outputChannels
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
                    actualValues: nativeOut.values,
                    actualMask: nativeOut.validMask,
                    referenceValues: refPayload.values,
                    referenceMask: refPayload.validMask
                )
            )
        }

        // 5. Evaluate numerical parity against verified reference bundle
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

        let disposition: DesktopExecutionDisposition
        if parityResult.status == .numericalParityPass {
            if usedOrchestrationOnly {
                disposition = .orchestrationOnlyPass
            } else if executedEvidence.count == request.componentSpecs.count {
                if case .ownerAuthorizedOfflineResearch = request.trustPolicy {
                    disposition = .ownerAuthorizedNativeExecutionPass
                } else {
                    disposition = .syntheticNativeExecutionPass
                }
            } else {
                disposition = .incompleteNativeComponentCoverage
            }
        } else {
            disposition = .nativeNumericalParityFail
        }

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
