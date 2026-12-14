#if !os(macOS)
#error("AegisOfflineParityCLI is macOS desktop-only and must never be compiled for iOS/mobile targets.")
#endif

import AegisObservationalCore
import AegisOfflineParityCore
import ArtifactVerification
import DesktopExecutionCandidate
import Foundation
import ReferenceVerification

private struct OfflinePrepCLIRequest: Decodable {
    struct MaskTestRequest: Decodable {
        let schemaIdentity: String
        let expectedNames: [String]
        let expectedUnits: [String]
        let suppliedNames: [String]
        let rows: [[Double?]]
    }

    let preparation: OfflineResearchPreparation
    let cutoffs: [Int]
    let channelRoles: [NativeChannelRole]?
    let channelStats: [NativeChannelStat]?
    let maskTest: MaskTestRequest?
}

private struct OfflinePrepCLIResponse: Encodable {
    let mode: String
    let supportedRawFeatures: [String]
    let contextChannelNames: [String]
    let featureRows: [[String: Double]]
    let rawContextWindows: [[[Float?]]]
    let packedWindows: [[[Double]]]?
    let maskedRows: [[Double?]]?
}

private struct BundleExecutionDescriptor: Codable {
    struct ComponentArtifactEntry: Codable {
        let componentID: String
        let role: String
        let artifactRelPath: String
        let manifestRelPath: String
        let expectedFreezeReceiptSHA256: String
        let expectedManifestSHA256: String
        let expectedManifestIdentity: String
        let expectedArtifactSHA256: String
        let expectedPackageFilesSHA256: [String: String]?
        let expectedComponentRole: String
        let expectedGraphRole: String
        let expectedFeatureSchemaID: String
        let expectedFeatureOrder: [String]
        let expectedNumericalDependencyID: String
        let expectedHorizonAssociation: [Int]
        let expectedOutputChannels: [String]?
        let expectedPreprocessingID: String
        let expectedCalibrationID: String
        let expectedResidualDependencyID: String
        let expectedReferenceSampleID: String
        let inputShape: [Int]
        let outputShape: [Int]
        let maxAllowedTolerance: Double
    }

    let evidenceClassification: String
    let referenceProvenance: String
    let expectedFreezeReceiptSHA256: String
    let expectedOriginIDs: [String]
    let lstmComponentID: String?
    let lstmInputName: String?
    let lstmOutputName: String?
    let lstmSidecarRelPath: String?
    let lstmSidecarSHA256: String?
    let lstmTargetScale: Double?
    let lstmTargetCenter: Double?
    let lstmCompareAllThreeChannels: Bool?
    let lstmWindows: [[[Double]]]?
    let lstmRawWindows: [[[Double?]]]?
    let lightgbmComponents: [String: [[Double?]]]?
    let extendedGraphComponents: [String: [[Double?]]]?
    let artifacts: [ComponentArtifactEntry]
}

private func interleaveChannels(_ channels: [NativeMaskedOutput]) -> NativeMaskedOutput {
    guard let first = channels.first else {
        return NativeMaskedOutput(values: [], validMask: [])
    }
    let nOrigins = first.values.count
    let nHorizons = first.values.first?.count ?? 0
    var outVals: [[Double]] = []
    var outMask: [[Bool]] = []
    for i in 0..<nOrigins {
        var rVals: [Double] = []
        var rMask: [Bool] = []
        for h in 0..<nHorizons {
            for ch in channels {
                rVals.append(ch.values[i][h])
                rMask.append(ch.validMask[i][h])
            }
        }
        outVals.append(rVals)
        outMask.append(rMask)
    }
    return NativeMaskedOutput(values: outVals, validMask: outMask)
}

private struct PreprocessLSTMRequest: Codable {
    let roles: [NativeChannelRole]
    let stats: [NativeChannelStat]
    let rawWindows: [[[Double?]]]
}

private struct PreprocessLSTMResponse: Codable {
    let packedWindows: [[[Double]]]
    let mode: String
}

@main
struct AegisOfflineParityCLI {
    static func main() throws {
        let args = CommandLine.arguments
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys, .prettyPrinted]

        if let idx = args.firstIndex(of: "--preprocess-lstm"), idx + 1 < args.count {
            let url = URL(fileURLWithPath: args[idx + 1])
            let req = try JSONDecoder().decode(PreprocessLSTMRequest.self, from: Data(contentsOf: url))
            let packed = try req.rawWindows.map { win in
                try NativeContextualLSTMPreprocessor.preprocess(
                    rawWindow: win,
                    roles: req.roles,
                    stats: req.stats
                )
            }
            let out = try encoder.encode(
                PreprocessLSTMResponse(
                    packedWindows: packed,
                    mode: "NATIVE_SWIFT_CONTEXTUAL_PREPROCESSING"
                )
            )
            print(String(decoding: out, as: UTF8.self))
            return
        }

        if let idx = args.firstIndex(of: "--verify"), idx + 1 < args.count {
            let url = URL(fileURLWithPath: args[idx + 1])
            let data = try Data(contentsOf: url)
            let request = try JSONDecoder().decode(ParityRequest.self, from: data)
            let result = OfflineParityEngine.evaluate(request)
            let out = try encoder.encode(result)
            print(String(decoding: out, as: UTF8.self))
            if result.status != .numericalParityPass {
                Foundation.exit(1)
            }
            return
        }

        if let idx = args.firstIndex(of: "--prepare-offline"), idx + 1 < args.count {
            let reqURL = URL(fileURLWithPath: args[idx + 1])
            let req = try JSONDecoder().decode(OfflinePrepCLIRequest.self, from: Data(contentsOf: reqURL))
            let featureRows = req.cutoffs.map { req.preparation.features(cutoff: $0) }
            let rawWindows = try req.cutoffs.map { try req.preparation.context(cutoff: $0) }
            var packedWindows: [[[Double]]]?
            if let roles = req.channelRoles, let stats = req.channelStats {
                packedWindows = try rawWindows.map { raw in
                    let doubleRows = raw.map { row in row.map { $0.map(Double.init) } }
                    return try NativeContextualLSTMPreprocessor.preprocess(
                        rawWindow: doubleRows,
                        roles: roles,
                        stats: stats
                    )
                }
            }
            var maskedRows: [[Double?]]?
            if let maskReq = req.maskTest {
                let schema = try ResearchFeatureSchema(
                    identity: maskReq.schemaIdentity,
                    names: maskReq.expectedNames,
                    units: maskReq.expectedUnits
                )
                maskedRows = try maskReq.rows.map { row in
                    try OfflineResearchPreparation.maskPrepared(
                        schema: schema,
                        names: maskReq.suppliedNames,
                        values: row
                    )
                }
            }
            let out = OfflinePrepCLIResponse(
                mode: "NATIVE_SWIFT_OFFLINE_PREPARATION",
                supportedRawFeatures: NativeCausalResearchFeatures.supported + OfflineResearchPreparation.additionalNames,
                contextChannelNames: ResearchContext288.names,
                featureRows: featureRows,
                rawContextWindows: rawWindows,
                packedWindows: packedWindows,
                maskedRows: maskedRows
            )
            let enc = JSONEncoder()
            enc.outputFormatting = [.sortedKeys]
            let data = try enc.encode(out)
            FileHandle.standardOutput.write(data)
            return
        }

        if let idx = args.firstIndex(of: "--execute-bundle"), idx + 1 < args.count {
            let bundleDir = URL(fileURLWithPath: args[idx + 1], isDirectory: true)
            let descURL = bundleDir.appendingPathComponent("execution_descriptor.json")
            let desc = try JSONDecoder().decode(BundleExecutionDescriptor.self, from: Data(contentsOf: descURL))

            let refArchiveURL = bundleDir.appendingPathComponent("reference_archive.json")
            let refManifestURL = bundleDir.appendingPathComponent("reference_manifest.json")

            var submissions: [DiskArtifactSubmission] = []
            var specs: [ComponentSpec] = []
            var executions: [String: PreparedComponentExecution] = [:]
            var expectedHorizons: [String: [Int]] = [:]
            var expectedChannels: [String: [String]] = [:]
            var expectedFeatures: [String: [String]] = [:]
            var hasExplicitChannels = false

            for item in desc.artifacts {
                let artURL = bundleDir.appendingPathComponent(item.artifactRelPath)
                let manURL = bundleDir.appendingPathComponent(item.manifestRelPath)
                submissions.append(
                    DiskArtifactSubmission(
                        artifactURL: artURL,
                        manifestURL: manURL,
                        allowedRootURL: bundleDir,
                        expected: ExpectedArtifactContract(
                            componentID: item.componentID,
                            expectedFreezeReceiptSHA256: item.expectedFreezeReceiptSHA256,
                            expectedManifestSHA256: item.expectedManifestSHA256,
                            expectedManifestIdentity: item.expectedManifestIdentity,
                            expectedArtifactSHA256: item.expectedArtifactSHA256,
                            expectedPackageFilesSHA256: item.expectedPackageFilesSHA256,
                            expectedComponentRole: item.expectedComponentRole,
                            expectedGraphRole: item.expectedGraphRole,
                            expectedFeatureSchemaID: item.expectedFeatureSchemaID,
                            expectedFeatureOrder: item.expectedFeatureOrder,
                            expectedNumericalDependencyID: item.expectedNumericalDependencyID,
                            expectedHorizonAssociation: item.expectedHorizonAssociation,
                            expectedPreprocessingID: item.expectedPreprocessingID,
                            expectedCalibrationID: item.expectedCalibrationID,
                            expectedResidualDependencyID: item.expectedResidualDependencyID,
                            expectedReferenceSampleID: item.expectedReferenceSampleID,
                            isSyntheticFixture: desc.evidenceClassification == "synthetic_fixture"
                        )
                    )
                )
                specs.append(
                    ComponentSpec(
                        componentID: item.componentID,
                        role: item.role,
                        artifactID: item.expectedManifestIdentity,
                        artifactSHA256: item.expectedArtifactSHA256,
                        dependencyID: item.expectedNumericalDependencyID,
                        featureSchemaID: item.expectedFeatureSchemaID,
                        featureOrder: item.expectedFeatureOrder,
                        expectedInputShape: item.inputShape,
                        expectedOutputShape: item.outputShape,
                        horizons: item.expectedHorizonAssociation,
                        outputChannels: item.expectedOutputChannels ?? ["point"],
                        expectedOriginIDs: desc.expectedOriginIDs,
                        maxAllowedTolerance: item.maxAllowedTolerance
                    )
                )
                expectedHorizons[item.componentID] = item.expectedHorizonAssociation
                expectedFeatures[item.componentID] = item.expectedFeatureOrder
                if let ch = item.expectedOutputChannels {
                    expectedChannels[item.componentID] = ch
                    hasExplicitChannels = true
                }

                if item.componentID == desc.lstmComponentID,
                   let inName = desc.lstmInputName,
                   let outName = desc.lstmOutputName,
                   desc.lstmRawWindows != nil || desc.lstmWindows != nil {
                    var resolvedScale = desc.lstmTargetScale ?? 1.0
                    var resolvedCenter = desc.lstmTargetCenter ?? 0.0
                    var decodedSidecar: AuthenticatedLSTMSidecarArtifact? = nil
                    if let sidecarRel = desc.lstmSidecarRelPath,
                       let expectedSidecarSHA = desc.lstmSidecarSHA256 {
                        let scURL = bundleDir.appendingPathComponent(sidecarRel)
                        guard ArtifactAuthenticator.isSafePath(scURL, under: bundleDir) else {
                            throw NativeExecutionError.invalidParameters("Unsafe LSTM sidecar path")
                        }
                        let actualSidecarSHA = try ArtifactAuthenticator.sha256Hex(fileURL: scURL)
                        guard actualSidecarSHA == expectedSidecarSHA else {
                            throw NativeExecutionError.invalidParameters("LSTM sidecar SHA-256 mismatch")
                        }
                        let sc = try JSONDecoder().decode(
                            AuthenticatedLSTMSidecarArtifact.self,
                            from: Data(contentsOf: scURL)
                        )
                        guard sc.componentID == item.componentID,
                              sc.dependencyID == item.expectedNumericalDependencyID,
                              sc.channelNames == item.expectedFeatureOrder else {
                            throw NativeExecutionError.invalidParameters("LSTM sidecar metadata mismatch")
                        }
                        resolvedScale = sc.targetScale
                        resolvedCenter = sc.targetCenter
                        decodedSidecar = sc
                    }
                    let packedWindows: [[[Double]]]
                    if let rawWins = desc.lstmRawWindows {
                        guard let sc = decodedSidecar,
                              let roles = sc.channelRoles,
                              let stats = sc.channelStats else {
                            throw NativeExecutionError.invalidParameters(
                                "lstmRawWindows requires authenticated sidecar with channelRoles and channelStats"
                            )
                        }
                        packedWindows = try rawWins.map { win in
                            try NativeContextualLSTMPreprocessor.preprocess(
                                rawWindow: win,
                                roles: roles,
                                stats: stats
                            )
                        }
                    } else if let prepacked = desc.lstmWindows {
                        packedWindows = prepacked
                    } else {
                        throw NativeExecutionError.invalidInputShape("Missing LSTM windows")
                    }
                    executions[item.componentID] = PreparedComponentExecution(
                        componentID: item.componentID,
                        featureOrder: item.expectedFeatureOrder,
                        inputShape: item.inputShape,
                        outputShape: item.outputShape,
                        executable: .coreMLLSTM(
                            inputFeatureName: inName,
                            outputFeatureName: outName,
                            targetScale: resolvedScale,
                            targetCenter: resolvedCenter,
                            compareAllThreeChannels: desc.lstmCompareAllThreeChannels ?? true,
                            windows: packedWindows
                        )
                    )
                } else if let rows72 = desc.extendedGraphComponents?[item.componentID] {
                    executions[item.componentID] = PreparedComponentExecution(
                        componentID: item.componentID,
                        featureOrder: item.expectedFeatureOrder,
                        inputShape: item.inputShape,
                        outputShape: item.outputShape,
                        executable: .extendedGraphJSON(featureRows72: rows72)
                    )
                } else if let rows = desc.lightgbmComponents?[item.componentID] {
                    executions[item.componentID] = PreparedComponentExecution(
                        componentID: item.componentID,
                        featureOrder: item.expectedFeatureOrder,
                        inputShape: item.inputShape,
                        outputShape: item.outputShape,
                        executable: .lightGBMJSON(featureRows: rows)
                    )
                } else {
                    let expectedDep = item.expectedNumericalDependencyID
                    let expectedCID = item.componentID
                    let expectedHCount = item.expectedHorizonAssociation.count
                    switch item.componentID {
                    case "parent_lightgbm":
                        executions[item.componentID] = PreparedComponentExecution(
                            componentID: item.componentID,
                            featureOrder: item.expectedFeatureOrder,
                            inputShape: item.inputShape,
                            outputShape: item.outputShape,
                            executable: .derivedPortfolioNode(dependencies: ["broad_lightgbm", "recent_lightgbm"]) { authURL, up in
                                let p = try JSONDecoder().decode(AuthenticatedParentBlendArtifact.self, from: Data(contentsOf: authURL))
                                guard p.componentID == expectedCID, p.dependencyID == expectedDep else {
                                    throw NativeExecutionError.invalidParameters("Parent componentID or dependencyID mismatch")
                                }
                                if let pairs = p.weightPairs {
                                    guard pairs.count == expectedHCount else {
                                        throw NativeExecutionError.invalidParameters("Parent weightPairs horizon count mismatch")
                                    }
                                    return try NativePortfolioCombiner.parentBlendPairs(
                                        broad: up["broad_lightgbm"]!,
                                        recent: up["recent_lightgbm"]!,
                                        weightPairs: pairs
                                    )
                                }
                                guard let w = p.weights, w.count == expectedHCount else {
                                    throw NativeExecutionError.invalidParameters("Parent weights missing or horizon count mismatch")
                                }
                                return try NativePortfolioCombiner.parentBlend(
                                    broad: up["broad_lightgbm"]!,
                                    recent: up["recent_lightgbm"]!,
                                    weights: w
                                )
                            }
                        )
                    case "extended_ensemble":
                        executions[item.componentID] = PreparedComponentExecution(
                            componentID: item.componentID,
                            featureOrder: item.expectedFeatureOrder,
                            inputShape: item.inputShape,
                            outputShape: item.outputShape,
                            executable: .derivedPortfolioNode(dependencies: ["parent_lightgbm", "contextual_lstm_q50"]) { _, up in
                                try NativePortfolioCombiner.extendedEnsemble5050(
                                    parent: up["parent_lightgbm"]!,
                                    lstm: up["contextual_lstm_q50"]!
                                )
                            }
                        )
                    case "calibrated_forecast":
                        let chCount = item.expectedOutputChannels?.count ?? 1
                        executions[item.componentID] = PreparedComponentExecution(
                            componentID: item.componentID,
                            featureOrder: item.expectedFeatureOrder,
                            inputShape: item.inputShape,
                            outputShape: item.outputShape,
                            executable: .derivedPortfolioNode(
                                dependencies: ["extended_ensemble"],
                                outputChannels: chCount
                            ) { authURL, up in
                                let c = try JSONDecoder().decode(AuthenticatedCalibrationArtifact.self, from: Data(contentsOf: authURL))
                                guard c.componentID == expectedCID,
                                      c.dependencyID == expectedDep,
                                      c.offsets.count == expectedHCount,
                                      c.pads.count == expectedHCount else {
                                    throw NativeExecutionError.invalidParameters("Calibration componentID, dependencyID, or dimension mismatch")
                                }
                                let res = try NativePortfolioCombiner.applyCalibration(
                                    raw: up["extended_ensemble"]!,
                                    offsets: c.offsets,
                                    pads: chCount == 3 ? c.pads : nil
                                )
                                if chCount == 3, let lo = res.low, let hi = res.high {
                                    return interleaveChannels([res.point, lo, hi])
                                }
                                return res.point
                            }
                        )
                    case "method_c_uncertainty":
                        let chCount = item.expectedOutputChannels?.count ?? 1
                        executions[item.componentID] = PreparedComponentExecution(
                            componentID: item.componentID,
                            featureOrder: item.expectedFeatureOrder,
                            inputShape: item.inputShape,
                            outputShape: item.outputShape,
                            executable: .derivedPortfolioNode(
                                dependencies: ["parent_lightgbm", "contextual_lstm_q50", "calibrated_forecast"],
                                outputChannels: chCount
                            ) { authURL, up in
                                let m = try JSONDecoder().decode(AuthenticatedMethodCArtifact.self, from: Data(contentsOf: authURL))
                                guard m.componentID == expectedCID,
                                      m.dependencyID == expectedDep,
                                      m.intercepts.count == expectedHCount else {
                                    throw NativeExecutionError.invalidParameters("Method C componentID, dependencyID, or dimension mismatch")
                                }
                                // calibrated_forecast may hold interleaved [point, low, high]; extract point channel if 3ch
                                let rawCal = up["calibrated_forecast"]!
                                let calPt: NativeMaskedOutput
                                if rawCal.values.first?.count == m.intercepts.count * 3 {
                                    let pts = rawCal.values.map { row in stride(from: 0, to: row.count, by: 3).map { row[$0] } }
                                    let pMask = rawCal.validMask.map { row in stride(from: 0, to: row.count, by: 3).map { row[$0] } }
                                    calPt = NativeMaskedOutput(values: pts, validMask: pMask)
                                } else {
                                    calPt = rawCal
                                }
                                let mc = try NativePortfolioCombiner.methodCUncertainty(
                                    lgbm: up["parent_lightgbm"]!,
                                    lstm: up["contextual_lstm_q50"]!,
                                    calibratedPoint: calPt,
                                    intercepts: m.intercepts,
                                    slopes: m.slopes,
                                    multipliers: m.multipliers
                                )
                                if chCount == 3 {
                                    return interleaveChannels([mc.halfWidth, mc.low, mc.high])
                                }
                                return mc.halfWidth
                            }
                        )
                    default:
                        break
                    }
                }
            }

            let ownerAuthorizedFlag = args.contains("--owner-authorized-offline-research")
            let trustPolicy: ArtifactTrustPolicy
            if desc.evidenceClassification == "synthetic_fixture" {
                trustPolicy = .syntheticOnly
            } else if desc.evidenceClassification == "owner_authorized_private_offline" && ownerAuthorizedFlag {
                trustPolicy = .ownerAuthorizedOfflineResearch(
                    expectedFreezeReceiptSHA256: PinnedFreezeInventory.freezeReceiptSHA256
                )
            } else {
                trustPolicy = .privateOffline(reviewApproved: false, reviewerID: nil)
            }

            let report = DesktopExecutionCoordinator.execute(
                DesktopExecutionRequest(
                    trustPolicy: trustPolicy,
                    evidenceClassification: desc.evidenceClassification,
                    referenceProvenance: desc.referenceProvenance,
                    artifactSubmissions: submissions,
                    referenceArchiveURL: refArchiveURL,
                    referenceManifestURL: refManifestURL,
                    referenceExpectation: ReferenceBundleExpectation(
                        expectedFreezeReceiptSHA256: desc.expectedFreezeReceiptSHA256,
                        expectedOriginIDs: desc.expectedOriginIDs,
                        expectedComponents: desc.artifacts.map { $0.componentID },
                        expectedHorizonOrdering: expectedHorizons,
                        expectedOutputChannels: hasExplicitChannels ? expectedChannels : nil,
                        expectedFeatureContracts: expectedFeatures
                    ),
                    componentSpecs: specs,
                    executions: executions
                )
            )
            let out = try encoder.encode(report)
            print(String(decoding: out, as: UTF8.self))
            if report.disposition != .syntheticNativeExecutionPass
                && report.disposition != .ownerAuthorizedNativeExecutionPass {
                Foundation.exit(1)
            }
            return
        }

        print("Usage: aegis-offline-parity --verify <request.json> | [--owner-authorized-offline-research] --execute-bundle <bundle-dir>")
        Foundation.exit(2)
    }
}
