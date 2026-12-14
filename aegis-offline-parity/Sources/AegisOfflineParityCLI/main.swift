#if !os(macOS)
#error("AegisOfflineParityCLI is macOS desktop-only and must never be compiled for iOS/mobile targets.")
#endif

import AegisOfflineParityCore
import ArtifactVerification
import DesktopExecutionCandidate
import Foundation
import ReferenceVerification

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
        let expectedComponentRole: String
        let expectedGraphRole: String
        let expectedFeatureSchemaID: String
        let expectedFeatureOrder: [String]
        let expectedNumericalDependencyID: String
        let expectedHorizonAssociation: [Int]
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
    let lstmMLPackageRelPath: String?
    let lstmWindows: [[[Double]]]?
    let lightgbmComponents: [String: [[Double?]]]?
    let artifacts: [ComponentArtifactEntry]
}

@main
struct AegisOfflineParityCLI {
    static func main() throws {
        let args = CommandLine.arguments
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys, .prettyPrinted]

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
            var expectedFeatures: [String: [String]] = [:]

            for item in desc.artifacts {
                let artURL = bundleDir.appendingPathComponent(item.artifactRelPath)
                let manURL = bundleDir.appendingPathComponent(item.manifestRelPath)
                submissions.append(
                    DiskArtifactSubmission(
                        artifactURL: artURL,
                        manifestURL: manURL,
                        expected: ExpectedArtifactContract(
                            componentID: item.componentID,
                            expectedFreezeReceiptSHA256: item.expectedFreezeReceiptSHA256,
                            expectedManifestSHA256: item.expectedManifestSHA256,
                            expectedManifestIdentity: item.expectedManifestIdentity,
                            expectedArtifactSHA256: item.expectedArtifactSHA256,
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
                        expectedOriginIDs: desc.expectedOriginIDs,
                        maxAllowedTolerance: item.maxAllowedTolerance
                    )
                )
                expectedHorizons[item.componentID] = item.expectedHorizonAssociation
                expectedFeatures[item.componentID] = item.expectedFeatureOrder

                if item.componentID == desc.lstmComponentID,
                   let pkgRel = desc.lstmMLPackageRelPath,
                   let windows = desc.lstmWindows {
                    let pkgURL = bundleDir.appendingPathComponent(pkgRel, isDirectory: true)
                    executions[item.componentID] = PreparedComponentExecution(
                        componentID: item.componentID,
                        featureOrder: item.expectedFeatureOrder,
                        inputShape: item.inputShape,
                        outputShape: item.outputShape,
                        executable: .coreMLLSTM(mlpackageURL: pkgURL, windows: windows)
                    )
                } else if let rows = desc.lightgbmComponents?[item.componentID] {
                    executions[item.componentID] = PreparedComponentExecution(
                        componentID: item.componentID,
                        featureOrder: item.expectedFeatureOrder,
                        inputShape: item.inputShape,
                        outputShape: item.outputShape,
                        executable: .lightGBMJSON(artifactURL: artURL, featureRows: rows)
                    )
                }
            }

            let trustPolicy: ArtifactTrustPolicy = desc.evidenceClassification == "synthetic_fixture"
                ? .syntheticOnly
                : .privateOffline(reviewApproved: false, reviewerID: nil)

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
                        expectedFeatureContracts: expectedFeatures
                    ),
                    componentSpecs: specs,
                    executions: executions
                )
            )
            let out = try encoder.encode(report)
            print(String(decoding: out, as: UTF8.self))
            if report.disposition != .syntheticExecutionPassed {
                Foundation.exit(1)
            }
            return
        }

        print("Usage: aegis-offline-parity --verify <request.json> | --execute-bundle <bundle-dir>")
        Foundation.exit(2)
    }
}
