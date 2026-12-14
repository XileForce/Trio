#if !os(macOS)
#error("AegisOfflineParityTests is macOS desktop-only.")
#endif

import AegisOfflineParityCore
import ArtifactVerification
import DesktopExecutionCandidate
import Foundation
import ReferenceVerification
import XCTest

final class DesktopExecutionTests: XCTestCase {
    private struct SyntheticBundle {
        let tempDir: URL
        let artifactURL: URL
        let manifestURL: URL
        let refArchiveURL: URL
        let refManifestURL: URL
        let expectedContract: ExpectedArtifactContract
        let refExpectation: ReferenceBundleExpectation
        let componentSpec: ComponentSpec
        let executions: [String: PreparedComponentExecution]
    }

    private func writeReferenceBundle(
        dir: URL,
        archiveURL: URL,
        manifestURL: URL,
        originIDs: [String],
        components: [String: ReferenceComponentPayload],
        featureContracts: [String: [String]],
        provenance: String = "SYNTHETIC_REFERENCE_FIXTURE",
        receipt: String = PinnedFreezeInventory.freezeReceiptSHA256,
        schemaVersion: String = ReferenceManifestDocument.expectedSchemaVersion,
        archiveOverride: Data? = nil
    ) throws {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys]

        let archiveDoc = CrossLanguageReferenceArchive(
            schemaVersion: schemaVersion,
            originIDs: originIDs,
            components: components
        )
        let archiveData = try encoder.encode(archiveDoc)
        try archiveData.write(to: archiveURL)
        let archiveSHA = ReferenceBundleVerifier.sha256Hex(data: archiveData)
        if let override = archiveOverride {
            try override.write(to: archiveURL)
        }

        let horizonOrdering = components.mapValues { $0.horizons }
        let manifestDoc = ReferenceManifestDocument(
            schemaVersion: schemaVersion,
            provenance: provenance,
            freezeReceiptSHA256: receipt,
            sampleID: "synth_2_origins_v1",
            nOrigins: originIDs.count,
            originIDs: originIDs,
            originBindingSHA256: ReferenceBundleVerifier.originBindingSHA256(originIDs),
            componentIdentities: components.keys.sorted(),
            horizonOrdering: horizonOrdering,
            featureContracts: featureContracts,
            referenceArchiveSHA256: archiveSHA,
            validityMaskSHA256: ReferenceBundleVerifier.validityMaskSHA256(components: components)
        )
        try encoder.encode(manifestDoc).write(to: manifestURL)
    }

    private func makeSyntheticBundle(
        isSynthetic: Bool = true,
        manifestMutator: ((DiskArtifactManifest) -> DiskArtifactManifest)? = nil,
        artifactBytesOverride: Data? = nil,
        originIDsOverride: [String]? = nil,
        schemaVersionOverride: String? = nil,
        refArchiveBytesOverride: Data? = nil
    ) throws -> SyntheticBundle {
        let fm = FileManager.default
        let dir = fm.temporaryDirectory.appendingPathComponent("aegis_p143_\(UUID().uuidString)")
        try fm.createDirectory(at: dir, withIntermediateDirectories: true)

        let artifactURL = dir.appendingPathComponent("lgbm_synthetic.json")
        let manifestURL = dir.appendingPathComponent("lgbm_synthetic.manifest.json")
        let refArchiveURL = dir.appendingPathComponent("reference_archive.json")
        let refManifestURL = dir.appendingPathComponent("reference_manifest.json")

        let featureOrder = ["bg_now", "bg_delta_5m"]
        let horizons = [30, 60]
        let originIDs = ["origin_1", "origin_2"]
        let receipt = PinnedFreezeInventory.freezeReceiptSHA256

        // Real 1-tree-per-horizon LightGBM JSON artifact
        let tree30: [NativeTreeNode] = [
            NativeTreeNode(featureIndex: 0, threshold: 120.0, defaultLeft: true, leftChild: 1, rightChild: 2),
            NativeTreeNode(leafValue: 105.0),
            NativeTreeNode(leafValue: 145.0),
        ]
        let tree60: [NativeTreeNode] = [
            NativeTreeNode(featureIndex: 1, threshold: 0.0, defaultLeft: true, leftChild: 1, rightChild: 2),
            NativeTreeNode(leafValue: 110.0),
            NativeTreeNode(leafValue: 150.0),
        ]
        let lgbmArtifact = NativeLightGBMArtifact(
            componentID: "phase1_3_short",
            featureOrder: featureOrder,
            horizons: horizons,
            horizonTrees: [[tree30], [tree60]]
        )
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys]
        try encoder.encode(lgbmArtifact).write(to: artifactURL)
        let expectedArtifactSHA = try ArtifactAuthenticator.sha256Hex(fileURL: artifactURL)

        let baseManifest = DiskArtifactManifest(
            freezeReceiptSHA256: receipt,
            manifestIdentity: "synth_lgbm_manifest_v1",
            componentRole: "short_horizon_phase1_3",
            graphRole: "dedicated_short_horizon",
            featureSchemaID: "short_2ch_synth_v1",
            featureOrder: featureOrder,
            numericalDependencyID: "lightgbm_tree_fp32_v1",
            horizonAssociation: horizons,
            preprocessingID: "raw_2ch_v1",
            calibrationID: "none",
            residualDependencyID: "none",
            referenceSampleID: "synth_2_origins_v1",
            isSyntheticFixture: isSynthetic
        )
        let writtenManifest = manifestMutator?(baseManifest) ?? baseManifest
        try encoder.encode(writtenManifest).write(to: manifestURL)
        let expectedManifestData = try encoder.encode(baseManifest)
        let expectedManifestSHA = ReferenceBundleVerifier.sha256Hex(data: expectedManifestData)

        if let override = artifactBytesOverride {
            try override.write(to: artifactURL)
        }

        // Reference values computed independently for inputs [100.0, -2.0] and [130.0, 5.0]
        let refValues: [[Double]] = [[105.0, 110.0], [145.0, 150.0]]
        let maskRows: [[Bool]] = [[true, true], [true, true]]
        let refPayload = ReferenceComponentPayload(
            horizons: horizons,
            shape: [2, 2],
            values: refValues,
            validMask: maskRows
        )
        try writeReferenceBundle(
            dir: dir,
            archiveURL: refArchiveURL,
            manifestURL: refManifestURL,
            originIDs: originIDsOverride ?? originIDs,
            components: ["phase1_3_short": refPayload],
            featureContracts: ["phase1_3_short": featureOrder],
            schemaVersion: schemaVersionOverride ?? ReferenceManifestDocument.expectedSchemaVersion,
            archiveOverride: refArchiveBytesOverride
        )

        let expectedContract = ExpectedArtifactContract(
            componentID: "phase1_3_short",
            expectedFreezeReceiptSHA256: receipt,
            expectedManifestSHA256: expectedManifestSHA,
            expectedManifestIdentity: "synth_lgbm_manifest_v1",
            expectedArtifactSHA256: expectedArtifactSHA,
            expectedComponentRole: "short_horizon_phase1_3",
            expectedGraphRole: "dedicated_short_horizon",
            expectedFeatureSchemaID: "short_2ch_synth_v1",
            expectedFeatureOrder: featureOrder,
            expectedNumericalDependencyID: "lightgbm_tree_fp32_v1",
            expectedHorizonAssociation: horizons,
            expectedPreprocessingID: "raw_2ch_v1",
            expectedCalibrationID: "none",
            expectedResidualDependencyID: "none",
            expectedReferenceSampleID: "synth_2_origins_v1",
            isSyntheticFixture: isSynthetic
        )

        let refExpectation = ReferenceBundleExpectation(
            expectedFreezeReceiptSHA256: receipt,
            expectedOriginIDs: originIDs,
            expectedComponents: ["phase1_3_short"],
            expectedHorizonOrdering: ["phase1_3_short": horizons],
            expectedFeatureContracts: ["phase1_3_short": featureOrder]
        )

        let spec = ComponentSpec(
            componentID: "phase1_3_short",
            role: "short_horizon_phase1_3",
            artifactID: "synth_lgbm_manifest_v1",
            artifactSHA256: expectedArtifactSHA,
            dependencyID: "lightgbm_tree_fp32_v1",
            featureSchemaID: "short_2ch_synth_v1",
            featureOrder: featureOrder,
            expectedInputShape: [2, 2],
            expectedOutputShape: [2, 2],
            horizons: horizons,
            expectedOriginIDs: originIDs,
            maxAllowedTolerance: 0.001
        )

        let executions: [String: PreparedComponentExecution] = [
            "phase1_3_short": PreparedComponentExecution(
                componentID: "phase1_3_short",
                featureOrder: featureOrder,
                inputShape: [2, 2],
                outputShape: [2, 2],
                executable: .lightGBMJSON(
                    artifactURL: artifactURL,
                    featureRows: [[100.0, -2.0], [130.0, 5.0]]
                )
            ),
        ]

        return SyntheticBundle(
            tempDir: dir,
            artifactURL: artifactURL,
            manifestURL: manifestURL,
            refArchiveURL: refArchiveURL,
            refManifestURL: refManifestURL,
            expectedContract: expectedContract,
            refExpectation: refExpectation,
            componentSpec: spec,
            executions: executions
        )
    }

    /// Reclassified Phase 1.42 test: verifies authentication + comparison orchestration ONLY (not model inference).
    func testAuthenticationAndComparisonOrchestrationOnly() throws {
        let b = try makeSyntheticBundle()
        defer { try? FileManager.default.removeItem(at: b.tempDir) }

        let orchExec: [String: PreparedComponentExecution] = [
            "phase1_3_short": PreparedComponentExecution(
                componentID: "phase1_3_short",
                featureOrder: b.componentSpec.featureOrder,
                inputShape: [2, 2],
                outputShape: [2, 2],
                executable: .orchestrationOnlyArrays(
                    values: [[105.0, 110.0], [145.0, 150.0]],
                    mask: [[true, true], [true, true]]
                )
            ),
        ]
        let report = DesktopExecutionCoordinator.execute(
            DesktopExecutionRequest(
                trustPolicy: .syntheticOnly,
                evidenceClassification: "synthetic_fixture",
                referenceProvenance: "SYNTHETIC_REFERENCE_FIXTURE",
                artifactSubmissions: [
                    DiskArtifactSubmission(artifactURL: b.artifactURL, manifestURL: b.manifestURL, expected: b.expectedContract)
                ],
                referenceArchiveURL: b.refArchiveURL,
                referenceManifestURL: b.refManifestURL,
                referenceExpectation: b.refExpectation,
                componentSpecs: [b.componentSpec],
                executions: orchExec
            )
        )
        XCTAssertEqual(report.disposition, .syntheticExecutionPassed)
        XCTAssertEqual(report.executedComponents.first?.executionMode, "ORCHESTRATION_ONLY_SUPPLIED_ARRAYS")
    }

    /// Genuine LightGBM tree execution + input sensitivity + wrong-reference failure.
    func testGenuineLightGBMExecutionAndInputSensitivity() throws {
        let b = try makeSyntheticBundle()
        defer { try? FileManager.default.removeItem(at: b.tempDir) }

        let report = DesktopExecutionCoordinator.execute(
            DesktopExecutionRequest(
                trustPolicy: .syntheticOnly,
                evidenceClassification: "synthetic_fixture",
                referenceProvenance: "SYNTHETIC_REFERENCE_FIXTURE",
                artifactSubmissions: [
                    DiskArtifactSubmission(artifactURL: b.artifactURL, manifestURL: b.manifestURL, expected: b.expectedContract)
                ],
                referenceArchiveURL: b.refArchiveURL,
                referenceManifestURL: b.refManifestURL,
                referenceExpectation: b.refExpectation,
                componentSpecs: [b.componentSpec],
                executions: b.executions
            )
        )
        XCTAssertEqual(report.disposition, .syntheticExecutionPassed)
        XCTAssertEqual(report.executedComponents.first?.executionMode, "GENUINE_LIGHTGBM_TREE_EXECUTION")
        XCTAssertEqual(report.executedComponents.first?.computePolicy, "cpuOnly_fp32")
        XCTAssertEqual(report.parityResult?.maxAbsError, 0.0)

        // Perturbing input must change model output and fail parity against unperturbed reference
        let perturbedExec: [String: PreparedComponentExecution] = [
            "phase1_3_short": PreparedComponentExecution(
                componentID: "phase1_3_short",
                featureOrder: b.componentSpec.featureOrder,
                inputShape: [2, 2],
                outputShape: [2, 2],
                executable: .lightGBMJSON(
                    artifactURL: b.artifactURL,
                    featureRows: [[135.0, 2.0], [100.0, -5.0]]
                )
            ),
        ]
        let perturbedReport = DesktopExecutionCoordinator.execute(
            DesktopExecutionRequest(
                trustPolicy: .syntheticOnly,
                evidenceClassification: "synthetic_fixture",
                referenceProvenance: "SYNTHETIC_REFERENCE_FIXTURE",
                artifactSubmissions: [
                    DiskArtifactSubmission(artifactURL: b.artifactURL, manifestURL: b.manifestURL, expected: b.expectedContract)
                ],
                referenceArchiveURL: b.refArchiveURL,
                referenceManifestURL: b.refManifestURL,
                referenceExpectation: b.refExpectation,
                componentSpecs: [b.componentSpec],
                executions: perturbedExec
            )
        )
        XCTAssertEqual(perturbedReport.disposition, .numericalParityFailed)
        XCTAssertEqual(perturbedReport.parityResult?.status, .numericalParityFail)
        XCTAssertEqual(perturbedReport.parityResult?.maxAbsError ?? 0.0, 40.0, accuracy: 1e-6)
    }

    func testGenuineNativePortfolioCombiners() throws {
        let broad = [[110.0, 120.0]]
        let recent = [[100.0, 140.0]]
        let weights = [0.25, 0.75]
        let parent = try NativePortfolioCombiner.parentBlend(broad: broad, recent: recent, weights: weights)
        XCTAssertEqual(parent[0][0], 102.5, accuracy: 1e-9)
        XCTAssertEqual(parent[0][1], 125.0, accuracy: 1e-9)

        let lstm = [[106.5, 121.0]]
        let ext = try NativePortfolioCombiner.extendedEnsemble5050(parent: parent, lstm: lstm)
        XCTAssertEqual(ext[0][0], 104.5, accuracy: 1e-9)
        XCTAssertEqual(ext[0][1], 123.0, accuracy: 1e-9)

        let cal = try NativePortfolioCombiner.applyCalibration(raw: ext, offsets: [-1.5, 2.0])
        XCTAssertEqual(cal[0][0], 103.0, accuracy: 1e-9)
        XCTAssertEqual(cal[0][1], 125.0, accuracy: 1e-9)

        let hw = try NativePortfolioCombiner.methodCHalfWidth(
            lgbm: parent,
            lstm: lstm,
            intercepts: [2.0, 3.0],
            slopes: [0.5, 0.25],
            multipliers: [1.5, 2.0]
        )
        XCTAssertEqual(hw[0][0], 1.5 * (2.0 + 0.5 * 4.0), accuracy: 1e-9)
        XCTAssertEqual(hw[0][1], 2.0 * (3.0 + 0.25 * 4.0), accuracy: 1e-9)
    }

    func testNegativeArtifactAndReferenceGates() throws {
        let bTampered = try makeSyntheticBundle(artifactBytesOverride: Data("tampered".utf8))
        defer { try? FileManager.default.removeItem(at: bTampered.tempDir) }
        XCTAssertEqual(
            ArtifactAuthenticator.authenticate(
                DiskArtifactSubmission(artifactURL: bTampered.artifactURL, manifestURL: bTampered.manifestURL, expected: bTampered.expectedContract),
                policy: .syntheticOnly
            ).status,
            .artifactDigestMismatch
        )

        let bReordered = try makeSyntheticBundle(originIDsOverride: ["origin_2", "origin_1"])
        defer { try? FileManager.default.removeItem(at: bReordered.tempDir) }
        XCTAssertEqual(
            ReferenceBundleVerifier.verify(
                archiveURL: bReordered.refArchiveURL,
                manifestURL: bReordered.refManifestURL,
                expectation: bReordered.refExpectation
            ).status,
            .originMismatch
        )

        let bTamperedRef = try makeSyntheticBundle(refArchiveBytesOverride: Data("tampered_ref".utf8))
        defer { try? FileManager.default.removeItem(at: bTamperedRef.tempDir) }
        XCTAssertEqual(
            ReferenceBundleVerifier.verify(
                archiveURL: bTamperedRef.refArchiveURL,
                manifestURL: bTamperedRef.refManifestURL,
                expectation: bTamperedRef.refExpectation
            ).status,
            .archiveDigestMismatch
        )

        let bInvalidSchema = try makeSyntheticBundle(schemaVersionOverride: "bad.schema.v0")
        defer { try? FileManager.default.removeItem(at: bInvalidSchema.tempDir) }
        XCTAssertEqual(
            ReferenceBundleVerifier.verify(
                archiveURL: bInvalidSchema.refArchiveURL,
                manifestURL: bInvalidSchema.refManifestURL,
                expectation: bInvalidSchema.refExpectation
            ).status,
            .invalidManifest
        )

        let bPrivate = try makeSyntheticBundle(isSynthetic: false)
        defer { try? FileManager.default.removeItem(at: bPrivate.tempDir) }
        XCTAssertEqual(
            ArtifactAuthenticator.authenticate(
                DiskArtifactSubmission(artifactURL: bPrivate.artifactURL, manifestURL: bPrivate.manifestURL, expected: bPrivate.expectedContract),
                policy: .syntheticOnly
            ).status,
            .syntheticLoaderRejectedPrivate
        )
    }
}
