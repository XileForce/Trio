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
        let preparedInputs: PreparedPortfolioInputs
    }

    private func makeSyntheticBundle(
        isSynthetic: Bool = true,
        manifestMutator: ((DiskArtifactManifest) -> DiskArtifactManifest)? = nil,
        artifactBytesOverride: Data? = nil,
        refManifestMutator: ((ReferenceManifestDocument) -> ReferenceManifestDocument)? = nil,
        refArchiveBytesOverride: Data? = nil
    ) throws -> SyntheticBundle {
        let fm = FileManager.default
        let dir = fm.temporaryDirectory.appendingPathComponent("aegis_p142_\(UUID().uuidString)")
        try fm.createDirectory(at: dir, withIntermediateDirectories: true)

        let artifactURL = dir.appendingPathComponent("lstm_synthetic.bin")
        let manifestURL = dir.appendingPathComponent("lstm_synthetic.manifest.json")
        let refArchiveURL = dir.appendingPathComponent("synthetic_refs.bin")
        let refManifestURL = dir.appendingPathComponent("synthetic_refs.manifest.json")

        let origArtifactData = Data("synthetic_lstm_weights_v1".utf8)
        try origArtifactData.write(to: artifactURL)
        let expectedArtifactSHA = try ArtifactAuthenticator.sha256Hex(fileURL: artifactURL)

        let featureOrder = (0..<38).map { "ch_\($0)" }
        let horizons = (1...48).map { $0 * 5 }
        let originIDs = ["origin_1", "origin_2"]
        let receipt = PinnedFreezeInventory.freezeReceiptSHA256

        let baseManifest = DiskArtifactManifest(
            freezeReceiptSHA256: receipt,
            manifestIdentity: "synth_lstm_manifest_v1",
            componentRole: "contextual_lstm",
            graphRole: "extended_ensemble_branch",
            featureSchemaID: "contextual_38ch_v1",
            featureOrder: featureOrder,
            numericalDependencyID: "coreml_fp32_cpuonly_v1",
            horizonAssociation: horizons,
            preprocessingID: "contextual_288_zscore_v1",
            calibrationID: "residual_offset_v1",
            residualDependencyID: "parent_blend_v1",
            referenceSampleID: "synth_2_origins_v1",
            isSyntheticFixture: isSynthetic
        )
        let writtenManifest = manifestMutator?(baseManifest) ?? baseManifest
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys]
        try encoder.encode(writtenManifest).write(to: manifestURL)
        // Expected manifest SHA corresponds to the unmutated manifest unless caller tests digest mismatch
        let expectedManifestData = try encoder.encode(baseManifest)
        let expectedManifestSHA = ReferenceBundleVerifier.sha256Hex(data: expectedManifestData)

        if let override = artifactBytesOverride {
            try override.write(to: artifactURL)
        }

        let refData = Data("synthetic_ref_payload_v1".utf8)
        try refData.write(to: refArchiveURL)
        let expectedRefArchiveSHA = ReferenceBundleVerifier.sha256Hex(data: refData)
        if let refOverride = refArchiveBytesOverride {
            try refOverride.write(to: refArchiveURL)
        }

        let validMaskSHA = ReferenceBundleVerifier.sha256Hex(data: Data("valid_mask_2x48".utf8))
        let baseRefManifest = ReferenceManifestDocument(
            provenance: "SYNTHETIC_REFERENCE_FIXTURE",
            freezeReceiptSHA256: receipt,
            sampleID: "synth_2_origins_v1",
            nOrigins: 2,
            originIDs: originIDs,
            originBindingSHA256: ReferenceBundleVerifier.originBindingSHA256(originIDs),
            componentIdentities: ["contextual_lstm"],
            horizonOrdering: ["contextual_lstm": horizons],
            referenceArchiveSHA256: expectedRefArchiveSHA,
            validityMaskSHA256: validMaskSHA
        )
        let writtenRefManifest = refManifestMutator?(baseRefManifest) ?? baseRefManifest
        try encoder.encode(writtenRefManifest).write(to: refManifestURL)

        let expectedContract = ExpectedArtifactContract(
            componentID: "contextual_lstm",
            expectedFreezeReceiptSHA256: receipt,
            expectedManifestSHA256: expectedManifestSHA,
            expectedManifestIdentity: "synth_lstm_manifest_v1",
            expectedArtifactSHA256: expectedArtifactSHA,
            expectedComponentRole: "contextual_lstm",
            expectedGraphRole: "extended_ensemble_branch",
            expectedFeatureSchemaID: "contextual_38ch_v1",
            expectedFeatureOrder: featureOrder,
            expectedNumericalDependencyID: "coreml_fp32_cpuonly_v1",
            expectedHorizonAssociation: horizons,
            expectedPreprocessingID: "contextual_288_zscore_v1",
            expectedCalibrationID: "residual_offset_v1",
            expectedResidualDependencyID: "parent_blend_v1",
            expectedReferenceSampleID: "synth_2_origins_v1",
            isSyntheticFixture: isSynthetic
        )

        let refExpectation = ReferenceBundleExpectation(
            expectedFreezeReceiptSHA256: receipt,
            expectedOriginIDs: originIDs,
            expectedComponents: ["contextual_lstm"],
            expectedHorizonOrdering: ["contextual_lstm": horizons],
            expectedValidityMaskSHA256: validMaskSHA
        )

        let spec = ComponentSpec(
            componentID: "contextual_lstm",
            role: "contextual_lstm",
            artifactID: "synth_lstm_manifest_v1",
            artifactSHA256: expectedArtifactSHA,
            dependencyID: "coreml_fp32_cpuonly_v1",
            featureSchemaID: "contextual_38ch_v1",
            featureOrder: featureOrder,
            expectedInputShape: PortfolioFeatureDimensions.contextualInputShape,
            expectedOutputShape: PortfolioFeatureDimensions.contextualOutputShape,
            horizons: horizons,
            expectedOriginIDs: originIDs,
            maxAllowedTolerance: 0.001
        )

        let row = Array(repeating: 115.0, count: 48)
        let maskRow = Array(repeating: true, count: 48)
        let arrays = ComponentPreparedArrays(
            horizons: horizons,
            originIDs: originIDs,
            outputShape: PortfolioFeatureDimensions.contextualOutputShape,
            actualValues: [row, row],
            actualMask: [maskRow, maskRow],
            referenceValues: [row, row],
            referenceMask: [maskRow, maskRow]
        )
        let prepared = PreparedPortfolioInputs(
            componentFeatureOrders: ["contextual_lstm": featureOrder],
            componentInputShapes: ["contextual_lstm": PortfolioFeatureDimensions.contextualInputShape],
            componentArrays: ["contextual_lstm": arrays]
        )

        return SyntheticBundle(
            tempDir: dir,
            artifactURL: artifactURL,
            manifestURL: manifestURL,
            refArchiveURL: refArchiveURL,
            refManifestURL: refManifestURL,
            expectedContract: expectedContract,
            refExpectation: refExpectation,
            componentSpec: spec,
            preparedInputs: prepared
        )
    }

    func testSyntheticExecutionCandidatePassesEndToEnd() throws {
        let b = try makeSyntheticBundle()
        defer { try? FileManager.default.removeItem(at: b.tempDir) }

        let req = DesktopExecutionRequest(
            trustPolicy: .syntheticOnly,
            evidenceClassification: "synthetic_fixture",
            referenceProvenance: "SYNTHETIC_REFERENCE_FIXTURE",
            artifactSubmissions: [
                DiskArtifactSubmission(
                    artifactURL: b.artifactURL,
                    manifestURL: b.manifestURL,
                    expected: b.expectedContract
                )
            ],
            referenceArchiveURL: b.refArchiveURL,
            referenceManifestURL: b.refManifestURL,
            referenceExpectation: b.refExpectation,
            componentSpecs: [b.componentSpec],
            preparedInputs: b.preparedInputs
        )
        let report = DesktopExecutionCoordinator.execute(req)
        XCTAssertEqual(report.disposition, .syntheticExecutionPassed)
        XCTAssertEqual(report.canonicalPolicy, "cpuOnly_fp32")
        XCTAssertFalse(report.clinicalValidityClaimed)
        XCTAssertEqual(report.parityResult?.status, .numericalParityPass)
        XCTAssertEqual(DesktopExecutionCoordinator.canonicalMLConfiguration().computeUnits, .cpuOnly)
    }

    func testNegativeArtifactAuthenticationFailures() throws {
        // 1. Incorrect frozen receipt
        let b1 = try makeSyntheticBundle(manifestMutator: { m in
            DiskArtifactManifest(
                freezeReceiptSHA256: String(repeating: "0", count: 64),
                manifestIdentity: m.manifestIdentity,
                componentRole: m.componentRole,
                graphRole: m.graphRole,
                featureSchemaID: m.featureSchemaID,
                featureOrder: m.featureOrder,
                numericalDependencyID: m.numericalDependencyID,
                horizonAssociation: m.horizonAssociation,
                preprocessingID: m.preprocessingID,
                calibrationID: m.calibrationID,
                residualDependencyID: m.residualDependencyID,
                referenceSampleID: m.referenceSampleID,
                isSyntheticFixture: m.isSyntheticFixture
            )
        })
        defer { try? FileManager.default.removeItem(at: b1.tempDir) }
        // Even if expectedManifestSHA matched the mutated manifest, receipt must still fail
        let mutatedSHA = try ArtifactAuthenticator.sha256Hex(fileURL: b1.manifestURL)
        let exp1 = ExpectedArtifactContract(
            componentID: b1.expectedContract.componentID,
            expectedFreezeReceiptSHA256: b1.expectedContract.expectedFreezeReceiptSHA256,
            expectedManifestSHA256: mutatedSHA,
            expectedManifestIdentity: b1.expectedContract.expectedManifestIdentity,
            expectedArtifactSHA256: b1.expectedContract.expectedArtifactSHA256,
            expectedComponentRole: b1.expectedContract.expectedComponentRole,
            expectedGraphRole: b1.expectedContract.expectedGraphRole,
            expectedFeatureSchemaID: b1.expectedContract.expectedFeatureSchemaID,
            expectedFeatureOrder: b1.expectedContract.expectedFeatureOrder,
            expectedNumericalDependencyID: b1.expectedContract.expectedNumericalDependencyID,
            expectedHorizonAssociation: b1.expectedContract.expectedHorizonAssociation,
            expectedPreprocessingID: b1.expectedContract.expectedPreprocessingID,
            expectedCalibrationID: b1.expectedContract.expectedCalibrationID,
            expectedResidualDependencyID: b1.expectedContract.expectedResidualDependencyID,
            expectedReferenceSampleID: b1.expectedContract.expectedReferenceSampleID,
            isSyntheticFixture: true
        )
        XCTAssertEqual(
            ArtifactAuthenticator.authenticate(
                DiskArtifactSubmission(artifactURL: b1.artifactURL, manifestURL: b1.manifestURL, expected: exp1),
                policy: .syntheticOnly
            ).status,
            .freezeReceiptMismatch
        )

        // 2. Modified artifact contents
        let b2 = try makeSyntheticBundle(artifactBytesOverride: Data("tampered_weights".utf8))
        defer { try? FileManager.default.removeItem(at: b2.tempDir) }
        XCTAssertEqual(
            ArtifactAuthenticator.authenticate(
                DiskArtifactSubmission(artifactURL: b2.artifactURL, manifestURL: b2.manifestURL, expected: b2.expectedContract),
                policy: .syntheticOnly
            ).status,
            .artifactDigestMismatch
        )

        // 3. Incorrect component/graph role, 4. residual dependency, 5. preprocessing identity
        let roleCases: [(String, (DiskArtifactManifest) -> DiskArtifactManifest, ArtifactAuthenticationStatus)] = [
            ("wrong_role", { m in
                DiskArtifactManifest(
                    freezeReceiptSHA256: m.freezeReceiptSHA256, manifestIdentity: m.manifestIdentity,
                    componentRole: "wrong_role", graphRole: m.graphRole, featureSchemaID: m.featureSchemaID,
                    featureOrder: m.featureOrder, numericalDependencyID: m.numericalDependencyID,
                    horizonAssociation: m.horizonAssociation, preprocessingID: m.preprocessingID,
                    calibrationID: m.calibrationID, residualDependencyID: m.residualDependencyID,
                    referenceSampleID: m.referenceSampleID, isSyntheticFixture: true
                )
            }, .roleMismatch),
            ("wrong_residual", { m in
                DiskArtifactManifest(
                    freezeReceiptSHA256: m.freezeReceiptSHA256, manifestIdentity: m.manifestIdentity,
                    componentRole: m.componentRole, graphRole: m.graphRole, featureSchemaID: m.featureSchemaID,
                    featureOrder: m.featureOrder, numericalDependencyID: m.numericalDependencyID,
                    horizonAssociation: m.horizonAssociation, preprocessingID: m.preprocessingID,
                    calibrationID: m.calibrationID, residualDependencyID: "wrong_residual_dep",
                    referenceSampleID: m.referenceSampleID, isSyntheticFixture: true
                )
            }, .dependencyMismatch),
            ("wrong_preproc", { m in
                DiskArtifactManifest(
                    freezeReceiptSHA256: m.freezeReceiptSHA256, manifestIdentity: m.manifestIdentity,
                    componentRole: m.componentRole, graphRole: m.graphRole, featureSchemaID: m.featureSchemaID,
                    featureOrder: m.featureOrder, numericalDependencyID: m.numericalDependencyID,
                    horizonAssociation: m.horizonAssociation, preprocessingID: "wrong_preproc_id",
                    calibrationID: m.calibrationID, residualDependencyID: m.residualDependencyID,
                    referenceSampleID: m.referenceSampleID, isSyntheticFixture: true
                )
            }, .preprocessingMismatch),
        ]
        for (_, mutator, expectedStatus) in roleCases {
            let bx = try makeSyntheticBundle(manifestMutator: mutator)
            defer { try? FileManager.default.removeItem(at: bx.tempDir) }
            let msha = try ArtifactAuthenticator.sha256Hex(fileURL: bx.manifestURL)
            let expx = ExpectedArtifactContract(
                componentID: bx.expectedContract.componentID,
                expectedFreezeReceiptSHA256: bx.expectedContract.expectedFreezeReceiptSHA256,
                expectedManifestSHA256: msha,
                expectedManifestIdentity: bx.expectedContract.expectedManifestIdentity,
                expectedArtifactSHA256: bx.expectedContract.expectedArtifactSHA256,
                expectedComponentRole: bx.expectedContract.expectedComponentRole,
                expectedGraphRole: bx.expectedContract.expectedGraphRole,
                expectedFeatureSchemaID: bx.expectedContract.expectedFeatureSchemaID,
                expectedFeatureOrder: bx.expectedContract.expectedFeatureOrder,
                expectedNumericalDependencyID: bx.expectedContract.expectedNumericalDependencyID,
                expectedHorizonAssociation: bx.expectedContract.expectedHorizonAssociation,
                expectedPreprocessingID: bx.expectedContract.expectedPreprocessingID,
                expectedCalibrationID: bx.expectedContract.expectedCalibrationID,
                expectedResidualDependencyID: bx.expectedContract.expectedResidualDependencyID,
                expectedReferenceSampleID: bx.expectedContract.expectedReferenceSampleID,
                isSyntheticFixture: true
            )
            XCTAssertEqual(
                ArtifactAuthenticator.authenticate(
                    DiskArtifactSubmission(artifactURL: bx.artifactURL, manifestURL: bx.manifestURL, expected: expx),
                    policy: .syntheticOnly
                ).status,
                expectedStatus
            )
        }
    }

    func testNegativeReferenceAndExecutionGates() throws {
        // 8 & 9. Missing & reordered origins, 10. Modified reference archive, 11. Invalid manifest
        let bReordered = try makeSyntheticBundle(refManifestMutator: { rm in
            ReferenceManifestDocument(
                provenance: rm.provenance,
                freezeReceiptSHA256: rm.freezeReceiptSHA256,
                sampleID: rm.sampleID,
                nOrigins: 2,
                originIDs: ["origin_2", "origin_1"],
                originBindingSHA256: ReferenceBundleVerifier.originBindingSHA256(["origin_2", "origin_1"]),
                componentIdentities: rm.componentIdentities,
                horizonOrdering: rm.horizonOrdering,
                referenceArchiveSHA256: rm.referenceArchiveSHA256,
                validityMaskSHA256: rm.validityMaskSHA256
            )
        })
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

        let bInvalidSchema = try makeSyntheticBundle(refManifestMutator: { rm in
            ReferenceManifestDocument(
                schemaVersion: "bad.schema.v0",
                provenance: rm.provenance,
                freezeReceiptSHA256: rm.freezeReceiptSHA256,
                sampleID: rm.sampleID,
                nOrigins: rm.nOrigins,
                originIDs: rm.originIDs,
                originBindingSHA256: rm.originBindingSHA256,
                componentIdentities: rm.componentIdentities,
                horizonOrdering: rm.horizonOrdering,
                referenceArchiveSHA256: rm.referenceArchiveSHA256,
                validityMaskSHA256: rm.validityMaskSHA256
            )
        })
        defer { try? FileManager.default.removeItem(at: bInvalidSchema.tempDir) }
        XCTAssertEqual(
            ReferenceBundleVerifier.verify(
                archiveURL: bInvalidSchema.refArchiveURL,
                manifestURL: bInvalidSchema.refManifestURL,
                expectation: bInvalidSchema.refExpectation
            ).status,
            .invalidManifest
        )

        // 6 & 7. Wrong feature ordering & wrong input tensor shape in DesktopExecutionCoordinator
        let bShape = try makeSyntheticBundle()
        defer { try? FileManager.default.removeItem(at: bShape.tempDir) }
        let badOrderInputs = PreparedPortfolioInputs(
            componentFeatureOrders: ["contextual_lstm": bShape.componentSpec.featureOrder.reversed()],
            componentInputShapes: ["contextual_lstm": PortfolioFeatureDimensions.contextualInputShape],
            componentArrays: bShape.preparedInputs.componentArrays
        )
        let badOrderReport = DesktopExecutionCoordinator.execute(
            DesktopExecutionRequest(
                trustPolicy: .syntheticOnly,
                evidenceClassification: "synthetic_fixture",
                referenceProvenance: "SYNTHETIC_REFERENCE_FIXTURE",
                artifactSubmissions: [
                    DiskArtifactSubmission(artifactURL: bShape.artifactURL, manifestURL: bShape.manifestURL, expected: bShape.expectedContract)
                ],
                referenceArchiveURL: bShape.refArchiveURL,
                referenceManifestURL: bShape.refManifestURL,
                referenceExpectation: bShape.refExpectation,
                componentSpecs: [bShape.componentSpec],
                preparedInputs: badOrderInputs
            )
        )
        XCTAssertEqual(badOrderReport.disposition, .featureContractFailed)

        let badShapeInputs = PreparedPortfolioInputs(
            componentFeatureOrders: ["contextual_lstm": bShape.componentSpec.featureOrder],
            componentInputShapes: ["contextual_lstm": [1, 144, 38]],
            componentArrays: bShape.preparedInputs.componentArrays
        )
        let badShapeReport = DesktopExecutionCoordinator.execute(
            DesktopExecutionRequest(
                trustPolicy: .syntheticOnly,
                evidenceClassification: "synthetic_fixture",
                referenceProvenance: "SYNTHETIC_REFERENCE_FIXTURE",
                artifactSubmissions: [
                    DiskArtifactSubmission(artifactURL: bShape.artifactURL, manifestURL: bShape.manifestURL, expected: bShape.expectedContract)
                ],
                referenceArchiveURL: bShape.refArchiveURL,
                referenceManifestURL: bShape.refManifestURL,
                referenceExpectation: bShape.refExpectation,
                componentSpecs: [bShape.componentSpec],
                preparedInputs: badShapeInputs
            )
        )
        XCTAssertEqual(badShapeReport.disposition, .featureContractFailed)

        // 15. Unauthorized private evidence classification & unreviewed private policy
        let unreviewedReport = DesktopExecutionCoordinator.execute(
            DesktopExecutionRequest(
                trustPolicy: .privateOffline(reviewApproved: false, reviewerID: nil),
                evidenceClassification: "authorized_private_offline",
                referenceProvenance: "NEWLY_GENERATED_FROZEN_PYTHON_REFERENCE",
                artifactSubmissions: [],
                referenceArchiveURL: bShape.refArchiveURL,
                referenceManifestURL: bShape.refManifestURL,
                referenceExpectation: bShape.refExpectation,
                componentSpecs: [bShape.componentSpec],
                preparedInputs: bShape.preparedInputs
            )
        )
        XCTAssertEqual(unreviewedReport.disposition, .awaitingIndependentReview)
        XCTAssertTrue(unreviewedReport.reasons.contains("PRIVATE_EXECUTION_AWAITING_INDEPENDENT_REVIEW"))

        // 18. Attempted use of synthetic loader for personalized artifacts
        let bPrivate = try makeSyntheticBundle(isSynthetic: false)
        defer { try? FileManager.default.removeItem(at: bPrivate.tempDir) }
        let guardAuth = ArtifactAuthenticator.authenticate(
            DiskArtifactSubmission(artifactURL: bPrivate.artifactURL, manifestURL: bPrivate.manifestURL, expected: bPrivate.expectedContract),
            policy: .syntheticOnly
        )
        XCTAssertEqual(guardAuth.status, .syntheticLoaderRejectedPrivate)
        XCTAssertFalse(guardAuth.authenticated)
    }
}
