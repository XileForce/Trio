#if !os(macOS)
#error("AegisOfflineParityTests is macOS desktop-only.")
#endif

import AegisOfflineParityCore
import ArtifactVerification
import CryptoKit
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
        let dir = fm.temporaryDirectory.appendingPathComponent("aegis_p144_\(UUID().uuidString)")
        try fm.createDirectory(at: dir, withIntermediateDirectories: true)

        let artifactURL = dir.appendingPathComponent("lgbm_synthetic.json")
        let manifestURL = dir.appendingPathComponent("lgbm_synthetic.manifest.json")
        let refArchiveURL = dir.appendingPathComponent("reference_archive.json")
        let refManifestURL = dir.appendingPathComponent("reference_manifest.json")

        let featureOrder = ["bg_now", "bg_delta_5m"]
        let horizons = [30, 60]
        let originIDs = ["origin_1", "origin_2"]
        let receipt = PinnedFreezeInventory.freezeReceiptSHA256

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

    /// Orchestration-only arrays must NEVER produce SYNTHETIC_NATIVE_EXECUTION_PASS.
    func testOrchestrationOnlyNeverProducesSyntheticNativePass() throws {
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
                    DiskArtifactSubmission(
                        artifactURL: b.artifactURL,
                        manifestURL: b.manifestURL,
                        allowedRootURL: b.tempDir,
                        expected: b.expectedContract
                    )
                ],
                referenceArchiveURL: b.refArchiveURL,
                referenceManifestURL: b.refManifestURL,
                referenceExpectation: b.refExpectation,
                componentSpecs: [b.componentSpec],
                executions: orchExec
            )
        )
        XCTAssertEqual(report.disposition, .orchestrationOnlyPass)
        XCTAssertNotEqual(report.disposition, .syntheticNativeExecutionPass)
    }

    func testGenuineLightGBMExecutionAndInputSensitivity() throws {
        let b = try makeSyntheticBundle()
        defer { try? FileManager.default.removeItem(at: b.tempDir) }

        let report = DesktopExecutionCoordinator.execute(
            DesktopExecutionRequest(
                trustPolicy: .syntheticOnly,
                evidenceClassification: "synthetic_fixture",
                referenceProvenance: "SYNTHETIC_REFERENCE_FIXTURE",
                artifactSubmissions: [
                    DiskArtifactSubmission(
                        artifactURL: b.artifactURL,
                        manifestURL: b.manifestURL,
                        allowedRootURL: b.tempDir,
                        expected: b.expectedContract
                    )
                ],
                referenceArchiveURL: b.refArchiveURL,
                referenceManifestURL: b.refManifestURL,
                referenceExpectation: b.refExpectation,
                componentSpecs: [b.componentSpec],
                executions: b.executions
            )
        )
        XCTAssertEqual(report.disposition, .syntheticNativeExecutionPass)
        XCTAssertEqual(report.executedComponents.first?.executionMode, "GENUINE_LIGHTGBM_TREE_EXECUTION")
        XCTAssertEqual(report.executedComponents.first?.invocationCount, 2)
        XCTAssertEqual(report.parityResult?.maxAbsError, 0.0)

        // Perturbing input must change model output and fail parity
        let perturbedExec: [String: PreparedComponentExecution] = [
            "phase1_3_short": PreparedComponentExecution(
                componentID: "phase1_3_short",
                featureOrder: b.componentSpec.featureOrder,
                inputShape: [2, 2],
                outputShape: [2, 2],
                executable: .lightGBMJSON(featureRows: [[135.0, 2.0], [100.0, -5.0]])
            ),
        ]
        let perturbedReport = DesktopExecutionCoordinator.execute(
            DesktopExecutionRequest(
                trustPolicy: .syntheticOnly,
                evidenceClassification: "synthetic_fixture",
                referenceProvenance: "SYNTHETIC_REFERENCE_FIXTURE",
                artifactSubmissions: [
                    DiskArtifactSubmission(
                        artifactURL: b.artifactURL,
                        manifestURL: b.manifestURL,
                        allowedRootURL: b.tempDir,
                        expected: b.expectedContract
                    )
                ],
                referenceArchiveURL: b.refArchiveURL,
                referenceManifestURL: b.refManifestURL,
                referenceExpectation: b.refExpectation,
                componentSpecs: [b.componentSpec],
                executions: perturbedExec
            )
        )
        XCTAssertEqual(perturbedReport.disposition, .nativeNumericalParityFail)
        XCTAssertEqual(perturbedReport.parityResult?.maxAbsError ?? 0.0, 40.0, accuracy: 1e-6)
    }

    func testIndependentValidityMasksAndMethodCFloor() throws {
        // 1. Method C floor: max(a + b * dis, 1.0) and missing-input mask propagation
        let lgbm = NativeMaskedOutput(values: [[100.0, 100.0]], validMask: [[true, false]])
        let lstm = NativeMaskedOutput(values: [[100.0, 102.0]], validMask: [[true, true]])
        let cal = NativeMaskedOutput(values: [[100.0, 101.0]], validMask: [[true, true]])
        let mc = try NativePortfolioCombiner.methodCUncertainty(
            lgbm: lgbm,
            lstm: lstm,
            calibratedPoint: cal,
            intercepts: [1.0, 1.0],
            slopes: [0.5, 0.5],
            multipliers: [2.0, 2.0]
        )
        XCTAssertTrue(mc.halfWidth.validMask[0][0])
        XCTAssertFalse(mc.halfWidth.validMask[0][1])
        XCTAssertEqual(mc.errHat.values[0][0], 1.0, accuracy: 1e-9)
        XCTAssertEqual(mc.halfWidth.values[0][0], 2.0, accuracy: 1e-9)

        // 2. Native combiner producing different validity mask than reference must FAIL parity
        let b = try makeSyntheticBundle()
        defer { try? FileManager.default.removeItem(at: b.tempDir) }
        let mismatchedMaskExec: [String: PreparedComponentExecution] = [
            "phase1_3_short": PreparedComponentExecution(
                componentID: "phase1_3_short",
                featureOrder: b.componentSpec.featureOrder,
                inputShape: [2, 2],
                outputShape: [2, 2],
                executable: .derivedPortfolioNode(dependencies: []) { _, _ in
                    NativeMaskedOutput(
                        values: [[105.0, 110.0], [145.0, 150.0]],
                        validMask: [[true, false], [true, true]]
                    )
                }
            ),
        ]
        let mismatchReport = DesktopExecutionCoordinator.execute(
            DesktopExecutionRequest(
                trustPolicy: .syntheticOnly,
                evidenceClassification: "synthetic_fixture",
                referenceProvenance: "SYNTHETIC_REFERENCE_FIXTURE",
                artifactSubmissions: [
                    DiskArtifactSubmission(
                        artifactURL: b.artifactURL,
                        manifestURL: b.manifestURL,
                        allowedRootURL: b.tempDir,
                        expected: b.expectedContract
                    )
                ],
                referenceArchiveURL: b.refArchiveURL,
                referenceManifestURL: b.refManifestURL,
                referenceExpectation: b.refExpectation,
                componentSpecs: [b.componentSpec],
                executions: mismatchedMaskExec
            )
        )
        XCTAssertEqual(mismatchReport.disposition, .nativeNumericalParityFail)
        XCTAssertEqual(mismatchReport.parityResult?.status, .missingnessMaskMismatch)
    }

    func testNegativePackageBindingUnsupportedTreesAndPaths() throws {
        let fm = FileManager.default
        let dir = fm.temporaryDirectory.appendingPathComponent("aegis_p144_pkg_\(UUID().uuidString)")
        try fm.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? fm.removeItem(at: dir) }

        // 1. Package directory contents verification & modification detection
        let pkgDir = dir.appendingPathComponent("test.mlpackage", isDirectory: true)
        try fm.createDirectory(at: pkgDir.appendingPathComponent("Data"), withIntermediateDirectories: true)
        let wURL = pkgDir.appendingPathComponent("Data/weight.bin")
        try Data("weights_v1".utf8).write(to: wURL)
        let pkgMap = try ArtifactAuthenticator.packageFilesSHA256(packageURL: pkgDir)
        let canonicalPkgString = pkgMap.keys.sorted().map { "\($0):\(pkgMap[$0] ?? "")" }.joined(separator: "\n")
        let pkgSHA = SHA256.hash(data: Data(canonicalPkgString.utf8)).map { String(format: "%02x", $0) }.joined()

        let manURL = dir.appendingPathComponent("pkg.manifest.json")
        let manDoc = DiskArtifactManifest(
            freezeReceiptSHA256: PinnedFreezeInventory.freezeReceiptSHA256,
            manifestIdentity: "pkg_v1",
            componentRole: "contextual_lstm",
            graphRole: "extended_ensemble_branch",
            featureSchemaID: "contextual_38ch_v1",
            featureOrder: ["x"],
            numericalDependencyID: "coreml_fp32_cpuonly_v1",
            horizonAssociation: [5],
            preprocessingID: "p1",
            calibrationID: "none",
            residualDependencyID: "none",
            referenceSampleID: "s1",
            isSyntheticFixture: true
        )
        try JSONEncoder().encode(manDoc).write(to: manURL)
        let manSHA = try ArtifactAuthenticator.sha256Hex(fileURL: manURL)
        let expPkg = ExpectedArtifactContract(
            componentID: "contextual_lstm",
            expectedFreezeReceiptSHA256: PinnedFreezeInventory.freezeReceiptSHA256,
            expectedManifestSHA256: manSHA,
            expectedManifestIdentity: "pkg_v1",
            expectedArtifactSHA256: pkgSHA,
            expectedPackageFilesSHA256: pkgMap,
            expectedComponentRole: "contextual_lstm",
            expectedGraphRole: "extended_ensemble_branch",
            expectedFeatureSchemaID: "contextual_38ch_v1",
            expectedFeatureOrder: ["x"],
            expectedNumericalDependencyID: "coreml_fp32_cpuonly_v1",
            expectedHorizonAssociation: [5],
            expectedPreprocessingID: "p1",
            expectedCalibrationID: "none",
            expectedResidualDependencyID: "none",
            expectedReferenceSampleID: "s1",
            isSyntheticFixture: true
        )
        let sub = DiskArtifactSubmission(artifactURL: pkgDir, manifestURL: manURL, allowedRootURL: dir, expected: expPkg)
        XCTAssertTrue(ArtifactAuthenticator.authenticate(sub, policy: .syntheticOnly).authenticated)

        // Duplicate component submission must fail
        let dupBatch = ArtifactAuthenticator.authenticateBatch([sub, sub], policy: .syntheticOnly)
        XCTAssertEqual(dupBatch[1].status, .duplicateComponent)

        // Unsafe escaping path must fail
        let unsafeSub = DiskArtifactSubmission(
            artifactURL: dir.appendingPathComponent("../escape"),
            manifestURL: manURL,
            allowedRootURL: dir,
            expected: expPkg
        )
        XCTAssertEqual(ArtifactAuthenticator.authenticate(unsafeSub, policy: .syntheticOnly).status, .unsafeArtifactPath)

        // Modifying a file inside the package must fail packageContentsMismatch
        try Data("tampered".utf8).write(to: wURL)
        XCTAssertEqual(ArtifactAuthenticator.authenticate(sub, policy: .syntheticOnly).status, .packageContentsMismatch)

        // 2. Unsupported LightGBM decisionType & tree cycle rejection
        let unsupportedTree = [
            NativeTreeNode(featureIndex: 0, threshold: 1.0, defaultLeft: true, decisionType: "==", leftChild: 1, rightChild: 2),
            NativeTreeNode(leafValue: 1.0),
            NativeTreeNode(leafValue: 2.0),
        ]
        XCTAssertThrowsError(try NativeLightGBMScorer.validateTree(unsupportedTree, featureCount: 1))

        let cyclicTree = [
            NativeTreeNode(featureIndex: 0, threshold: 1.0, defaultLeft: true, leftChild: 1, rightChild: 0),
            NativeTreeNode(leafValue: 1.0),
        ]
        XCTAssertThrowsError(try NativeLightGBMScorer.validateTree(cyclicTree, featureCount: 1))

        // 3. Explicit LightGBM horizon association mismatch must fail even when slot count matches
        let hMismatchURL = dir.appendingPathComponent("h_mismatch.json")
        let hArtifact = NativeLightGBMArtifact(
            componentID: "short",
            featureOrder: ["x"],
            horizons: [45],
            horizonTrees: [[[NativeTreeNode(leafValue: 100.0)]]]
        )
        try JSONEncoder().encode(hArtifact).write(to: hMismatchURL)
        XCTAssertThrowsError(
            try NativeLightGBMScorer.execute(
                authenticatedArtifactURL: hMismatchURL,
                inputs: [[1.0]],
                expectedFeatureOrder: ["x"],
                expectedHorizons: [30],
                expectedOutputSlots: 1
            )
        )
    }

    func testExtended3BranchGraphExecution() throws {
        let fm = FileManager.default
        let dir = fm.temporaryDirectory.appendingPathComponent("aegis_p145_ext_\(UUID().uuidString)")
        try fm.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? fm.removeItem(at: dir) }

        let feats72 = (0..<72).map { "f_\($0)" }
        var keepMask = Array(repeating: false, count: 72)
        for i in 0..<46 { keepMask[i] = true }

        let indTree = [NativeTreeNode(leafValue: 100.0)]
        let condTree = [
            NativeTreeNode(featureIndex: 72, threshold: 7.5, defaultLeft: true, leftChild: 1, rightChild: 2),
            NativeTreeNode(leafValue: 10.0),
            NativeTreeNode(leafValue: 20.0),
        ]
        let rb = NativeExtendedGraphArtifact.ResidualBranch(
            dependencyID: "res_dep_v1",
            imputer: Array(repeating: 0.0, count: 46),
            mean: Array(repeating: 1.0, count: 46),
            scale: Array(repeating: 2.0, count: 46),
            coefficients: [2.0] + Array(repeating: 0.0, count: 45),
            intercept: 5.0,
            trees: [[NativeTreeNode(leafValue: 3.0)]]
        )
        let graph = NativeExtendedGraphArtifact(
            componentID: "broad_lightgbm",
            graphID: "broad_full_s6",
            featureOrder72: feats72,
            horizons: [5, 10],
            keepMask72: keepMask,
            independentTrees: [[indTree], [indTree]],
            conditionedTrees: [condTree],
            residualBranches: [rb, rb],
            branchWeights: [[0.5, 0.25, 0.25], [0.5, 0.25, 0.25]]
        )
        let url = dir.appendingPathComponent("ext_graph.json")
        try JSONEncoder().encode(graph).write(to: url)

        // Row with f_0 = 3.0 -> dot = ((3 - 1) / 2) * 2 = 2.0; resPred = 2 + 5 + 3 = 10.0
        // h=5 (<= 7.5): cond = 10.0 -> 0.5*100 + 0.25*10 + 0.25*10 = 55.0
        // h=10 (> 7.5): cond = 20.0 -> 0.5*100 + 0.25*20 + 0.25*10 = 57.5
        // Also verify NaN and nil impute identically to rb.imputer[0] = 0.0 -> dot = ((0-1)/2)*2 = -1.0 -> resPred = 7.0
        let out = try NativeExtendedGraphExecutor.execute(
            authenticatedArtifactURL: url,
            inputs72: [
                [3.0] + Array(repeating: 0.0, count: 71),
                [Double.nan] + Array(repeating: 0.0, count: 71),
                [nil] + Array(repeating: 0.0, count: 71),
            ],
            expectedFeatureOrder72: feats72,
            expectedHorizons: [5, 10]
        )
        XCTAssertEqual(out.validMask, [[true, true], [true, true], [true, true]])
        XCTAssertEqual(out.values[0][0], 55.0, accuracy: 1e-9)
        XCTAssertEqual(out.values[0][1], 57.5, accuracy: 1e-9)
        XCTAssertEqual(out.values[1][0], out.values[2][0], accuracy: 1e-12)
        XCTAssertEqual(out.values[1][1], out.values[2][1], accuracy: 1e-12)
    }

    func testParentWeightPairsAndShortHorizonAbstentionContract() throws {
        let broad = NativeMaskedOutput(values: [[100.0, 200.0]], validMask: [[true, true]])
        let recent = NativeMaskedOutput(values: [[120.0, 240.0]], validMask: [[true, true]])
        let blended = try NativePortfolioCombiner.parentBlendPairs(
            broad: broad,
            recent: recent,
            weightPairs: [[0.25, 0.75], [0.6, 0.4]]
        )
        XCTAssertEqual(blended.values[0][0], 115.0, accuracy: 1e-9)
        XCTAssertEqual(blended.values[0][1], 216.0, accuracy: 1e-9)

        let gate = ShortHorizonAbstentionContract(
            conformalHalfPad: 2.0,
            maxIntervalWidth: 30.0,
            maxCgmAgeSec: 900.0,
            oodBgMin: 39.0,
            oodBgMax: 450.0,
            oodZMax: 8.0,
            requiresInsulin: false
        )
        let feats = ["bg_now", "cgm_age_sec", "is_post_gap_warmup"]
        let res = try gate.apply(
            rawQuantiles3Col: [
                [110.0, 105.0, 115.0],  // valid -> [110, 103, 117], width 14 <= 30
                [110.0, 112.0, 108.0],  // non-monotonic raw + stale CGM -> abstain
                [110.0, 105.0, 115.0],  // post-gap warmup -> abstain
                [110.0, 90.0, 130.0],   // width 44 > 30 -> abstain
            ],
            featureRows: [
                [110.0, 300.0, 0.0],
                [110.0, 1200.0, 0.0],
                [110.0, 300.0, 1.0],
                [110.0, 300.0, 0.0],
            ],
            featureOrder: feats
        )
        XCTAssertEqual(res.validMask[0], [true, true, true])
        XCTAssertEqual(res.values[0], [110.0, 103.0, 117.0])
        XCTAssertEqual(res.validMask[1], [false, false, false])
        XCTAssertEqual(res.validMask[2], [false, false, false])
        XCTAssertEqual(res.validMask[3], [false, false, false])

        // Verify NativeLightGBMArtifact.abstentionContract executes end-to-end inside NativeLightGBMScorer
        let fm = FileManager.default
        let dir = fm.temporaryDirectory.appendingPathComponent("aegis_p147_gate_\(UUID().uuidString)")
        try fm.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? fm.removeItem(at: dir) }
        let gURL = dir.appendingPathComponent("gated_short.json")
        let gatedArt = NativeLightGBMArtifact(
            componentID: "gated_short",
            featureOrder: feats,
            horizons: [30],
            abstentionContract: gate,
            horizonTrees: [
                [[NativeTreeNode(leafValue: 110.0)]],
                [[NativeTreeNode(leafValue: 105.0)]],
                [[NativeTreeNode(leafValue: 115.0)]],
            ]
        )
        try JSONEncoder().encode(gatedArt).write(to: gURL)
        let gatedOut = try NativeLightGBMScorer.execute(
            authenticatedArtifactURL: gURL,
            inputs: [[110.0, 300.0, 0.0], [110.0, 1200.0, 0.0]],
            expectedFeatureOrder: feats,
            expectedHorizons: [30],
            expectedOutputSlots: 3
        )
        XCTAssertEqual(gatedOut.validMask[0], [true, true, true])
        XCTAssertEqual(gatedOut.values[0], [110.0, 103.0, 117.0])
        XCTAssertEqual(gatedOut.validMask[1], [false, false, false])
    }

    func testOwnerAuthorizedOfflinePolicyPreservesSyntheticLoaderGuard() throws {
        let b = try makeSyntheticBundle(isSynthetic: false)
        defer { try? FileManager.default.removeItem(at: b.tempDir) }

        let sub = DiskArtifactSubmission(
            artifactURL: b.artifactURL,
            manifestURL: b.manifestURL,
            allowedRootURL: b.tempDir,
            expected: b.expectedContract
        )
        // Synthetic-only loader must STILL reject non-synthetic private artifacts
        XCTAssertEqual(
            ArtifactAuthenticator.authenticate(sub, policy: .syntheticOnly).status,
            .syntheticLoaderRejectedPrivate
        )
        // Owner-authorized policy authenticates non-synthetic artifacts bound to pinned receipt
        let ownerAuth = ArtifactAuthenticator.authenticate(
            sub,
            policy: .ownerAuthorizedOfflineResearch(
                expectedFreezeReceiptSHA256: PinnedFreezeInventory.freezeReceiptSHA256
            )
        )
        XCTAssertTrue(ownerAuth.authenticated)
        XCTAssertEqual(ownerAuth.status, .authenticatedOwnerAuthorizedPrivate)
    }

    func testNativeContextualLSTMPreprocessorContracts() throws {
        var roles: [NativeChannelRole] = [
            NativeChannelRole(name: "cgm", kind: .value, observationPartnerIndex: 1),
            NativeChannelRole(name: "cgm_obs", kind: .indicator),
        ]
        for i in 2..<19 {
            roles.append(NativeChannelRole(name: "ch_\(i)", kind: .value))
        }
        let stats = [NativeChannelStat(center: 120.0, scale: 30.0)]
            + [NativeChannelStat(center: 0.0, scale: 1.0, method: "identity")]
            + Array(repeating: NativeChannelStat(center: 10.0, scale: 2.0), count: 17)

        var window = Array(repeating: Array<Double?>(repeating: nil, count: 19), count: 288)
        // Step 0: observed CGM=150, obs=1.0 -> scaled (150-120)/30 = 1.0, mask=1.0
        window[0][0] = 150.0
        window[0][1] = 1.0
        // Step 1: cgm=150 but obs=0.0 -> missing, scaled=0.0, mask=0.0
        window[1][0] = 150.0
        window[1][1] = 0.0
        // Step 2: NaN value -> missing, scaled=0.0, mask=0.0
        window[2][0] = Double.nan
        window[2][1] = 1.0

        let packed1 = try NativeContextualLSTMPreprocessor.preprocess(
            rawWindow: window, roles: roles, stats: stats
        )
        let packed2 = try NativeContextualLSTMPreprocessor.preprocess(
            rawWindow: window, roles: roles, stats: stats
        )
        XCTAssertEqual(packed1, packed2)
        XCTAssertEqual(packed1.count, 288)
        XCTAssertEqual(packed1[0].count, 38)
        XCTAssertEqual(packed1[0][0], 1.0, accuracy: 1e-6)
        XCTAssertEqual(packed1[0][19], 1.0, accuracy: 1e-6)
        XCTAssertEqual(packed1[1][0], 0.0, accuracy: 1e-6)
        XCTAssertEqual(packed1[1][19], 0.0, accuracy: 1e-6)
        XCTAssertEqual(packed1[2][0], 0.0, accuracy: 1e-6)
        XCTAssertEqual(packed1[2][19], 0.0, accuracy: 1e-6)

        // Incomplete window must fail
        XCTAssertThrowsError(
            try NativeContextualLSTMPreprocessor.preprocess(
                rawWindow: Array(window.prefix(100)), roles: roles, stats: stats
            )
        )
    }
}
