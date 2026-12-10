import XCTest
@testable import AegisObservationalCore

final class HardeningTests: XCTestCase {
    private let timingHash = "cf6f2654c0dc2bfe52a7e2a83e7bb488bc12257ff6ea2022519a6447a840f265"

    func testEightCancellationRaces() async throws {
        let request = try ExplicitResearchDeletion(phrase: ExplicitResearchDeletion.requiredPhrase)

        let deletionIngest = try await session()
        await deletionIngest.send(.setResearchEnabled(true))
        await deletionIngest.setBeforeStoreHook {
            try? await deletionIngest.deleteExistingResearchData(request)
        }
        await assertCancelled { try await deletionIngest.ingest(from: SyntheticObservationalProvider()) }
        checkEqual(await deletionIngest.acceptedIngestCount, 0)

        let evalDirectory = try makeTempDir()
        let evalStorage = ResearchStorage(directoryURL: evalDirectory)
        let deletionEval = ResearchSession(storage: evalStorage, now: { 21 })
        _ = try await evalStorage.append(try SyntheticObservationalProvider().loadRecord(nowUTC: 4), retention: .disabled)
        await deletionEval.send(.setResearchEnabled(true))
        await deletionEval.send(.setHistoricalResultsVisible(true))
        await deletionEval.setBeforeEvaluationHook { _ in
            try? await deletionEval.deleteExistingResearchData(request)
        }
        await assertCancelled { try await deletionEval.evaluate(using: try makeEvaluator()) }
        checkNil(await deletionEval.lastEvaluation)
        checkEqual(try await evalStorage.loadSnapshot().records.count, 0)

        let exportDirectory = try makeTempDir()
        let exportStorage = ResearchStorage(directoryURL: exportDirectory)
        let deletionExport = ResearchSession(storage: exportStorage, now: { 22 })
        await deletionExport.send(.setResearchEnabled(true))
        _ = try await deletionExport.ingest(from: SyntheticObservationalProvider())
        await deletionExport.send(.setExportArmed(true))
        await deletionExport.setBeforeExportHook {
            try? await deletionExport.deleteExistingResearchData(request)
        }
        await assertCancelled { try await deletionExport.export() }
        checkEqual(try await exportStorage.loadSnapshot().records.count, 0)

        let suspended = ResearchSession(
            storage: ResearchStorage(directoryURL: try makeTempDir()),
            monitor: ResourceMonitor(residentMemoryOverride: 5_000),
            memoryBudgetBytes: 1,
            now: { 9 }
        )
        await suspended.send(.setResearchEnabled(true))
        await suspended.send(.setHistoricalResultsVisible(true))
        let epoch = await suspended.currentEpoch()
        await suspended.setBeforeResourceCommitHook {
            await suspended.send(.setContextualDataConsent(false))
            await suspended.send(.setHistoricalResultsVisible(false))
        }
        await assertCancelled { try await suspended.ingest(from: SyntheticObservationalProvider()) }
        let published = await suspended.publishIfCurrent(epoch: epoch, evaluation: [abstained("stale")])
        XCTAssertFalse(published)
        checkNil(await suspended.lastEvaluation)

        let toggled = try await session()
        await toggled.send(.setResearchEnabled(true))
        await toggled.setBeforeStoreHook {
            await toggled.send(.setResearchEnabled(false))
            await toggled.send(.setResearchEnabled(true))
        }
        await assertCancelled { try await toggled.ingest(from: SyntheticObservationalProvider()) }
        checkEqual(await toggled.acceptedIngestCount, 0)
        let stored = try await toggled.ingest(from: SyntheticObservationalProvider())
        XCTAssertEqual(stored.recordID.isEmpty, false)

        let stale = try await session()
        await stale.send(.setResearchEnabled(true))
        await stale.send(.setHistoricalResultsVisible(true))
        let liveEpoch = await stale.currentEpoch()
        await stale.send(.setHistoricalResultsVisible(false))
        let revoked = await stale.publishIfCurrent(epoch: liveEpoch, evaluation: [abstained("revoked")])
        XCTAssertFalse(revoked)
        checkNil(await stale.lastEvaluation)

        let concurrent = try await session()
        await concurrent.send(.setResearchEnabled(true))
        _ = try await concurrent.ingest(from: SyntheticObservationalProvider())
        await withTaskGroup(of: Void.self) { group in
            group.addTask { try? await concurrent.deleteExistingResearchData(request) }
            group.addTask { try? await concurrent.deleteExistingResearchData(request) }
        }
        checkEqual(await concurrent.storedRecordCount, .known(0))

        let sampling = try await session()
        await sampling.send(.setResearchEnabled(true))
        await sampling.setBeforeResourceCommitHook {
            await sampling.resetSession()
        }
        await assertCancelled { try await sampling.sampleResources() }
        checkEqual(await sampling.resourceSamples.count, 0)
        checkTrue(await sampling.diagnosticEvents.contains("session_reset"))
    }

    func testNeverGrantedConsentStillStoresWithheldContext() async throws {
        let session = try await session()
        await session.send(.setResearchEnabled(true))
        let record = try await session.ingest(from: SyntheticObservationalProvider(includeWearable: true))
        XCTAssertEqual(record.wearableContext, .withheld)
        checkEqual(await session.acceptedIngestCount, 1)
    }

    func testStorageFaultsOrphansIdentityCeilingsAndFootprint() async throws {
        let directory = try makeTempDir()
        let storage = ResearchStorage(directoryURL: directory)
        for point in [
            StorageFaultPoint.beforeProvenanceWrite,
            .beforeRecordWrite,
            .beforeManifestRename,
        ] {
            await storage.setFaultPoint(point)
            do {
                _ = try await storage.append(try record("fault"), retention: .disabled)
                XCTFail("Expected \(point.rawValue)")
            } catch {
                XCTAssertEqual(error as? ResearchStorageError, .writeFailure("fault_\(point.rawValue)"))
            }
        }
        let reconciled = try await storage.loadSnapshot()
        XCTAssertTrue(reconciled.records.isEmpty)
        let leftover = try FileManager.default.contentsOfDirectory(
            at: directory.appendingPathComponent("records"),
            includingPropertiesForKeys: nil
        )
        XCTAssertTrue(leftover.isEmpty)

        _ = try await storage.append(try record("kept"), retention: .disabled)
        #if os(iOS)
        checkTrue(await storage.fileProtectionApplied)
        for file in ["manifest.json", "records/1.json"] {
            let attributes = try FileManager.default.attributesOfItem(
                atPath: directory.appendingPathComponent(file).path
            )
            let rawProtection = (attributes[.protectionKey] as? FileProtectionType)?.rawValue
                ?? (attributes[.protectionKey] as? String)
            #if targetEnvironment(simulator)
            if rawProtection == nil {
                print("File protection API accepted writes; simulator readback unavailable for \(file)")
                continue
            }
            #endif
            XCTAssertEqual(rawProtection, FileProtectionType.completeUntilFirstUserAuthentication.rawValue)
        }
        #endif
        await storage.setFaultPoint(.beforeManifestRename)
        do {
            _ = try await storage.append(try record("orphan"), retention: .disabled)
            XCTFail("Expected an interrupted record write")
        } catch {
            XCTAssertEqual(error as? ResearchStorageError, .writeFailure("fault_beforeManifestRename"))
        }
        XCTAssertTrue(FileManager.default.fileExists(atPath: directory.appendingPathComponent("records/2.json").path))
        let afterOrphan = try await ResearchStorage(directoryURL: directory).loadSnapshot()
        XCTAssertEqual(afterOrphan.records.map(\.recordID), ["kept"])
        XCTAssertFalse(FileManager.default.fileExists(atPath: directory.appendingPathComponent("records/2.json").path))

        await storage.setFaultPoint(.afterManifestCommit)
        do {
            _ = try await storage.append(try record("committed"), retention: .disabled)
            XCTFail("Expected a post-commit fault")
        } catch {
            XCTAssertEqual(error as? ResearchStorageError, .writeFailure("fault_afterManifestCommit"))
        }
        let committed = try await ResearchStorage(directoryURL: directory).loadSnapshot()
        XCTAssertEqual(committed.records.map(\.recordID), ["kept", "committed"])

        await storage.setDeleteBeforeManifestCommit(true)
        do {
            _ = try await storage.append(try record("blocked"), retention: .disabled)
            XCTFail("Expected the deletion barrier")
        } catch {
            XCTAssertEqual(error as? ResearchStorageError, .notPermitted)
        }
        let blocked = try await ResearchStorage(directoryURL: directory).loadSnapshot()
        XCTAssertTrue(blocked.records.isEmpty)
        let footprint = await storage.footprint()
        XCTAssertEqual(footprint.logicalPayloadBytes, 0)

        let durableDirectory = try makeTempDir()
        let durable = ResearchStorage(directoryURL: durableDirectory)
        _ = try await durable.append(try record("sized"), retention: .disabled)
        let sized = await durable.footprint()
        XCTAssertGreaterThan(sized.manifestBytes, 0)
        XCTAssertGreaterThan(sized.recordBytes, 0)
        XCTAssertGreaterThan(sized.provenanceBytes, 0)
        XCTAssertGreaterThan(sized.physicalBytes, sized.logicalPayloadBytes)
        XCTAssertEqual(sized.migrationBytes, 0)

        let tight = ResearchStorage(directoryURL: durableDirectory, hardByteCeiling: sized.manifestBytes)
        do {
            _ = try await tight.loadSnapshot()
            XCTFail("Expected the record file to be rejected before decoding")
        } catch {
            XCTAssertEqual(error as? ResearchStorageError, .byteCeilingReached(sized.manifestBytes))
        }
        checkEqual(await tight.bodyReadCount, 0)

        let crowded = ResearchStorage(directoryURL: durableDirectory, hardRecordCeiling: 0)
        do {
            _ = try await crowded.loadSnapshot()
            XCTFail("Expected the stored manifest to exceed the record ceiling")
        } catch {
            XCTAssertEqual(error as? ResearchStorageError, .ceilingReached(0))
        }

        try rewriteManifest(in: durableDirectory) { manifest in
            var entry = manifest
            if var records = entry["entries"] as? [[String: Any]], records.isEmpty == false {
                records[0]["recordID"] = "someone-else"
                entry["entries"] = records
            }
            return entry
        }
        let mismatched = ResearchStorage(directoryURL: durableDirectory)
        do {
            _ = try await mismatched.loadSnapshot()
            XCTFail("Expected an identity mismatch")
        } catch {
            XCTAssertEqual(error as? ResearchStorageError, .corrupt("identity_mismatch"))
        }
    }

    func testLegacyRemovalWaitsForVerification() async throws {
        let directory = try makeTempDir()
        let snapshot = ResearchStoreSnapshot(records: [try record("legacy")], integrity: .ok)
        let legacy = directory.appendingPathComponent("aegis_observational_store.json")
        try JSONEncoder().encode(snapshot).write(to: legacy)
        let storage = ResearchStorage(directoryURL: directory)
        await storage.setFaultPoint(.beforeLegacyRemoval)
        do {
            _ = try await storage.loadSnapshot()
            XCTFail("Expected the legacy-removal fault")
        } catch {
            XCTAssertEqual(error as? ResearchStorageError, .writeFailure("fault_beforeLegacyRemoval"))
        }
        XCTAssertTrue(FileManager.default.fileExists(atPath: legacy.path))
        let loaded = try await storage.loadSnapshot()
        XCTAssertEqual(loaded.records.map(\.recordID), ["legacy"])
        XCTAssertFalse(FileManager.default.fileExists(atPath: legacy.path))
        XCTAssertFalse(FileManager.default.fileExists(atPath: legacy.path + ".migrated"))
    }

    func testTimingParityFixtureAndSharedResolution() throws {
        let url = fixture("archive_timing_parity_fixtures_v1.json")
        let data = try Data(contentsOf: url)
        XCTAssertEqual(SHA256Digest.hex(data), timingHash)
        let bundle = try JSONDecoder().decode(TimingParityFixture.self, from: data)
        XCTAssertEqual(bundle.schemaVersion, "aegis.archive_timing_parity.v1")
        XCTAssertEqual(bundle.cases.map(\.name), [
            "origin_inclusive",
            "future_only",
            "irregular_native_timestamps",
            "unknown_timing",
            "partial_native_trajectories",
            "missing_outcomes",
            "explicit_timestamp_arrays",
        ])

        let inclusive = try caseNamed("origin_inclusive", bundle)
        let inclusiveStamps = try resolved(inclusive.timing)
        XCTAssertEqual(inclusiveStamps, inclusive.expectedTimestampsUTC)
        XCTAssertEqual(inclusiveStamps?.first, "2026-12-08T12:00:00Z")
        XCTAssertEqual(inclusiveStamps?.last, "2026-12-08T15:55:00Z")

        let future = try caseNamed("future_only", bundle)
        let futureStamps = try resolved(future.timing)
        XCTAssertEqual(futureStamps, future.expectedTimestampsUTC)
        XCTAssertEqual(futureStamps?.first, "2026-12-08T12:05:00Z")
        XCTAssertEqual(futureStamps?.last, "2026-12-08T16:00:00Z")
        XCTAssertFalse(futureStamps?.contains("2026-12-08T12:00:00Z") ?? true)

        let irregular = try caseNamed("irregular_native_timestamps", bundle)
        XCTAssertEqual(try resolved(irregular.timing), irregular.expectedTimestampsUTC)

        let unknown = try caseNamed("unknown_timing", bundle)
        XCTAssertEqual(TrajectoryTimingResolver.resolve(try XCTUnwrap(unknown.timing)), .unavailable)
        XCTAssertEqual(unknown.expectedTimestampsUTC, [])
        XCTAssertEqual(unknown.scoreHorizonErrors, false)
        let unknownChart = ForecastComparisonChartModel.build(
            archive: try timingArchive(timing: unknown.timing, points: [100], observation: nil),
            exploration: ComparisonExploration()
        )
        let unknownCurve = try XCTUnwrap(unknownChart.curves.first { $0.kind == "aegis_point" })
        XCTAssertEqual(unknownCurve.availabilityLabel, "timing_unknown")
        XCTAssertEqual(unknownChart.errorSummary.matchedPairs, 0)
        XCTAssertNil(unknownChart.errorSummary.maeMgDl)

        let futureArchive = try timingArchive(
            timing: future.timing,
            points: [100],
            observation: "2026-12-08T12:05:00Z"
        )
        let futureChart = ForecastComparisonChartModel.build(archive: futureArchive, exploration: ComparisonExploration())
        XCTAssertEqual(futureChart.errorSummary.maeMgDl, 0)
        XCTAssertEqual(futureChart.curves.first { $0.kind == "aegis_point" }?.points.first?.timestampUTC, "2026-12-08T12:05:00Z")
        let filtered = ForecastComparisonChartModel.build(
            archive: futureArchive,
            exploration: ComparisonExploration(horizonMinutes: 4)
        )
        XCTAssertEqual(filtered.errorSummary.matchedPairs, 0)

        let partial = try caseNamed("partial_native_trajectories", bundle)
        let partialChart = ForecastComparisonChartModel.build(
            archive: try partialArchive(partial),
            exploration: ComparisonExploration()
        )
        XCTAssertEqual(partialChart.curves.first { $0.scenario == "IOB" }?.points.count, 48)
        XCTAssertEqual(partialChart.curves.first { $0.scenario == "COB" }?.points.count, 48)
        XCTAssertEqual(partialChart.curves.first { $0.scenario == "UAM" }?.availability, .expired)
        XCTAssertEqual(partialChart.curves.first { $0.scenario == "UAM" }?.points.count, 0)
        XCTAssertEqual(partialChart.curves.first { $0.scenario == "ZT" }?.points.count, 10)

        let missing = try caseNamed("missing_outcomes", bundle)
        let pending = try outcomeArchive(maturity: "pending")
        XCTAssertTrue(ArchiveChronology.completedOutcomes(pending).isEmpty)
        let matureToken = try outcomeArchive(maturity: "mature")
        XCTAssertTrue(ArchiveChronology.completedOutcomes(matureToken).isEmpty)
        let matured = try outcomeArchive(maturity: "matured")
        XCTAssertEqual(ArchiveChronology.completedOutcomes(matured).map(\.outcomeID), ["outcome"])
        XCTAssertEqual(missing.outcomes?.first { $0.maturityStatus == "matured" }?.includeInCompletedEvidence, true)

        let explicit = try caseNamed("explicit_timestamp_arrays", bundle)
        XCTAssertEqual(try resolved(explicit.nativeTiming), explicit.expectedTimestampsUTC)
        XCTAssertEqual(try resolved(explicit.experimentalTiming), explicit.expectedTimestampsUTC)
        let explicitChart = ForecastComparisonChartModel.build(
            archive: try explicitArchive(explicit),
            exploration: ComparisonExploration()
        )
        let native = try XCTUnwrap(explicitChart.curves.first { $0.kind == "native" })
        let experimental = try XCTUnwrap(explicitChart.curves.first { $0.kind == "aegis_point" })
        XCTAssertEqual(native.timestampSource, .original)
        XCTAssertEqual(experimental.timestampSource, .original)
        XCTAssertEqual(native.points.map(\.timestampUTC), explicit.expectedTimestampsUTC)
        XCTAssertEqual(experimental.points.map(\.timestampUTC), explicit.expectedTimestampsUTC)
        XCTAssertEqual(explicitChart.errorSummary.maeMgDl, 0)
    }

    func testChronologyAndModelVersionIsolation() throws {
        var archive = try timingArchive(timing: nil, points: [100, 110], observation: "2024-01-01T00:00:00Z")
        archive.records[0].availabilityTimestampUTC = "2024-01-01T00:00:02Z"
        archive.records[0].originTimestampUTC = "2024-01-01T00:00:00Z"
        let findings = ArchiveChronology.assess(archive).findings.map(\.code)
        XCTAssertTrue(findings.contains("data_availability_after_origin"))
        XCTAssertTrue(findings.contains("byte_integrity_only"))
        XCTAssertEqual(ArchiveChronology.byteIntegrityCaveat.contains("byte integrity"), true)
        do {
            try ArchiveChronology.validate(archive)
            XCTFail("Expected a chronology failure")
        } catch {
            XCTAssertEqual(error as? ArchiveContractError, .chronological("data_availability_after_origin"))
        }

        var prospective = try timingArchive(timing: nil, points: [100], observation: "2024-01-01T00:00:00Z")
        prospective.records[0].experimentalForecasts[0].evaluationMode = "prospective_live_shadow"
        prospective.records[0].experimentalForecasts[0].generatedAtUTC = "2024-01-01T00:40:00Z"
        var historical = prospective
        historical.records[0].experimentalForecasts[0].evaluationMode = "historical_replay"
        XCTAssertEqual(HistoricalPerformanceDashboard.build(archive: historical).rows.first?.horizons.first?.maeMgDl, 0)
        XCTAssertFalse(
            ArchiveChronology.prospectivePairAllowed(
                forecast: prospective.records[0].experimentalForecasts[0],
                observationTimestamp: "2024-01-01T00:30:00Z"
            )
        )
        let withheld = HistoricalPerformanceDashboard.build(archive: prospective)
        XCTAssertTrue(withheld.rows.first?.horizons.isEmpty ?? false)

        var revised = try outcomeArchive(maturity: "matured")
        let loser = MaturedOutcome(
            outcomeID: "older",
            recordID: "record",
            linkedAtUTC: "2024-01-01T03:00:00Z",
            observations: [MaturedObservation(timestampUTC: "2024-01-01T00:00:00Z", valueMgDl: 50, status: "ok")],
            maturityStatus: "matured",
            revisionNumber: 1
        )
        revised.maturedOutcomes.append(loser)
        revised.maturedOutcomes[0].revisionNumber = 2
        revised.maturedOutcomes[0].observations.append(
            MaturedObservation(timestampUTC: "2024-01-01T00:00:00Z", valueMgDl: 100, status: "ok")
        )
        let winner = ArchiveChronology.completedOutcomes(revised)
        XCTAssertEqual(winner.map(\.outcomeID), ["outcome"])
        XCTAssertEqual(winner.first?.observations.count, 1)
        let revisedDashboard = HistoricalPerformanceDashboard.build(archive: revised)
        XCTAssertEqual(revisedDashboard.rows.first?.horizons.first?.comparedPairs, 1)
        XCTAssertEqual(revisedDashboard.rows.first?.horizons.first?.maeMgDl, 0)

        var duplicate = try outcomeArchive(maturity: "matured")
        duplicate.maturedOutcomes[0].observations = [
            MaturedObservation(timestampUTC: "2024-01-01T00:00:00Z", valueMgDl: 100, status: "ok"),
            MaturedObservation(timestampUTC: "2024-01-01T00:00:00Z", valueMgDl: 100, status: "ok"),
        ]
        XCTAssertEqual(ArchiveChronology.completedOutcomes(duplicate).first?.observations.count, 1)

        var bent = try timingArchive(timing: nil, points: [100], observation: nil)
        bent.records[0].experimentalForecasts[0].quantiles = ["0.9": [90], "0.1": [110]]
        do {
            try ArchiveChronology.validate(bent)
            XCTFail("Expected a quantile failure")
        } catch {
            XCTAssertEqual(error as? ArchiveContractError, .chronological("quantile_not_monotonic"))
        }

        let isolated = versionArchive()
        let dashboard = HistoricalPerformanceDashboard.build(archive: isolated)
        XCTAssertEqual(dashboard.rows.map(\.versionKey.calibrationVersion), ["cal-a", "cal-b"])
        XCTAssertEqual(dashboard.rows.map(\.versionKey.artifactVersionOrHash), ["v1", "v1"])
        XCTAssertEqual(dashboard.rows.map(\.evidenceSufficiency), [.insufficient, .sufficient])
        XCTAssertEqual(dashboard.modelSummaries.first?.versionCount, 2)
        XCTAssertEqual(dashboard.modelSummaries.first?.evidenceSufficiency, .sufficient)
        XCTAssertEqual(dashboard.evidenceSufficiency, .sufficient)
        XCTAssertEqual(dashboard.rows.first { $0.versionKey.calibrationVersion == "cal-a" }?.coverage, 0)
        XCTAssertEqual(dashboard.rows.first { $0.versionKey.calibrationVersion == "cal-b" }?.maturedOutcomeCount, 30)
        let onlyA = ForecastComparisonChartModel.build(
            archive: chartVersionArchive(),
            exploration: ComparisonExploration(modelID: "shared", artifactVersion: "v9")
        )
        XCTAssertEqual(onlyA.errorSummary.maeMgDl, 5)
        let onlyB = ForecastComparisonChartModel.build(
            archive: chartVersionArchive(),
            exploration: ComparisonExploration(modelID: "shared", artifactVersion: "v8")
        )
        XCTAssertEqual(onlyB.errorSummary.maeMgDl, 1)
    }

    func testBoundedAggregationAndCompiledModelProfile() async throws {
        var aggregate = StreamingEvaluationAggregate()
        aggregate.absorb(abstained("one"), retained: true)
        aggregate.absorb(abstained("two"), retained: false)
        XCTAssertEqual(aggregate.evaluatedCount, 2)
        XCTAssertEqual(aggregate.retainedCount, 1)
        XCTAssertTrue(aggregate.truncated)
        XCTAssertFalse(ResearchResourceLimits.actorIsolationEstablishesProcessNoninterference)
        XCTAssertFalse(ConcurrencyOwnership.actorIsolationEstablishesProcessNoninterference)

        let data = try Data(contentsOf: fixture("lightweight_golden_fixtures_v1.json"))
        let bundle = try JSONDecoder().decode(RealisticScaleBundle.self, from: data)
        let context = EvaluationContext(
            inputSchemaVersion: "aegis.features.v1",
            dataAgeSeconds: 60,
            observationStalenessSeconds: 30,
            eligibilityFlags: ["cgm_sensor_active"]
        )
        let features = [120.0, 118.0, -0.2, 70.0, 0.0, 1.0]
        let before = memoryKilobytes()
        let clock = ContinuousClock()
        let coldStart = clock.now
        let compiled = try CompiledLightweightModel(artifact: bundle.realisticScale.model)
        let cold = clock.now - coldStart
        _ = try compiled.predict(features, context: context)
        let warmStart = clock.now
        let warm = try compiled.predict(features, context: context)
        let warmElapsed = clock.now - warmStart
        XCTAssertEqual(warm.pointMgDl, 0.26171875)
        XCTAssertEqual(warm.q05, -0.26171875)
        XCTAssertEqual(warm.q95, 0.26171875)
        XCTAssertFalse(warm.abstained)
        let concurrentStart = clock.now
        let concurrent = try await concurrentPredictions(compiled, features: features, context: context)
        let concurrentElapsed = clock.now - concurrentStart
        XCTAssertEqual(concurrent, [0.26171875, 0.26171875, 0.26171875, 0.26171875])
        let after = memoryKilobytes()

        let sampling = ResearchSession(
            storage: ResearchStorage(directoryURL: try makeTempDir()),
            now: { 12 }
        )
        await sampling.send(.setResearchEnabled(true))
        await sampling.setBeforeResourceCommitHook { await sampling.resetSession() }
        let cancelStart = clock.now
        do {
            _ = try await sampling.sampleResources()
            XCTFail("Expected cancellation")
        } catch {
            XCTAssertEqual(error as? ResearchGateError, .cancelled)
        }
        let cancelElapsed = clock.now - cancelStart
        let report = """
        BENCH cold_init_us=\(microseconds(cold))
        BENCH warm_eval_us=\(microseconds(warmElapsed))
        BENCH rss_kib_before=\(before.rss)
        BENCH rss_kib_after=\(after.rss)
        BENCH peak_rss_kib=\(after.peak)
        BENCH cancellation_us=\(microseconds(cancelElapsed))
        BENCH concurrent_eval_us=\(microseconds(concurrentElapsed))
        BENCH actor_isolation_process_noninterference=false
        BENCH semantic_drift_max_abs=0
        """
        print(report)
        try report.write(toFile: "/tmp/aegis-bench.txt", atomically: true, encoding: .utf8)
        XCTAssertGreaterThan(microseconds(cold), 0)
        XCTAssertGreaterThan(microseconds(warmElapsed), 0)
        XCTAssertGreaterThan(after.peak, 0)
    }

    private func concurrentPredictions(
        _ model: CompiledLightweightModel,
        features: [Double],
        context: EvaluationContext
    ) async throws -> [Double] {
        try await withThrowingTaskGroup(of: Double.self) { group in
            for _ in 0..<4 {
                group.addTask {
                    let prediction = try model.predict(features, context: context)
                    return try XCTUnwrap(prediction.pointMgDl)
                }
            }
            var values: [Double] = []
            for try await value in group {
                values.append(value)
            }
            return values.sorted()
        }
    }

    private func session() async throws -> ResearchSession {
        ResearchSession(storage: ResearchStorage(directoryURL: try makeTempDir()), now: { 20 })
    }

    private func assertCancelled<T>(_ body: () async throws -> T) async {
        do {
            _ = try await body()
            XCTFail("Expected cancellation")
        } catch {
            XCTAssertEqual(error as? ResearchGateError, .cancelled)
        }
    }

    private func abstained(_ identifier: String) -> RetrospectiveEvaluation {
        RetrospectiveEvaluation(
            recordID: identifier,
            modelID: identifier,
            abstained: true,
            abstentionReasons: [identifier],
            horizonComparisons: []
        )
    }

    private func makeEvaluator() throws -> ArchivedNativeTrajectoryEvaluator {
        ArchivedNativeTrajectoryEvaluator(
            provenance: try ModelProvenance(
                modelID: "archived-native-trajectory",
                modelVersion: "phase2c",
                artifactHash: .unknown
            )
        )
    }

    private func record(_ identifier: String) throws -> ObservationalResearchRecord {
        let base = try SyntheticObservationalProvider().loadRecord(nowUTC: 10)
        return ObservationalResearchRecord(
            recordID: identifier,
            archivedAtUTC: 10,
            provenance: base.provenance,
            cgmHistory: base.cgmHistory,
            confirmedInsulinHistory: base.confirmedInsulinHistory,
            iobEstimates: base.iobEstimates,
            cobEstimates: base.cobEstimates,
            nativePredictionTrajectories: base.nativePredictionTrajectories,
            algorithmDeterminations: base.algorithmDeterminations,
            sensitivityCalculations: base.sensitivityCalculations,
            wearableContext: base.wearableContext
        )
    }

    private func rewriteManifest(in directory: URL, _ edit: ([String: Any]) -> [String: Any]) throws {
        let url = directory.appendingPathComponent("manifest.json")
        let object = try JSONSerialization.jsonObject(with: Data(contentsOf: url))
        let manifest = try XCTUnwrap(object as? [String: Any])
        let rewritten = try JSONSerialization.data(withJSONObject: edit(manifest))
        try rewritten.write(to: url)
    }

    private func fixture(_ name: String) -> URL {
        URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .appendingPathComponent("Fixtures/\(name)")
    }

    private func makeTempDir() throws -> URL {
        let url = FileManager.default.temporaryDirectory.appendingPathComponent("aegis_obs_\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: url, withIntermediateDirectories: true)
        return url
    }

    private func caseNamed(_ name: String, _ bundle: TimingParityFixture) throws -> TimingParityCase {
        try XCTUnwrap(bundle.cases.first { $0.name == name })
    }

    private func resolved(_ timing: TrajectoryTiming?) throws -> [String]? {
        switch TrajectoryTimingResolver.resolve(try XCTUnwrap(timing)) {
        case .unavailable:
            return nil
        case .timestamps(let stamps, _):
            return stamps
        }
    }

    private func timingArchive(
        timing: TrajectoryTiming?,
        points: [Double],
        observation: String?
    ) throws -> AegisArchiveV1 {
        let observations = observation.map {
            [MaturedObservation(timestampUTC: $0, valueMgDl: points[0], status: "ok")]
        } ?? []
        return try archive(
            forecasts: [
                ArchiveExperimentalForecast(
                    modelID: "timed",
                    artifactVersion: "v1",
                    featureContractVersion: "cgm.v1",
                    originTimestampUTC: "2024-01-01T00:00:00Z",
                    generatedAtUTC: "2024-01-01T00:00:01Z",
                    stepMinutes: 30,
                    pointMgDl: points,
                    quantiles: ["0.1": points.map { $0 - 1 }, "0.9": points.map { $0 + 1 }],
                    eligible: true,
                    trajectoryTiming: timing
                ),
            ],
            outcomes: observations.isEmpty ? [] : [
                MaturedOutcome(
                    outcomeID: "outcome",
                    recordID: "record",
                    linkedAtUTC: "2099-01-01T00:00:00Z",
                    observations: observations,
                    maturityStatus: "matured"
                ),
            ],
            origin: timing?.originUTC ?? "2024-01-01T00:00:00Z"
        )
    }

    private func partialArchive(_ item: TimingParityCase) throws -> AegisArchiveV1 {
        let timing = try XCTUnwrap(item.timing)
        let scenarios = try XCTUnwrap(item.scenarios)
        let natives = scenarios.map { scenario in
            ArchiveNativeForecast(
                forecastID: scenario.scenario,
                scenario: scenario.scenario,
                originTimestampUTC: timing.originUTC,
                stepMinutes: 5,
                valuesMgDl: Array(repeating: 100.0, count: scenario.pointCount),
                available: scenario.available,
                metadata: scenario.expired ? ["availability": "expired"] : [:],
                trajectoryTiming: timing
            )
        }
        return try archive(forecasts: [], natives: natives, outcomes: [], origin: timing.originUTC)
    }

    private func outcomeArchive(maturity: String) throws -> AegisArchiveV1 {
        try timingArchive(timing: nil, points: [100], observation: "2024-01-01T00:00:00Z").replacingMaturity(maturity)
    }

    private func explicitArchive(_ item: TimingParityCase) throws -> AegisArchiveV1 {
        let stamps = try XCTUnwrap(item.expectedTimestampsUTC)
        let nativeTiming = try XCTUnwrap(item.nativeTiming)
        let experimentalTiming = try XCTUnwrap(item.experimentalTiming)
        return try archive(
            forecasts: [
                ArchiveExperimentalForecast(
                    modelID: "explicit",
                    artifactVersion: "v1",
                    featureContractVersion: "cgm.v1",
                    originTimestampUTC: nativeTiming.originUTC,
                    generatedAtUTC: "2026-12-08T12:00:01Z",
                    stepMinutes: 5,
                    pointMgDl: Array(repeating: 100.0, count: stamps.count),
                    quantiles: [
                        "0.05": Array(repeating: 90.0, count: stamps.count),
                        "0.95": Array(repeating: 110.0, count: stamps.count),
                    ],
                    eligible: true,
                    trajectoryTiming: experimentalTiming
                ),
            ],
            natives: [
                ArchiveNativeForecast(
                    forecastID: "native",
                    scenario: "IOB",
                    originTimestampUTC: nativeTiming.originUTC,
                    stepMinutes: 5,
                    valuesMgDl: Array(repeating: 100.0, count: stamps.count),
                    available: true,
                    trajectoryTiming: nativeTiming
                ),
            ],
            outcomes: [
                MaturedOutcome(
                    outcomeID: "explicit-outcome",
                    recordID: "record",
                    linkedAtUTC: "2026-12-08T20:00:00Z",
                    observations: stamps.map { MaturedObservation(timestampUTC: $0, valueMgDl: 100, status: "ok") },
                    maturityStatus: "matured"
                ),
            ],
            origin: nativeTiming.originUTC
        )
    }

    private func versionArchive() -> AegisArchiveV1 {
        var records: [ArchiveRecord] = []
        var outcomes: [MaturedOutcome] = []
        for index in 0..<30 {
            let day = index % 15
            let origin = UTCTimestamp.addMinutes("2024-01-01T00:00:00Z", minutes: day * 24 * 60 + (index / 15)) ?? ""
            let identifier = "record-\(index)"
            records.append(
                ArchiveRecord(
                    recordID: identifier,
                    originTimestampUTC: origin,
                    availabilityTimestampUTC: origin,
                    cgmHistory: [],
                    nativeForecasts: [],
                    experimentalForecasts: [
                        ArchiveExperimentalForecast(
                            modelID: "shared",
                            artifactVersion: "v1",
                            featureContractVersion: "cgm.v1",
                            originTimestampUTC: origin,
                            generatedAtUTC: origin,
                            stepMinutes: 5,
                            pointMgDl: [150],
                            quantiles: ["0.05": [90], "0.5": [200], "0.95": [110]],
                            eligible: true,
                            calibrationVersion: "cal-b"
                        ),
                    ]
                )
            )
            outcomes.append(
                MaturedOutcome(
                    outcomeID: "outcome-\(index)",
                    recordID: identifier,
                    linkedAtUTC: UTCTimestamp.addMinutes(origin, minutes: 60) ?? origin,
                    observations: [MaturedObservation(timestampUTC: origin, valueMgDl: 150, status: "ok")],
                    maturityStatus: "matured"
                )
            )
        }
        records.append(
            ArchiveRecord(
                recordID: "other-version",
                originTimestampUTC: "2024-01-01T00:00:00Z",
                availabilityTimestampUTC: "2024-01-01T00:00:00Z",
                cgmHistory: [],
                nativeForecasts: [],
                experimentalForecasts: [
                    ArchiveExperimentalForecast(
                        modelID: "shared",
                        artifactVersion: "v1",
                        featureContractVersion: "cgm.v1",
                        originTimestampUTC: "2024-01-01T00:00:00Z",
                        generatedAtUTC: "2024-01-01T00:00:00Z",
                        stepMinutes: 5,
                        pointMgDl: [150],
                        quantiles: ["0.05": [90], "0.5": [200], "0.95": [110]],
                        eligible: true,
                        calibrationVersion: "cal-a"
                    ),
                ]
            )
        )
        outcomes.append(
            MaturedOutcome(
                outcomeID: "other-outcome",
                recordID: "other-version",
                linkedAtUTC: "2024-01-01T01:00:00Z",
                observations: [MaturedObservation(timestampUTC: "2024-01-01T00:00:00Z", valueMgDl: 150, status: "ok")],
                maturityStatus: "matured"
            )
        )
        return AegisArchiveV1(
            archiveID: "versions",
            createdAtUTC: "2024-02-01T00:00:00Z",
            sourceProvenance: ArchiveSourceProvenance(
                appVersion: "test",
                controllerVersion: "test",
                deviceClass: "synthetic-host",
                synthetic: true
            ),
            records: records,
            maturedOutcomes: outcomes
        )
    }

    private func chartVersionArchive() -> AegisArchiveV1 {
        let origin = "2024-01-01T00:00:00Z"
        func forecast(_ version: String, _ point: Double) -> ArchiveExperimentalForecast {
            ArchiveExperimentalForecast(
                modelID: "shared",
                artifactVersion: version,
                featureContractVersion: "cgm.v1",
                originTimestampUTC: origin,
                generatedAtUTC: origin,
                stepMinutes: 30,
                pointMgDl: [point],
                quantiles: ["0.1": [point - 1], "0.9": [point + 1]],
                eligible: true
            )
        }
        return AegisArchiveV1(
            archiveID: "chart-versions",
            createdAtUTC: "2024-01-02T00:00:00Z",
            sourceProvenance: ArchiveSourceProvenance(
                appVersion: "test",
                controllerVersion: "test",
                deviceClass: "synthetic-host",
                synthetic: true
            ),
            records: [
                ArchiveRecord(
                    recordID: "record",
                    originTimestampUTC: origin,
                    availabilityTimestampUTC: origin,
                    cgmHistory: [],
                    nativeForecasts: [],
                    experimentalForecasts: [forecast("v9", 105), forecast("v8", 101)]
                ),
            ],
            maturedOutcomes: [
                MaturedOutcome(
                    outcomeID: "chart-outcome",
                    recordID: "record",
                    linkedAtUTC: "2024-01-01T02:00:00Z",
                    observations: [MaturedObservation(timestampUTC: origin, valueMgDl: 100, status: "ok")],
                    maturityStatus: "matured"
                ),
            ]
        )
    }

    private func archive(
        forecasts: [ArchiveExperimentalForecast],
        natives: [ArchiveNativeForecast] = [],
        outcomes: [MaturedOutcome],
        origin: String
    ) throws -> AegisArchiveV1 {
        AegisArchiveV1(
            archiveID: "timing",
            createdAtUTC: "2026-12-08T18:00:00Z",
            sourceProvenance: ArchiveSourceProvenance(
                appVersion: "test",
                controllerVersion: "test",
                deviceClass: "synthetic-host",
                synthetic: true
            ),
            records: [
                ArchiveRecord(
                    recordID: "record",
                    originTimestampUTC: origin,
                    availabilityTimestampUTC: origin,
                    cgmHistory: [],
                    nativeForecasts: natives,
                    experimentalForecasts: forecasts
                ),
            ],
            maturedOutcomes: outcomes
        )
    }

    private func microseconds(_ duration: Duration) -> Int64 {
        let parts = duration.components
        return parts.seconds * 1_000_000 + parts.attoseconds / 1_000_000_000_000
    }
}

private struct TimingParityFixture: Decodable {
    var schemaVersion: String
    var cases: [TimingParityCase]

    private enum CodingKeys: String, CodingKey {
        case schemaVersion = "schema_version"
        case cases
    }
}

private struct TimingParityCase: Decodable {
    var name: String
    var timing: TrajectoryTiming?
    var nativeTiming: TrajectoryTiming?
    var experimentalTiming: TrajectoryTiming?
    var expectedTimestampsUTC: [String]?
    var scoreHorizonErrors: Bool?
    var scenarios: [TimingScenario]?
    var outcomes: [TimingOutcome]?

    private enum CodingKeys: String, CodingKey {
        case name
        case timing
        case nativeTiming = "native_timing"
        case experimentalTiming = "experimental_timing"
        case expectedTimestampsUTC = "expected_timestamps_utc"
        case scoreHorizonErrors = "score_horizon_errors"
        case scenarios
        case outcomes
    }
}

private struct TimingScenario: Decodable {
    var scenario: String
    var available: Bool
    var expired: Bool
    var pointCount: Int

    private enum CodingKeys: String, CodingKey {
        case scenario
        case available
        case expired
        case pointCount = "point_count"
    }
}

private struct TimingOutcome: Decodable {
    var maturityStatus: String
    var includeInCompletedEvidence: Bool

    private enum CodingKeys: String, CodingKey {
        case maturityStatus = "maturity_status"
        case includeInCompletedEvidence = "include_in_completed_evidence"
    }
}

private struct RealisticScaleBundle: Decodable {
    var realisticScale: RealisticScale

    private enum CodingKeys: String, CodingKey {
        case realisticScale = "realistic_scale"
    }
}

private struct RealisticScale: Decodable {
    var model: LightweightModelArtifact
}

private extension AegisArchiveV1 {
    func replacingMaturity(_ maturity: String) -> AegisArchiveV1 {
        var copy = self
        if copy.maturedOutcomes.isEmpty == false {
            copy.maturedOutcomes[0].maturityStatus = maturity
        }
        return copy
    }
}
