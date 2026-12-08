import XCTest
@testable import AegisObservationalCore

final class SchemaStorageEvaluationTests: XCTestCase {
    func testFieldPresenceRoundTripDoesNotResurrectWithheldValues() throws {
        let values: [FieldPresence<Int>] = [.known(72), .unknown, .unsupported, .withheld]
        let data = try JSONEncoder().encode(values)
        let decoded = try JSONDecoder().decode([FieldPresence<Int>].self, from: data)
        XCTAssertEqual(decoded, values)

        let sneaky = Data(#"{"status":"withheld","value":72}"#.utf8)
        let withheld = try JSONDecoder().decode(FieldPresence<Int>.self, from: sneaky)
        XCTAssertEqual(withheld, .withheld)
        let encoded = try JSONEncoder().encode(withheld)
        let text = String(decoding: encoded, as: UTF8.self)
        XCTAssertFalse(text.contains("72"))
    }

    func testPartialPrerecordedArchivePreservesUnknownsAndDropsUnsupportedCommands() throws {
        let fixture = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .appendingPathComponent("Fixtures/partial_archive.json")
        let record = try PrerecordedObservationalProvider(fileURL: fixture).loadRecord(nowUTC: 0)
        XCTAssertEqual(record.recordID, "prerecorded-partial-1")
        XCTAssertEqual(record.provenance.livePumpAttached, false)
        XCTAssertEqual(record.provenance.treatmentControlLinked, false)
        XCTAssertEqual(record.provenance.archiveDescribesHistoricalPumpUse, .unknown)
        XCTAssertEqual(record.confirmedInsulinHistory, .unknown)
        XCTAssertEqual(record.iobEstimates, .unknown)
        XCTAssertEqual(record.cobEstimates, .known([]))
        XCTAssertNotEqual(record.cobEstimates, .unknown)
        XCTAssertEqual(record.nativePredictionTrajectories, .unsupported)
        XCTAssertEqual(record.algorithmDeterminations, .unknown)
        XCTAssertEqual(record.sensitivityCalculations, .unknown)
        XCTAssertEqual(record.wearableContext, .unknown)
        guard case .known(let cgm) = record.cgmHistory else {
            return XCTFail("CGM history should be known")
        }
        XCTAssertEqual(cgm.count, 1)
        XCTAssertEqual(cgm[0].glucoseMgdl, .known(101))
        XCTAssertEqual(cgm[0].direction, .unknown)
        XCTAssertNotEqual(cgm[0].direction, .known(""))

        let exported = try JSONEncoder().encode(record)
        let text = String(decoding: exported, as: UTF8.self)
        XCTAssertFalse(text.contains("recommendedBolusUnits"))
        XCTAssertFalse(text.contains("5.5"))

        let evaluation = try makeEvaluator().evaluate(record: record)
        XCTAssertTrue(evaluation.abstained)
        XCTAssertEqual(evaluation.abstentionReasons, ["native_predictions_unsupported"])
        XCTAssertFalse(evaluation.liveForecastEmitted)
        XCTAssertFalse(evaluation.alarmEmitted)
        XCTAssertFalse(evaluation.dosingAdviceEmitted)
        XCTAssertTrue(evaluation.horizonComparisons.isEmpty)
    }

    func testUnsupportedSchemaAndLivePumpPayloadsAreRefused() {
        let future = Data(#"""
        {"schemaVersion":"aegis.observational.v2","recordID":"x","archivedAtUTC":1,"cgmHistory":[{"glucoseMgdl":120}]}
        """#.utf8)
        XCTAssertThrowsError(try JSONDecoder().decode(ObservationalResearchRecord.self, from: future)) { error in
            XCTAssertEqual(error as? SchemaDecodeError, .unsupportedSchemaVersion("aegis.observational.v2"))
        }

        let livePump = Data(#"""
        {"schemaVersion":"aegis.observational.v1","recordID":"x","archivedAtUTC":1,"provenance":{"schemaVersion":"aegis.observational.v1","origin":"prerecorded","producer":"t","producerVersion":"1","livePumpAttached":true,"treatmentControlLinked":false}}
        """#.utf8)
        XCTAssertThrowsError(try JSONDecoder().decode(ObservationalResearchRecord.self, from: livePump)) { error in
            XCTAssertEqual(error as? SchemaDecodeError, .livePumpAttachmentRefused)
        }
    }

    func testUnknownStepIsNotAssumedAndKnownTrajectoryIsScored() async throws {
        let directory = try makeTempDir()
        let clock: Int64 = 1_700_000_100
        let session = ResearchSession(
            storage: ResearchStorage(directoryURL: directory),
            now: { clock }
        )
        await session.send(.setResearchEnabled(true))
        await session.send(.setHistoricalResultsVisible(true))
        await session.send(.setModelProvenanceVisible(true))
        let stored = try await session.ingest(from: SyntheticObservationalProvider())
        XCTAssertEqual(stored.cobEstimates, .unknown)
        XCTAssertEqual(stored.provenance.origin, .synthetic)
        XCTAssertFalse(stored.provenance.livePumpAttached)

        let evaluations = try await session.evaluate(using: try makeEvaluator())
        XCTAssertEqual(evaluations.count, 1)
        XCTAssertFalse(evaluations[0].abstained)
        XCTAssertEqual(evaluations[0].horizonComparisons.map(\.absoluteErrorMgdl), [.known(0), .known(2)])
        XCTAssertFalse(evaluations[0].dosingAdviceEmitted)

        let unknownStep = ObservationalResearchRecord(
            recordID: "unknown-step",
            archivedAtUTC: clock,
            provenance: stored.provenance,
            cgmHistory: stored.cgmHistory,
            confirmedInsulinHistory: .unknown,
            iobEstimates: .unknown,
            cobEstimates: .unknown,
            nativePredictionTrajectories: .known([
                NativePredictionTrajectory(
                    timestampUTC: .known(1_700_000_000),
                    stepMinutes: .unknown,
                    series: .known([
                        PredictionSeries(kind: .known("IOB"), valuesMgdl: .known([100, 108])),
                    ])
                ),
            ]),
            algorithmDeterminations: .unknown,
            sensitivityCalculations: .unknown,
            wearableContext: .unknown
        )
        let abstained = try makeEvaluator().evaluate(record: unknownStep)
        XCTAssertTrue(abstained.abstained)
        XCTAssertEqual(abstained.abstentionReasons, ["step_minutes_not_known"])
        XCTAssertTrue(abstained.horizonComparisons.isEmpty)

        let presentation = await session.presentation(modelProvenance: try makeEvaluator().provenance)
        guard case .available(let compared, let abstainedRecords) = presentation.historicalResults else {
            return XCTFail("Expected retrospective results")
        }
        XCTAssertEqual(compared, 2)
        XCTAssertEqual(abstainedRecords, 0)
        guard case .visible(let modelID, _, let prohibited) = presentation.modelProvenance else {
            return XCTFail("Expected visible provenance")
        }
        XCTAssertEqual(modelID, "archived-native-trajectory")
        XCTAssertTrue(prohibited)
    }

    func testStorageExportDeleteRetentionAndCorruption() async throws {
        let directory = try makeTempDir()
        let storage = ResearchStorage(directoryURL: directory, hardRecordCeiling: 1)
        let provider = SyntheticObservationalProvider()
        let first = try provider.loadRecord(nowUTC: 10)
        checkEqual(try await storage.append(first, retention: .disabled), 0)
        let second = try provider.loadRecord(nowUTC: 20)
        do {
            _ = try await storage.append(second, retention: .disabled)
            XCTFail("Expected the hard record ceiling")
        } catch {
            XCTAssertEqual(error as? ResearchStorageError, .ceilingReached(1))
        }
        let stillOne = try await storage.loadSnapshot()
        XCTAssertEqual(stillOne.records.count, 1)

        let bounded = ResearchStorage(directoryURL: directory)
        _ = try await bounded.append(second, retention: RetentionPolicy(enabled: true, maxRecords: 1))
        let kept = try await bounded.loadSnapshot()
        XCTAssertEqual(kept.records.map(\.archivedAtUTC), [20])

        let sessionClock: Int64 = 30
        let session = ResearchSession(storage: bounded, now: { sessionClock })
        await session.send(.setResearchEnabled(true))
        await session.send(.setExportArmed(true))
        let exported = try await session.export()
        let exportedText = String(decoding: exported, as: UTF8.self)
        XCTAssertTrue(exportedText.contains("synthetic-1700000000"))
        checkFalse(await session.settings.exportArmed)
        do {
            _ = try await session.export()
            XCTFail("Expected export to be disarmed")
        } catch {
            XCTAssertEqual(error as? ResearchGateError, .exportDisabled)
        }

        await session.send(.setDeleteArmed(true))
        try await session.deleteResearchData()
        checkFalse(await session.settings.deleteArmed)
        let afterDelete = try await bounded.loadSnapshot()
        XCTAssertEqual(afterDelete.integrity, .empty)
        XCTAssertEqual(afterDelete.records.count, 0)
        checkEqual(await session.storedRecordCount, .known(0))

        let corruptURL = directory.appendingPathComponent("aegis_observational_store.json")
        try Data("not-json".utf8).write(to: corruptURL)
        let corruptStorage = ResearchStorage(directoryURL: directory)
        let corruptSession = ResearchSession(storage: corruptStorage)
        checkEqual(await corruptSession.integrity, .notInspected)
        checkEqual(await corruptSession.operatingState, .disabled)
        checkEqual(await corruptStorage.contentReadCount, 0)
        await corruptSession.send(.setResearchEnabled(true))
        checkEqual(await corruptSession.integrity, .corrupt)
        checkEqual(await corruptSession.storedRecordCount, .unknown)
        checkEqual(await corruptSession.operatingState, .storageFailure)
        checkNotEqual(await corruptSession.storedRecordCount, .known(0))
    }

    func testResourceMonitorDoesNotInventBatteryAndCanSuspend() async throws {
        let monitor = ResourceMonitor()
        let sample = await monitor.sample(nowUTC: 1)
        #if os(Linux)
        XCTAssertEqual(sample.thermalState, .unknown)
        XCTAssertEqual(sample.batteryLevel, .unknown)
        XCTAssertEqual(sample.batteryState, .unknown)
        XCTAssertEqual(sample.lowPowerMode, .unknown)
        XCTAssertEqual(sample.taskDurationSeconds, .unknown)
        guard case .known(let bytes) = sample.residentMemoryBytes else {
            return XCTFail("Linux resident memory should be measured")
        }
        XCTAssertGreaterThan(bytes, 0)
        #else
        if case .known(let thermal) = sample.thermalState {
            XCTAssertTrue(["nominal", "fair", "serious", "critical"].contains(thermal))
        }
        #endif

        let directory = try makeTempDir()
        let pressured = ResourceMonitor(residentMemoryOverride: 5_000)
        let session = ResearchSession(
            storage: ResearchStorage(directoryURL: directory),
            monitor: pressured,
            memoryBudgetBytes: 1_000,
            now: { 50 }
        )
        await session.send(.setResearchEnabled(true))
        do {
            _ = try await session.ingest(from: SyntheticObservationalProvider())
            XCTFail("Expected resource suspension")
        } catch {
            XCTAssertEqual(error as? ResearchGateError, .resourceSuspended)
        }
        checkEqual(await session.operatingState, .suspended)
        checkEqual(try await ResearchStorage(directoryURL: directory).loadSnapshot().records.count, 0)

        await session.send(.setResearchEnabled(false))
        checkEqual(await session.operatingState, .disabled)
    }

    func testTreatmentPermittedModelIsRejected() {
        XCTAssertThrowsError(
            try ModelProvenance(
                modelID: "not-allowed",
                modelVersion: "0",
                artifactHash: .unknown,
                intendedUse: "treatment",
                prohibitedForTreatment: false
            )
        ) { error in
            XCTAssertEqual(error as? SchemaDecodeError, .modelNotPermittedForResearch)
        }
    }

    func testWriteFailureLeavesPriorArchiveUntouched() async throws {
        let directory = try makeTempDir()
        let storage = ResearchStorage(directoryURL: directory)
        let record = try SyntheticObservationalProvider().loadRecord(nowUTC: 5)
        _ = try await storage.append(record, retention: .disabled)
        await storage.setSimulateWriteFailure(true)
        let session = ResearchSession(storage: storage, now: { 6 })
        await session.send(.setResearchEnabled(true))
        do {
            _ = try await session.ingest(from: SyntheticObservationalProvider())
            XCTFail("Expected a storage failure")
        } catch {
            XCTAssertEqual(error as? ResearchGateError, .storageFailure)
        }
        checkEqual(await session.operatingState, .storageFailure)
        await storage.setSimulateWriteFailure(false)
        let snapshot = try await ResearchStorage(directoryURL: directory).loadSnapshot()
        XCTAssertEqual(snapshot.records.count, 1)
        XCTAssertEqual(snapshot.records[0].recordID, record.recordID)
    }

    private func makeTempDir() throws -> URL {
        let url = FileManager.default.temporaryDirectory
            .appendingPathComponent("aegis_obs_\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: url, withIntermediateDirectories: true)
        return url
    }

    private func makeEvaluator() throws -> ArchivedNativeTrajectoryEvaluator {
        let provenance = try ModelProvenance(
            modelID: "archived-native-trajectory",
            modelVersion: "phase2b",
            artifactHash: .unknown
        )
        return ArchivedNativeTrajectoryEvaluator(provenance: provenance)
    }
}
