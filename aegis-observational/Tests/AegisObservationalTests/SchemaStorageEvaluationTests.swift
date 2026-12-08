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

    func testUnknownStepIsNotAssumedAndKnownTrajectoryIsScored() throws {
        let directory = try makeTempDir()
        let clock: Int64 = 1_700_000_100
        let session = ResearchSession(
            storage: ResearchStorage(directoryURL: directory),
            now: { clock }
        )
        session.send(.setResearchEnabled(true))
        session.send(.setHistoricalResultsVisible(true))
        session.send(.setModelProvenanceVisible(true))
        let stored = try session.ingest(from: SyntheticObservationalProvider())
        XCTAssertEqual(stored.cobEstimates, .unknown)
        XCTAssertEqual(stored.provenance.origin, .synthetic)
        XCTAssertFalse(stored.provenance.livePumpAttached)

        let evaluations = try session.evaluate(using: try makeEvaluator())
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

        let presentation = session.presentation(modelProvenance: try makeEvaluator().provenance)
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

    func testStorageExportDeleteRetentionAndCorruption() throws {
        let directory = try makeTempDir()
        let storage = ResearchStorage(directoryURL: directory, hardRecordCeiling: 1)
        let provider = SyntheticObservationalProvider()
        let first = try provider.loadRecord(nowUTC: 10)
        XCTAssertEqual(try storage.append(first, retention: .disabled), 0)
        let second = try provider.loadRecord(nowUTC: 20)
        XCTAssertThrowsError(try storage.append(second, retention: .disabled)) { error in
            XCTAssertEqual(error as? ResearchStorageError, .ceilingReached(1))
        }
        let stillOne = try storage.loadSnapshot()
        XCTAssertEqual(stillOne.records.count, 1)

        let bounded = ResearchStorage(directoryURL: directory)
        _ = try bounded.append(second, retention: RetentionPolicy(enabled: true, maxRecords: 1))
        let kept = try bounded.loadSnapshot()
        XCTAssertEqual(kept.records.map(\.archivedAtUTC), [20])

        let sessionClock: Int64 = 30
        let session = ResearchSession(storage: bounded, now: { sessionClock })
        session.send(.setResearchEnabled(true))
        session.send(.setExportArmed(true))
        let exported = try session.export()
        let exportedText = String(decoding: exported, as: UTF8.self)
        XCTAssertTrue(exportedText.contains("synthetic-1700000000"))
        XCTAssertFalse(session.settings.exportArmed)
        XCTAssertThrowsError(try session.export()) { error in
            XCTAssertEqual(error as? ResearchGateError, .exportDisabled)
        }

        session.send(.setDeleteArmed(true))
        try session.deleteResearchData()
        XCTAssertFalse(session.settings.deleteArmed)
        let afterDelete = try bounded.loadSnapshot()
        XCTAssertEqual(afterDelete.integrity, .empty)
        XCTAssertEqual(afterDelete.records.count, 0)
        XCTAssertEqual(session.storedRecordCount, .known(0))

        let corruptURL = directory.appendingPathComponent("aegis_observational_store.json")
        try Data("not-json".utf8).write(to: corruptURL)
        let corruptSession = ResearchSession(storage: ResearchStorage(directoryURL: directory))
        XCTAssertEqual(corruptSession.integrity, .corrupt)
        XCTAssertEqual(corruptSession.storedRecordCount, .unknown)
        XCTAssertEqual(corruptSession.operatingState, .storageFailure)
        XCTAssertNotEqual(corruptSession.storedRecordCount, .known(0))
    }

    func testResourceMonitorDoesNotInventBatteryAndCanSuspend() throws {
        let monitor = ResourceMonitor()
        let sample = monitor.sample(nowUTC: 1)
        XCTAssertEqual(sample.thermalState, .unknown)
        XCTAssertEqual(sample.batteryLevel, .unknown)
        XCTAssertEqual(sample.lowPowerMode, .unknown)
        #if os(Linux)
        guard case .known(let bytes) = sample.residentMemoryBytes else {
            return XCTFail("Linux resident memory should be measured")
        }
        XCTAssertGreaterThan(bytes, 0)
        #endif

        let directory = try makeTempDir()
        let pressured = ResourceMonitor()
        pressured.residentMemoryOverride = 5_000
        let session = ResearchSession(
            storage: ResearchStorage(directoryURL: directory),
            monitor: pressured,
            memoryBudgetBytes: 1_000,
            now: { 50 }
        )
        session.send(.setResearchEnabled(true))
        XCTAssertThrowsError(try session.ingest(from: SyntheticObservationalProvider())) { error in
            XCTAssertEqual(error as? ResearchGateError, .resourceSuspended)
        }
        XCTAssertEqual(session.operatingState, .suspended)
        XCTAssertEqual(try ResearchStorage(directoryURL: directory).loadSnapshot().records.count, 0)

        session.send(.setResearchEnabled(false))
        XCTAssertEqual(session.operatingState, .disabled)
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

    func testWriteFailureLeavesPriorArchiveUntouched() throws {
        let directory = try makeTempDir()
        let storage = ResearchStorage(directoryURL: directory)
        let record = try SyntheticObservationalProvider().loadRecord(nowUTC: 5)
        _ = try storage.append(record, retention: .disabled)
        storage.simulateWriteFailure = true
        let session = ResearchSession(storage: storage, now: { 6 })
        session.send(.setResearchEnabled(true))
        XCTAssertThrowsError(try session.ingest(from: SyntheticObservationalProvider())) { error in
            XCTAssertEqual(error as? ResearchGateError, .storageFailure)
        }
        XCTAssertEqual(session.operatingState, .storageFailure)
        storage.simulateWriteFailure = false
        let snapshot = try ResearchStorage(directoryURL: directory).loadSnapshot()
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
