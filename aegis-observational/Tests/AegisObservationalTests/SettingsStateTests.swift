import XCTest
@testable import AegisObservationalCore

final class SettingsStateTests: XCTestCase {
    func testEveryControlDefaultsDisabled() {
        let state = ResearchSettingsState.disabledDefault
        XCTAssertFalse(state.researchEnabled)
        XCTAssertFalse(state.contextualDataConsent)
        XCTAssertFalse(state.historicalResultsVisible)
        XCTAssertFalse(state.modelProvenanceVisible)
        XCTAssertFalse(state.diagnosticsVisible)
        XCTAssertFalse(state.retentionEnabled)
        XCTAssertFalse(state.exportArmed)
        XCTAssertFalse(state.deleteArmed)

        let view = ResearchSettingsPresenter.present(
            settings: state,
            operatingState: .disabled,
            storedRecordCount: .known(0),
            lastEvaluation: nil,
            evictedCount: 0,
            lastError: nil,
            latestResource: nil,
            modelProvenance: nil
        )
        XCTAssertEqual(view.historicalResults, .disabled)
        XCTAssertEqual(view.modelProvenance, .disabled)
        XCTAssertFalse(view.diagnostics.visible)
        XCTAssertFalse(view.retention.enabled)
        XCTAssertFalse(view.exportControl.armed)
        XCTAssertFalse(view.exportControl.actionable)
        XCTAssertFalse(view.deleteControl.armed)
        XCTAssertFalse(view.deleteControl.actionable)
        XCTAssertFalse(view.contextualCollectionAuthorized)
        XCTAssertFalse(view.exposesLiveForecast)
        XCTAssertFalse(view.exposesAlarm)
        XCTAssertFalse(view.exposesDosingAdvice)
    }

    func testConsentTransitionsCannotArmControlsWhileResearchIsOff() {
        var state = ResearchSettingsState.disabledDefault
        let blocked: [ResearchSettingsAction] = [
            .setContextualDataConsent(true),
            .setHistoricalResultsVisible(true),
            .setModelProvenanceVisible(true),
            .setDiagnosticsVisible(true),
            .setRetentionEnabled(true),
            .setExportArmed(true),
            .setDeleteArmed(true),
        ]
        for action in blocked {
            state = ResearchSettingsReducer.reduce(state, action)
        }
        XCTAssertEqual(state, .disabledDefault)

        state = ResearchSettingsReducer.reduce(state, .setResearchEnabled(true))
        state = ResearchSettingsReducer.reduce(state, .setContextualDataConsent(true))
        state = ResearchSettingsReducer.reduce(state, .setHistoricalResultsVisible(true))
        state = ResearchSettingsReducer.reduce(state, .setModelProvenanceVisible(true))
        state = ResearchSettingsReducer.reduce(state, .setDiagnosticsVisible(true))
        state = ResearchSettingsReducer.reduce(state, .setRetentionEnabled(true))
        state = ResearchSettingsReducer.reduce(state, .setExportArmed(true))
        state = ResearchSettingsReducer.reduce(state, .setDeleteArmed(true))
        XCTAssertTrue(state.researchEnabled)
        XCTAssertTrue(state.contextualDataConsent)
        XCTAssertTrue(state.historicalResultsVisible)
        XCTAssertTrue(state.modelProvenanceVisible)
        XCTAssertTrue(state.diagnosticsVisible)
        XCTAssertTrue(state.retentionEnabled)
        XCTAssertTrue(state.exportArmed)
        XCTAssertTrue(state.deleteArmed)

        state = ResearchSettingsReducer.reduce(state, .setContextualDataConsent(false))
        XCTAssertTrue(state.researchEnabled)
        XCTAssertFalse(state.contextualDataConsent)

        state = ResearchSettingsReducer.reduce(state, .setResearchEnabled(false))
        XCTAssertEqual(state.researchEnabled, false)
        XCTAssertEqual(state.contextualDataConsent, false)
        XCTAssertEqual(state.historicalResultsVisible, false)
        XCTAssertEqual(state.modelProvenanceVisible, false)
        XCTAssertEqual(state.diagnosticsVisible, false)
        XCTAssertEqual(state.retentionEnabled, false)
        XCTAssertEqual(state.exportArmed, false)
        XCTAssertEqual(state.deleteArmed, false)
    }

    func testSessionRefusesWorkUntilEnabledAndDisablesAgain() async throws {
        let directory = try makeTempDir()
        let session = ResearchSession(storage: ResearchStorage(directoryURL: directory))
        checkEqual(await session.operatingState, .disabled)
        await assertGate({ try await session.ingest(from: SyntheticObservationalProvider()) }, .researchDisabled)
        await assertGate({ try await session.export() }, .exportDisabled)
        await assertGate({ try await session.deleteResearchData() }, .deleteDisabled)

        await session.send(.setResearchEnabled(true))
        checkEqual(await session.operatingState, .observational)
        await assertGate({ try await session.evaluate(using: try makeEvaluator()) }, .historicalResultsDisabled)

        let withheld = try await session.ingest(from: SyntheticObservationalProvider(includeWearable: true))
        XCTAssertEqual(withheld.wearableContext, .withheld)
        XCTAssertNotEqual(withheld.wearableContext, .unknown)

        await session.send(.setContextualDataConsent(true))
        checkTrue(await session.contextualCollectionAuthorized)
        let kept = try await session.ingest(from: SyntheticObservationalProvider(includeWearable: true))
        guard case .known(let wearable) = kept.wearableContext else {
            return XCTFail("Expected known wearable context")
        }
        XCTAssertEqual(wearable.heartRateBPM, .known([
            TimestampedQuantity(timestampUTC: .known(1_700_000_000), value: .known(72), unit: .known("count/min")),
        ]))
        XCTAssertEqual(wearable.activity, .unsupported)
        XCTAssertEqual(wearable.exercise, .unknown)

        await session.send(.setContextualDataConsent(false))
        let withheldAgain = try await session.ingest(from: SyntheticObservationalProvider(includeWearable: true))
        XCTAssertEqual(withheldAgain.wearableContext, .withheld)
        let stored = try await ResearchStorage(directoryURL: directory).loadSnapshot()
        XCTAssertEqual(stored.records[1].wearableContext, kept.wearableContext)

        await session.send(.setResearchEnabled(false))
        checkEqual(await session.operatingState, .disabled)
        checkFalse(await session.settings.contextualDataConsent)
        await assertGate({ try await session.ingest(from: SyntheticObservationalProvider()) }, .researchDisabled)
    }

    private func assertGate<T>(_ body: () async throws -> T, _ expected: ResearchGateError) async {
        do {
            _ = try await body()
            XCTFail("Expected \(expected)")
        } catch {
            XCTAssertEqual(error as? ResearchGateError, expected)
        }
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
