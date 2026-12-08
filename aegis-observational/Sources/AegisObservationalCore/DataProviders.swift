import Foundation

public enum ProviderError: Error, Equatable, Sendable {
    case fixtureMissing
    case fixtureUnreadable
}

public protocol ObservationalDataProvider {
    func loadRecord(nowUTC: Int64) throws -> ObservationalResearchRecord
}

/// Deterministic pump-disabled archive. Values are synthetic and labeled as such.
public struct SyntheticObservationalProvider: ObservationalDataProvider, Sendable {
    public var includeWearable: Bool
    public let originClockUTC: Int64

    public init(includeWearable: Bool = false, originClockUTC: Int64 = 1_700_000_000) {
        self.includeWearable = includeWearable
        self.originClockUTC = originClockUTC
    }

    public func loadRecord(nowUTC: Int64) throws -> ObservationalResearchRecord {
        let start = originClockUTC
        let cgm = [
            CGMSample(
                timestampUTC: .known(start),
                glucoseMgdl: .known(100),
                direction: .known("Flat"),
                sourceIdentifier: .known("synthetic-cgm"),
                isManual: .known(false)
            ),
            CGMSample(
                timestampUTC: .known(start + 1800),
                glucoseMgdl: .known(110),
                direction: .unknown,
                sourceIdentifier: .known("synthetic-cgm"),
                isManual: .known(false)
            ),
        ]
        let insulin = ConfirmedInsulinSample(
            timestampUTC: .known(start - 600),
            archivedEventType: .known("Bolus"),
            units: .known(1.0),
            durationMinutes: .unknown,
            sourceIdentifier: .known("synthetic-archive")
        )
        let iob = IOBEstimate(
            timestampUTC: .known(start),
            iobUnits: .known(1.5),
            activity: .unknown,
            basalIOBUnits: .unknown,
            bolusIOBUnits: .unknown
        )
        let trajectory = NativePredictionTrajectory(
            timestampUTC: .known(start),
            stepMinutes: .known(30),
            series: .known([
                PredictionSeries(kind: .known("IOB"), valuesMgdl: .known([100, 108])),
            ])
        )
        let determination = AlgorithmDeterminationRecord(
            timestampUTC: .known(start),
            deliverAtUTC: .known(start),
            reason: .known("synthetic archived reason"),
            enacted: .unknown,
            glucoseMgdl: .known(100),
            iobUnits: .known(1.5),
            cobGrams: .unknown,
            insulinSensitivity: .unknown,
            sensitivityRatio: .known(0.9),
            eventualBGMgdl: .unknown,
            archivedInsulinRequirementUnits: .unknown,
            archivedRateUnitsPerHour: .unknown,
            predictions: .unknown
        )
        let sensitivity = SensitivityCalculation(
            timestampUTC: .known(start),
            ratio: .known(0.9),
            newISFMgdlPerUnit: .unknown,
            error: .unknown
        )
        let wearable: FieldPresence<WearableContext>
        if includeWearable {
            wearable = .known(
                WearableContext(
                    heartRateBPM: .known([
                        TimestampedQuantity(
                            timestampUTC: .known(start),
                            value: .known(72),
                            unit: .known("count/min")
                        ),
                    ]),
                    exercise: .unknown,
                    activity: .unsupported,
                    sleep: .unknown
                )
            )
        } else {
            wearable = .unknown
        }
        let provenance = DataProvenance(
            origin: .synthetic,
            producer: "AegisObservationalCore",
            producerVersion: "phase2b",
            trioSoftwareVersion: .unknown,
            sourceArtifactName: .known("synthetic-harness"),
            capturedAtUTC: .known(nowUTC),
            archiveDescribesHistoricalPumpUse: .unknown
        )
        return ObservationalResearchRecord(
            recordID: "synthetic-\(start)",
            archivedAtUTC: nowUTC,
            provenance: provenance,
            cgmHistory: .known(cgm),
            confirmedInsulinHistory: .known([insulin]),
            iobEstimates: .known([iob]),
            cobEstimates: .unknown,
            nativePredictionTrajectories: .known([trajectory]),
            algorithmDeterminations: .known([determination]),
            sensitivityCalculations: .known([sensitivity]),
            wearableContext: wearable
        )
    }
}

/// Reads a JSON archive exactly as stored. Missing keys stay unknown.
public struct PrerecordedObservationalProvider: ObservationalDataProvider, Sendable {
    public let fileURL: URL

    public init(fileURL: URL) {
        self.fileURL = fileURL
    }

    public func loadRecord(nowUTC _: Int64) throws -> ObservationalResearchRecord {
        guard FileManager.default.fileExists(atPath: fileURL.path) else {
            throw ProviderError.fixtureMissing
        }
        let data: Data
        do {
            data = try Data(contentsOf: fileURL)
        } catch {
            throw ProviderError.fixtureUnreadable
        }
        do {
            return try JSONDecoder().decode(ObservationalResearchRecord.self, from: data)
        } catch let error as SchemaDecodeError {
            throw error
        } catch {
            throw ProviderError.fixtureUnreadable
        }
    }
}
