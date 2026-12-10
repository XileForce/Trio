#if os(iOS) && canImport(CoreML)
import AegisObservationalCore
import Charts
import SwiftUI

private actor SyntheticResearchRunner {
    private let fixtures: URL
    private var workflow: SyntheticIntegratedResearch?
    private var parity: [String: SyntheticIntegratedResearch.Parity]?

    init(fixtures: URL) { self.fixtures = fixtures }

    func execute(_ scenario: SyntheticResearchScenario, root: URL, benchmark: Bool,
                 replayExisting: Bool) throws -> SyntheticResearchReport {
        try Task.checkCancellation()
        let memoryBefore = SyntheticIntegratedResearch.memory()
        let engine = try workflow ?? SyntheticIntegratedResearch(fixtures: fixtures)
        workflow = engine
        let verified = try parity ?? engine.verifyParity()
        parity = verified
        let export: URL
        if scenario == .storageFailure {
            try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
            export = root.appendingPathComponent("blocked")
            try Data("synthetic storage obstruction".utf8).write(to: export, options: .atomic)
        } else {
            export = root.appendingPathComponent("archives")
        }
        let original = replayExisting && FileManager.default.fileExists(atPath: export.path) ?
            try FileManager.default.contentsOfDirectory(at: export,
            includingPropertiesForKeys: nil, options: .skipsHiddenFiles).first : nil
        let result = try engine.run(scenario, exportRoot: export)
        if let original {
            _ = try SyntheticShadowArchive.republish(snapshot: original, root: root.appendingPathComponent("reexports"))
        }
        let structuralFixture = fixtures.appendingPathComponent("native_contract_phase128_v1.json")
        let kit = fixtures.appendingPathComponent("phase130_v2")
        let offlineFixture = kit.appendingPathComponent("integration.json")
        let offlineReport: OfflineResearchVerification.Report?
        let structural: NativeStructuralVerification.Report?
        if scenario == .ordinary && FileManager.default.fileExists(atPath: offlineFixture.path) {
            offlineReport = try OfflineResearchVerification.verify(kit: kit,
                export: benchmark ? root.appendingPathComponent("short-archives") : nil)
            let preparation = try JSONDecoder().decode(OfflineResearchPreparation.self,
                from: Data(contentsOf: kit.appendingPathComponent("preprocessing.json")))
            structural = try NativeStructuralVerification.verify(fixture: offlineFixture, coreML: engine,
                repetitions: benchmark ? 20 : 1, exportRoot: benchmark ? root.appendingPathComponent("structural-archives") : nil,
                offline: preparation)
        } else if scenario == .ordinary && FileManager.default.fileExists(atPath: structuralFixture.path) {
            offlineReport = nil
            structural = try NativeStructuralVerification.verify(fixture: structuralFixture, coreML: engine,
                repetitions: benchmark ? 20 : 1, exportRoot: benchmark ? root.appendingPathComponent("structural-archives") : nil)
        } else {
            offlineReport = nil
            structural = nil
        }
        let repetitions = benchmark && scenario == .ordinary ? 30 : 0
        var warmSamples: [[String: Double]] = []
        for _ in 0..<repetitions {
            let sample = try engine.run(.ordinary, exportRoot: root.appendingPathComponent("benchmark"))
            guard sample.archiveSHA256 != nil else { throw CocoaError(.fileWriteUnknown) }
            warmSamples.append(sample.timings)
        }
        return SyntheticResearchReport(result: result, parity: verified, initialization: engine.initialization,
            warmSamples: warmSamples, memoryBefore: memoryBefore, memoryAfter: SyntheticIntegratedResearch.memory(),
            structural: structural, offline: offlineReport)
    }
}

private struct SyntheticResearchReport: Codable {
    let result: SyntheticIntegratedResearch.Result
    let parity: [String: SyntheticIntegratedResearch.Parity]
    let initialization: [String: Double]
    let warmSamples: [[String: Double]]
    let memoryBefore: [String: UInt64]
    let memoryAfter: [String: UInt64]
    let structural: NativeStructuralVerification.Report?
    let offline: OfflineResearchVerification.Report?
}

public struct SyntheticResearchView: View {
    private let runner: SyntheticResearchRunner
    private let root: URL
    private let initialScenario: SyntheticResearchScenario?
    private let benchmark: Bool
    private let replayExisting: Bool
    @State private var scenario = SyntheticResearchScenario.ordinary
    @State private var operation: Task<Void, Never>?
    @State private var report: SyntheticResearchReport?
    @State private var status = "Ready to run fixture"
    @State private var showingDiagnostics = false

    public init(fixtures: URL, root: URL, initialScenario: SyntheticResearchScenario? = nil,
                benchmark: Bool = false, diagnostics: Bool = false) {
        runner = SyntheticResearchRunner(fixtures: fixtures)
        self.root = root
        self.initialScenario = initialScenario
        self.benchmark = benchmark
        self.replayExisting = diagnostics && initialScenario == .ordinary
        _showingDiagnostics = State(initialValue: diagnostics)
    }

    public var body: some View {
        NavigationStack {
            ScrollView {
                VStack(alignment: .leading, spacing: 16) {
                    Label("SYNTHETIC RESEARCH DATA", systemImage: "flask.fill")
                        .font(.caption.weight(.bold))
                        .foregroundStyle(.teal)
                    Text("Fixture forecasts only. No live measurements or treatment actions.")
                        .font(.subheadline).foregroundStyle(.secondary)
                    if showingDiagnostics, let report {
                        diagnostics(report)
                    } else if let result = report?.result {
                        overview(result)
                    }
                    GroupBox("Research workflow") {
                        VStack(alignment: .leading, spacing: 10) {
                            Picker("Fixture", selection: $scenario) {
                                ForEach(SyntheticResearchScenario.allCases, id: \.self) {
                                    Text(title($0)).tag($0)
                                }
                            }
                            .disabled(operation != nil)
                            HStack {
                                Button("Run & export") { start() }
                                    .buttonStyle(.borderedProminent).disabled(operation != nil)
                                if operation != nil { Button("Cancel") { operation?.cancel() } }
                            }
                            Text(status).font(.footnote).foregroundStyle(.secondary)
                        }
                        .frame(maxWidth: .infinity, alignment: .leading)
                    }
                }
                .padding()
            }
            .navigationTitle(showingDiagnostics ? "Native diagnostics" : "Aegis Research")
            .toolbar {
                ToolbarItem(placement: .topBarTrailing) {
                    Button(showingDiagnostics ? "Forecast" : "Diagnostics") { showingDiagnostics.toggle() }
                }
            }
            .task {
                if let initialScenario, operation == nil, report == nil {
                    scenario = initialScenario
                    start()
                }
            }
            .onDisappear { operation?.cancel() }
        }
        .tint(.teal)
    }

    private func overview(_ result: SyntheticIntegratedResearch.Result) -> some View {
        VStack(alignment: .leading, spacing: 12) {
            GroupBox("Synthetic observation") {
                HStack {
                    if let origin = result.observationHistory.last {
                        Text(origin.glucoseMgDl.formatted(.number.precision(.fractionLength(0)))).font(.largeTitle.bold())
                        Text("mg/dL • fixture at origin").font(.subheadline).foregroundStyle(.secondary)
                    }
                    Spacer()
                }
            }
            GroupBox("Observed history & forecast") {
                let hasForecast = result.forecasts.contains { $0.point != nil }
                VStack(alignment: .leading, spacing: 6) {
                    if hasForecast {
                        Text("Synthetic weights — forecast values are not physiologic.")
                            .font(.caption.weight(.semibold))
                    }
                    Chart {
                        ForEach(result.forecasts, id: \.horizon) { cell in
                            if let low = cell.low, let high = cell.high, let point = cell.point {
                                AreaMark(x: .value("Minutes", cell.horizon), yStart: .value("Low", low), yEnd: .value("High", high))
                                    .foregroundStyle(.teal.opacity(0.18))
                                LineMark(x: .value("Minutes", cell.horizon), y: .value("mg/dL", point),
                                         series: .value("Series", "Toy ensemble forecast"))
                                    .lineStyle(.init(lineWidth: 2, dash: [5, 3])).foregroundStyle(.teal)
                            }
                        }
                        ForEach(result.observationHistory, id: \.minute) { cell in
                            LineMark(x: .value("Minutes", cell.minute), y: .value("mg/dL", cell.glucoseMgDl),
                                     series: .value("Series", "Synthetic observed glucose"))
                                .lineStyle(.init(lineWidth: 2)).foregroundStyle(.indigo)
                        }
                        RuleMark(x: .value("Fixture origin", 0))
                            .lineStyle(.init(lineWidth: 1, dash: [2, 3])).foregroundStyle(.secondary)
                    }
                    .chartXScale(domain: -180...240)
                    .chartXAxis {
                        AxisMarks(values: [-180, -90, 0, 60, 120, 240])
                    }
                    .chartXAxisLabel("Minutes from fixture origin (0)")
                    .chartYAxisLabel("mg/dL")
                    .frame(height: 145)
                    VStack(alignment: .leading, spacing: 3) {
                        Label("Synthetic observed glucose", systemImage: "line.diagonal")
                            .foregroundStyle(.indigo)
                        if hasForecast {
                            Label("Toy ensemble forecast · Method C band", systemImage: "ellipsis")
                                .foregroundStyle(.teal)
                        }
                    }
                    .font(.caption)
                    if !hasForecast {
                        Text("Ensemble and interval unavailable. Tree component retained.").font(.subheadline)
                    }
                    LabeledContent("Short · 30 / 60 min", value: points(result, [30, 60]))
                    LabeledContent("Extended · 120 / 240 min", value: points(result, [120, 240]))
                }
                .font(.subheadline)
            }
            GroupBox("Component availability") {
                VStack(alignment: .leading, spacing: 7) {
                    LabeledContent("Representative trees", value: "\(result.tree.compactMap { $0 }.count) / 48")
                    LabeledContent("Contextual LSTM", value: result.contextStatus)
                    LabeledContent("Uncertainty", value: "\(result.forecasts.filter { $0.low != nil }.count) / 48")
                }
                .font(.subheadline)
            }
        }
    }

    private func diagnostics(_ report: SyntheticResearchReport) -> some View {
        VStack(alignment: .leading, spacing: 12) {
            GroupBox("Swift Core ML · CPU only") {
                VStack(alignment: .leading, spacing: 5) {
                    Text(report.result.contextIdentity).font(.subheadline.monospaced())
                    Text("Context 288 × 38 → 48 × 3")
                    ForEach(["fp32", "fp16"], id: \.self) { precision in
                        let maxError = report.parity.filter { $0.key.hasPrefix(precision) }.values.map(\.maxAbs).max() ?? .infinity
                        LabeledContent("\(precision.uppercased()) · 5 cases",
                                       value: "max Δ \(String(format: "%.3g", maxError))")
                    }
                    Text("Parity differences in native model-output units.").foregroundStyle(.secondary)
                }
            }
            GroupBox("Synthetic pipeline") {
                VStack(alignment: .leading, spacing: 5) {
                    Text(report.result.treeIdentity).font(.caption.monospaced())
                    LabeledContent("Horizons", value: "5–240 min, every 5 min")
                    LabeledContent("Missing context values", value: "\(report.result.missingContextCells) / 5472")
                    LabeledContent("Complete workflow", value: String(format: "%.2f ms", report.result.timings["complete_ms"] ?? 0))
                    Text(report.result.contextStatus)
                    if report.structural != nil {
                        Text(report.offline == nil ? "Phase 1.28 · structural fixture verified" :
                            "Phase 1.30 · offline engine verified").font(.caption.weight(.semibold))
                    }
                }
            }
            GroupBox("Research archive") {
                VStack(alignment: .leading, spacing: 6) {
                    Text("aegis_shadow_archive_v2").font(.caption.monospaced())
                    Text(report.result.archiveStatus)
                    if let digest = report.result.archiveSHA256 {
                        Text("SHA-256 \(digest.prefix(16))…").font(.caption.monospaced())
                    }
                    Text("No HealthKit export.").foregroundStyle(.secondary)
                }
                .frame(maxWidth: .infinity, alignment: .leading)
            }
        }
        .font(.subheadline)
    }

    private func points(_ result: SyntheticIntegratedResearch.Result, _ horizons: [Int]) -> String {
        let values = horizons.compactMap { horizon in result.forecasts.first { $0.horizon == horizon }?.point }
        guard values.count == horizons.count else { return "Unavailable" }
        return values.map { String(format: "%.1f", $0) }.joined(separator: " / ") + " mg/dL"
    }

    private func title(_ value: SyntheticResearchScenario) -> String {
        switch value {
        case .ordinary: "Ordinary"
        case .missingContext: "Missing context"
        case .unavailableModel: "Unavailable model"
        case .invalidArtifact: "Invalid artifact"
        case .interrupted: "Interrupted operation"
        case .storageFailure: "Research storage failure"
        }
    }

    private func start() {
        let selected = scenario
        status = "Running synthetic inference…"
        report = nil
        operation = Task {
            defer { operation = nil }
            do {
                try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
                let value = try await runner.execute(selected, root: root, benchmark: benchmark, replayExisting: replayExisting)
                let encoder = JSONEncoder()
                encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
                try encoder.encode(value).write(to: root.appendingPathComponent("result-\(selected.rawValue).json"), options: .atomic)
                report = value
                status = value.result.archiveStatus
            } catch is CancellationError {
                status = "Interrupted; no archive published"
                try? Data(status.utf8).write(to: root.appendingPathComponent("interrupted.txt"), options: .atomic)
            } catch {
                status = "Verification failed: \(error)"
                try? Data(status.utf8).write(to: root.appendingPathComponent("failed.txt"), options: .atomic)
            }
        }
    }
}
#endif
