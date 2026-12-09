import XCTest
@testable import AegisObservationalCore
import AegisObservationalHarness

final class ApplePlatformAuditTests: XCTestCase {
    func testAppleBranchesStayGuardedAndLinuxHostStaysDeterministic() async throws {
        let package = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
        let monitor = try String(contentsOf: package.appendingPathComponent("Sources/AegisObservationalCore/ResourceMonitor.swift"), encoding: .utf8)
        XCTAssertTrue(monitor.contains("#if canImport(Darwin)"))
        XCTAssertTrue(monitor.contains("#if canImport(UIKit)"))
        XCTAssertTrue(monitor.contains("#elseif os(Linux)"))
        XCTAssertTrue(monitor.contains("VmRSS:"))
        XCTAssertTrue(monitor.contains("ProcessInfo.processInfo.thermalState"))
        XCTAssertTrue(monitor.contains("isLowPowerModeEnabled"))
        XCTAssertTrue(monitor.contains("task_thread_times_info"))
        XCTAssertTrue(monitor.contains("mach_task_basic_info"))
        XCTAssertTrue(monitor.contains("UIDevice.current"))
        XCTAssertTrue(monitor.contains("MainActor.run"))
        XCTAssertTrue(monitor.contains("MemoryLayout<mach_task_basic_info>.size / MemoryLayout<natural_t>.size"))
        XCTAssertTrue(monitor.contains("MemoryLayout<task_thread_times_info>.size / MemoryLayout<natural_t>.size"))
        XCTAssertFalse(monitor.contains(".stride / MemoryLayout<integer_t>"))
        XCTAssertFalse(monitor.contains("import HealthKit"))

        let storage = try String(contentsOf: package.appendingPathComponent("Sources/AegisObservationalCore/ResearchStorage.swift"), encoding: .utf8)
        XCTAssertTrue(storage.contains("completeUntilFirstUserAuthentication"))
        XCTAssertTrue(storage.contains("#if os(iOS)"))
        XCTAssertTrue(storage.contains("applyFileProtection(records)"))
        XCTAssertTrue(storage.contains("applyFileProtection(provenance)"))
        XCTAssertTrue(storage.contains("applyFileProtection(url)"))

        let views = try String(contentsOf: package.appendingPathComponent("Sources/AegisObservationalHarness/RetrospectiveResearchViews.swift"), encoding: .utf8)
        XCTAssertTrue(views.contains("#if canImport(SwiftUI)"))
        XCTAssertTrue(views.contains("ForEach(model.rows, id: \\.versionKey)"))
        XCTAssertFalse(views.contains("id: \\.modelID"))
        XCTAssertTrue(views.contains("Offline read-only archive."))
        XCTAssertTrue(views.contains("model.observationalFraming"))
        XCTAssertTrue(views.contains("model.evidenceProvenance.label"))
        XCTAssertTrue(views.contains("Forecast origin"))
        XCTAssertTrue(views.contains("ForEach(Array(model.contextFindings.enumerated()), id: \\.offset)"))

        let settings = try String(contentsOf: package.appendingPathComponent("Sources/AegisObservationalHarness/AegisResearchSettingsView.swift"), encoding: .utf8)
        XCTAssertTrue(settings.contains("#if canImport(SwiftUI)"))
        XCTAssertTrue(settings.contains("@MainActor"))
        XCTAssertTrue(settings.contains("settingsGeneration"))
        XCTAssertTrue(settings.contains("guard generation == settingsGeneration else { return }"))
        XCTAssertTrue(settings.contains("Enable Aegis research"))
        XCTAssertFalse(settings.contains("Learning rate"))

        let model = try String(contentsOf: package.appendingPathComponent("Sources/AegisObservationalCore/LightweightModel.swift"), encoding: .utf8)
            + (try String(contentsOf: package.appendingPathComponent("Sources/AegisObservationalCore/CompiledLightweightModel.swift"), encoding: .utf8))
        XCTAssertFalse(model.contains("import Darwin"))
        XCTAssertFalse(model.contains("import UIKit"))
        XCTAssertFalse(model.contains("import SwiftUI"))

        #if os(Linux)
        XCTAssertFalse(AegisResearchSettingsViewAvailability.swiftUILinked)
        XCTAssertFalse(ResearchFileProtection.appliedOnThisPlatform)
        let sample = await ResourceMonitor().sample(nowUTC: 1_704_067_200)
        guard case .known = sample.residentMemoryBytes else {
            XCTFail("Linux resident memory is VmRSS and must be known in this process")
            return
        }
        XCTAssertEqual(sample.thermalState, .unknown)
        XCTAssertEqual(sample.batteryLevel, .unknown)
        XCTAssertEqual(sample.batteryState, .unknown)
        XCTAssertEqual(sample.lowPowerMode, .unknown)
        XCTAssertEqual(sample.taskDurationSeconds, .unknown)
        let forced = await ResourceMonitor(
            residentMemoryOverride: 4096,
            thermalOverride: "critical",
            batteryOverride: 0.5,
            batteryStateOverride: "unplugged",
            lowPowerOverride: true,
            taskDurationOverride: 1.25
        ).sample(nowUTC: 1_704_067_200)
        XCTAssertEqual(forced.residentMemoryBytes, .known(4096))
        XCTAssertEqual(forced.thermalState, .known("critical"))
        XCTAssertEqual(forced.batteryLevel, .known(0.5))
        XCTAssertEqual(forced.batteryState, .known("unplugged"))
        XCTAssertEqual(forced.lowPowerMode, .known(true))
        XCTAssertEqual(forced.taskDurationSeconds, .known(1.25))
        #endif

        #if os(macOS)
        XCTAssertTrue(AegisResearchSettingsViewAvailability.swiftUILinked)
        XCTAssertFalse(ResearchFileProtection.appliedOnThisPlatform)
        let apple = await ResourceMonitor().sample(nowUTC: 1_704_067_200)
        guard case .known = apple.residentMemoryBytes else {
            XCTFail("macOS resident memory must come from mach_task_basic_info")
            return
        }
        guard case .known = apple.thermalState else {
            XCTFail("macOS thermal state must come from ProcessInfo")
            return
        }
        guard case .known = apple.lowPowerMode else {
            XCTFail("macOS Low Power Mode must come from ProcessInfo")
            return
        }
        guard case .known = apple.taskDurationSeconds else {
            XCTFail("macOS task duration must come from task_thread_times_info")
            return
        }
        #endif

        #if os(iOS)
        XCTAssertTrue(AegisResearchSettingsViewAvailability.swiftUILinked)
        XCTAssertTrue(ResearchFileProtection.appliedOnThisPlatform)
        let phone = await ResourceMonitor().sample(nowUTC: 1_704_067_200)
        guard case .known = phone.residentMemoryBytes else {
            XCTFail("iOS resident memory must come from mach_task_basic_info")
            return
        }
        guard case .known = phone.thermalState else {
            XCTFail("iOS thermal state must come from ProcessInfo")
            return
        }
        #endif

        let directory = FileManager.default.temporaryDirectory.appendingPathComponent("aegis_obs_\(UUID().uuidString)")
        let session = ResearchSession(storage: ResearchStorage(directoryURL: directory), now: { 10 })
        do {
            _ = try await session.loadLightweightModel(from: Data("{}".utf8))
            XCTFail("Disabled session must refuse artifact loading")
        } catch {
            XCTAssertEqual(error as? ResearchGateError, .researchDisabled)
        }
        await session.send(.setResearchEnabled(true))
        await session.setBeforeResourceCommitHook { await session.resetSession() }
        do {
            _ = try await session.sampleResources()
            XCTFail("A reset during sampling must cancel the sample")
        } catch {
            XCTAssertEqual(error as? ResearchGateError, .cancelled)
        }
        checkEqual(await session.operatingState, .observational)
        checkEqual(await session.modelLoadCount, 0)
    }
}
