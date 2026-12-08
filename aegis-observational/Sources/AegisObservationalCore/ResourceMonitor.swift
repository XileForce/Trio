import Foundation
#if canImport(Darwin)
import Darwin
#endif
#if canImport(UIKit)
import UIKit
#endif

public struct ResourceSample: Codable, Equatable, Sendable {
    public let timestampUTC: Int64
    public let residentMemoryBytes: FieldPresence<UInt64>
    public let thermalState: FieldPresence<String>
    public let batteryLevel: FieldPresence<Double>
    public let batteryState: FieldPresence<String>
    public let lowPowerMode: FieldPresence<Bool>
    public let taskDurationSeconds: FieldPresence<Double>

    public init(
        timestampUTC: Int64,
        residentMemoryBytes: FieldPresence<UInt64>,
        thermalState: FieldPresence<String>,
        batteryLevel: FieldPresence<Double>,
        batteryState: FieldPresence<String>,
        lowPowerMode: FieldPresence<Bool>,
        taskDurationSeconds: FieldPresence<Double>
    ) {
        self.timestampUTC = timestampUTC
        self.residentMemoryBytes = residentMemoryBytes
        self.thermalState = thermalState
        self.batteryLevel = batteryLevel
        self.batteryState = batteryState
        self.lowPowerMode = lowPowerMode
        self.taskDurationSeconds = taskDurationSeconds
    }
}

/// Samples process resources this host can actually observe.
/// Overrides, when set, win so tests stay deterministic.
/// A field this host cannot observe stays `unknown`. It is not filled with a nominal value.
public actor ResourceMonitor {
    public let residentMemoryOverride: UInt64?
    public let thermalOverride: String?
    public let batteryOverride: Double?
    public let batteryStateOverride: String?
    public let lowPowerOverride: Bool?
    public let taskDurationOverride: Double?
    public private(set) var sampleCount = 0

    public init(
        residentMemoryOverride: UInt64? = nil,
        thermalOverride: String? = nil,
        batteryOverride: Double? = nil,
        batteryStateOverride: String? = nil,
        lowPowerOverride: Bool? = nil,
        taskDurationOverride: Double? = nil
    ) {
        self.residentMemoryOverride = residentMemoryOverride
        self.thermalOverride = thermalOverride
        self.batteryOverride = batteryOverride
        self.batteryStateOverride = batteryStateOverride
        self.lowPowerOverride = lowPowerOverride
        self.taskDurationOverride = taskDurationOverride
    }

    public func sample(nowUTC: Int64) async -> ResourceSample {
        sampleCount += 1
        let memory: FieldPresence<UInt64>
        if let residentMemoryOverride {
            memory = .known(residentMemoryOverride)
        } else if let measured = Self.readResidentBytes() {
            memory = .known(measured)
        } else {
            memory = .unknown
        }
        let thermal: FieldPresence<String>
        if let thermalOverride {
            thermal = .known(thermalOverride)
        } else if let measured = Self.readThermalState() {
            thermal = .known(measured)
        } else {
            thermal = .unknown
        }
        let battery: FieldPresence<Double>
        if let batteryOverride {
            battery = .known(batteryOverride)
        } else {
            battery = await Self.readBatteryLevel()
        }
        let batteryState: FieldPresence<String>
        if let batteryStateOverride {
            batteryState = .known(batteryStateOverride)
        } else {
            batteryState = await Self.readBatteryState()
        }
        let lowPower: FieldPresence<Bool>
        if let lowPowerOverride {
            lowPower = .known(lowPowerOverride)
        } else if let measured = Self.readLowPowerMode() {
            lowPower = .known(measured)
        } else {
            lowPower = .unknown
        }
        let duration: FieldPresence<Double>
        if let taskDurationOverride {
            duration = .known(taskDurationOverride)
        } else if let measured = Self.readTaskDurationSeconds() {
            duration = .known(measured)
        } else {
            duration = .unknown
        }
        return ResourceSample(
            timestampUTC: nowUTC,
            residentMemoryBytes: memory,
            thermalState: thermal,
            batteryLevel: battery,
            batteryState: batteryState,
            lowPowerMode: lowPower,
            taskDurationSeconds: duration
        )
    }

    static func readResidentBytes() -> UInt64? {
        #if canImport(Darwin)
        var info = mach_task_basic_info()
        var count = mach_msg_type_number_t(MemoryLayout<mach_task_basic_info>.stride / MemoryLayout<integer_t>.stride)
        let result = withUnsafeMutablePointer(to: &info) { pointer -> kern_return_t in
            pointer.withMemoryRebound(to: integer_t.self, capacity: Int(count)) { intPointer in
                task_info(mach_task_self_, task_flavor_t(MACH_TASK_BASIC_INFO), intPointer, &count)
            }
        }
        guard result == KERN_SUCCESS else { return nil }
        return UInt64(info.resident_size)
        #elseif os(Linux)
        guard let text = try? String(contentsOfFile: "/proc/self/status", encoding: .utf8) else {
            return nil
        }
        for line in text.split(separator: "\n") where line.hasPrefix("VmRSS:") {
            let parts = line.split(whereSeparator: { $0 == " " || $0 == "\t" })
            if parts.count >= 2, let kilobytes = UInt64(parts[1]) {
                return kilobytes * 1024
            }
        }
        return nil
        #else
        return nil
        #endif
    }

    static func readThermalState() -> String? {
        #if os(iOS) || os(macOS) || os(tvOS) || os(watchOS) || os(visionOS)
        switch ProcessInfo.processInfo.thermalState {
        case .nominal: return "nominal"
        case .fair: return "fair"
        case .serious: return "serious"
        case .critical: return "critical"
        @unknown default: return nil
        }
        #else
        return nil
        #endif
    }

    static func readLowPowerMode() -> Bool? {
        #if os(iOS) || os(macOS) || os(tvOS) || os(watchOS) || os(visionOS)
        return ProcessInfo.processInfo.isLowPowerModeEnabled
        #else
        return nil
        #endif
    }

    static func readTaskDurationSeconds() -> Double? {
        #if canImport(Darwin)
        var info = task_thread_times_info()
        var count = mach_msg_type_number_t(MemoryLayout<task_thread_times_info>.stride / MemoryLayout<integer_t>.stride)
        let result = withUnsafeMutablePointer(to: &info) { pointer -> kern_return_t in
            pointer.withMemoryRebound(to: integer_t.self, capacity: Int(count)) { intPointer in
                task_info(mach_task_self_, task_flavor_t(TASK_THREAD_TIMES_INFO), intPointer, &count)
            }
        }
        guard result == KERN_SUCCESS else { return nil }
        let user = Double(info.user_time.seconds) + Double(info.user_time.microseconds) / 1_000_000
        let system = Double(info.system_time.seconds) + Double(info.system_time.microseconds) / 1_000_000
        return user + system
        #else
        return nil
        #endif
    }

    static func readBatteryLevel() async -> FieldPresence<Double> {
        #if canImport(UIKit)
        let level = await MainActor.run { () -> Double in
            let device = UIDevice.current
            device.isBatteryMonitoringEnabled = true
            return Double(device.batteryLevel)
        }
        guard level >= 0 else { return .unknown }
        return .known(level)
        #else
        return .unknown
        #endif
    }

    static func readBatteryState() async -> FieldPresence<String> {
        #if canImport(UIKit)
        let label = await MainActor.run { () -> String? in
            let device = UIDevice.current
            device.isBatteryMonitoringEnabled = true
            switch device.batteryState {
            case .unknown: return nil
            case .unplugged: return "unplugged"
            case .charging: return "charging"
            case .full: return "full"
            @unknown default: return nil
            }
        }
        guard let label else { return .unknown }
        return .known(label)
        #else
        return .unknown
        #endif
    }
}
