import Foundation

public struct ResourceSample: Codable, Equatable, Sendable {
    public let timestampUTC: Int64
    public let residentMemoryBytes: FieldPresence<UInt64>
    public let thermalState: FieldPresence<String>
    public let batteryLevel: FieldPresence<Double>
    public let lowPowerMode: FieldPresence<Bool>

    public init(
        timestampUTC: Int64,
        residentMemoryBytes: FieldPresence<UInt64>,
        thermalState: FieldPresence<String>,
        batteryLevel: FieldPresence<Double>,
        lowPowerMode: FieldPresence<Bool>
    ) {
        self.timestampUTC = timestampUTC
        self.residentMemoryBytes = residentMemoryBytes
        self.thermalState = thermalState
        self.batteryLevel = batteryLevel
        self.lowPowerMode = lowPowerMode
    }
}

/// Samples process resources this host can actually observe.
/// Thermal state and battery level stay unknown unless a test injects them.
/// Unknown is never replaced with a nominal value.
public final class ResourceMonitor {
    public var residentMemoryOverride: UInt64?
    public var thermalOverride: String?
    public var batteryOverride: Double?
    public var lowPowerOverride: Bool?

    public init() {}

    public func sample(nowUTC: Int64) -> ResourceSample {
        let memory: FieldPresence<UInt64>
        if let residentMemoryOverride {
            memory = .known(residentMemoryOverride)
        } else if let measured = Self.readResidentBytes() {
            memory = .known(measured)
        } else {
            memory = .unknown
        }
        let thermal: FieldPresence<String> = thermalOverride.map { .known($0) } ?? .unknown
        let battery: FieldPresence<Double> = batteryOverride.map { .known($0) } ?? .unknown
        let lowPower: FieldPresence<Bool> = lowPowerOverride.map { .known($0) } ?? .unknown
        return ResourceSample(
            timestampUTC: nowUTC,
            residentMemoryBytes: memory,
            thermalState: thermal,
            batteryLevel: battery,
            lowPowerMode: lowPower
        )
    }

    static func readResidentBytes() -> UInt64? {
        #if os(Linux)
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
}
