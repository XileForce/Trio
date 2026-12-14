#if !os(macOS)
#error("DesktopExecutionCandidate is macOS desktop-only and must never be compiled for iOS/mobile targets.")
#endif

import Foundation

public struct NativeChannelStat: Codable, Sendable, Equatable {
    public let center: Double
    public let scale: Double
    public let method: String

    public init(center: Double, scale: Double, method: String = "zscore") {
        self.center = center
        self.scale = scale
        self.method = method
    }
}

public struct NativeChannelRole: Codable, Sendable, Equatable {
    public enum Kind: String, Codable, Sendable {
        case value
        case indicator
    }

    public let name: String
    public let kind: Kind
    public let observationPartnerIndex: Int?

    public init(name: String, kind: Kind, observationPartnerIndex: Int? = nil) {
        self.name = name
        self.kind = kind
        self.observationPartnerIndex = observationPartnerIndex
    }
}

/// Native contextual LSTM preprocessing mirroring `ml_research/phase17/neural_data.py`
/// (`observation_mask`, `apply_channel_stats`, `pack_typed`) for `[288, 19] -> [288, 38]`.
public enum NativeContextualLSTMPreprocessor {
    public static let expectedContextLength = 288
    public static let expectedRawChannels = 19
    public static let expectedPackedChannels = 38

    public static func preprocess(
        rawWindow: [[Double?]],
        roles: [NativeChannelRole],
        stats: [NativeChannelStat]
    ) throws -> [[Double]] {
        guard rawWindow.count == expectedContextLength else {
            throw NativeExecutionError.invalidInputShape(
                "Expected \(expectedContextLength) context steps, got \(rawWindow.count)"
            )
        }
        guard roles.count == expectedRawChannels, stats.count == expectedRawChannels else {
            throw NativeExecutionError.invalidInputShape(
                "Expected \(expectedRawChannels) channel roles and stats"
            )
        }
        for (idx, st) in stats.enumerated() {
            guard st.center.isFinite, st.scale.isFinite, st.scale > 0.0 else {
                throw NativeExecutionError.invalidParameters("Invalid channel stat at index \(idx)")
            }
        }
        for (idx, role) in roles.enumerated() {
            if let partner = role.observationPartnerIndex {
                guard partner >= 0 && partner < expectedRawChannels && partner != idx else {
                    throw NativeExecutionError.invalidParameters("Invalid observationPartnerIndex at \(idx)")
                }
            }
        }

        var packed: [[Double]] = []
        packed.reserveCapacity(expectedContextLength)

        for step in rawWindow {
            guard step.count == expectedRawChannels else {
                throw NativeExecutionError.invalidInputShape(
                    "Expected \(expectedRawChannels) raw channels per step, got \(step.count)"
                )
            }
            var maskRow = Array(repeating: 1.0, count: expectedRawChannels)
            for col in 0..<expectedRawChannels {
                let role = roles[col]
                if role.kind != .value {
                    maskRow[col] = 1.0
                    continue
                }
                let finite = step[col].map(\.isFinite) ?? false
                if let pIdx = role.observationPartnerIndex {
                    let pVal = step[pIdx] ?? 0.0
                    let partnerActive = pVal.isFinite && pVal > 0.5
                    maskRow[col] = (partnerActive && finite) ? 1.0 : 0.0
                } else {
                    maskRow[col] = finite ? 1.0 : 0.0
                }
            }

            var scaledRow = Array(repeating: 0.0, count: expectedRawChannels)
            for col in 0..<expectedRawChannels {
                let role = roles[col]
                let rawVal = step[col]
                if role.kind != .value {
                    if let v = rawVal, v.isFinite {
                        scaledRow[col] = Double(Float32(v))
                    } else {
                        scaledRow[col] = 0.0
                    }
                    continue
                }
                let keep = maskRow[col] > 0.5
                if keep, let v = rawVal, v.isFinite {
                    let num = Float32(v) - Float32(stats[col].center)
                    let den = Float32(stats[col].scale)
                    let z = num / den
                    scaledRow[col] = z.isFinite ? Double(z) : 0.0
                } else {
                    scaledRow[col] = 0.0
                }
            }

            packed.append(scaledRow + maskRow)
        }
        return packed
    }
}
