import Foundation

public enum ResearchSchema {
    public static let currentVersion = "aegis.observational.v1"
    public static let requiredModelUse = "offline_observational_research_only"
}

public enum SchemaDecodeError: Error, Equatable, Sendable {
    case missingSchemaVersion
    case unsupportedSchemaVersion(String)
    case missingRecordID
    case missingArchiveTimestamp
    case missingProvenance
    case incompleteProvenance
    case livePumpAttachmentRefused
    case treatmentControlLinkageRefused
    case modelNotPermittedForResearch
}

/// Explicit presence for an archived field.
///
/// `unknown` means the source did not supply the field. `unsupported` means the
/// source supplied a shape this schema cannot represent and the value was not
/// reconstructed. `withheld` means a value was available and this module refused
/// to store it because consent was absent. None of these are imputed zeros.
public enum FieldPresence<Value: Codable & Equatable & Sendable>: Codable, Equatable, Sendable {
    case known(Value)
    case unknown
    case unsupported
    case withheld

    private enum CodingKeys: String, CodingKey {
        case status
        case value
    }

    public func encode(to encoder: Encoder) throws {
        var container = encoder.container(keyedBy: CodingKeys.self)
        switch self {
        case .known(let value):
            try container.encode("known", forKey: .status)
            try container.encode(value, forKey: .value)
        case .unknown:
            try container.encode("unknown", forKey: .status)
        case .unsupported:
            try container.encode("unsupported", forKey: .status)
        case .withheld:
            try container.encode("withheld", forKey: .status)
        }
    }

    public init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        let status = try container.decodeIfPresent(String.self, forKey: .status) ?? ""
        switch status {
        case "known":
            if !container.contains(.value) || ((try? container.decodeNil(forKey: .value)) == true) {
                self = .unknown
                return
            }
            do {
                self = .known(try container.decode(Value.self, forKey: .value))
            } catch {
                self = .unsupported
            }
        case "unknown":
            self = .unknown
        case "unsupported":
            self = .unsupported
        case "withheld":
            self = .withheld
        default:
            self = .unsupported
        }
    }
}

enum PresenceDecoding {
    static func field<T: Decodable, Key: CodingKey>(
        _ type: T.Type,
        from container: KeyedDecodingContainer<Key>,
        forKey key: Key
    ) -> FieldPresence<T> {
        guard container.contains(key) else { return .unknown }
        if (try? container.decodeNil(forKey: key)) == true {
            return .unknown
        }
        if let envelope = try? container.decode(FieldPresence<T>.self, forKey: key) {
            return envelope
        }
        if let bare = try? container.decode(T.self, forKey: key) {
            return .known(bare)
        }
        return .unsupported
    }
}
