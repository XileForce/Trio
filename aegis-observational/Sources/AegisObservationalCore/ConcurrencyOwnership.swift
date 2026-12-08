import Foundation

/// Explicit concurrency map for the observational module.
///
/// `ResearchSession`, `ResearchStorage`, and `ResourceMonitor` are actors.
/// Settings reduction is a pure function. Retrospective values and the
/// lightweight model are `Sendable` and are created only on the session actor,
/// and only after research is enabled. SwiftUI views are `@MainActor` and hop
/// into the session actor; they do not touch storage themselves.
public enum ConcurrencyOwnership {
    public static let session = "actor"
    public static let storage = "actor"
    public static let resourceMonitor = "actor"
    public static let settingsReducer = "pure-function"
    public static let retrospectiveEvaluation = "sendable-value"
    public static let modelInitialization = "session-actor-explicit"
    public static let swiftUI = "main-actor"
    /// Actor isolation serializes this module's research state inside one process.
    /// It does not establish process-level noninterference.
    public static let actorIsolationEstablishesProcessNoninterference = false
}
