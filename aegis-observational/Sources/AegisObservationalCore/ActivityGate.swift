import Foundation

/// Generation token for in-flight research work.
///
/// The lock covers only the epoch and permission words. It is never held across
/// filesystem reads or writes. Callers re-check `isCurrent` after every await
/// and immediately before a manifest rename.
final class ActivityGate: @unchecked Sendable {
    private let lock = NSLock()
    private var epoch: UInt64 = 0
    private var enabled = false
    private var consent = false
    private var historical = false
    private var exportArmed = false

    func setEnabled(_ enabled: Bool) {
        lock.lock()
        defer { lock.unlock() }
        if self.enabled && !enabled {
            epoch &+= 1
        }
        self.enabled = enabled
    }

    /// Bumps the epoch when a previously granted permission is revoked.
    /// Turning a permission on does not restore an old token.
    func notePermissions(consent: Bool, historical: Bool, exportArmed: Bool) {
        lock.lock()
        defer { lock.unlock() }
        let revoked = (self.consent && !consent) || (self.historical && !historical) || (self.exportArmed && !exportArmed)
        if revoked {
            epoch &+= 1
        }
        self.consent = consent
        self.historical = historical
        self.exportArmed = exportArmed
    }

    func invalidate() {
        lock.lock()
        defer { lock.unlock() }
        epoch &+= 1
    }

    func currentEpoch() -> UInt64 {
        lock.lock()
        defer { lock.unlock() }
        return epoch
    }

    func isCurrent(_ token: UInt64) -> Bool {
        lock.lock()
        defer { lock.unlock() }
        return enabled && epoch == token
    }
}
