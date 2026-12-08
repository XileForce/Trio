import Foundation

/// Shared permit checked by in-flight storage writes.
/// Disabling the session increments the epoch under the same lock that guards
/// a write, so a stale operation cannot commit after cancellation has won the lock
/// and cannot publish once its epoch is stale.
final class ActivityGate: @unchecked Sendable {
    private let lock = NSLock()
    private var epoch: UInt64 = 0
    private var enabled = false
    private var entered = false

    func setEnabled(_ enabled: Bool) {
        lock.lock()
        defer { lock.unlock() }
        if self.enabled && !enabled {
            epoch &+= 1
        }
        self.enabled = enabled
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

    /// Returns false when the operation's epoch is stale or research is off.
    /// Caller must `leave()` exactly once after a true result, including on throw.
    func enter(_ token: UInt64) -> Bool {
        lock.lock()
        if entered || !enabled || epoch != token {
            lock.unlock()
            return false
        }
        entered = true
        return true
    }

    func leave() {
        entered = false
        lock.unlock()
    }
}
