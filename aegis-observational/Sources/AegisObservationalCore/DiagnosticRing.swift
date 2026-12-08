import Foundation

/// Fixed-capacity diagnostic buffer. Appending past capacity drops the oldest
/// element. The buffer does not grow with session lifetime.
public struct DiagnosticRing<Element: Sendable>: Sendable {
    public let capacity: Int
    private var items: [Element] = []

    public init(capacity: Int) {
        self.capacity = max(capacity, 1)
    }

    public mutating func append(_ element: Element) {
        if items.count >= capacity {
            items.removeFirst(items.count - capacity + 1)
        }
        items.append(element)
    }

    public var contents: [Element] { items }
    public var count: Int { items.count }
}
