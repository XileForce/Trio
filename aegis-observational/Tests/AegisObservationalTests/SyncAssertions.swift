import XCTest

func checkEqual<T: Equatable>(
    _ actual: T,
    _ expected: T,
    file: StaticString = #filePath,
    line: UInt = #line
) {
    XCTAssertEqual(actual, expected, file: file, line: line)
}

func checkNotEqual<T: Equatable>(
    _ actual: T,
    _ expected: T,
    file: StaticString = #filePath,
    line: UInt = #line
) {
    XCTAssertNotEqual(actual, expected, file: file, line: line)
}

func checkTrue(
    _ actual: Bool,
    file: StaticString = #filePath,
    line: UInt = #line
) {
    XCTAssertTrue(actual, file: file, line: line)
}

func checkFalse(
    _ actual: Bool,
    file: StaticString = #filePath,
    line: UInt = #line
) {
    XCTAssertFalse(actual, file: file, line: line)
}

func checkNil<T>(
    _ actual: T?,
    file: StaticString = #filePath,
    line: UInt = #line
) {
    XCTAssertNil(actual, file: file, line: line)
}

func checkLessOrEqual<T: Comparable>(
    _ actual: T,
    _ expected: T,
    file: StaticString = #filePath,
    line: UInt = #line
) {
    XCTAssertLessThanOrEqual(actual, expected, file: file, line: line)
}
