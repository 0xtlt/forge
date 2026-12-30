public struct Matrix: Equatable, Sendable {
    public let rows: Int, columns: Int
    @usableFromInline var cells: [Double]
    public init(_ rows: Int, _ columns: Int, _ fill: (Int, Int) -> Double) {
        (self.rows, self.columns) = (rows, columns)
        cells = []; cells.reserveCapacity(rows * columns)
        for r in 0..<rows { for c in 0..<columns { cells.append(fill(r, c)) } }
    }
    public subscript(r: Int, c: Int) -> Double { cells[r * columns + c] }
    public static func * (a: Matrix, b: Matrix) -> Matrix {
        precondition(a.columns == b.rows)
        return Matrix(a.rows, b.columns) { r, c in (0..<a.columns).reduce(0) { $0 + a[r, $1] * b[$1, c] } }
    }
    public var trace: Double { (0..<min(rows, columns)).reduce(0) { $0 + self[$1, $1] } }
}
