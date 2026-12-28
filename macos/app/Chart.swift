import SwiftUI


struct Trend: View {
    let data: [Reading]
    @Binding var hover: Double?
    private let left: CGFloat = 46, bottom: CGFloat = 24
    private var selected: Reading? {
        guard let hover, let last = data.last else { return data.last }
        let target = hover * Double(last.total)
        return data.min { abs(Double($0.windows)-target) < abs(Double($1.windows)-target) }
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 14) {
            HStack(alignment: .firstTextBaseline) {
                Text("Lectures cumulées").font(.system(size: 16, weight: .semibold))
                Spacer()
                if let r = selected {
                    Text("Fenêtre \(number(Int64(r.windows))) / \(number(Int64(r.total)))")
                        .monospacedDigit().foregroundStyle(Color.secondaryInk)
                }
            }
            HStack(spacing: 24) {
                key("Cache classique", selected?.regular, .iris)
                key("Avec prédiction", selected?.learned, .sea)
            }
            GeometryReader { proxy in
                let width = max(1, proxy.size.width-left-8)
                Canvas { context, size in
                    let maxY = max(100_000.0, ceil(Double(max(data.last?.regular ?? 0, data.last?.learned ?? 0)) / 100_000) * 100_000)
                    let height = max(1, size.height-bottom-10)
                    let point: (Reading, Bool) -> CGPoint = { sample, learned in
                        let value = Double(learned ? sample.learned : sample.regular)
                        return CGPoint(x: left+width*sample.progress, y: 6+height*(1-value/maxY))
                    }
                    func label(_ value: String, _ p: CGPoint, _ anchor: UnitPoint) {
                        let t = Text(value).font(.system(size: 11, weight: .medium))
                            .monospacedDigit().foregroundColor(.secondaryInk)
                        context.draw(t, at: p, anchor: anchor)
                    }
                    for i in 0...4 {
                        let t = Double(i)/4
                        let y = 6+height*(1-t)
                        var grid = Path()
                        grid.move(to: CGPoint(x: left,y: y)); grid.addLine(to: CGPoint(x: left+width,y: y))
                        context.stroke(grid, with: .color(.faint), style: StrokeStyle(lineWidth: 1, dash: i==0 ? [] : [3,4]))
                        label(i==0 ? "0" : "\(Int(maxY*t/1000)) k", CGPoint(x: left-8,y: y), .trailing)
                    }
                    let total = data.last?.total ?? 1395
                    for i in [0, 350, 700, 1050, total] where i <= total {
                        label(number(Int64(i)), CGPoint(x: left+width*Double(i)/Double(total), y: size.height-6),
                              i==total ? .trailing : .center)
                    }
                    guard let last = data.last else { return }
                    let start = CGPoint(x: left,y: 6+height)
                    var band = Path()
                    band.move(to: start)
                    for p in data { band.addLine(to: point(p,false)) }
                    for p in data.reversed() { band.addLine(to: point(p,true)) }
                    band.closeSubpath()
                    context.fill(band, with: .linearGradient(Gradient(colors: [.sea.opacity(0.02), .sea.opacity(0.21)]),
                                                            startPoint: start, endPoint: point(last,false)))
                    if let p = selected, hover != nil {
                        let x = point(p,true).x
                        var cross = Path()
                        cross.move(to: CGPoint(x: x,y: 6)); cross.addLine(to: CGPoint(x: x,y: height+6))
                        context.stroke(cross, with: .color(.white.opacity(0.4)), lineWidth: 1)
                    }
                    for learned in [false,true] {
                        let color: Color = learned ? .sea : .iris
                        var curve = Path()
                        curve.move(to: start)
                        for p in data { curve.addLine(to: point(p,learned)) }
                        context.stroke(curve, with: .color(color),
                                       style: StrokeStyle(lineWidth: 2.4,lineCap: .round,lineJoin: .round))
                        let dot = point(selected ?? last,learned)
                        context.fill(Path(ellipseIn: CGRect(x: dot.x-4, y: dot.y-4, width: 8, height: 8)), with: .color(color))
                    }
                }
                .contentShape(Rectangle())
                .onContinuousHover { phase in
                    switch phase {
                    case .active(let p): hover = min(1, max(0,(p.x-left)/width))
                    case .ended: hover = nil
                    }
                }
                .accessibilityLabel("Lectures SSD simulées cumulées par fenêtre")
            }
        }
    }

    func key(_ title: String, _ value: Int64?, _ color: Color) -> some View {
        HStack(spacing: 7) {
            Circle().fill(color).frame(width: 8,height: 8)
            Text(title).foregroundStyle(Color.secondaryInk)
            Text(value.map(number) ?? "—").fontWeight(.semibold).monospacedDigit()
        }.font(.system(size: 12))
    }
}
