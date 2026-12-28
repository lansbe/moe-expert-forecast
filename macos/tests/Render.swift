import AppKit
import SwiftUI

@main
struct Render {
    @MainActor static func main() throws {
        _ = NSApplication.shared
        let args = CommandLine.arguments
        let session = Session()
        let resources = URL(fileURLWithPath: args[1])
        session.running = true
        session.hover = 0.16
        try Runner.play(session.settings, resources: resources) {
            session.receive($0)
            return true
        }
        guard let r = session.last, session.complete, !session.running, session.hover == nil,
              r.total == 1395, r.lookups == 1_334_639,
              r.regular == 670_696, abs(r.learned - 563_079) < 2_000, session.exportCSV().split(separator: "\n").count == 89
            else { fatalError("unexpected replay data") }
        print(session.exportCSV().split(separator: "\n").last!)
        for (index,width,height) in [(1,970,670),(2,900,628)] {
            let content = Dashboard(session: session, showHardware: false).frame(width: CGFloat(width),height: CGFloat(height))
                .environment(\.colorScheme,.dark).environment(\.locale,fr)
            let renderer = ImageRenderer(content: content)
            renderer.scale=1
            guard let image=renderer.cgImage,
                  let png=NSBitmapImageRep(cgImage:image).representation(using:.png,properties:[:])
                else { fatalError("missing preview") }
            try png.write(to:URL(fileURLWithPath:args[2] + String(index) + ".png"))
        }
    }
}
