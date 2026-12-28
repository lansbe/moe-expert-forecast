import SwiftUI
import AppKit

final class Delegate: NSObject, NSApplicationDelegate {
    func applicationShouldTerminateAfterLastWindowClosed(_ sender: NSApplication) -> Bool { true }
}

@main
struct ForecastApp: App {
    @NSApplicationDelegateAdaptor(Delegate.self) var delegate
    @StateObject private var session = Session()
    var body: some Scene {
        Window("MoE Forecast", id: "main") {
            Dashboard(session: session)
                .onAppear { if session.last == nil && !session.running { session.run() } }
                .onDisappear { session.cancel() }
        }
        .defaultSize(width: 970,height: 670)
        .windowStyle(.hiddenTitleBar)
        .windowResizability(.contentMinSize)
        .commands {
            CommandGroup(replacing: .help) {
                Button("Méthode de simulation") { session.help = true }.keyboardShortcut("?")
            }
        }
    }
}
