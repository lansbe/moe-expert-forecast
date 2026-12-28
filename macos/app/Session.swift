import AppKit
import SwiftUI
import UniformTypeIdentifiers
import Metal

let fr = Locale(identifier: "fr_CA")
func number(_ n: Int64) -> String { n.formatted(.number.locale(fr)) }
func decimal(_ x: Double, _ digits: Int = 1) -> String {
    x.formatted(.number.locale(fr).precision(.fractionLength(digits)))
}

struct Reading: Sendable {
    let windows: Int, total: Int
    let lookups: Int64, regular: Int64, learned: Int64
    let ms: Double, elapsed: Double
    let device: String
    var saved: Int64 { regular - learned }
    var reduction: Double { regular > 0 ? 100 * Double(saved) / Double(regular) : 0 }
    var progress: Double { Double(windows) / Double(max(1,total)) }
    init(_ s: MFSnapshot, _ name: String) {
        windows = Int(s.windows)
        total = Int(s.total)
        lookups = s.lookups
        regular = s.baseline_reads
        learned = s.forecast_reads
        ms = s.prediction_ms / Double(max(1,s.windows))
        elapsed = s.elapsed_ms / 1000
        device = name
    }
}

enum Backend: Int32, CaseIterable, Identifiable {
    case auto = 0, metal = 1, cpu = 2
    var id: Int32 { rawValue }
    var title: String { switch self { case .auto: "Auto"; case .metal: "Metal"; case .cpu: "CPU" } }
}

struct Settings: Sendable, Equatable {
    var gib = 8
    var backend: Backend = .auto
    var slots: Int32 { Int32(24576 * gib / 102) }
}

struct RunFailure: LocalizedError {
    let message: String
    var errorDescription: String? { message }
    static func native() -> RunFailure { RunFailure(message: String(cString: mf_error())) }
}

enum Runner {
    // Run off the main actor. Only value snapshots cross the thread boundary.
    static func play(_ settings: Settings, resources: URL,
                     onSample: (Reading) -> Bool) throws {
        let model = resources.appendingPathComponent("forecaster.bin").path
        let trace = resources.appendingPathComponent("sample.trace").path
        guard let r = mf_replay_open(model, trace, settings.backend.rawValue, settings.slots)
            else { throw RunFailure.native() }
        defer { mf_replay_close(r) }
        let device = String(cString: mf_replay_backend(r))
        var sample = MFSnapshot()
        while true {
            let status = mf_advance(r, 16, &sample)
            if status < 0 { throw RunFailure.native() }
            if !onSample(Reading(sample, device)) || status == 1 { return }
        }
    }
}

@MainActor
final class Session: ObservableObject {
    @Published var settings = Settings()
    @Published var hover: Double?
    @Published var readings = [Reading]()
    @Published var running = false
    @Published var failure: String?
    @Published var help = false
    private var task: Task<Void, Never>?
    private var generation = 0
    let deviceName = MTLCreateSystemDefaultDevice()?.name ?? "Apple Silicon"
    let memory = ProcessInfo.processInfo.physicalMemory / (1 << 30)
    var last: Reading? { readings.last }
    var complete: Bool { last.map { $0.windows == $0.total } ?? false }

    func run() {
        task?.cancel()
        generation += 1
        let id = generation
        let config = settings
        guard let resources = Bundle.main.resourceURL else { failure = "Données introuvables."; return }
        running = true
        failure = nil
        hover = nil
        readings.removeAll(keepingCapacity: true)
        task = Task.detached(priority: .userInitiated) { [weak self] in
            do {
                try Runner.play(config, resources: resources) { sample in
                    if Task.isCancelled { return false }
                    DispatchQueue.main.async { [weak self] in
                        guard let self, self.generation == id else { return }
                        self.receive(sample)
                    }
                    return true
                }
            } catch {
                let reason = error.localizedDescription
                DispatchQueue.main.async { [weak self] in
                    guard let self, self.generation == id else { return }
                    self.running = false
                    self.failure = "Calcul interrompu. " + reason
                }
            }
        }
    }

    func receive(_ sample: Reading) {
        readings.append(sample)
        if sample.windows == sample.total {
            // A pointer already over the plot at launch can leave the legend
            // on a partial reading. Always finish on the two complete totals.
            hover = nil
            running = false
        }
    }

    func cancel() {
        task?.cancel()
        generation += 1
        running = false
    }

    func export() {
        guard complete else { return }
        let panel = NSSavePanel()
        panel.nameFieldStringValue = "MoE-Forecast-\(settings.gib)Gio.csv"
        panel.allowedContentTypes = [.commaSeparatedText]
        let csv = exportCSV()
        guard panel.runModal() == .OK, let url = panel.url else { return }
        do { try csv.write(to: url, atomically: true, encoding: .utf8) }
        catch { failure = "Export impossible. " + error.localizedDescription }
    }

    func exportCSV() -> String {
        let header = "windows,cache_gib,slots,backend,lookups,lru_reads,forecast_reads,saved_reads,model_ms_per_window,elapsed_sec"
        return ([header] + readings.map { r in
            let device = r.device.replacingOccurrences(of: "\"", with: "\"\"")
            return "\(r.windows),\(settings.gib),\(settings.slots),\"\(device)\",\(r.lookups),\(r.regular),\(r.learned),\(r.saved),\(r.ms),\(r.elapsed)"
        }).joined(separator: "\n") + "\n"
    }
}
