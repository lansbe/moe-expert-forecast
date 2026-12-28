import SwiftUI

struct ForecastMark: View {
    var body: some View {
        ZStack {
            RoundedRectangle(cornerRadius: 12).fill(Color.sea.opacity(0.12))
            Glyph()
        }.frame(width: 46,height: 46)
    }
}

struct ChoiceBar<Value: Hashable>: View {
    let values: [Value]
    @Binding var selection: Value
    let name: (Value) -> String
    var body: some View {
        HStack(spacing: 2) {
            ForEach(values,id: \.self) { item in
                let selected = selection == item
                Button { selection=item } label: {
                    Text(name(item)).font(.system(size: 12, weight: .semibold))
                        .lineLimit(1).minimumScaleFactor(0.85)
                        .foregroundStyle(selected ? Color.sea : Color.secondaryInk)
                        .frame(maxWidth: .infinity, minHeight: 30)
                        .background(selected ? Color.sea.opacity(0.14) : Color.clear, in: RoundedRectangle(cornerRadius: 7))
                        .contentShape(Rectangle())
                }.buttonStyle(.plain).accessibilityAddTraits(selected ? .isSelected : [])
            }
        }.padding(3).background(Color.panel, in: RoundedRectangle(cornerRadius: 10))
        .overlay(RoundedRectangle(cornerRadius: 10).stroke(Color.faint))
    }
}

struct Dashboard: View {
    @ObservedObject var session: Session
    var showHardware = true

    var body: some View {
        VStack(alignment: .leading, spacing: 20) {
            HStack(spacing: 13) {
                ForecastMark()
                VStack(alignment: .leading, spacing: 3) {
                    Text("MoE Forecast").font(.system(size: 25,weight: .semibold))
                    Text("Qwen3.8-Flash-Next   ·   Q6_K_XL").foregroundStyle(Color.secondaryInk)
                }
                Spacer()
                Label(showHardware ? "\(session.deviceName)  ·  \(session.memory) Go" : "Apple Silicon", systemImage: "cpu")
                    .font(.system(size: 13,weight: .medium)).foregroundStyle(Color.secondaryInk)
                Divider().frame(height: 17)
                Button { session.help = true } label: {
                    Label("Méthode", systemImage: "info.circle")
                }.buttonStyle(.plain).foregroundStyle(Color.secondaryInk)
                    .help("Comprendre la simulation")
            }
            VStack(alignment: .leading,spacing: 6) {
                Text("Simulation du cache SSD").font(.system(size: 22,weight: .semibold))
                Text("Compare deux façons de garder en mémoire les experts les plus utiles.")
                    .font(.system(size: 14)).foregroundStyle(Color.secondaryInk)
            }
            HStack(alignment: .top,spacing: 24) {
                summary.frame(width: 215,alignment: .leading)
                Rectangle().fill(Color.faint).frame(width: 1).padding(.vertical,2)
                Trend(data: session.readings, hover: $session.hover)
            }
            .padding(22).frame(minHeight: 268, maxHeight: .infinity)
            .background(Color.panel, in: RoundedRectangle(cornerRadius: 18))
            .overlay(RoundedRectangle(cornerRadius: 18).stroke(Color.faint))
            HStack(alignment: .bottom,spacing: 25) {
                VStack(alignment: .leading,spacing: 9) {
                    Text("Cache simulé").fontWeight(.medium)
                    ChoiceBar(values: [4,8,12,16,20],selection: $session.settings.gib,
                              name: { "\($0) Gio" }).frame(maxWidth: 350)
                }
                VStack(alignment: .leading,spacing: 9) {
                    Text("Calcul du prédicteur").fontWeight(.medium)
                    ChoiceBar(values: Backend.allCases,selection: $session.settings.backend,
                              name: { $0.title }).frame(maxWidth: 236)
                }
                Spacer(minLength: 0)
                Button {
                    if session.running { session.cancel() } else { session.run() }
                } label: {
                    Label(session.running ? "Arrêter" : "Relancer", systemImage: session.running ? "stop.fill" : "arrow.clockwise")
                        .font(.system(size: 14,weight: .semibold))
                        .frame(width: 118,height: 36)
                        .background(session.running ? Color.iris : Color.sea, in: RoundedRectangle(cornerRadius: 10))
                        .foregroundStyle(Color.ground)
                }.buttonStyle(.plain).keyboardShortcut("r")
            }.onChange(of: session.settings) { _,_ in session.run() }
            VStack(spacing: 12) {
                GeometryReader { bounds in
                    Capsule().fill(Color.faint)
                        .overlay(alignment: .leading) {
                            Capsule().fill(Color.sea.opacity(session.running ? 1 : 0.42))
                                .frame(width: bounds.size.width * (session.last?.progress ?? 0))
                        }
                }.frame(height: 3)
                .accessibilityLabel("Progression").accessibilityValue("\(Int(100*(session.last?.progress ?? 0))) %")
                HStack(spacing: 10) {
                    Image(systemName: session.running ? "waveform" : session.complete ? "checkmark.circle.fill" : "pause.circle")
                        .foregroundStyle(Color.sea)
                    Text(status).monospacedDigit().lineLimit(1)
                    Spacer(minLength: 6)
                    Button { session.export() } label: {
                        Label("Exporter en CSV",systemImage: "square.and.arrow.up")
                    }.buttonStyle(.plain).disabled(!session.complete).keyboardShortcut("s")
                }.foregroundStyle(Color.secondaryInk)
            }
            HStack(spacing: 8) {
                Image(systemName: "internaldrive")
                Text("Échantillon local de trois réponses. Les lectures sont simulées. La vitesse de génération de texte n’est pas mesurée.")
            }.font(.system(size: 12)).foregroundStyle(Color.secondaryInk)
        }
        .padding(.horizontal,30).padding(.top,34).padding(.bottom,23)
        .frame(minWidth: 900,minHeight: 628)
        .background(Color.ground).foregroundStyle(.white)
        .preferredColorScheme(.dark)
        .sheet(isPresented: $session.help) { MethodSheet() }
        .alert("MoE Forecast",isPresented: Binding(get: { session.failure != nil }, set: { if !$0 { session.failure = nil } })) {
            Button("Fermer") { session.failure = nil }
        } message: { Text(session.failure ?? "") }
    }

    var status: String {
        guard let r = session.last else { return session.running ? "Préparation du modèle…" : "Prêt" }
        let state = session.running ? "Calcul en cours" : session.complete ? "Terminé en \(decimal(r.elapsed,2)) s" : "Interrompu"
        let device = showHardware ? r.device : r.device.components(separatedBy: " · ").first ?? r.device
        return "\(state)    ·    \(device)    ·    \(decimal(r.ms,2)) ms par prédiction"
    }
    private var summary: some View {
        VStack(alignment: .leading,spacing: 12) {
            let result = session.last
            let diff = result?.saved ?? 0
            let positive = diff >= 0
            let usable = (result?.regular ?? 0) > 0
            Text(positive ? "Lectures évitées" : "Lectures en plus")
                .foregroundStyle(Color.secondaryInk).font(.system(size: 15,weight: .medium))
            Text(usable ? "\(decimal(abs(result?.reduction ?? 0))) %" : "—")
                .font(.system(size: 47,weight: .semibold,design: .rounded)).monospacedDigit()
                .foregroundStyle(positive ? Color.sea : Color.orange)
                .lineLimit(1).minimumScaleFactor(0.7)
            Text(result == nil ? (session.running ? "Chargement…" : "Aucun résultat") :
                    "\(number(abs(diff))) \(positive ? "de moins" : "de plus")")
                .font(.system(size: 15)).monospacedDigit()
            Spacer(minLength: 10)
            Rectangle().fill(Color.faint).frame(height: 1)
            stat("Experts en cache", number(Int64(session.settings.slots)))
            stat("Accès simulés", result.map { number($0.lookups) } ?? "—")
            stat("Taux de succès", result.map { "\(decimal(100 * (1-Double($0.learned)/Double(max(1,$0.lookups))))) %" } ?? "—")
        }.accessibilityElement(children: .combine)
    }
    func stat(_ name: String,_ value: String) -> some View {
        HStack {
            Text(name).foregroundStyle(Color.secondaryInk)
            Spacer()
            Text(value).fontWeight(.medium).monospacedDigit()
        }.font(.system(size: 13))
    }
}

struct MethodSheet: View {
    @Environment(\.dismiss) var dismiss
    var body: some View {
        VStack(alignment: .leading,spacing: 18) {
            Text("Comment lire ces résultats").font(.title2.bold())
            section("Un test local", "Le petit réseau de prédiction analyse 1 395 fenêtres enregistrées sur trois réponses de Qwen. Il tourne sur ton Mac avec Metal ou Accelerate. Le modèle de langage complet n’est pas chargé.")
            section("Deux caches de même taille", "Un expert absent compte pour une lecture. Le cache classique retire l’expert le moins récemment utilisé. La prédiction compare ce choix à 32 autres emplacements et garde les experts dont le modèle prévoit avoir besoin.")
            section("Une estimation", "Le budget simule des experts de taille égale, sur un total de 102 Gio. Il ne réserve pas cette mémoire. Les lectures anticipées, les débits du SSD et les temps de génération dépendent du moteur réel.")
            section("Le graphique", "Chaque point cumule les lectures depuis le début. Survole une courbe pour examiner les valeurs. Le taux de succès indique la part des accès servis depuis le cache avec prédiction.")
            HStack { Spacer(); Button("Compris") { dismiss() }.keyboardShortcut(.defaultAction) }
        }.padding(26).frame(width: 520).preferredColorScheme(.dark)
    }
    func section(_ title: String,_ text: String) -> some View {
        VStack(alignment: .leading,spacing: 5) {
            Text(title).font(.headline)
            Text(text).foregroundStyle(.secondary).lineSpacing(2).fixedSize(horizontal: false,vertical: true)
        }
    }
}
