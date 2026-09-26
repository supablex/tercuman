import AVFoundation
import Carbon
import Cocoa

// MARK: - API anahtarı

// Keychain yerine 0600 dosya: ad-hoc imzada her derlemede Keychain izni yeniden soruluyor.
enum KeyStore {
    private static var url: URL {
        FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask)[0]
            .appendingPathComponent("Tercuman/api-key")
    }

    static func load() -> String? {
        let value = (try? String(contentsOf: url, encoding: .utf8))?.trimmingCharacters(in: .whitespacesAndNewlines)
        return value?.isEmpty == false ? value : nil
    }

    static func save(_ value: String) {
        try? FileManager.default.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true,
                                                 attributes: [.posixPermissions: 0o700])
        FileManager.default.createFile(atPath: url.path, contents: Data(value.utf8), attributes: [.posixPermissions: 0o600])
    }
}

// MARK: - Diller

enum Lang: String {
    case no, tr

    var speechCode: String { self == .no ? "nb-NO" : "tr-TR" }
    var label: String { rawValue.uppercased() }
    var other: Lang { self == .no ? .tr : .no }

    static func from(_ code: String) -> Lang? {
        let c = code.lowercased()
        if c.hasPrefix("tr") { return .tr }
        if c.hasPrefix("no") || c.hasPrefix("nb") || c.hasPrefix("nn") { return .no }
        return nil
    }
}

// MARK: - Google Cloud API'leri

struct APIError: LocalizedError {
    let message: String
    var errorDescription: String? { message }
}

struct Google {
    let key: String

    private func post(_ url: String, _ body: [String: Any]) async throws -> [String: Any] {
        var request = URLRequest(url: URL(string: url)!, timeoutInterval: 60)
        request.httpMethod = "POST"
        request.setValue("application/json", forHTTPHeaderField: "Content-Type")
        request.setValue(key, forHTTPHeaderField: "X-Goog-Api-Key")
        request.httpBody = try JSONSerialization.data(withJSONObject: body)
        let (data, response) = try await URLSession.shared.data(for: request)
        let json = (try? JSONSerialization.jsonObject(with: data)) as? [String: Any] ?? [:]
        if let http = response as? HTTPURLResponse, http.statusCode != 200 {
            let message = (json["error"] as? [String: Any])?["message"] as? String
            throw APIError(message: message ?? "HTTP \(http.statusCode)")
        }
        return json
    }

    /// 16 kHz mono LINEAR16 ses -> metin + algılanan dil.
    func recognize(pcm: Data, primary: Lang, alternative: Lang?) async throws -> (text: String, lang: Lang) {
        var config: [String: Any] = [
            "encoding": "LINEAR16",
            "sampleRateHertz": 16000,
            "languageCode": primary.speechCode,
            "enableAutomaticPunctuation": true,
        ]
        if let alternative { config["alternativeLanguageCodes"] = [alternative.speechCode] }
        let json = try await post("https://speech.googleapis.com/v1p1beta1/speech:recognize",
                                  ["config": config, "audio": ["content": pcm.base64EncodedString()]])
        let results = json["results"] as? [[String: Any]] ?? []
        let text = results
            .compactMap { (($0["alternatives"] as? [[String: Any]])?.first?["transcript"] as? String)?.trimmingCharacters(in: .whitespaces) }
            .filter { !$0.isEmpty }
            .joined(separator: " ")
        let lang = (results.first?["languageCode"] as? String).flatMap(Lang.from) ?? primary
        return (text, lang)
    }

    /// `from` Translation API dil kodu ("no", "tr", OCR'da algılanan başka bir dil); nil = otomatik algıla.
    func translate(_ text: String, from: String?, to: Lang) async throws -> (text: String, detected: String?) {
        var body: [String: Any] = ["q": [text], "target": to.rawValue, "format": "text"]
        if let from { body["source"] = from }
        let json = try await post("https://translation.googleapis.com/language/translate/v2", body)
        let first = ((json["data"] as? [String: Any])?["translations"] as? [[String: Any]])?.first
        return (first?["translatedText"] as? String ?? "", first?["detectedSourceLanguage"] as? String ?? from)
    }

    func ocr(png: Data) async throws -> String {
        let request: [String: Any] = [
            "image": ["content": png.base64EncodedString()],
            "features": [["type": "DOCUMENT_TEXT_DETECTION"]],
            "imageContext": ["languageHints": ["no", "tr"]],
        ]
        let json = try await post("https://vision.googleapis.com/v1/images:annotate", ["requests": [request]])
        let response = (json["responses"] as? [[String: Any]])?.first ?? [:]
        if let message = (response["error"] as? [String: Any])?["message"] as? String { throw APIError(message: message) }
        let text = (response["fullTextAnnotation"] as? [String: Any])?["text"] as? String ?? ""
        return text.trimmingCharacters(in: .whitespacesAndNewlines)
    }
}

// MARK: - Mikrofon + konuşma bölütleme

/// Mikrofonu 16 kHz mono'ya çevirir, sessizlikte keserek her cümleyi ayrı parça olarak verir.
final class Recorder {
    private let engine = AVAudioEngine()
    private let format = AVAudioFormat(commonFormat: .pcmFormatInt16, sampleRate: 16000, channels: 1, interleaved: true)!
    private let queue = DispatchQueue(label: "tercuman.recorder")
    private(set) var isRunning = false
    var onSegment: (@MainActor (Data) -> Void)?
    var onLevel: (@MainActor (Float) -> Void)?

    private var preRoll: [Data] = []
    private var current = Data()
    private var inSpeech = false
    private var voiced = 0
    private var silence = 0
    private var noiseFloor: Float = 0.003

    private let sampleRate = 16000
    private var maxSilence: Int { sampleRate * 7 / 10 }
    private var minVoiced: Int { sampleRate * 3 / 10 }
    private var maxBytes: Int { sampleRate * 2 * 15 }
    private var preRollBytes: Int { sampleRate * 2 * 4 / 10 }

    func start() throws {
        let input = engine.inputNode
        let inFormat = input.outputFormat(forBus: 0)
        guard inFormat.sampleRate > 0, inFormat.channelCount > 0,
              let converter = AVAudioConverter(from: inFormat, to: format) else {
            throw APIError(message: "Mikrofon bulunamadı")
        }
        let format = self.format
        input.installTap(onBus: 0, bufferSize: 4096, format: inFormat) { [weak self] buffer, _ in
            let capacity = AVAudioFrameCount(Double(buffer.frameLength) * 16000 / inFormat.sampleRate) + 64
            guard let out = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: capacity) else { return }
            var fed = false
            _ = converter.convert(to: out, error: nil) { _, status in
                if fed { status.pointee = .noDataNow; return nil }
                fed = true
                status.pointee = .haveData
                return buffer
            }
            guard out.frameLength > 0, let channel = out.int16ChannelData else { return }
            let chunk = Data(bytes: channel[0], count: Int(out.frameLength) * 2)
            self?.queue.async { self?.feed(chunk) }
        }
        engine.prepare()
        try engine.start()
        isRunning = true
    }

    func stop() {
        guard isRunning else { return }
        engine.inputNode.removeTap(onBus: 0)
        engine.stop()
        isRunning = false
        queue.async { self.finishSegment() }
    }

    private func feed(_ chunk: Data) {
        let count = chunk.count / 2
        var sum: Float = 0
        chunk.withUnsafeBytes { raw in
            for sample in raw.bindMemory(to: Int16.self) {
                let f = Float(sample) / 32768
                sum += f * f
            }
        }
        let rms = (sum / Float(max(count, 1))).squareRoot()
        DispatchQueue.main.async { self.onLevel?(rms) }

        let isSpeech = rms > max(0.01, noiseFloor * 3)
        if inSpeech {
            current.append(chunk)
            if isSpeech { voiced += count; silence = 0 } else { silence += count }
            if silence >= maxSilence || current.count >= maxBytes { finishSegment() }
        } else if isSpeech {
            inSpeech = true
            current = preRoll.reduce(Data(), +) + chunk
            preRoll.removeAll()
            voiced = count
            silence = 0
        } else {
            noiseFloor = noiseFloor * 0.95 + rms * 0.05
            preRoll.append(chunk)
            while preRoll.reduce(0, { $0 + $1.count }) > preRollBytes { preRoll.removeFirst() }
        }
    }

    private func finishSegment() {
        if inSpeech && voiced >= minVoiced {
            let segment = current
            DispatchQueue.main.async { self.onSegment?(segment) }
        }
        inSpeech = false
        current = Data()
        voiced = 0
        silence = 0
    }
}

// MARK: - Global kısayol (Carbon)

final class HotKey {
    private var ref: EventHotKeyRef?
    private var handler: EventHandlerRef?
    private let action: () -> Void

    init(keyCode: UInt32, modifiers: UInt32, action: @escaping () -> Void) {
        self.action = action
        var spec = EventTypeSpec(eventClass: OSType(kEventClassKeyboard), eventKind: UInt32(kEventHotKeyPressed))
        InstallEventHandler(GetApplicationEventTarget(), { _, _, userData in
            guard let userData else { return noErr }
            Unmanaged<HotKey>.fromOpaque(userData).takeUnretainedValue().action()
            return noErr
        }, 1, &spec, Unmanaged.passUnretained(self).toOpaque(), &handler)
        let id = EventHotKeyID(signature: OSType(0x5452_4355), id: 1)
        let status = RegisterEventHotKey(keyCode, modifiers, id, GetApplicationEventTarget(), 0, &ref)
        if status != noErr { NSLog("Tercüman: kısayol kaydedilemedi (\(status))") }
    }
}

// MARK: - Arayüz

final class Panel: NSPanel {
    override var canBecomeKey: Bool { true }
    override var canBecomeMain: Bool { true }
}

struct Entry {
    let kind: String
    let source: String?
    let fromLabel: String
    let target: Lang
    let original: String
    let translation: String
}

final class FlippedView: NSView {
    override var isFlipped: Bool { true }
}

/// Yüksekliği metne göre büyüyen, kaydırmasız metin görünümü.
final class AutoTextView: NSTextView {
    override var intrinsicContentSize: NSSize {
        guard let layoutManager, let textContainer else { return super.intrinsicContentSize }
        layoutManager.ensureLayout(for: textContainer)
        let height = layoutManager.usedRect(for: textContainer).height + textContainerInset.height * 2
        return NSSize(width: NSView.noIntrinsicMetric, height: ceil(height))
    }

    override func didChangeText() {
        super.didChangeText()
        invalidateIntrinsicContentSize()
    }

    override func setFrameSize(_ newSize: NSSize) {
        let widthChanged = newSize.width != frame.width
        super.setFrameSize(newSize)
        if widthChanged { invalidateIntrinsicContentSize() }
    }

    override func becomeFirstResponder() -> Bool {
        let ok = super.becomeFirstResponder()
        if ok && isEditable { drawsBackground = true }
        return ok
    }

    override func resignFirstResponder() -> Bool {
        let ok = super.resignFirstResponder()
        if ok { drawsBackground = false }
        return ok
    }

    static func make(font: NSFont, color: NSColor, editable: Bool) -> AutoTextView {
        let view = AutoTextView(frame: NSRect(x: 0, y: 0, width: 600, height: 20))
        view.font = font
        view.textColor = color
        view.isEditable = editable
        view.isSelectable = true
        view.isRichText = false
        view.allowsUndo = true
        view.drawsBackground = false
        view.backgroundColor = NSColor.labelColor.withAlphaComponent(0.08)
        view.isVerticallyResizable = false
        view.isHorizontallyResizable = false
        view.textContainerInset = NSSize(width: 0, height: 2)
        view.textContainer?.lineFragmentPadding = 2
        view.textContainer?.widthTracksTextView = true
        view.textContainer?.containerSize = NSSize(width: 600, height: CGFloat.greatestFiniteMagnitude)
        view.isAutomaticQuoteSubstitutionEnabled = false
        view.isAutomaticSpellingCorrectionEnabled = false
        view.translatesAutoresizingMaskIntoConstraints = false
        return view
    }
}

/// Tek kayıt: başlık, düzenlenebilir özgün metin ve kendiliğinden güncellenen çeviri.
@MainActor
final class EntryView: NSView, NSTextViewDelegate {
    private let header: NSTextField
    private let original: AutoTextView
    private let translation: AutoTextView
    private var retranslateTask: Task<Void, Never>?
    var translate: (@MainActor (String) async throws -> String)?
    var onError: (@MainActor (Error) -> Void)?

    init(entry: Entry, time: String) {
        header = NSTextField(labelWithString: "\(time)  ·  \(entry.kind)  ·  \(entry.fromLabel) → \(entry.target.label)")
        header.font = .systemFont(ofSize: 11, weight: .medium)
        header.textColor = .secondaryLabelColor
        original = .make(font: .systemFont(ofSize: 14), color: NSColor.labelColor.withAlphaComponent(0.75), editable: true)
        original.string = entry.original
        original.toolTip = "Düzeltmek için tıkla ve yaz; çeviri kendiliğinden güncellenir"
        translation = .make(font: .systemFont(ofSize: 17, weight: .semibold), color: .labelColor, editable: false)
        translation.string = entry.translation
        super.init(frame: .zero)
        original.delegate = self
        translatesAutoresizingMaskIntoConstraints = false

        let stack = NSStackView(views: [header, original, translation])
        stack.orientation = .vertical
        stack.alignment = .leading
        stack.spacing = 3
        stack.translatesAutoresizingMaskIntoConstraints = false
        addSubview(stack)
        NSLayoutConstraint.activate([
            stack.topAnchor.constraint(equalTo: topAnchor),
            stack.bottomAnchor.constraint(equalTo: bottomAnchor),
            stack.leadingAnchor.constraint(equalTo: leadingAnchor),
            stack.trailingAnchor.constraint(equalTo: trailingAnchor),
            original.widthAnchor.constraint(equalTo: stack.widthAnchor),
            translation.widthAnchor.constraint(equalTo: stack.widthAnchor),
        ])
    }

    required init?(coder: NSCoder) { fatalError() }

    var isEditing: Bool { window?.firstResponder === original }
    var plainText: String { "\(header.stringValue)\n\(original.string)\n\(translation.string)" }

    func cancel() { retranslateTask?.cancel() }

    func textDidChange(_ notification: Notification) {
        retranslateTask?.cancel()
        let text = original.string.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !text.isEmpty else { setTranslation(""); return }
        translation.alphaValue = 0.45
        // Yazmayı bırakınca kısa bir süre sonra çevir; her tuşta istek atma.
        retranslateTask = Task { [weak self] in
            try? await Task.sleep(nanoseconds: 500_000_000)
            guard let self, !Task.isCancelled, let translate = self.translate else { return }
            do {
                let result = try await translate(text)
                if !Task.isCancelled { self.setTranslation(result) }
            } catch {
                guard !Task.isCancelled else { return }
                self.translation.alphaValue = 1
                self.onError?(error)
            }
        }
    }

    private func setTranslation(_ text: String) {
        translation.string = text
        translation.alphaValue = 1
        translation.invalidateIntrinsicContentSize()
    }
}

@MainActor
final class AppDelegate: NSObject, NSApplicationDelegate, NSWindowDelegate {
    private var window: Panel!
    private var scrollView: NSScrollView!
    private var entriesStack: NSStackView!
    private let micButton = NSButton(title: "Dinle", image: NSImage(systemSymbolName: "mic.fill", accessibilityDescription: nil)!, target: nil, action: nil)
    private let ocrButton = NSButton(title: "OCR", image: NSImage(systemSymbolName: "text.viewfinder", accessibilityDescription: nil)!, target: nil, action: nil)
    private let modeControl = NSSegmentedControl(labels: ["Otomatik", "NO → TR", "TR → NO"], trackingMode: .selectOne, target: nil, action: nil)
    private let level = NSLevelIndicator()
    private let statusLabel = NSTextField(labelWithString: "")
    private let opacitySlider = NSSlider(value: 1, minValue: 0.3, maxValue: 1, target: nil, action: nil)
    private let recorder = Recorder()
    private let defaults = UserDefaults.standard
    private var hotKey: HotKey?
    private var apiKey: String?
    private var displayTail: Task<Void, Never>?
    private var pending = 0
    private var statusText = ""

    func applicationDidFinishLaunching(_ notification: Notification) {
        apiKey = KeyStore.load()
        buildMenu()
        buildWindow()
        recorder.onSegment = { [weak self] pcm in self?.enqueue(pcm) }
        recorder.onLevel = { [weak self] rms in self?.level.doubleValue = Double(min(1, rms * 12)) * 10 }
        // ⌥3
        hotKey = HotKey(keyCode: UInt32(kVK_ANSI_3), modifiers: UInt32(optionKey)) { [weak self] in
            DispatchQueue.main.async { self?.toggleWindow() }
        }
        showWindow()
        setStatus(apiKey == nil ? "API anahtarı gerekli (anahtar düğmesi)" : "Hazır · ⌥3 ile aç/kapat")
        if apiKey == nil { askKey() }
    }

    func applicationShouldHandleReopen(_ sender: NSApplication, hasVisibleWindows flag: Bool) -> Bool {
        showWindow()
        return true
    }

    func windowShouldClose(_ sender: NSWindow) -> Bool {
        hideWindow()
        return false
    }

    private func buildMenu() {
        let main = NSMenu()
        let appItem = NSMenuItem()
        let appMenu = NSMenu()
        appMenu.addItem(withTitle: "API anahtarı…", action: #selector(changeKey), keyEquivalent: ",").target = self
        appMenu.addItem(.separator())
        appMenu.addItem(withTitle: "Tercüman'ı Gizle", action: #selector(NSApplication.hide(_:)), keyEquivalent: "h")
        appMenu.addItem(withTitle: "Tercüman'dan Çık", action: #selector(NSApplication.terminate(_:)), keyEquivalent: "q")
        appItem.submenu = appMenu
        main.addItem(appItem)

        let editItem = NSMenuItem()
        let edit = NSMenu(title: "Düzen")
        edit.addItem(withTitle: "Kes", action: #selector(NSText.cut(_:)), keyEquivalent: "x")
        edit.addItem(withTitle: "Kopyala", action: #selector(NSText.copy(_:)), keyEquivalent: "c")
        edit.addItem(withTitle: "Yapıştır", action: #selector(NSText.paste(_:)), keyEquivalent: "v")
        edit.addItem(withTitle: "Tümünü Seç", action: #selector(NSText.selectAll(_:)), keyEquivalent: "a")
        edit.addItem(.separator())
        edit.addItem(withTitle: "Pencereyi Kapat", action: #selector(NSWindow.performClose(_:)), keyEquivalent: "w")
        editItem.submenu = edit
        main.addItem(editItem)
        NSApp.mainMenu = main
    }

    private func buildWindow() {
        window = Panel(contentRect: NSRect(x: 0, y: 0, width: 780, height: 520),
                       styleMask: [.titled, .closable, .resizable, .fullSizeContentView],
                       backing: .buffered, defer: false)
        window.title = "Tercüman"
        window.titlebarAppearsTransparent = true
        window.isFloatingPanel = true
        window.level = .floating
        window.hidesOnDeactivate = false
        window.collectionBehavior = [.canJoinAllSpaces, .fullScreenAuxiliary]
        window.isMovableByWindowBackground = true
        window.minSize = NSSize(width: 640, height: 300)
        window.delegate = self
        window.center()
        window.setFrameAutosaveName("TercumanWindow")

        let root = NSVisualEffectView()
        root.material = .hudWindow
        root.blendingMode = .behindWindow
        root.state = .active
        window.contentView = root

        micButton.target = self
        micButton.action = #selector(toggleMic)
        micButton.imagePosition = .imageLeading
        ocrButton.target = self
        ocrButton.action = #selector(startOCR)
        ocrButton.imagePosition = .imageLeading
        ocrButton.toolTip = "Ekranda bir alan seç, metni oku ve çevir"

        modeControl.selectedSegment = defaults.integer(forKey: "mode")
        modeControl.target = self
        modeControl.action = #selector(modeChanged)

        level.levelIndicatorStyle = .continuousCapacity
        level.minValue = 0
        level.maxValue = 10
        level.warningValue = 8
        level.criticalValue = 9.5
        level.widthAnchor.constraint(equalToConstant: 70).isActive = true

        let copyButton = iconButton("doc.on.doc", "Tümünü kopyala", #selector(copyAll))
        let clearButton = iconButton("trash", "Temizle", #selector(clearAll))
        let keyButton = iconButton("key", "Google API anahtarı", #selector(changeKey))

        let top = NSStackView()
        top.spacing = 10
        for view in [micButton, level, modeControl, ocrButton] { top.addView(view, in: .leading) }
        for view in [copyButton, clearButton, keyButton] { top.addView(view, in: .trailing) }

        let scroll = NSScrollView()
        scroll.drawsBackground = false
        scroll.borderType = .noBorder
        scroll.hasVerticalScroller = true
        scroll.autohidesScrollers = true
        let document = FlippedView()
        document.translatesAutoresizingMaskIntoConstraints = false
        scroll.documentView = document
        let entries = NSStackView()
        entries.orientation = .vertical
        entries.alignment = .leading
        entries.spacing = 16
        entries.edgeInsets = NSEdgeInsets(top: 8, left: 10, bottom: 12, right: 10)
        entries.translatesAutoresizingMaskIntoConstraints = false
        document.addSubview(entries)
        NSLayoutConstraint.activate([
            document.topAnchor.constraint(equalTo: scroll.contentView.topAnchor),
            document.leadingAnchor.constraint(equalTo: scroll.contentView.leadingAnchor),
            document.trailingAnchor.constraint(equalTo: scroll.contentView.trailingAnchor),
            entries.topAnchor.constraint(equalTo: document.topAnchor),
            entries.bottomAnchor.constraint(equalTo: document.bottomAnchor),
            entries.leadingAnchor.constraint(equalTo: document.leadingAnchor),
            entries.trailingAnchor.constraint(equalTo: document.trailingAnchor),
        ])
        scrollView = scroll
        entriesStack = entries

        statusLabel.textColor = .secondaryLabelColor
        statusLabel.font = .systemFont(ofSize: 12)
        statusLabel.lineBreakMode = .byTruncatingTail
        statusLabel.setContentCompressionResistancePriority(.defaultLow, for: .horizontal)

        opacitySlider.doubleValue = defaults.object(forKey: "opacity") as? Double ?? 1
        opacitySlider.target = self
        opacitySlider.action = #selector(opacityChanged)
        opacitySlider.widthAnchor.constraint(equalToConstant: 130).isActive = true
        opacitySlider.toolTip = "Saydamlık"
        window.alphaValue = opacitySlider.doubleValue
        let opacityIcon = NSImageView(image: NSImage(systemSymbolName: "circle.lefthalf.filled", accessibilityDescription: "Saydamlık")!)
        opacityIcon.contentTintColor = .secondaryLabelColor

        let bottom = NSStackView()
        bottom.spacing = 8
        bottom.addView(statusLabel, in: .leading)
        bottom.addView(opacityIcon, in: .trailing)
        bottom.addView(opacitySlider, in: .trailing)

        for view in [top, scroll, bottom] {
            view.translatesAutoresizingMaskIntoConstraints = false
            root.addSubview(view)
        }
        NSLayoutConstraint.activate([
            top.topAnchor.constraint(equalTo: root.topAnchor, constant: 36),
            top.leadingAnchor.constraint(equalTo: root.leadingAnchor, constant: 14),
            top.trailingAnchor.constraint(equalTo: root.trailingAnchor, constant: -14),
            scroll.topAnchor.constraint(equalTo: top.bottomAnchor, constant: 10),
            scroll.leadingAnchor.constraint(equalTo: root.leadingAnchor, constant: 8),
            scroll.trailingAnchor.constraint(equalTo: root.trailingAnchor, constant: -8),
            scroll.bottomAnchor.constraint(equalTo: bottom.topAnchor, constant: -8),
            bottom.leadingAnchor.constraint(equalTo: root.leadingAnchor, constant: 14),
            bottom.trailingAnchor.constraint(equalTo: root.trailingAnchor, constant: -14),
            bottom.bottomAnchor.constraint(equalTo: root.bottomAnchor, constant: -10),
        ])
    }

    private func iconButton(_ symbol: String, _ tip: String, _ action: Selector) -> NSButton {
        let button = NSButton(image: NSImage(systemSymbolName: symbol, accessibilityDescription: tip)!, target: self, action: action)
        button.bezelStyle = .accessoryBarAction
        button.toolTip = tip
        return button
    }

    // MARK: Pencere

    private func toggleWindow() {
        if window.isVisible && NSApp.isActive { hideWindow() } else { showWindow() }
    }

    private func showWindow() {
        NSApp.unhide(nil)
        NSApp.activate(ignoringOtherApps: true)
        window.makeKeyAndOrderFront(nil)
        window.orderFrontRegardless()
    }

    private func hideWindow() {
        window.orderOut(nil)
        NSApp.hide(nil)
    }

    @objc private func opacityChanged() {
        window.alphaValue = opacitySlider.doubleValue
        defaults.set(opacitySlider.doubleValue, forKey: "opacity")
    }

    @objc private func modeChanged() {
        defaults.set(modeControl.selectedSegment, forKey: "mode")
    }

    /// 0 = otomatik, 1 = NO → TR, 2 = TR → NO
    private var fixedSource: Lang? {
        switch modeControl.selectedSegment {
        case 1: return .no
        case 2: return .tr
        default: return nil
        }
    }

    // MARK: Durum

    private func setStatus(_ text: String) {
        statusText = text
        refreshStatus()
    }

    private func refreshStatus() {
        statusLabel.stringValue = pending > 0 ? "\(statusText) · \(pending) parça işleniyor…" : statusText
    }

    private func report(_ error: Error) {
        setStatus("Hata: \(error.localizedDescription)")
    }

    // MARK: API anahtarı

    @objc private func changeKey() { askKey() }

    private func askKey() {
        showWindow()
        let alert = NSAlert()
        alert.messageText = "Google Cloud API anahtarı"
        alert.informativeText = "Cloud Console › APIs & Services › Credentials sayfasındaki API anahtarını yapıştır. Projede Speech-to-Text, Cloud Translation ve Cloud Vision API'leri açık olmalı. Anahtar yalnızca bu Mac'te saklanır."
        // NSSecureTextField Secure Input açıp tüm global kısayolları (⌥3 dahil) engelliyor.
        let field = NSTextField(frame: NSRect(x: 0, y: 0, width: 340, height: 24))
        field.placeholderString = "AIza…"
        alert.accessoryView = field
        alert.addButton(withTitle: "Kaydet")
        alert.addButton(withTitle: "İptal")
        alert.addButton(withTitle: "Anahtar Sayfası…")
        alert.window.initialFirstResponder = field
        alert.beginSheetModal(for: window) { [weak self] response in
            guard let self else { return }
            switch response {
            case .alertFirstButtonReturn:
                let value = field.stringValue.trimmingCharacters(in: .whitespacesAndNewlines)
                guard !value.isEmpty else { return }
                KeyStore.save(value)
                self.apiKey = value
                self.setStatus("Anahtar kaydedildi")
            case .alertThirdButtonReturn:
                NSWorkspace.shared.open(URL(string: "https://console.cloud.google.com/apis/credentials")!)
            default:
                break
            }
        }
    }

    // MARK: Konuşma

    @objc private func toggleMic() {
        if recorder.isRunning {
            recorder.stop()
            updateMicButton()
            level.doubleValue = 0
            setStatus("Durduruldu")
            return
        }
        guard apiKey != nil else { askKey(); return }
        AVCaptureDevice.requestAccess(for: .audio) { granted in
            DispatchQueue.main.async {
                guard granted else {
                    self.setStatus("Mikrofon izni yok: Sistem Ayarları › Gizlilik ve Güvenlik › Mikrofon")
                    return
                }
                do {
                    try self.recorder.start()
                    self.updateMicButton()
                    self.setStatus("Dinliyor…")
                } catch {
                    self.report(error)
                }
            }
        }
    }

    private func updateMicButton() {
        let on = recorder.isRunning
        micButton.title = on ? "Durdur" : "Dinle"
        micButton.image = NSImage(systemSymbolName: on ? "stop.fill" : "mic.fill", accessibilityDescription: nil)
        micButton.contentTintColor = on ? .systemRed : nil
    }

    private func enqueue(_ pcm: Data) {
        guard let key = apiKey else { return }
        let source = fixedSource
        let google = Google(key: key)
        // İstekler paralel gider, sonuçlar konuşma sırasıyla yazılır.
        let work = Task { () throws -> Entry? in
            let primary = source ?? .no
            let heard = try await google.recognize(pcm: pcm, primary: primary, alternative: source == nil ? .tr : nil)
            guard !heard.text.isEmpty else { return nil }
            let translated = try await google.translate(heard.text, from: heard.lang.rawValue, to: heard.lang.other)
            return Entry(kind: "Ses", source: heard.lang.rawValue, fromLabel: heard.lang.label, target: heard.lang.other,
                         original: heard.text, translation: translated.text)
        }
        pending += 1
        refreshStatus()
        let previous = displayTail
        displayTail = Task {
            await previous?.value
            switch await work.result {
            case .success(let entry?): append(entry)
            case .success(nil): break
            case .failure(let error): report(error)
            }
            pending -= 1
            refreshStatus()
        }
    }

    // MARK: OCR

    @objc private func startOCR() {
        guard let key = apiKey else { askKey(); return }
        // Preflight izin verilmiş olsa da false dönebiliyor; sadece ilk seferde izin istemek için.
        if !CGPreflightScreenCaptureAccess() { CGRequestScreenCaptureAccess() }
        let file = FileManager.default.temporaryDirectory.appendingPathComponent("tercuman-ocr.png")
        try? FileManager.default.removeItem(at: file)
        window.orderOut(nil)
        DispatchQueue.main.asyncAfter(deadline: .now() + 0.25) {
            let process = Process()
            process.executableURL = URL(fileURLWithPath: "/usr/sbin/screencapture")
            process.arguments = ["-i", "-x", file.path]
            process.terminationHandler = { process in
                let code = process.terminationStatus
                DispatchQueue.main.async { self.finishOCR(file: file, key: key, exitCode: code) }
            }
            do { try process.run() } catch {
                self.showWindow()
                self.report(error)
            }
        }
    }

    private func finishOCR(file: URL, key: String, exitCode: Int32) {
        showWindow()
        guard let png = try? Data(contentsOf: file) else {
            setStatus(exitCode == 0 ? "OCR iptal edildi" : "Ekran görüntüsü alınamadı: Gizlilik › Ekran ve Sistem Ses Kaydı'nda Tercüman'ı aç")
            return
        }
        try? FileManager.default.removeItem(at: file)
        let source = fixedSource
        let google = Google(key: key)
        pending += 1
        setStatus("OCR")
        Task {
            defer { pending -= 1; refreshStatus() }
            do {
                let text = try await google.ocr(png: png)
                guard !text.isEmpty else { setStatus("Seçilen alanda metin bulunamadı"); return }
                let flowing = Self.reflow(text)
                var target = source?.other ?? .tr
                var result = try await google.translate(flowing, from: source?.rawValue, to: target)
                var detected = source?.rawValue ?? result.detected
                if source == nil, detected.flatMap(Lang.from) == .tr {
                    target = .no
                    result = try await google.translate(flowing, from: Lang.tr.rawValue, to: target)
                    detected = Lang.tr.rawValue
                }
                append(Entry(kind: "OCR", source: detected, fromLabel: detected?.uppercased() ?? "?", target: target,
                             original: text, translation: result.text))
                setStatus("OCR tamam")
            } catch {
                report(error)
            }
        }
    }

    /// Satır sonlarını cümle içinde birleştirir; böylece çeviri satır satır bölünmez.
    private static func reflow(_ text: String) -> String {
        var out = ""
        for line in text.components(separatedBy: "\n") {
            let trimmed = line.trimmingCharacters(in: .whitespaces)
            guard !trimmed.isEmpty else { out += "\n"; continue }
            if let last = out.last, last != "\n" {
                out += ".!?:;".contains(last) ? "\n" : " "
            }
            out += trimmed
        }
        return out
    }

    // MARK: Metin alanı

    private var entryViews: [EntryView] { entriesStack.arrangedSubviews.compactMap { $0 as? EntryView } }

    private func append(_ entry: Entry) {
        let time = DateFormatter.localizedString(from: Date(), dateStyle: .none, timeStyle: .short)
        let view = EntryView(entry: entry, time: time)
        view.translate = { [weak self] text in
            guard let key = self?.apiKey else { throw APIError(message: "API anahtarı yok") }
            let input = entry.kind == "OCR" ? Self.reflow(text) : text
            return try await Google(key: key).translate(input, from: entry.source, to: entry.target).text
        }
        view.onError = { [weak self] error in self?.report(error) }
        let editing = entryViews.contains { $0.isEditing }
        entriesStack.addArrangedSubview(view)
        view.widthAnchor.constraint(equalTo: entriesStack.widthAnchor, constant: -20).isActive = true
        // Düzenleme sırasında yeni kayıt gelirse kaydırma; kullanıcının yeri kaybolmasın.
        guard !editing else { return }
        scrollView.layoutSubtreeIfNeeded()
        let clip = scrollView.contentView
        let bottom = max(0, (scrollView.documentView?.frame.height ?? 0) - clip.bounds.height)
        clip.scroll(to: NSPoint(x: 0, y: bottom))
        scrollView.reflectScrolledClipView(clip)
    }

    @objc private func copyAll() {
        NSPasteboard.general.clearContents()
        NSPasteboard.general.setString(entryViews.map(\.plainText).joined(separator: "\n\n"), forType: .string)
        setStatus("Kopyalandı")
    }

    @objc private func clearAll() {
        for view in entryViews {
            view.cancel()
            view.removeFromSuperview()
        }
    }
}

MainActor.assumeIsolated {
    let app = NSApplication.shared
    let delegate = AppDelegate()
    app.delegate = delegate
    // Accessory: tam ekran uygulamaların Space'inde de üste gelebilsin.
    app.setActivationPolicy(.accessory)
    app.run()
}
