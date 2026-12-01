import Cocoa
import Foundation

private let applicationURL = URL(string: "http://127.0.0.1:3012")!

final class KeymakerDelegate: NSObject, NSApplicationDelegate {
    private var server: Process?

    func applicationDidFinishLaunching(_ notification: Notification) {
        guard let matrixRoot = locateMatrixRoot() else {
            showFailure("MATRIX non è configurato. Eseguire matrix-build prima di aprire l’app.")
            return
        }
        startServer(matrixRoot: matrixRoot)
    }

    func applicationShouldHandleReopen(
        _ sender: NSApplication,
        hasVisibleWindows flag: Bool
    ) -> Bool {
        NSWorkspace.shared.open(applicationURL)
        return true
    }

    func applicationWillTerminate(_ notification: Notification) {
        if let task = server, task.isRunning {
            task.terminate()
        }
    }

    private func locateMatrixRoot() -> URL? {
        let manager = FileManager.default
        let environment = ProcessInfo.processInfo.environment
        var candidates: [String] = []
        if let configured = environment["MATRIX_HOME"], !configured.isEmpty {
            candidates.append(configured)
        }
        let home = manager.homeDirectoryForCurrentUser.path
        candidates.append(contentsOf: [
            "\(home)/Documents/git/software/nano-MATRIX",
            "\(home)/Documents/Git/software/nano-MATRIX",
        ])
        for candidate in candidates {
            let script = URL(fileURLWithPath: candidate)
                .appendingPathComponent("scripts/matrix_env.sh")
            if manager.fileExists(atPath: script.path) {
                return URL(fileURLWithPath: candidate, isDirectory: true)
            }
        }
        return nil
    }

    private func startServer(matrixRoot: URL) {
        let manager = FileManager.default
        let logDirectory = manager.homeDirectoryForCurrentUser
            .appendingPathComponent("Library/Logs/MATRIX", isDirectory: true)
        try? manager.createDirectory(at: logDirectory, withIntermediateDirectories: true)
        let logURL = logDirectory.appendingPathComponent("KEYMAKER.log")
        manager.createFile(atPath: logURL.path, contents: nil)

        let task = Process()
        task.executableURL = URL(fileURLWithPath: "/bin/zsh")
        task.currentDirectoryURL = matrixRoot
        task.arguments = [
            "-lc",
            """
            source "$1/scripts/matrix_env.sh"
            matrix-set
            exec python -m matrix_gui.web_app \
              --base-dir "${MATRIX_PROJECTS_DIR:-$2}" --no-open
            """,
            "keymaker",
            matrixRoot.path,
            manager.homeDirectoryForCurrentUser
                .appendingPathComponent("MATRIX Projects", isDirectory: true).path,
        ]
        if let stream = try? FileHandle(forWritingTo: logURL) {
            task.standardOutput = stream
            task.standardError = stream
        }
        task.terminationHandler = { _ in
            DispatchQueue.main.async {
                if NSApp.isRunning {
                    NSApp.terminate(nil)
                }
            }
        }
        do {
            try task.run()
        } catch {
            showFailure("Impossibile avviare KEYMAKER: \(error.localizedDescription)")
            return
        }
        server = task
        waitForServerAndOpen()
    }

    private func waitForServerAndOpen() {
        DispatchQueue.global(qos: .userInitiated).async {
            for _ in 0..<100 {
                if let data = try? Data(
                    contentsOf: applicationURL.appendingPathComponent("api/health")
                ),
                   let payload = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
                   payload["status"] as? String == "ok" {
                    DispatchQueue.main.async {
                        NSWorkspace.shared.open(applicationURL)
                    }
                    return
                }
                Thread.sleep(forTimeInterval: 0.1)
            }
            DispatchQueue.main.async {
                self.showFailure(
                    "Il server locale non ha risposto. Consultare ~/Library/Logs/MATRIX/KEYMAKER.log."
                )
            }
        }
    }

    private func showFailure(_ message: String) {
        let alert = NSAlert()
        alert.messageText = "KEYMAKER"
        alert.informativeText = message
        alert.alertStyle = .critical
        alert.runModal()
        NSApp.terminate(nil)
    }
}

let application = NSApplication.shared
let delegate = KeymakerDelegate()
application.delegate = delegate
application.setActivationPolicy(.regular)
application.run()
