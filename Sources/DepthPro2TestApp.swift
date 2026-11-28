import AppKit
import SwiftUI

@main
struct DepthPro2TestApp: App {
    @NSApplicationDelegateAdaptor private var appDelegate: AppDelegate
    @State private var model = AppModel()

    var body: some Scene {
        Window("Depth Pro 2 S", id: "main") {
            ContentView(model: model)
        }
        .defaultSize(width: 1280, height: 600)
    }
}

final class AppDelegate: NSObject, NSApplicationDelegate {
    func applicationShouldTerminateAfterLastWindowClosed(_ sender: NSApplication) -> Bool { true }
}
