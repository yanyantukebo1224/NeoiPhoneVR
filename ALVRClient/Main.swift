//
//  File.swift
//  ALVRClient
//
//  Created by Viktor Varenik on 22.02.2024.
//

import SwiftUI

@main
struct Main: App {
    @State private var isLobbyPresented: Bool = true
    
    var body: some Scene {
        WindowGroup {
            MetalView()
                .overlay(alignment: .top) {
                    Button {
                        EventHandler.shared.resetOrientation()
                    } label: {
                        Label("Recenter", systemImage: "scope")
                            .font(.system(size: 15, weight: .semibold))
                            .padding(.horizontal, 14)
                            .padding(.vertical, 10)
                            .background(.ultraThinMaterial, in: Capsule())
                    }
                    .padding(.top, 18)
                    .frame(maxWidth: .infinity, alignment: .center)
                }
                .fullScreenCover(isPresented: $isLobbyPresented, content: {
                    LobbyView(isPresentedLobby: $isLobbyPresented)
                        .background(.windowBackground)
                })
                .ignoresSafeArea()
        }
    }
}
