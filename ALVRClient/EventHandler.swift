//
//  EventHandler.swift
//  ALVRClient
//
//  Created by Viktor Varenik on 26.02.2024.
//

import UIKit
import simd
import GameController
import CoreMotion
import AVFAudio

class EventHandler: ObservableObject {
    enum ConnectionState {
        case disconnected
        case connected
        // case connecting
    }
    
    static let shared = EventHandler()
    
    @Published var connectionState: ConnectionState = .disconnected
    @Published var hostname: String = ""
    @Published var ipAddr: String = ""
    
    var alvrInitialized = false
    var streamingActive = false
    private var lastBatteryStateUpdateTime: Int64 = 0
    private var lastHandDebugUpdateTime: Int64 = 0
    private let pollingQueue = DispatchQueue(label: "NeoiPhoneVR.ALVR.EventPolling", qos: .userInteractive)
    private let pollingLock = NSLock()
    private var pollingStarted = false

    func startPolling() {
        pollingLock.lock()
        guard !pollingStarted else { pollingLock.unlock(); return }
        pollingStarted = true
        pollingLock.unlock()
        pollingQueue.async { [weak self] in
            guard let self else { return }
            while true { autoreleasepool { self.pollEvents() } }
        }
    }
    private var worldTracker: WorldTracker? = nil
    private var alvrEvent: AlvrEvent = AlvrEvent()
    
    var delegate: EventHandlerDelegate? = nil
    
    /// Initialize alvr client but don't allow connecting
    func initialize(size: CGSize) {
        let refreshRates: [Float] = [60]
        let width = UInt32(size.width)
        let oneViewWidth = (width / 2)
        let height = UInt32(size.height)
        var capabilities = AlvrClientCapabilities()
        // Request 1.5x per-eye supersampling to retain more detail in the encoded stream.
        let supersampling: Float = 1.5
        capabilities.default_view_width = UInt32((Float(oneViewWidth) * supersampling).rounded())
        capabilities.default_view_height = UInt32((Float(height) * supersampling).rounded())
        capabilities.refresh_rates = UnsafePointer(refreshRates)
        capabilities.refresh_rates_count = Int32(refreshRates.count)
        capabilities.external_decoder = true
        capabilities.foveated_encoding = false
        capabilities.encoder_high_profile = true
        capabilities.encoder_10_bits = true
        capabilities.encoder_av1 = false
        alvr_initialize(capabilities)
        
        print("ALVR initialized.")
    }
    
    /// Allow connection and request frames
    func start() {
        activateAudioOutput()
        alvr_resume()
        alvr_request_idr()
    }

    /// Make the iPhone's speaker/headphone route available to the ALVR audio renderer.
    private func activateAudioOutput() {
        let session = AVAudioSession.sharedInstance()
        do {
            try session.setCategory(.playback, mode: .moviePlayback, options: [.mixWithOthers])
            try session.setActive(true)
            print("Audio output session active: \(session.currentRoute.outputs.map { $0.portType.rawValue })")
        } catch {
            print("Failed to activate audio output: \(error)")
        }
    }
    
    /// Recreate world tracking with new params
    func resetOrientation() {
        worldTracker?.resetOrientation()
    }

    func setWorldTrackingParams(isTrackOrientation: Bool, isTrackPosition: Bool) {
        worldTracker?.stop()
        worldTracker = .init(isTrackOrientation: isTrackOrientation, isTrackPosition: isTrackPosition)
        worldTracker?.start()
    }
    
    private func parseMessage(_ message: String) {
        let lines = message.components(separatedBy: "\n")
        for line in lines {
            let keyValuePair = line.split(separator: ":")
            if keyValuePair.count == 2 {
                let key = keyValuePair[0].trimmingCharacters(in: .whitespaces)
                let value = keyValuePair[1].trimmingCharacters(in: .whitespaces)
                        if key == "hostname" {
                            updateHostname(value)
                        } else if key == "IP" {
                            updateIp(value)
                        }
            }
        }
    }
    
    private func updateHostname(_ newHostname: String) {
        DispatchQueue.main.async {
            self.hostname = newHostname
        }
    }

    private func updateIp(_ newIp: String) {
        DispatchQueue.main.async {
            self.ipAddr = newIp
        }
    }
    
    private func updateConnectionState(_ newState: ConnectionState) {
        DispatchQueue.main.async {
            self.connectionState = newState
        }
    }
    
    /// Poll all alvr events
    func pollEvents() {
        let res = alvr_poll_event(&alvrEvent)
        if res {
            // print(alvrEvent.tag)
            switch UInt32(alvrEvent.tag) {
            case ALVR_EVENT_HUD_MESSAGE_UPDATED.rawValue:
                print("hud message updated")
                let hudMessageBuffer = UnsafeMutableBufferPointer<CChar>.allocate(capacity: 1024)
                alvr_hud_message(hudMessageBuffer.baseAddress)
                
                let message = String(cString: hudMessageBuffer.baseAddress!, encoding: .utf8)!
                parseMessage(message)
                print(message)
                
                hudMessageBuffer.deallocate()
            case ALVR_EVENT_STREAMING_STARTED.rawValue:
                updateConnectionState(.connected)
                PhysicalControllerManager.shared.resetProfiles()
                
                print("streaming started: \(alvrEvent.STREAMING_STARTED)")
                activateAudioOutput()
                delegate?.updateStreamingState(isStarted: true)
                if !streamingActive {
                    streamingActive = true
                    alvr_request_idr()
                }
                alvrInitialized = true
            case ALVR_EVENT_STREAMING_STOPPED.rawValue:
                updateConnectionState(.disconnected)
                
                print("streaming stopped")
                alvrInitialized = false
                streamingActive = false
                delegate?.updateStreamingState(isStarted: false)
            case ALVR_EVENT_HAPTICS.rawValue:
                print("haptics: \(alvrEvent.HAPTICS)")
            case ALVR_EVENT_DECODER_CONFIG.rawValue:
                streamingActive = true
                print("create decoder: \(alvrEvent.DECODER_CONFIG)")
                delegate?.createDecoder()
            case ALVR_EVENT_FRAME_READY.rawValue:
                // print("frame ready")
                if connectionState == .connected {
                    delegate?.updateFrame()
                    
                    if let worldTracker = worldTracker {
                        // Vision hand-pose detection runs asynchronously from ARSession.
                        // Emit a low-rate diagnostic so tracking can be verified without
                        // flooding the console or adding work to the render loop.
                        let now = Int64.getCurrentMillis()
                        if now - lastHandDebugUpdateTime >= 1000 {
                            lastHandDebugUpdateTime = now
                            let hands = worldTracker.getHandTrackingSnapshot().hands
                            if !hands.isEmpty {
                                let summary = hands.map { hand in
                                    let curls = hand.fingerCurl
                                        .sorted { $0.key < $1.key }
                                        .map { "\($0.key)=\(String(format: "%.2f", $0.value))" }
                                        .joined(separator: ",")
                                    return "\(hand.chirality)(\(hand.alvrSkeleton.count)/26 joints, conf=\(String(format: "%.2f", hand.confidence)), depth=\(String(format: "%.2f", hand.estimatedDepth))m, sceneDepth=\(hand.usedSceneDepth)): [\(curls)]"
                                }.joined(separator: " | ")
                                print("Hand tracking: \(summary)")
                            }
                        }

                        let headRotation = worldTracker.getRotation()
                        let headPosition = worldTracker.getPosition()
                        let pose = AlvrPose(orientation: worldTracker.getQuaterionRotation(), position: headPosition)
                        // The C API expects nanoseconds; mach_absolute_time() returns raw ticks.
                        let timestamp = DispatchTime.now().uptimeNanoseconds

                        let angles = atan(simd_float4(1.0, 1.0, 1.0, 1.0))
                        let leftFov = AlvrFov(left: -angles.x, right: angles.y, up: angles.z, down: -angles.w)
                        let rightFov = AlvrFov(left: -angles.x, right: angles.y, up: angles.z, down: -angles.w)
                        let leftPose = pose
                        var rightPose = pose
                        rightPose.position.0 += 0.063
                        let viewFovsPtr = UnsafeMutablePointer<AlvrViewParams>.allocate(capacity: 2)
                        viewFovsPtr[0] = AlvrViewParams(pose: leftPose, fov: leftFov)
                        viewFovsPtr[1] = AlvrViewParams(pose: rightPose, fov: rightFov)

                        var deviceMotions = [AlvrDeviceMotion(
                            device_id: MetalView.Coordinator.deviceIdHead,
                            pose: pose,
                            linear_velocity: (0, 0, 0),
                            angular_velocity: (0, 0, 0)
                        )]
                        // Use one timestamp-consistent camera snapshot for both Joy-Con poses
                        // and the ALVR finger skeleton. Joy-Con IMU attitude is deliberately ignored.
                        let handSnapshot = worldTracker.getHandTrackingSnapshot()
                        deviceMotions.append(contentsOf: PhysicalControllerManager.shared.deviceMotions(
                            headPosition: headPosition,
                            headRotation: headRotation,
                            handSnapshot: handSnapshot
                        ))

                        let handPointers = UnsafeMutablePointer<UnsafePointer<AlvrPose>?>.allocate(capacity: 2)
                        handPointers.initialize(repeating: nil, count: 2)
                        var allocatedHandBuffers: [UnsafeMutablePointer<AlvrPose>] = []

                        for hand in handSnapshot.hands {
                            let handIndex = hand.chirality == "left" ? 0 : (hand.chirality == "right" ? 1 : -1)
                            guard handIndex >= 0, hand.alvrSkeleton.count == 26 else { continue }
                            let buffer = UnsafeMutablePointer<AlvrPose>.allocate(capacity: 26)
                            allocatedHandBuffers.append(buffer)
                            let childIndices: [Int: Int] = [
                                0: 1, 1: 6, 2: 3, 3: 4, 4: 5,
                                6: 7, 7: 8, 8: 9, 9: 10,
                                11: 12, 12: 13, 13: 14, 14: 15,
                                16: 17, 17: 18, 18: 19, 19: 20,
                                21: 22, 22: 23, 23: 24, 24: 25
                            ]
                            for jointIndex in 0..<26 {
                                let point = hand.alvrSkeleton[jointIndex]
                                let childIndex = childIndices[jointIndex] ?? max(0, jointIndex - 1)
                                // Finger tips have no child. Their orientation must
                                // continue along the incoming phalanx, not point backward.
                                let terminalParents: [Int: Int] = [5: 4, 10: 9, 15: 14, 20: 19, 25: 24]
                                let direction: SIMD3<Float>
                                if let parentIndex = terminalParents[jointIndex] {
                                    direction = point - hand.alvrSkeleton[parentIndex]
                                } else {
                                    direction = hand.alvrSkeleton[childIndex] - point
                                }
                                // Stable palm-plane frame prevents unconstrained roll on every joint.
                                let wrist = hand.alvrSkeleton[1]
                                let indexBase = hand.alvrSkeleton[7]
                                let littleBase = hand.alvrSkeleton[22]
                                let palmAcross = littleBase - indexBase
                                let palmForward = ((indexBase + littleBase) * 0.5) - wrist
                                var palmNormal = simd_cross(palmAcross, palmForward)
                                if simd_length(palmNormal) < 0.0001 { palmNormal = SIMD3<Float>(0, 0, 1) }
                                else { palmNormal = simd_normalize(palmNormal) }
                                let up = simd_length(direction) > 0.0001 ? simd_normalize(direction) : simd_normalize(palmForward)
                                var right = simd_cross(up, palmNormal)
                                if simd_length(right) < 0.0001 { right = SIMD3<Float>(1, 0, 0) }
                                else { right = simd_normalize(right) }
                                let normal = simd_normalize(simd_cross(right, up))
                                let basis = simd_float3x3(columns: (right, up, normal))
                                let orientation = simd_normalize(simd_quatf(basis))
                                let alvrOrientation = AlvrQuat(
                                    x: orientation.imag.x, y: orientation.imag.y,
                                    z: orientation.imag.z, w: orientation.real
                                )
                                buffer.advanced(by: jointIndex).initialize(to: AlvrPose(
                                    orientation: alvrOrientation,
                                    position: (point.x, point.y, point.z)
                                ))
                            }
                            handPointers[handIndex] = UnsafePointer(buffer)
                        }

                        deviceMotions.withUnsafeBufferPointer { motionBuffer in
                            alvr_send_tracking(
                                timestamp, UnsafePointer(viewFovsPtr),
                                motionBuffer.baseAddress, UInt64(motionBuffer.count),
                                UnsafePointer(handPointers), nil
                            )
                        }

                        handPointers.deinitialize(count: 2)
                        handPointers.deallocate()
                        for buffer in allocatedHandBuffers {
                            buffer.deinitialize(count: 26)
                            buffer.deallocate()
                        }
                        viewFovsPtr.deallocate()
                    }
                    
                    // Send battery state every 30 secs
                    if Int64.getCurrentMillis() - lastBatteryStateUpdateTime > 1000 * 30 {
                        lastBatteryStateUpdateTime = Int64.getCurrentMillis()
                        UIDevice.current.isBatteryMonitoringEnabled = true
                        print("Update battery state: \(UIDevice.current.batteryLevel) / 1.0 | Is charging: \(UIDevice.current.batteryState == .charging)")
                        alvr_send_battery(MetalView.Coordinator.deviceIdHead, UIDevice.current.batteryLevel, UIDevice.current.batteryState == .charging)
                    }
                }
            default:
                print("what")
            }
        } else {
            usleep(10000)
        }
    }
}


/// Maps physical GameController input to ALVR controller paths while leaving
/// Vision hand skeletons active as a separate tracking stream.
private final class PhysicalControllerManager {
    static let shared = PhysicalControllerManager()
    private let lock = NSRecursiveLock()
    private var filteredJoyConPositions: [Int: SIMD3<Float>] = [:]
    private var filteredJoyConRotations: [Int: simd_quatf] = [:]
    // Keep controller pose ownership stable through brief optical hand-tracking dropouts.
    // A missing hand must not cause the controller to jump to an HMD-relative fallback.
    private var lastOpticalHandPoseTime: [Int: TimeInterval] = [:]
    private var sentProfiles: Set<Int> = []
    private var lastValues: [String: Float] = [:]
    private var observers: [NSObjectProtocol] = []

    private init() {
        GCController.shouldMonitorBackgroundEvents = true
        observers.append(NotificationCenter.default.addObserver(forName: .GCControllerDidConnect, object: nil, queue: nil) { [weak self] _ in self?.refreshControllers() })
        observers.append(NotificationCenter.default.addObserver(forName: .GCControllerDidDisconnect, object: nil, queue: nil) { [weak self] _ in self?.refreshControllers() })
        refreshControllers()
        GCController.startWirelessControllerDiscovery { [weak self] in
            self?.refreshControllers()
        }
    }

    func resetProfiles() {
        lock.lock(); sentProfiles.removeAll(); lock.unlock()
    }

    private func refreshControllers() {
        lock.lock()
        defer { lock.unlock() }
        let connected = GCController.controllers()
        for (index, controller) in connected.prefix(2).enumerated() {
            if controller.playerIndex == .indexUnset {
                controller.playerIndex = index == 0 ? .index1 : .index2
            }
            // Polling only from the render event was fragile when the ALVR frame
            // callback paused. GameController delivers changes immediately here.
            controller.extendedGamepad?.valueChangedHandler = { [weak self] _, _ in
                self?.pollConnectedInputs()
            }
            controller.microGamepad?.valueChangedHandler = { [weak self] _, _ in
                self?.pollConnectedInputs()
            }
            print("GameController: vendor=\(controller.vendorName ?? "unknown"), category=\(controller.productCategory), player=\(controller.playerIndex.rawValue), extended=\(controller.extendedGamepad != nil), micro=\(controller.microGamepad != nil)")
        }
        if connected.isEmpty {
            filteredJoyConPositions.removeAll()
            filteredJoyConRotations.removeAll()
            sentProfiles.removeAll()
            lastValues.removeAll()
        }
    }

    private func pathID(_ path: String) -> UInt64 {
        path.withCString { alvr_path_string_to_id($0) }
    }

    private func pollConnectedInputs() {
        lock.lock()
        defer { lock.unlock() }
        sendGamepadInputs(GCController.controllers())
    }

    private func sendValue(_ path: String, _ value: Float, binary: Bool) {
        let normalized = binary ? (value >= 0.5 ? 1.0 : 0.0) : min(1.0, max(-1.0, value))
        if let previous = lastValues[path], abs(previous - normalized) <= 0.01 { return }
        lastValues[path] = normalized
        let id = pathID(path)
        if binary { neoi_alvr_send_button_binary(id, normalized >= 0.5) }
        else { neoi_alvr_send_button_scalar(id, normalized) }
    }

    /// Apply a radial deadzone while preserving the full useful stick range.
    private func normalizedStick(_ x: Float, _ y: Float, deadzone: Float = 0.14) -> SIMD2<Float> {
        let raw = SIMD2<Float>(min(1, max(-1, x)), min(1, max(-1, y)))
        let magnitude = simd_length(raw)
        guard magnitude > deadzone else { return .zero }
        let scaledMagnitude = min(1, (magnitude - deadzone) / (1 - deadzone))
        return simd_normalize(raw) * scaledMagnitude
    }

    private func physicalJoyConTrigger(_ controller: GCController, slot: Int) -> Float? {
        // Joy-Con halves are often exposed as MicroGamepad, which has no
        // trigger properties. Read ZL/ZR from the physical profile.
        let target = slot == 0 ? "zl" : "zr"
        for (name, element) in controller.physicalInputProfile.elements {
            let key = name.lowercased().replacingOccurrences(of: " ", with: "")
            guard key.contains(target), let button = element as? GCControllerButtonInput else { continue }
            return min(1, max(0, Float(button.value)))
        }
        return nil
    }

    private func sendHandInputs(_ pad: GCExtendedGamepad, controller: GCController, slot: Int) {
        let side = slot == 0 ? "left" : "right"
        // Joy-Con halves may be exposed by iOS with either logical stick slot.
        // Read the stick that is actually moving instead of assuming its profile side.
        let preferredStick = slot == 0 ? pad.leftThumbstick : pad.rightThumbstick
        let alternateStick = slot == 0 ? pad.rightThumbstick : pad.leftThumbstick
        let preferredMagnitude = abs(preferredStick.xAxis.value) + abs(preferredStick.yAxis.value)
        let alternateMagnitude = abs(alternateStick.xAxis.value) + abs(alternateStick.yAxis.value)
        let stick = alternateMagnitude > preferredMagnitude ? alternateStick : preferredStick
        let trigger = slot == 0 ? pad.leftTrigger : pad.rightTrigger
        let shoulder = slot == 0 ? pad.leftShoulder : pad.rightShoulder
        let stickButton = slot == 0 ? pad.leftThumbstickButton : pad.rightThumbstickButton
        let dpadX = slot == 0 ? pad.dpad.xAxis.value : 0
        let dpadY = slot == 0 ? pad.dpad.yAxis.value : 0
        let sourceX = abs(stick.xAxis.value) > 0.06 ? stick.xAxis.value : dpadX
        let sourceY = abs(stick.yAxis.value) > 0.06 ? stick.yAxis.value : dpadY
        let stickValue = normalizedStick(sourceX, sourceY)
        sendValue("/user/hand/\(side)/input/thumbstick/x", stickValue.x, binary: false)
        sendValue("/user/hand/\(side)/input/thumbstick/y", stickValue.y, binary: false)
        sendValue("/user/hand/\(side)/input/thumbstick/click", stickButton?.value ?? 0, binary: true)
        sendValue("/user/hand/\(side)/input/thumbstick/touch", simd_length(stickValue) > 0.01 ? 1 : 0, binary: true)
        let triggerValue = physicalJoyConTrigger(controller, slot: slot)
            ?? min(1, max(0, trigger.value))
        let squeezeValue = min(1, max(0, shoulder.value))
        sendValue("/user/hand/\(side)/input/trigger/value", triggerValue, binary: false)
        sendValue("/user/hand/\(side)/input/trigger/click", trigger.isPressed || triggerValue >= 0.92 ? 1 : 0, binary: true)
        sendValue("/user/hand/\(side)/input/trigger/touch", triggerValue > 0.015 ? 1 : 0, binary: true)
        sendValue("/user/hand/\(side)/input/squeeze/value", squeezeValue, binary: false)
        sendValue("/user/hand/\(side)/input/squeeze/click", shoulder.isPressed ? 1 : 0, binary: true)
        let primary = slot == 0 ? pad.buttonX : pad.buttonA
        let secondary = slot == 0 ? pad.buttonY : pad.buttonB
        let primaryName = slot == 0 ? "x" : "a"
        let secondaryName = slot == 0 ? "y" : "b"
        sendValue("/user/hand/\(side)/input/\(primaryName)/click", primary.value, binary: true)
        sendValue("/user/hand/\(side)/input/\(primaryName)/touch", primary.isTouched ? 1 : 0, binary: true)
        sendValue("/user/hand/\(side)/input/\(secondaryName)/click", secondary.value, binary: true)
        sendValue("/user/hand/\(side)/input/\(secondaryName)/touch", secondary.isTouched ? 1 : 0, binary: true)
        if slot == 0 {
            sendValue("/user/hand/left/input/menu/click", pad.buttonMenu.value, binary: true)
            if let options = pad.buttonOptions {
                sendValue("/user/hand/left/input/system/click", options.value, binary: true)
            }
        } else {
            sendValue("/user/hand/right/input/system/click", pad.buttonMenu.value, binary: true)
            if let options = pad.buttonOptions {
                sendValue("/user/hand/right/input/menu/click", options.value, binary: true)
            }
        }
    }

    private func sendMicroInputs(_ pad: GCMicroGamepad, controller: GCController, slot: Int) {
        let side = slot == 0 ? "left" : "right"
        let stick = normalizedStick(pad.dpad.xAxis.value, pad.dpad.yAxis.value)
        sendValue("/user/hand/\(side)/input/thumbstick/x", stick.x, binary: false)
        sendValue("/user/hand/\(side)/input/thumbstick/y", stick.y, binary: false)
        sendValue("/user/hand/\(side)/input/thumbstick/touch", simd_length(stick) > 0.01 ? 1 : 0, binary: true)
        // MicroGamepad omits trigger properties; forward physical Joy-Con ZL/ZR.
        let triggerValue = physicalJoyConTrigger(controller, slot: slot) ?? 0
        sendValue("/user/hand/\(side)/input/trigger/value", triggerValue, binary: false)
        sendValue("/user/hand/\(side)/input/trigger/click", triggerValue >= 0.5 ? 1 : 0, binary: true)
        sendValue("/user/hand/\(side)/input/trigger/touch", triggerValue > 0.015 ? 1 : 0, binary: true)
        // MicroGamepad exposes only two face buttons; don't assume B/Y exist.
        let primary = slot == 0 ? pad.buttonX : pad.buttonA
        let primaryName = slot == 0 ? "x" : "a"
        sendValue("/user/hand/\(side)/input/\(primaryName)/click", primary.value, binary: true)
        sendValue("/user/hand/\(side)/input/\(primaryName)/touch", primary.isTouched ? 1 : 0, binary: true)
        sendValue("/user/hand/\(side)/input/menu/click", pad.buttonMenu.value, binary: true)
    }

    private func joyConSide(_ controller: GCController) -> Int? {
        // vendorName is only the manufacturer (usually "Nintendo"). The model
        // and L/R suffix are exposed by productCategory on supported iOS versions.
        let category = controller.productCategory.lowercased()
            .replacingOccurrences(of: " ", with: "")
        let vendor = (controller.vendorName ?? "").lowercased()
        let name = category + " " + vendor
        guard name.contains("joy-con") || name.contains("joycon") else { return nil }
        if name.contains("(l)") || name.contains("joy-conl") || name.contains("left") { return 0 }
        if name.contains("(r)") || name.contains("joy-conr") || name.contains("right") { return 1 }
        return nil
    }

    private func sendGamepadInputs(_ controllers: [GCController]) {
        let pads = controllers.filter { $0.extendedGamepad != nil || $0.microGamepad != nil }
        guard !pads.isEmpty else { return }

        let joyCons = pads.filter { joyConSide($0) != nil }
        if !joyCons.isEmpty {
            // Split Joy-Cons are independent physical devices. Never mirror one
            // half's inputs into both virtual hands.
            for controller in joyCons {
                guard let side = joyConSide(controller) else { continue }
                if let pad = controller.extendedGamepad {
                    sendHandInputs(pad, controller: controller, slot: side)
                } else if let pad = controller.microGamepad {
                    sendMicroInputs(pad, controller: controller, slot: side)
                }
            }
            return
        }

        let ordered = pads.sorted {
            let a = $0.playerIndex.rawValue
            let b = $1.playerIndex.rawValue
            if a == GCControllerPlayerIndex.indexUnset.rawValue { return false }
            if b == GCControllerPlayerIndex.indexUnset.rawValue { return true }
            return a < b
        }
        guard let firstController = ordered.first else { return }
        guard let first = firstController.extendedGamepad else {
            if let micro = firstController.microGamepad {
                sendMicroInputs(micro, controller: firstController, slot: 0)
                sendMicroInputs(micro, controller: firstController, slot: 1)
            }
            return
        }
        if ordered.count == 1 {
            sendHandInputs(first, controller: firstController, slot: 0)
            sendHandInputs(first, controller: firstController, slot: 1)
        } else {
            for controller in ordered.prefix(2) {
                let slot = controller.playerIndex == .index2 ? 1 : (controller.playerIndex == .index1 ? 0 : (controller === ordered.first ? 0 : 1))
                if let pad = controller.extendedGamepad {
                    sendHandInputs(pad, controller: controller, slot: slot)
                } else if let micro = controller.microGamepad {
                    sendMicroInputs(micro, controller: controller, slot: slot)
                }
            }
        }
    }

    func deviceMotions(
        headPosition: (Float, Float, Float),
        headRotation: CMQuaternion,
        handSnapshot: HandTrackingSnapshot
    ) -> [AlvrDeviceMotion] {
        lock.lock()
        defer { lock.unlock() }
        let controllers = GCController.controllers()
        guard !controllers.isEmpty else { return [] }
        sendGamepadInputs(controllers)

        let head = simd_normalize(simd_quatf(
            real: Float(headRotation.w),
            imag: SIMD3<Float>(Float(headRotation.x), Float(headRotation.y), Float(headRotation.z))
        ))
        let headPoint = SIMD3<Float>(headPosition.0, headPosition.1, headPosition.2)
        let profileID = pathID("/interaction_profiles/oculus/touch_controller")
        let joyCons = controllers.filter { ($0.extendedGamepad != nil || $0.microGamepad != nil) && joyConSide($0) != nil }
        let selected: [(GCController, Int)]
        if !joyCons.isEmpty {
            selected = joyCons.compactMap { controller in
                guard let side = joyConSide(controller) else { return nil }
                return (controller, side)
            }
        } else {
            let gamepads = controllers.filter { $0.extendedGamepad != nil || $0.microGamepad != nil }
            if gamepads.count == 1, let controller = gamepads.first {
                // Some iOS versions expose a paired Joy-Con set as one GCController.
                // Inputs already feed both virtual hands; emit both poses too.
                selected = [(controller, 0), (controller, 1)]
            } else {
                selected = gamepads.prefix(2).enumerated().map { index, controller in
                    let side = controller.playerIndex == .index2 ? 1 :
                        (controller.playerIndex == .index1 ? 0 : index)
                    return (controller, side)
                }
            }
        }

        var motions: [AlvrDeviceMotion] = []
        for (_, slot) in selected {
            let deviceID = pathID(slot == 0 ? "/user/hand/left" : "/user/hand/right")
            if !sentProfiles.contains(slot) {
                alvr_send_active_interaction_profile(deviceID, profileID)
                sentProfiles.insert(slot)
            }

            let detectedHand = handSnapshot.hands.first { $0.chirality == (slot == 0 ? "left" : "right") }
            let worldPosition: SIMD3<Float>
            let worldRotation: simd_quatf

            if let hand = detectedHand {
                // Optical hand data updates the pose, but does not change the
                // controller's identity or input source. Smooth reacquisition from
                // the last stable pose instead of alternating pose sources.
                let targetPosition = hand.controllerPosition
                let targetRotation = hand.controllerOrientation
                let previousPosition = filteredJoyConPositions[slot] ?? targetPosition
                let previousRotation = filteredJoyConRotations[slot] ?? targetRotation
                let nextPosition = previousPosition + (targetPosition - previousPosition) * 0.42
                let nextRotation = simd_normalize(simd_slerp(previousRotation, targetRotation, 0.42))
                filteredJoyConPositions[slot] = nextPosition
                filteredJoyConRotations[slot] = nextRotation
                lastOpticalHandPoseTime[slot] = CACurrentMediaTime()
                worldPosition = nextPosition
                worldRotation = nextRotation
            } else if filteredJoyConPositions[slot] != nil {
                // Hold the last known pose on temporary hand loss. Previously this
                // branch immediately switched to an HMD-relative arm pose, causing
                // visible controller/hand toggling whenever detection flickered.
                worldPosition = filteredJoyConPositions[slot]!
                worldRotation = filteredJoyConRotations[slot] ?? head
            } else {
                // No optical pose has ever been acquired: seed a stable neutral pose.
                let localOffset = SIMD3<Float>(slot == 0 ? -0.22 : 0.22, -0.20, -0.32)
                worldPosition = headPoint + simd_act(head, localOffset)
                worldRotation = simd_normalize(head * simd_quatf(
                    angle: slot == 0 ? -0.22 : 0.22,
                    axis: SIMD3<Float>(0, 1, 0)
                ))
                filteredJoyConPositions[slot] = worldPosition
                filteredJoyConRotations[slot] = worldRotation
            }

            let orientation = AlvrQuat(
                x: worldRotation.imag.x, y: worldRotation.imag.y,
                z: worldRotation.imag.z, w: worldRotation.real
            )
            let pose = AlvrPose(
                orientation: orientation,
                position: (worldPosition.x, worldPosition.y, worldPosition.z)
            )
            motions.append(AlvrDeviceMotion(
                device_id: deviceID, pose: pose,
                linear_velocity: (0, 0, 0), angular_velocity: (0, 0, 0)
            ))
        }
        return motions
    }
}
