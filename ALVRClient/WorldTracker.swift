//
//  WorldTracker.swift
//  ALVRClient
//
//  Created by Viktor Varenik on 22.02.2024.
//

import ARKit
import CoreMotion\nimport Vision\nimport CoreVideo\nimport simd

final class WorldTracker: NSObject, ARSessionDelegate {
    private let dispatchQueue: DispatchQueue
    private let configuration: ARWorldTrackingConfiguration
    private let arSession: ARSession\n    private let handTracker = HandTrackingManager()
    
    #if DEBUG
    private var lastTickTime: Int64 = 0
    private var tps = 0
    #endif
    
    // FIXME: Monkey code
    private var position: (Float, Float, Float) = (Float.zero, Float.zero + 1.6, Float.zero)
    private var rotation: CMQuaternion = .init()
    
    private let isTrackOrientation: Bool
    private let isTrackPosition: Bool
    
    init(isTrackOrientation: Bool, isTrackPosition: Bool) {
        print("World tracking params: isTrackOrientation: \(isTrackOrientation), isTrackPosition: \(isTrackPosition)")
        
        self.isTrackOrientation = isTrackOrientation
        self.isTrackPosition = isTrackPosition
        
        dispatchQueue = .init(label: "ARWorldTrackingSource", qos: .background)
        
        configuration = .init()
        configuration.planeDetection = .horizontal
        
        arSession = ARSession()
        
        super.init()
        arSession.delegate = self
    }
    
    func session(_ session: ARSession, didUpdate frame: ARFrame) {\n        handTracker.process(pixelBuffer: frame.capturedImage, timestamp: frame.timestamp)
        if isTrackOrientation {
            if let frameEuler = arSession.currentFrame?.camera.eulerAngles {
                let r = frameEuler
                
                // Get quaternion components
                let cr = cos(r.x * 0.5)
                let sr = sin(r.x * 0.5)
                let cp = cos(r.y * 0.5)
                let sp = sin(r.y * 0.5)
                let cy = cos(r.z * 0.5)
                let sy = sin(r.z * 0.5)
                
                // Get quaternion values
                let w = (cr * cp * cy + sr * sp * sy)
                let x = (sr * cp * cy - cr * sp * sy)
                let y = (cr * sp * cy + sr * cp * sy)
                let z = (cr * cp * sy - sr * sp * cy)
                
                self.rotation = .init(x: Double(x), y: Double(y), z: Double(z), w: Double(w))
            }
        }
        
        if isTrackPosition {
            if let pos = arSession.currentFrame?.camera.transform.columns.3 {
                self.position = (pos.x, pos.y + 1.0, pos.z)
            }
        }
        
        #if DEBUG
        tps += 1
        if Int64.getCurrentMillis() - lastTickTime > 1000 {
            lastTickTime = Int64.getCurrentMillis()
            // print("World tracker tps is \(tps)")
            tps = 0
        }
        #endif
    }
    
    func start() {
        // Start ar session
        dispatchQueue.async { [weak self] in
            guard let self = self else { return }
            self.arSession.run(self.configuration)
        }
    }
    
    func stop() {
        arSession.pause()
    }
    
    /// Latest camera-space hand landmarks and per-finger curl estimates.\n    func getHandTrackingSnapshot() -> HandTrackingSnapshot {\n        return handTracker.snapshot()\n    }\n    \n    /// Get device position
    func getPosition() -> (Float, Float, Float) {
        return position
    }
    
    /// Get device euler rotation
    func getRotation() -> CMQuaternion {
        return rotation
    }
    
    /// Get device quaterion rotation
    func getQuaterionRotation() -> AlvrQuat {
        let r = getRotation()
        
        return AlvrQuat.init(x: Float(r.x), y: Float(r.y), z: Float(r.z), w: Float(r.w))
    }
}


import Vision
import CoreVideo
import simd

/// A camera-space hand sample. Coordinates are normalized to [0, 1].
/// This is intentionally 2D: a monocular RGB camera cannot provide reliable
/// metric 3D joint positions without an additional depth/pose-estimation stage.
struct HandTrackingSnapshot {
    struct Hand {
        let chirality: String
        let joints: [String: SIMD2<Float>]
        let fingerCurl: [String: Float]
        let confidence: Float
    }

    let timestamp: TimeInterval
    let hands: [Hand]
}

/// Runs Apple's Vision hand-pose detector away from the ARSession callback.
/// The result contains 21 landmark points per detected hand when available.
final class HandTrackingManager {
    private let queue = DispatchQueue(label: "NeoiPhoneVR.HandTracking", qos: .userInitiated)
    private let request: VNDetectHumanHandPoseRequest = {
        let request = VNDetectHumanHandPoseRequest()
        request.maximumHandCount = 2
        return request
    }()

    private let lock = NSLock()
    private var latestSnapshot = HandTrackingSnapshot(timestamp: 0, hands: [])

    // Limit Vision work to 30 Hz; ARKit itself may deliver frames faster.
    private var lastSubmittedTimestamp: TimeInterval = 0
    private let minimumFrameInterval: TimeInterval = 1.0 / 30.0

    private let jointNames: [(String, VNHumanHandPoseObservation.JointName)] = [
        ("wrist", .wrist),
        ("thumbCMC", .thumbCMC), ("thumbMP", .thumbMP), ("thumbIP", .thumbIP), ("thumbTip", .thumbTip),
        ("indexMCP", .indexMCP), ("indexPIP", .indexPIP), ("indexDIP", .indexDIP), ("indexTip", .indexTip),
        ("middleMCP", .middleMCP), ("middlePIP", .middlePIP), ("middleDIP", .middleDIP), ("middleTip", .middleTip),
        ("ringMCP", .ringMCP), ("ringPIP", .ringPIP), ("ringDIP", .ringDIP), ("ringTip", .ringTip),
        ("littleMCP", .littleMCP), ("littlePIP", .littlePIP), ("littleDIP", .littleDIP), ("littleTip", .littleTip)
    ]

    func process(pixelBuffer: CVPixelBuffer, timestamp: TimeInterval) {
        guard timestamp - lastSubmittedTimestamp >= minimumFrameInterval else { return }
        lastSubmittedTimestamp = timestamp

        queue.async { [weak self] in
            guard let self else { return }
            let handler = VNImageRequestHandler(cvPixelBuffer: pixelBuffer, orientation: .up, options: [:])
            do {
                try handler.perform([self.request])
                let observations = self.request.results ?? []
                let hands = observations.compactMap { self.makeHand(from: $0) }
                let snapshot = HandTrackingSnapshot(timestamp: timestamp, hands: hands)
                self.lock.lock()
                self.latestSnapshot = snapshot
                self.lock.unlock()
            } catch {
                // Keep the last valid sample; transient camera frames can fail.
            }
        }
    }

    func snapshot() -> HandTrackingSnapshot {
        lock.lock()
        defer { lock.unlock() }
        return latestSnapshot
    }

    private func makeHand(from observation: VNHumanHandPoseObservation) -> HandTrackingSnapshot.Hand? {
        var points: [String: SIMD2<Float>] = [:]
        var confidenceTotal: Float = 0
        var confidenceCount: Float = 0

        for (name, joint) in jointNames {
            guard let point = try? observation.recognizedPoint(joint),
                  point.confidence >= 0.25 else { continue }
            points[name] = SIMD2(Float(point.location.x), Float(point.location.y))
            confidenceTotal += point.confidence
            confidenceCount += 1
        }

        guard points["wrist"] != nil, confidenceCount >= 8 else { return nil }

        let curls: [String: Float] = [
            "thumb": curl(points["thumbCMC"], points["thumbMP"], points["thumbIP"]),
            "index": curl(points["indexMCP"], points["indexPIP"], points["indexDIP"]),
            "middle": curl(points["middleMCP"], points["middlePIP"], points["middleDIP"]),
            "ring": curl(points["ringMCP"], points["ringPIP"], points["ringDIP"]),
            "little": curl(points["littleMCP"], points["littlePIP"], points["littleDIP"])
        ]

        let side: String
        switch observation.chirality {
        case .left: side = "left"
        case .right: side = "right"
        @unknown default: side = "unknown"
        }

        return HandTrackingSnapshot.Hand(
            chirality: side,
            joints: points,
            fingerCurl: curls,
            confidence: confidenceTotal / confidenceCount
        )
    }

    /// Returns 0 for an extended finger and 1 for a tightly curled finger.
    private func curl(_ a: SIMD2<Float>?, _ b: SIMD2<Float>?, _ c: SIMD2<Float>?) -> Float {
        guard let a, let b, let c else { return 0 }
        let v1 = simd_normalize(a - b)
        let v2 = simd_normalize(c - b)
        let cosine = min(1, max(-1, simd_dot(v1, v2)))
        let angle = acos(cosine)
        return min(1, max(0, (Float.pi - angle) / Float.pi))
    }
}
