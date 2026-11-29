//
//  WorldTracker.swift
//  ALVRClient
//

import ARKit
import CoreMotion
import Vision
import CoreVideo
import simd

final class WorldTracker: NSObject, ARSessionDelegate {
    private let dispatchQueue = DispatchQueue(label: "NeoiPhoneVR.ARSession", qos: .userInteractive)
    private let configuration = ARWorldTrackingConfiguration()
    private let arSession = ARSession()
    private let handTracker = HandTrackingManager.shared

    private var position: (Float, Float, Float) = (0, 1.6, 0)
    private var rotation: CMQuaternion = CMQuaternion(x: 0, y: 0, z: 0, w: 1)
    private var rawRotation = simd_quatf(real: 1, imag: SIMD3<Float>.zero)
    private var rotationOffset = simd_quatf(real: 1, imag: SIMD3<Float>.zero)
    private let poseLock = NSLock()
    private let isTrackOrientation: Bool
    private let isTrackPosition: Bool

    init(isTrackOrientation: Bool, isTrackPosition: Bool) {
        self.isTrackOrientation = isTrackOrientation
        self.isTrackPosition = isTrackPosition
        super.init()

        configuration.planeDetection = []
        configuration.isAutoFocusEnabled = true
        configuration.worldAlignment = .gravity

        // The 16e has no LiDAR. Scene Depth is opportunistic only; the hand
        // estimator always has a monocular path and never waits for this data.
        if ARWorldTrackingConfiguration.supportsFrameSemantics(.sceneDepth) {
            configuration.frameSemantics.insert(.sceneDepth)
        }

        // Prefer a 60 Hz capture format at a moderate resolution. A18 can run
        // the Vision hand detector on a separate queue without processing
        // unnecessarily large camera frames.
        let formats = ARWorldTrackingConfiguration.supportedVideoFormats
        let candidates60 = formats.filter {
            $0.framesPerSecond >= 60 && $0.imageResolution.width >= 1280
        }
        if let selected = candidates60.min(by: {
            $0.imageResolution.width * $0.imageResolution.height <
            $1.imageResolution.width * $1.imageResolution.height
        }) {
            configuration.videoFormat = selected
        } else if let selected = formats.filter({ $0.framesPerSecond >= 30 }).min(by: {
            $0.imageResolution.width * $0.imageResolution.height <
            $1.imageResolution.width * $1.imageResolution.height
        }) {
            configuration.videoFormat = selected
        }

        arSession.delegateQueue = dispatchQueue
        arSession.delegate = self
    }

    func session(_ session: ARSession, didUpdate frame: ARFrame) {
        handTracker.process(frame: frame)

        var nextRotation: CMQuaternion?
        var nextPosition: (Float, Float, Float)?
        if isTrackOrientation {
            let q = simd_normalize(simd_quatf(frame.camera.transform))
            poseLock.lock()
            rawRotation = q
            let recentered = simd_normalize(rotationOffset * q)
            poseLock.unlock()
            nextRotation = CMQuaternion(x: Double(recentered.imag.x), y: Double(recentered.imag.y), z: Double(recentered.imag.z), w: Double(recentered.real))
        }
        if isTrackPosition {
            let p = frame.camera.transform.columns.3
            nextPosition = (p.x, p.y + 1.6, p.z)
        }
        poseLock.lock()
        if let nextRotation { rotation = nextRotation }
        if let nextPosition { position = nextPosition }
        poseLock.unlock()
    }

    func session(_ session: ARSession, didFailWithError error: Error) {
        print("ARSession failed: \(error.localizedDescription)")
    }

    func sessionWasInterrupted(_ session: ARSession) {
        print("ARSession interrupted")
    }

    func sessionInterruptionEnded(_ session: ARSession) {
        arSession.run(configuration, options: [.resetTracking, .removeExistingAnchors])
    }

    func start() {
        dispatchQueue.async { [weak self] in
            guard let self else { return }
            self.arSession.run(self.configuration, options: [.resetTracking, .removeExistingAnchors])
        }
    }

    func stop() {
        dispatchQueue.async { [weak self] in
            self?.arSession.pause()
            self?.handTracker.reset()
        }
    }

    /// Recenter the current headset orientation as the new forward direction.
    /// Tracking remains live; only the reference frame changes.
    func resetOrientation() {
        poseLock.lock()
        rotationOffset = simd_normalize(simd_inverse(rawRotation))
        rotation = CMQuaternion(x: 0, y: 0, z: 0, w: 1)
        poseLock.unlock()
    }

    func getHandTrackingSnapshot() -> HandTrackingSnapshot { handTracker.snapshot() }
    func getPosition() -> (Float, Float, Float) {
        poseLock.lock(); defer { poseLock.unlock() }
        return position
    }

    func getRotation() -> CMQuaternion {
        poseLock.lock(); defer { poseLock.unlock() }
        return rotation
    }

    func getQuaterionRotation() -> AlvrQuat {
        let r = getRotation()
        let q = simd_normalize(simd_quatf(real: Float(r.w), imag: SIMD3<Float>(Float(r.x), Float(r.y), Float(r.z))))
        return AlvrQuat(x: q.imag.x, y: q.imag.y, z: q.imag.z, w: q.real)
    }
}

struct HandTrackingSnapshot {
    struct Hand {
        let chirality: String
        let joints: [String: SIMD2<Float>]
        /// Camera-space joint positions, in meters.
        let joints3D: [String: SIMD3<Float>]
        /// ALVR/OpenXR global joint order: palm, wrist, thumb[4], then 4 x 5 finger joints.
        let alvrSkeleton: [SIMD3<Float>]
        let fingerCurl: [String: Float]
        let confidence: Float
        let estimatedDepth: Float
        let usedSceneDepth: Bool
        /// Camera-derived Joy-Con grip pose in the same ARKit world frame as the HMD.
        let controllerPosition: SIMD3<Float>
        let controllerOrientation: simd_quatf
    }

    let timestamp: TimeInterval
    let hands: [Hand]
}

/// One Euro low-pass filter. Low-speed jitter is damped while fast movement
/// raises the cutoff so quick hand motions remain responsive.
private final class OneEuroVector2 {
    private var previousRaw: SIMD2<Float>?
    private var filtered: SIMD2<Float>?
    private var filteredDerivative = SIMD2<Float>(repeating: 0)
    private var previousTime: TimeInterval?
    private let minCutoff: Float = 1.8
    private let beta: Float = 0.025
    private let derivativeCutoff: Float = 1.0

    func reset() {
        previousRaw = nil
        filtered = nil
        filteredDerivative = .zero
        previousTime = nil
    }

    func filter(_ value: SIMD2<Float>, timestamp: TimeInterval) -> SIMD2<Float> {
        guard let previousRaw, let previousFiltered = filtered, let previousTime else {
            self.previousRaw = value
            self.filtered = value
            self.previousTime = timestamp
            return value
        }
        let dt = Float(min(0.1, max(1.0 / 120.0, timestamp - previousTime)))
        let derivative = (value - previousRaw) / dt
        let derivativeAlpha = Self.alpha(cutoff: derivativeCutoff, dt: dt)
        filteredDerivative += (derivative - filteredDerivative) * derivativeAlpha
        let cutoff = minCutoff + beta * simd_length(filteredDerivative)
        let valueAlpha = Self.alpha(cutoff: cutoff, dt: dt)
        let next = previousFiltered + (value - previousFiltered) * valueAlpha
        self.previousRaw = value
        self.filtered = next
        self.previousTime = timestamp
        return next
    }

    private static func alpha(cutoff: Float, dt: Float) -> Float {
        let tau = 1.0 / (2.0 * Float.pi * max(0.01, cutoff))
        return 1.0 / (1.0 + tau / dt)
    }
}

private final class OneEuroVector3 {
    private var previousRaw: SIMD3<Float>?
    private var filtered: SIMD3<Float>?
    private var filteredDerivative = SIMD3<Float>(repeating: 0)
    private var previousTime: TimeInterval?

    private let minCutoff: Float = 1.6
    private let beta: Float = 0.035
    private let derivativeCutoff: Float = 1.0

    func reset() {
        previousRaw = nil
        filtered = nil
        filteredDerivative = .zero
        previousTime = nil
    }

    func filter(_ value: SIMD3<Float>, timestamp: TimeInterval) -> SIMD3<Float> {
        guard let previousRaw, let previousFiltered = filtered, let previousTime else {
            self.previousRaw = value
            self.filtered = value
            self.previousTime = timestamp
            return value
        }

        let dt = Float(min(0.1, max(1.0 / 120.0, timestamp - previousTime)))
        let derivative = (value - previousRaw) / dt
        let derivativeAlpha = Self.alpha(cutoff: derivativeCutoff, dt: dt)
        filteredDerivative += (derivative - filteredDerivative) * derivativeAlpha

        let cutoff = minCutoff + beta * simd_length(filteredDerivative)
        let valueAlpha = Self.alpha(cutoff: cutoff, dt: dt)
        let next = previousFiltered + (value - previousFiltered) * valueAlpha

        self.previousRaw = value
        self.filtered = next
        self.previousTime = timestamp
        return next
    }

    private static func alpha(cutoff: Float, dt: Float) -> Float {
        let safeCutoff = max(0.01, cutoff)
        let tau = 1.0 / (2.0 * Float.pi * safeCutoff)
        return 1.0 / (1.0 + tau / dt)
    }
}

final class HandTrackingManager {
    static let shared = HandTrackingManager()

    private let queue = DispatchQueue(label: "NeoiPhoneVR.HandTracking", qos: .userInteractive)
    private let request: VNDetectHumanHandPoseRequest = {
        let request = VNDetectHumanHandPoseRequest()
        request.maximumHandCount = 2
        request.preferBackgroundProcessing = false
        return request
    }()

    private let lock = NSLock()
    private var latestSnapshot = HandTrackingSnapshot(timestamp: 0, hands: [])
    private var lastSubmittedTimestamp: TimeInterval = 0
    private let minimumFrameInterval: TimeInterval = 1.0 / 30.0
    private var filters: [String: OneEuroVector3] = [:]
    private var filters2D: [String: OneEuroVector2] = [:]
    private var lastDetectedTimestamp: [String: TimeInterval] = [:]

    private let jointNames: [(String, VNHumanHandPoseObservation.JointName)] = [
        ("wrist", .wrist),
        ("thumbCMC", .thumbCMC), ("thumbMP", .thumbMP), ("thumbIP", .thumbIP), ("thumbTip", .thumbTip),
        ("indexMCP", .indexMCP), ("indexPIP", .indexPIP), ("indexDIP", .indexDIP), ("indexTip", .indexTip),
        ("middleMCP", .middleMCP), ("middlePIP", .middlePIP), ("middleDIP", .middleDIP), ("middleTip", .middleTip),
        ("ringMCP", .ringMCP), ("ringPIP", .ringPIP), ("ringDIP", .ringDIP), ("ringTip", .ringTip),
        ("littleMCP", .littleMCP), ("littlePIP", .littlePIP), ("littleDIP", .littleDIP), ("littleTip", .littleTip)
    ]

    func process(frame: ARFrame) {
        let timestamp = frame.timestamp
        guard timestamp - lastSubmittedTimestamp >= minimumFrameInterval else { return }
        lastSubmittedTimestamp = timestamp

        let pixelBuffer = frame.capturedImage
        let depthMap = frame.smoothedSceneDepth?.depthMap ?? frame.sceneDepth?.depthMap
        let intrinsics = frame.camera.intrinsics
        let cameraTransform = frame.camera.transform
        let imageWidth = Float(CVPixelBufferGetWidth(pixelBuffer))
        let imageHeight = Float(CVPixelBufferGetHeight(pixelBuffer))

        queue.async { [weak self] in
            guard let self else { return }
            let handler = VNImageRequestHandler(cvPixelBuffer: pixelBuffer, orientation: .up, options: [:])
            do {
                try handler.perform([self.request])
                let observations = self.request.results ?? []
                let hands = observations.compactMap {
                    self.makeHand(
                        from: $0,
                        depthMap: depthMap,
                        intrinsics: intrinsics,
                        cameraTransform: cameraTransform,
                        imageWidth: imageWidth,
                        imageHeight: imageHeight,
                        timestamp: timestamp
                    )
                }

                self.lock.lock()
                if hands.isEmpty {
                    // Bridge brief detector dropouts without freezing a hand forever.
                    if timestamp - self.latestSnapshot.timestamp > 0.12 {
                        self.latestSnapshot = HandTrackingSnapshot(timestamp: timestamp, hands: [])
                    }
                } else {
                    self.latestSnapshot = HandTrackingSnapshot(timestamp: timestamp, hands: hands)
                }
                self.lock.unlock()
            } catch {
                // Keep the previous filtered sample for a short detector hiccup.
            }
        }
    }

    func snapshot() -> HandTrackingSnapshot {
        lock.lock()
        defer { lock.unlock() }
        if CACurrentMediaTime() - latestSnapshot.timestamp > 0.2 {
            return HandTrackingSnapshot(timestamp: latestSnapshot.timestamp, hands: [])
        }
        return latestSnapshot
    }

    func reset() {
        queue.async {
            self.filters.values.forEach { $0.reset() }
            self.filters.removeAll()
            self.filters2D.values.forEach { $0.reset() }
            self.filters2D.removeAll()
            self.lastDetectedTimestamp.removeAll()
            self.lastSubmittedTimestamp = 0
            self.lock.lock()
            self.latestSnapshot = HandTrackingSnapshot(timestamp: 0, hands: [])
            self.lock.unlock()
        }
    }

    private func makeHand(
        from observation: VNHumanHandPoseObservation,
        depthMap: CVPixelBuffer?,
        intrinsics: simd_float3x3,
        cameraTransform: simd_float4x4,
        imageWidth: Float,
        imageHeight: Float,
        timestamp: TimeInterval
    ) -> HandTrackingSnapshot.Hand? {
        var points: [String: SIMD2<Float>] = [:]
        var confidenceTotal: Float = 0
        var confidenceCount: Float = 0

        for (name, joint) in jointNames {
            guard let point = try? observation.recognizedPoint(joint),
                  point.confidence >= 0.22 else { continue }
            points[name] = SIMD2(Float(point.location.x), Float(point.location.y))
            confidenceTotal += point.confidence
            confidenceCount += 1
        }

        // A Joy-Con grip occludes part of the palm. Keep the three palm anchors
        // mandatory, but allow a few hidden finger joints to be reconstructed.
        guard points["wrist"] != nil,
              points["indexMCP"] != nil,
              points["littleMCP"] != nil,
              confidenceCount >= 12 else { return nil }

        let side: String
        switch observation.chirality {
        case .left: side = "left"
        case .right: side = "right"
        @unknown default: side = "unknown"
        }
        completeMissingLandmarks(&points, side: side)

        // Smooth screen-space landmarks as well as 3D positions; the renderer
        // and the ALVR skeleton therefore share the same filtered motion.
        for name in Array(points.keys) {
            guard let point = points[name] else { continue }
            let key = "\(side).\(name)"
            let filter = filters2D[key] ?? OneEuroVector2()
            filters2D[key] = filter
            points[name] = filter.filter(point, timestamp: timestamp)
        }

        // Compute flexion from filtered landmarks, not raw detector output.
        let curls: [String: Float] = [
            "thumb": curl(points["thumbCMC"], points["thumbMP"], points["thumbIP"]),
            "index": curl(points["indexMCP"], points["indexPIP"], points["indexDIP"]),
            "middle": curl(points["middleMCP"], points["middlePIP"], points["middleDIP"]),
            "ring": curl(points["ringMCP"], points["ringPIP"], points["ringDIP"]),
            "little": curl(points["littleMCP"], points["littlePIP"], points["littleDIP"])
        ]

        // Use the index-to-little MCP span as a palm-width ruler. This is a
        // monocular anthropometric prior, not a measured metric depth.
        let palmWidthPixels: Float
        if let index = points["indexMCP"], let little = points["littleMCP"] {
            let normalizedPalmSpan = simd_distance(index, little)
            // Reject tiny/implausibly wide detections instead of turning them
            // into unstable depth estimates and large 3D skeleton jumps.
            guard normalizedPalmSpan >= 0.025, normalizedPalmSpan <= 0.42 else { return nil }
            palmWidthPixels = max(8, normalizedPalmSpan * imageWidth)
        } else {
            return nil
        }

        let fx = max(1, intrinsics.columns.0.x)
        let fy = max(1, intrinsics.columns.1.y)
        let fallbackDepth = min(0.95, max(0.20, fx * 0.075 / palmWidthPixels))
        let hasSceneDepth = depthMap != nil

        var points3D: [String: SIMD3<Float>] = [:]
        var depthSum: Float = 0
        var depthCount: Float = 0

        if let depthMap {
            CVPixelBufferLockBaseAddress(depthMap, .readOnly)
            defer { CVPixelBufferUnlockBaseAddress(depthMap, .readOnly) }
        }

        for (name, point) in points {
            let measuredDepth = sampleDepth(
                depthMap,
                point: point,
                imageWidth: imageWidth,
                imageHeight: imageHeight
            )

            // Scene Depth is optional. The 16e uses this anatomical prior:
            // MCPs stay near the palm plane; flexed phalanges progressively
            // move along the camera-depth axis. This gives a coherent 3D
            // articulated hand, while acknowledging monocular ambiguity.
            let priorOffset = monocularDepthOffset(joint: name, curls: curls)
            let depth = max(0.12, (measuredDepth ?? fallbackDepth) + (measuredDepth == nil ? priorOffset : 0))
            let u = point.x * imageWidth
            let v = (1 - point.y) * imageHeight
            let cameraPoint = SIMD3<Float>(
                (u - intrinsics.columns.2.x) * depth / fx,
                -(v - intrinsics.columns.2.y) * depth / fy,
                -depth
            )

            let filterKey = "\(side).\(name)"
            let filter = filters[filterKey] ?? OneEuroVector3()
            filters[filterKey] = filter
            let smoothPoint = filter.filter(cameraPoint, timestamp: timestamp)
            points3D[name] = smoothPoint
            depthSum += depth
            depthCount += 1
        }

        guard
            let wrist = points3D["wrist"],
            let thumbCMC = points3D["thumbCMC"],
            let thumbMP = points3D["thumbMP"],
            let thumbIP = points3D["thumbIP"],
            let thumbTip = points3D["thumbTip"],
            let indexMCP = points3D["indexMCP"], let indexPIP = points3D["indexPIP"],
            let indexDIP = points3D["indexDIP"], let indexTip = points3D["indexTip"],
            let middleMCP = points3D["middleMCP"], let middlePIP = points3D["middlePIP"],
            let middleDIP = points3D["middleDIP"], let middleTip = points3D["middleTip"],
            let ringMCP = points3D["ringMCP"], let ringPIP = points3D["ringPIP"],
            let ringDIP = points3D["ringDIP"], let ringTip = points3D["ringTip"],
            let littleMCP = points3D["littleMCP"], let littlePIP = points3D["littlePIP"],
            let littleDIP = points3D["littleDIP"], let littleTip = points3D["littleTip"]
        else { return nil }

        let palm = (wrist + indexMCP + middleMCP + ringMCP + littleMCP) / 5
        // Camera-derived controller frame: no Joy-Con IMU/attitude is used.
        // Local +X spans index-to-little finger, +Y points toward the fingers,
        // and +Z is the palm normal. This frame is stable under finger flexion.
        let acrossRaw = littleMCP - indexMCP
        let forwardRaw = middleMCP - wrist
        let across = simd_length(acrossRaw) > 0.0001
            ? simd_normalize(acrossRaw) : SIMD3<Float>(1, 0, 0)
        let forwardProjected = forwardRaw - across * simd_dot(forwardRaw, across)
        let forward = simd_length(forwardProjected) > 0.0001
            ? simd_normalize(forwardProjected) : SIMD3<Float>(0, 1, 0)
        let palmNormal = simd_normalize(simd_cross(across, forward))
        let controllerBasis = simd_float3x3(columns: (across, palmNormal, -forward))
        let controllerOrientation = simd_normalize(simd_quatf(controllerBasis))
        let indexMetacarpal = wrist + (indexMCP - wrist) * 0.55
        let middleMetacarpal = wrist + (middleMCP - wrist) * 0.62
        let ringMetacarpal = wrist + (ringMCP - wrist) * 0.62
        let littleMetacarpal = wrist + (littleMCP - wrist) * 0.55

        // ALVR's 26 global joints are: palm, wrist, thumb[4], index[5],
        // middle[5], ring[5], little[5]. Do not insert a thumb metacarpal.
        let localSkeleton: [SIMD3<Float>] = [
            palm, wrist,
            thumbCMC, thumbMP, thumbIP, thumbTip,
            indexMetacarpal, indexMCP, indexPIP, indexDIP, indexTip,
            middleMetacarpal, middleMCP, middlePIP, middleDIP, middleTip,
            ringMetacarpal, ringMCP, ringPIP, ringDIP, ringTip,
            littleMetacarpal, littleMCP, littlePIP, littleDIP, littleTip
        ]

        // ALVR tracking and the headset pose share the ARKit world origin.
        let worldSkeleton = localSkeleton.map { point -> SIMD3<Float> in
            let world = cameraTransform * SIMD4<Float>(point.x, point.y, point.z, 1)
            return SIMD3<Float>(world.x, world.y + 1.6, world.z)
        }

        // Expire stale filter keys to keep memory bounded during long sessions.
        lastDetectedTimestamp[side] = timestamp
        for key in Array(filters.keys) where timestamp - (lastDetectedTimestamp[String(key.split(separator: ".").first ?? "")] ?? timestamp) > 1.0 {
            filters[key]?.reset()
            filters.removeValue(forKey: key)
            filters2D[key]?.reset()
            filters2D.removeValue(forKey: key)
        }

        return HandTrackingSnapshot.Hand(
            chirality: side,
            joints: points,
            joints3D: points3D,
            alvrSkeleton: worldSkeleton,
            fingerCurl: curls,
            confidence: confidenceTotal / confidenceCount,
            estimatedDepth: depthCount > 0 ? depthSum / depthCount : fallbackDepth,
            usedSceneDepth: hasSceneDepth,
            controllerPosition: palm + forward * 0.035,
            controllerOrientation: controllerOrientation
        )
    }

    private func monocularDepthOffset(joint: String, curls: [String: Float]) -> Float {
        let mapping: [(String, String, Float)] = [
            ("thumbMP", "thumb", 0.008), ("thumbIP", "thumb", 0.018), ("thumbTip", "thumb", 0.030),
            ("indexPIP", "index", 0.008), ("indexDIP", "index", 0.018), ("indexTip", "index", 0.030),
            ("middlePIP", "middle", 0.008), ("middleDIP", "middle", 0.018), ("middleTip", "middle", 0.030),
            ("ringPIP", "ring", 0.008), ("ringDIP", "ring", 0.018), ("ringTip", "ring", 0.030),
            ("littlePIP", "little", 0.008), ("littleDIP", "little", 0.018), ("littleTip", "little", 0.030)
        ]
        guard let item = mapping.first(where: { $0.0 == joint }) else { return 0 }
        return -(curls[item.1] ?? 0) * item.2
    }

    private func sampleDepth(
        _ depthMap: CVPixelBuffer?,
        point: SIMD2<Float>,
        imageWidth: Float,
        imageHeight: Float
    ) -> Float? {
        guard let depthMap,
              CVPixelBufferGetPixelFormatType(depthMap) == kCVPixelFormatType_DepthFloat32,
              let baseAddress = CVPixelBufferGetBaseAddress(depthMap) else { return nil }

        let width = CVPixelBufferGetWidth(depthMap)
        let height = CVPixelBufferGetHeight(depthMap)
        let x = min(width - 1, max(0, Int(point.x * Float(width))))
        let y = min(height - 1, max(0, Int((1 - point.y) * Float(height))))
        let bytesPerRow = CVPixelBufferGetBytesPerRow(depthMap)
        var samples: [Float] = []
        for dy in -1...1 {
            let sampleY = min(height - 1, max(0, y + dy))
            let row = baseAddress.advanced(by: sampleY * bytesPerRow)
                .assumingMemoryBound(to: Float32.self)
            for dx in -1...1 {
                let sampleX = min(width - 1, max(0, x + dx))
                let value = row[sampleX]
                if value.isFinite && value > 0.08 && value < 3.0 {
                    samples.append(value)
                }
            }
        }
        guard samples.count >= 3 else { return nil }
        samples.sort()
        return samples[samples.count / 2]
    }

    private func completeMissingLandmarks(_ points: inout [String: SIMD2<Float>], side: String) {
        guard let wrist = points["wrist"],
              let index = points["indexMCP"],
              let little = points["littleMCP"] else { return }

        let span = little - index
        if points["middleMCP"] == nil { points["middleMCP"] = index + span * 0.58 }
        if points["ringMCP"] == nil { points["ringMCP"] = index + span * 0.82 }

        func completeFinger(_ prefix: String, base: SIMD2<Float>, fallbackDirection: SIMD2<Float>) {
            let pipName = "\(prefix)PIP"
            let dipName = "\(prefix)DIP"
            let tipName = "\(prefix)Tip"

            let direction: SIMD2<Float>
            if let tip = points[tipName], simd_distance(base, tip) > 0.015 {
                direction = tip - base
            } else if let dip = points[dipName], simd_distance(base, dip) > 0.01 {
                direction = dip - base
            } else if let pip = points[pipName], simd_distance(base, pip) > 0.01 {
                direction = pip - base
            } else {
                direction = fallbackDirection
            }

            let safeDirection = simd_length(direction) > 0.0001
                ? simd_normalize(direction)
                : SIMD2<Float>(0, 1)

            if points[tipName] == nil {
                let anchor = points[dipName] ?? points[pipName] ?? base
                points[tipName] = anchor + safeDirection * 0.035
            }
            guard let tip = points[tipName] else { return }
            if points[pipName] == nil { points[pipName] = base + (tip - base) * 0.42 }
            if points[dipName] == nil { points[dipName] = base + (tip - base) * 0.72 }
        }

        let middleBase = points["middleMCP"] ?? index + span * 0.58
        let ringBase = points["ringMCP"] ?? index + span * 0.82
        func outward(_ base: SIMD2<Float>) -> SIMD2<Float> {
            let direction = base - wrist
            return simd_length(direction) > 0.0001
                ? simd_normalize(direction) : SIMD2<Float>(0, 1)
        }
        completeFinger("index", base: index, fallbackDirection: outward(index))
        completeFinger("middle", base: middleBase, fallbackDirection: outward(middleBase))
        completeFinger("ring", base: ringBase, fallbackDirection: outward(ringBase))
        completeFinger("little", base: little, fallbackDirection: outward(little))

        let thumbCMC = points["thumbCMC"] ?? wrist + (index - wrist) * 0.28
        points["thumbCMC"] = thumbCMC
        // The thumb lies on the radial side of the palm; derive its fallback
        // from the observed wrist/index/little geometry, not screen X.
        let thumbFallbackRaw = (index - wrist) - span * 0.55
        let thumbFallback = simd_length(thumbFallbackRaw) > 0.0001
            ? simd_normalize(thumbFallbackRaw) * 0.07 : outward(index) * 0.07
        let thumbTip = points["thumbTip"] ?? points["thumbIP"] ?? thumbCMC + thumbFallback
        points["thumbTip"] = thumbTip
        if points["thumbMP"] == nil { points["thumbMP"] = thumbCMC + (thumbTip - thumbCMC) * 0.38 }
        if points["thumbIP"] == nil { points["thumbIP"] = thumbCMC + (thumbTip - thumbCMC) * 0.72 }
    }

    /// 0 = extended, 1 = curled.
    private func curl(_ a: SIMD2<Float>?, _ b: SIMD2<Float>?, _ c: SIMD2<Float>?) -> Float {
        guard let a, let b, let c else { return 0 }
        let first = a - b
        let second = c - b
        let l1 = simd_length(first)
        let l2 = simd_length(second)
        guard l1 > 0.0001, l2 > 0.0001 else { return 0 }
        let cosine = min(1, max(-1, simd_dot(first / l1, second / l2)))
        return min(1, max(0, (Float.pi - acos(cosine)) / Float.pi))
    }
}
