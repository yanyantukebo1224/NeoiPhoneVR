//
//  WorldTracker.swift
//  ALVRClient
//

import Foundation
import ARKit
import CoreMotion
import CoreImage
import CoreGraphics
import MediaPipeTasksVision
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

/// MediaPipe-based two-hand tracker. The model is fetched once into the app cache,
/// then video-mode inference keeps temporal palm/landmark tracking across frames.
final class HandTrackingManager {
    static let shared = HandTrackingManager()

    private let queue = DispatchQueue(label: "NeoiPhoneVR.MediaPipeHands", qos: .userInteractive)
    private let lock = NSLock()
    private let ciContext = CIContext(options: [.cacheIntermediates: false])
    private var landmarker: HandLandmarker?
    private var isLoadingModel = false
    private var latestSnapshot = HandTrackingSnapshot(timestamp: 0, hands: [])
    private var lastSubmittedTimestamp: TimeInterval = 0
    private let minimumFrameInterval: TimeInterval = 1.0 / 30.0
    private var lastHandWrist: [String: SIMD2<Float>] = [:]
    private var filters: [String: OneEuroVector3] = [:]
    private var filters2D: [String: OneEuroVector2] = [:]
    private var lastSeen: [String: TimeInterval] = [:]

    private let modelURL = URL(string: "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task")!

    func process(frame: ARFrame) {
        let timestamp = frame.timestamp
        guard timestamp - lastSubmittedTimestamp >= minimumFrameInterval else { return }
        lastSubmittedTimestamp = timestamp
        queue.async { [weak self] in
            guard let self else { return }
            guard let landmarker = self.landmarker else {
                self.loadModelIfNeeded()
                return
            }
            do {
                let input = try self.makeBGRAImage(from: frame.capturedImage)
                let image = try MPImage(pixelBuffer: input)
                let timestampMs = Int((timestamp * 1000.0).rounded())
                let result = try landmarker.detect(videoFrame: image, timestampInMilliseconds: timestampMs)
                let hands = self.makeHands(
                    result: result,
                    intrinsics: frame.camera.intrinsics,
                    cameraTransform: frame.camera.transform,
                    imageWidth: Float(CVPixelBufferGetWidth(input)),
                    imageHeight: Float(CVPixelBufferGetHeight(input)),
                    timestamp: timestamp
                )
                self.lock.lock()
                self.latestSnapshot = HandTrackingSnapshot(timestamp: timestamp, hands: hands)
                self.lock.unlock()
            } catch {
                print("MediaPipe hand frame failed: \(error.localizedDescription)")
            }
        }
    }

    private func loadModelIfNeeded() {
        guard !isLoadingModel, landmarker == nil else { return }
        isLoadingModel = true
        let cache = FileManager.default.urls(for: .cachesDirectory, in: .userDomainMask)[0]
            .appendingPathComponent("hand_landmarker.task")
        if FileManager.default.fileExists(atPath: cache.path) {
            initializeModel(at: cache)
            return
        }

        URLSession.shared.downloadTask(with: modelURL) { [weak self] temporaryURL, response, error in
            guard let self else { return }
            let validURL: URL?
            if error == nil, let temporaryURL,
               let http = response as? HTTPURLResponse,
               (200..<300).contains(http.statusCode) {
                do {
                    try? FileManager.default.removeItem(at: cache)
                    try FileManager.default.moveItem(at: temporaryURL, to: cache)
                    validURL = cache
                } catch {
                    print("MediaPipe model cache failed: \(error.localizedDescription)")
                    validURL = nil
                }
            } else {
                validURL = nil
                print("MediaPipe model download failed: \(error?.localizedDescription ?? "bad HTTP response")")
            }
            // All model state is owned by the serial inference queue.
            self.queue.async {
                self.initializeModel(at: validURL)
            }
        }.resume()
    }

    private func initializeModel(at fileURL: URL?) {
        defer { isLoadingModel = false }
        guard let fileURL else { return }
        do {
            let options = HandLandmarkerOptions()
            options.baseOptions.modelAssetPath = fileURL.path
            options.baseOptions.delegate = .CPU
            options.runningMode = .video
            options.numHands = 2
            options.minHandDetectionConfidence = 0.55
            options.minHandPresenceConfidence = 0.50
            options.minTrackingConfidence = 0.50
            landmarker = try HandLandmarker(options: options)
            print("MediaPipe HandLandmarker ready (2 hands, video mode)")
        } catch {
            print("MediaPipe model init failed: \(error.localizedDescription)")
        }
    }

    private func makeBGRAImage(from source: CVPixelBuffer) throws -> CVPixelBuffer {
        let width = CVPixelBufferGetWidth(source)
        let height = CVPixelBufferGetHeight(source)
        var output: CVPixelBuffer?
        let attributes: [String: Any] = [
            kCVPixelBufferIOSurfacePropertiesKey as String: [:],
            kCVPixelBufferMetalCompatibilityKey as String: true
        ]
        let status = CVPixelBufferCreate(
            kCFAllocatorDefault, width, height, kCVPixelFormatType_32BGRA,
            attributes as CFDictionary, &output
        )
        guard status == kCVReturnSuccess, let output else {
            throw NSError(domain: "NeoiPhoneVR.MediaPipe", code: Int(status))
        }
        let image = CIImage(cvPixelBuffer: source)
        ciContext.render(image, to: output, bounds: image.extent, colorSpace: CGColorSpaceCreateDeviceRGB())
        return output
    }

    func snapshot() -> HandTrackingSnapshot {
        lock.lock()
        defer { lock.unlock() }
        if CACurrentMediaTime() - latestSnapshot.timestamp > 0.18 {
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
            self.lastHandWrist.removeAll()
            self.lastSeen.removeAll()
            self.lastSubmittedTimestamp = 0
            self.lock.lock()
            self.latestSnapshot = HandTrackingSnapshot(timestamp: 0, hands: [])
            self.lock.unlock()
        }
    }

    private func makeHands(
        result: HandLandmarkerResult,
        intrinsics: simd_float3x3,
        cameraTransform: simd_float4x4,
        imageWidth: Float,
        imageHeight: Float,
        timestamp: TimeInterval
    ) -> [HandTrackingSnapshot.Hand] {
        let fx = max(1, intrinsics.columns.0.x)
        let fy = max(1, intrinsics.columns.1.y)
        let cx = intrinsics.columns.2.x
        let cy = intrinsics.columns.2.y
        let cameraRotation = simd_normalize(simd_quatf(cameraTransform))
        var output: [HandTrackingSnapshot.Hand] = []
        var seenSides = Set<String>()

        for handIndex in result.landmarks.indices {
            let landmarks = result.landmarks[handIndex]
            guard landmarks.count == 21 else { continue }
            let label = result.handedness.indices.contains(handIndex)
                ? (result.handedness[handIndex].first?.categoryName ?? "").lowercased()
                : ""
            let side = label.contains("left") ? "left" : (label.contains("right") ? "right" : "")
            guard !side.isEmpty, !seenSides.contains(side) else { continue }
            seenSides.insert(side)

            let wrist = landmarks[0]
            let indexBase = landmarks[5]
            let littleBase = landmarks[17]
            let palmSpan = hypot(littleBase.x - indexBase.x, littleBase.y - indexBase.y)
            guard palmSpan >= 0.025, palmSpan <= 0.50 else { continue }

            // MediaPipe world landmarks retain the model's 3D finger articulation
            // in meters. Anchor their wrist to the camera ray using monocular palm
            // scale, then use the metric landmark deltas instead of rebuilding every
            // joint from 2D pixels (which flattened curls and distorted finger depth).
            let palmWidthMeters: Float = 0.080
            let depth = min(1.8, max(0.18, fx * palmWidthMeters / (palmSpan * imageWidth)))
            let metric = result.worldLandmarks.indices.contains(handIndex) ? result.worldLandmarks[handIndex] : []
            let hasMetricLandmarks = metric.count == 21
            let metricSpan = hasMetricLandmarks ? simd_distance(
                SIMD3<Float>(metric[5].x, metric[5].y, metric[5].z),
                SIMD3<Float>(metric[17].x, metric[17].y, metric[17].z)
            ) : 0
            let metricScale = metricSpan > 0.0001 ? palmWidthMeters / metricSpan : palmWidthMeters / palmSpan
            let wristU = wrist.x * imageWidth
            let wristV = wrist.y * imageHeight
            let wristAnchor = SIMD3<Float>(
                (wristU - cx) * depth / fx,
                -(wristV - cy) * depth / fy,
                -depth
            )
            let metricWrist = hasMetricLandmarks
                ? SIMD3<Float>(metric[0].x, metric[0].y, metric[0].z)
                : SIMD3<Float>.zero
            var cameraPoints: [SIMD3<Float>] = []
            var normalizedPoints: [SIMD2<Float>] = []

            for (landmarkIndex, landmark) in landmarks.enumerated() {
                let point2D = SIMD2<Float>(landmark.x, 1 - landmark.y)
                normalizedPoints.append(point2D)
                let point: SIMD3<Float>
                if hasMetricLandmarks && metricSpan > 0.0001 {
                    let metricPoint = SIMD3<Float>(metric[landmarkIndex].x, metric[landmarkIndex].y, metric[landmarkIndex].z)
                    let delta = (metricPoint - metricWrist) * metricScale
                    // MediaPipe camera-facing depth is converted to ARKit's -Z forward axis.
                    point = wristAnchor + SIMD3<Float>(delta.x, delta.y, -delta.z)
                } else {
                    let u = landmark.x * imageWidth
                    let v = landmark.y * imageHeight
                    let relativeZ = (landmark.z - wrist.z) * palmWidthMeters / palmSpan
                    point = SIMD3<Float>(
                        (u - cx) * depth / fx,
                        -(v - cy) * depth / fy,
                        -depth - relativeZ
                    )
                }
                cameraPoints.append(point)
            }

            // Stable left/right temporal association. MediaPipe handedness is the
            // primary label; if its confidence flips, use each side's wrist track.
            let wrist2D = normalizedPoints[0]
            if let previous = lastHandWrist[side], simd_distance(previous, wrist2D) > 0.30 {
                // A sudden jump is a relocalization; reset that side's filters.
                for key in Array(filters.keys) where key.hasPrefix(side + ".") {
                    filters[key]?.reset()
                }
                for key in Array(filters2D.keys) where key.hasPrefix(side + ".") {
                    filters2D[key]?.reset()
                }
            }
            lastHandWrist[side] = wrist2D
            lastSeen[side] = timestamp

            for index in cameraPoints.indices {
                let key = "\(side).\(index)"
                let filter = filters[key] ?? OneEuroVector3()
                filters[key] = filter
                cameraPoints[index] = filter.filter(cameraPoints[index], timestamp: timestamp)
            }
            for index in normalizedPoints.indices {
                let key = "\(side).2d.\(index)"
                let filter = filters2D[key] ?? OneEuroVector2()
                filters2D[key] = filter
                normalizedPoints[index] = filter.filter(normalizedPoints[index], timestamp: timestamp)
            }

            let wrist3D = cameraPoints[0]
            let palm = (wrist3D + cameraPoints[5] + cameraPoints[9] + cameraPoints[13] + cameraPoints[17]) / 5
            let forwardRaw = cameraPoints[9] - wrist3D
            let acrossRaw = side == "right" ? cameraPoints[17] - cameraPoints[5] : cameraPoints[5] - cameraPoints[17]
            guard simd_length(forwardRaw) > 0.0001, simd_length(acrossRaw) > 0.0001 else { continue }
            let forward = simd_normalize(forwardRaw)
            let across = simd_normalize(acrossRaw)
            var palmNormal = simd_cross(-forward, across)
            guard simd_length(palmNormal) > 0.0001 else { continue }
            palmNormal = simd_normalize(palmNormal)
            let localUp = simd_normalize(simd_cross(palmNormal, -forward))
            let localForward = -forward
            let localRight = simd_normalize(simd_cross(localUp, localForward))
            let localBasis = simd_float3x3(columns: (localRight, localUp, localForward))
            let localRotation = simd_normalize(simd_quatf(localBasis))
            let worldRotation = simd_normalize(cameraRotation * localRotation)

            func world(_ point: SIMD3<Float>) -> SIMD3<Float> {
                let transformed = cameraTransform * SIMD4<Float>(point.x, point.y, point.z, 1)
                return SIMD3<Float>(transformed.x, transformed.y + 1.6, transformed.z)
            }
            let worldPoints = cameraPoints.map(world)
            let worldPalm = world(palm)

            // ALVR's 26-joint order: palm, wrist, thumb(4), then four fingers(5).
            let skeleton: [SIMD3<Float>] = [
                worldPalm, worldPoints[0],
                worldPoints[1], worldPoints[2], worldPoints[3], worldPoints[4],
                worldPoints[0] + (worldPoints[5] - worldPoints[0]) * 0.55,
                worldPoints[5], worldPoints[6], worldPoints[7], worldPoints[8],
                worldPoints[0] + (worldPoints[9] - worldPoints[0]) * 0.62,
                worldPoints[9], worldPoints[10], worldPoints[11], worldPoints[12],
                worldPoints[0] + (worldPoints[13] - worldPoints[0]) * 0.62,
                worldPoints[13], worldPoints[14], worldPoints[15], worldPoints[16],
                worldPoints[0] + (worldPoints[17] - worldPoints[0]) * 0.55,
                worldPoints[17], worldPoints[18], worldPoints[19], worldPoints[20]
            ]

            let curls: [String: Float] = [
                "thumb": fingerCurl(cameraPoints[1], cameraPoints[2], cameraPoints[3], cameraPoints[4]),
                "index": fingerCurl(cameraPoints[5], cameraPoints[6], cameraPoints[7], cameraPoints[8]),
                "middle": fingerCurl(cameraPoints[9], cameraPoints[10], cameraPoints[11], cameraPoints[12]),
                "ring": fingerCurl(cameraPoints[13], cameraPoints[14], cameraPoints[15], cameraPoints[16]),
                "little": fingerCurl(cameraPoints[17], cameraPoints[18], cameraPoints[19], cameraPoints[20])
            ]
            let confidence = result.handedness.indices.contains(handIndex)
                ? result.handedness[handIndex].first?.score ?? 0.8 : 0.8

            output.append(HandTrackingSnapshot.Hand(
                chirality: side,
                joints: Dictionary(uniqueKeysWithValues: normalizedPoints.enumerated().map { ("\($0.offset)", $0.element) }),
                joints3D: Dictionary(uniqueKeysWithValues: cameraPoints.enumerated().map { ("\($0.offset)", $0.element) }),
                alvrSkeleton: skeleton,
                fingerCurl: curls,
                confidence: confidence,
                estimatedDepth: depth,
                usedSceneDepth: false,
                controllerPosition: world(palm + forward * 0.035),
                controllerOrientation: worldRotation
            ))
        }

        for side in ["left", "right"] {
            if let last = lastSeen[side], timestamp - last > 0.5 {
                lastHandWrist.removeValue(forKey: side)
                lastSeen.removeValue(forKey: side)
                for key in Array(filters.keys) where key.hasPrefix(side + ".") { filters.removeValue(forKey: key) }
                for key in Array(filters2D.keys) where key.hasPrefix(side + ".") { filters2D.removeValue(forKey: key) }
            }
        }
        return output
    }

    private func fingerCurl(_ a: SIMD3<Float>, _ b: SIMD3<Float>, _ c: SIMD3<Float>, _ tip: SIMD3<Float>) -> Float {
        let straightDistance = simd_distance(a, tip)
        let chainLength = simd_distance(a, b) + simd_distance(b, c) + simd_distance(c, tip)
        guard chainLength > 0.0001 else { return 0 }
        return min(1, max(0, 1 - straightDistance / chainLength))
    }
}
