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
    private let dispatchQueue: DispatchQueue
    private let configuration: ARWorldTrackingConfiguration
    private let arSession: ARSession
    private let handTracker = HandTrackingManager.shared

    #if DEBUG
    private var lastTickTime: Int64 = 0
    private var tps = 0
    #endif

    private var position: (Float, Float, Float) = (0, 1.6, 0)
    private var rotation: CMQuaternion = .init()
    private let isTrackOrientation: Bool
    private let isTrackPosition: Bool

    init(isTrackOrientation: Bool, isTrackPosition: Bool) {
        print("World tracking params: isTrackOrientation: \(isTrackOrientation), isTrackPosition: \(isTrackPosition)")
        self.isTrackOrientation = isTrackOrientation
        self.isTrackPosition = isTrackPosition

        dispatchQueue = DispatchQueue(label: "ARWorldTrackingSource", qos: .background)
        configuration = ARWorldTrackingConfiguration()
        configuration.planeDetection = .horizontal
        if ARWorldTrackingConfiguration.supportsFrameSemantics(.sceneDepth) {
            configuration.frameSemantics.insert(.sceneDepth)
        }

        arSession = ARSession()
        super.init()
        arSession.delegate = self
    }

    func session(_ session: ARSession, didUpdate frame: ARFrame) {
        handTracker.process(frame: frame)

        if isTrackOrientation {
            let r = frame.camera.eulerAngles
            let cr = cos(r.x * 0.5), sr = sin(r.x * 0.5)
            let cp = cos(r.y * 0.5), sp = sin(r.y * 0.5)
            let cy = cos(r.z * 0.5), sy = sin(r.z * 0.5)
            rotation = CMQuaternion(
                x: Double(sr * cp * cy - cr * sp * sy),
                y: Double(cr * sp * cy + sr * cp * sy),
                z: Double(cr * cp * sy - sr * sp * cy),
                w: Double(cr * cp * cy + sr * sp * sy)
            )
        }

        if isTrackPosition {
            let p = frame.camera.transform.columns.3
            position = (p.x, p.y + 1.0, p.z)
        }

        #if DEBUG
        tps += 1
        if Int64.getCurrentMillis() - lastTickTime > 1000 {
            lastTickTime = Int64.getCurrentMillis()
            tps = 0
        }
        #endif
    }

    func start() {
        dispatchQueue.async { [weak self] in
            guard let self else { return }
            self.arSession.run(self.configuration)
        }
    }

    func stop() {
        arSession.pause()
    }

    func getHandTrackingSnapshot() -> HandTrackingSnapshot {
        handTracker.snapshot()
    }

    func getPosition() -> (Float, Float, Float) { position }
    func getRotation() -> CMQuaternion { rotation }

    func getQuaterionRotation() -> AlvrQuat {
        let r = getRotation()
        return AlvrQuat(x: Float(r.x), y: Float(r.y), z: Float(r.z), w: Float(r.w))
    }
}

struct HandTrackingSnapshot {
    struct Hand {
        let chirality: String
        let joints: [String: SIMD2<Float>]
        let joints3D: [String: SIMD3<Float>]
        /// ALVR-compatible 26-joint order: palm, thumb, index, middle, ring, little.
        let alvrSkeleton: [SIMD3<Float>]
        let fingerCurl: [String: Float]
        let confidence: Float
        let estimatedDepth: Float
        let usedSceneDepth: Bool
    }

    let timestamp: TimeInterval
    let hands: [Hand]
}

/// Vision supplies 2D landmarks. When ARKit scene depth is available, each
/// landmark is unprojected with the camera intrinsics. On non-LiDAR devices,
/// a calibrated hand-width estimate provides approximate depth and finger
/// curl supplies a conservative out-of-plane offset.
final class HandTrackingManager {
    static let shared = HandTrackingManager()

    private let queue = DispatchQueue(label: "NeoiPhoneVR.HandTracking", qos: .userInitiated)
    private let request: VNDetectHumanHandPoseRequest = {
        let request = VNDetectHumanHandPoseRequest()
        request.maximumHandCount = 2
        return request
    }()

    private let lock = NSLock()
    private var latestSnapshot = HandTrackingSnapshot(timestamp: 0, hands: [])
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

    func process(frame: ARFrame) {
        let timestamp = frame.timestamp
        guard timestamp - lastSubmittedTimestamp >= minimumFrameInterval else { return }
        lastSubmittedTimestamp = timestamp

        let pixelBuffer = frame.capturedImage
        let depthMap = frame.smoothedSceneDepth?.depthMap ?? frame.sceneDepth?.depthMap
        let intrinsics = frame.camera.intrinsics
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
                        imageWidth: imageWidth,
                        imageHeight: imageHeight
                    )
                }
                self.lock.lock()
                self.latestSnapshot = HandTrackingSnapshot(timestamp: timestamp, hands: hands)
                self.lock.unlock()
            } catch {
                // Preserve the last valid sample if one camera frame fails.
            }
        }
    }

    func snapshot() -> HandTrackingSnapshot {
        lock.lock()
        defer { lock.unlock() }
        return latestSnapshot
    }

    private func makeHand(
        from observation: VNHumanHandPoseObservation,
        depthMap: CVPixelBuffer?,
        intrinsics: simd_float3x3,
        imageWidth: Float,
        imageHeight: Float
    ) -> HandTrackingSnapshot.Hand? {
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

        guard let wrist = points["wrist"], confidenceCount >= 8 else { return nil }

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

        let validX = points.values.map(\.x)
        let handWidthPixels = max(1.0, (validX.max()! - validX.min()!) * imageWidth)
        let fx = max(1, intrinsics.columns.0.x)
        // Average adult palm/hand width is used only as a monocular fallback.
        let fallbackDepth = min(0.85, max(0.18, fx * 0.085 / handWidthPixels))
        let hasDepth = depthMap != nil

        var points3D: [String: SIMD3<Float>] = [:]
        var depthSum: Float = 0
        var depthCount: Float = 0

        if let depthMap {
            CVPixelBufferLockBaseAddress(depthMap, .readOnly)
            defer { CVPixelBufferUnlockBaseAddress(depthMap, .readOnly) }
        }

        for (name, point) in points {
            let depth = sampleDepth(
                depthMap,
                point: point,
                imageWidth: imageWidth,
                imageHeight: imageHeight
            ) ?? fallbackDepth

            let u = point.x * imageWidth
            let v = (1 - point.y) * imageHeight
            let cx = intrinsics.columns.2.x
            let cy = intrinsics.columns.2.y
            let fy = max(1, intrinsics.columns.1.y)
            var z = SIMD3<Float>(
                (u - cx) * depth / fx,
                -(v - cy) * depth / fy,
                -depth
            )

            // Monocular fallback: model a small amount of finger flexion
            // toward the palm so the rendered fingers are not a flat decal.
            if !hasDepth {
                let finger: String? = ["thumbTip", "indexTip", "middleTip", "ringTip", "littleTip"].first {
                    name == $0
                }
                if let finger, let curlValue = curls[String(finger.dropLast(3))] {
                    z.z += curlValue * 0.025
                }
            }
            points3D[name] = z
            depthSum += depth
            depthCount += 1
        }

        // Build the exact 26-joint layout expected by ALVR:
        // palm (1), thumb (5), then four fingers with 5 joints each.
        guard
            let wrist3D = points3D["wrist"],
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

        let palm = (wrist3D + indexMCP + middleMCP + ringMCP + littleMCP) / 5
        let thumbMetacarpal = wrist3D + (thumbCMC - wrist3D) * 0.55
        let indexMetacarpal = wrist3D + (indexMCP - wrist3D) * 0.55
        let middleMetacarpal = wrist3D + (middleMCP - wrist3D) * 0.62
        let ringMetacarpal = wrist3D + (ringMCP - wrist3D) * 0.62
        let littleMetacarpal = wrist3D + (littleMCP - wrist3D) * 0.55

        points3D["palm"] = palm
        points3D["thumbMetacarpal"] = thumbMetacarpal
        points3D["indexMetacarpal"] = indexMetacarpal
        points3D["middleMetacarpal"] = middleMetacarpal
        points3D["ringMetacarpal"] = ringMetacarpal
        points3D["littleMetacarpal"] = littleMetacarpal

        let alvrSkeleton: [SIMD3<Float>] = [
            palm,
            thumbMetacarpal, thumbCMC, thumbMP, thumbIP, thumbTip,
            indexMetacarpal, indexMCP, indexPIP, indexDIP, indexTip,
            middleMetacarpal, middleMCP, middlePIP, middleDIP, middleTip,
            ringMetacarpal, ringMCP, ringPIP, ringDIP, ringTip,
            littleMetacarpal, littleMCP, littlePIP, littleDIP, littleTip
        ]

        return HandTrackingSnapshot.Hand(
            chirality: side,
            joints: points,
            joints3D: points3D,
            alvrSkeleton: alvrSkeleton,
            fingerCurl: curls,
            confidence: confidenceTotal / confidenceCount,
            estimatedDepth: depthCount > 0 ? depthSum / depthCount : fallbackDepth,
            usedSceneDepth: hasDepth
        )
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
        let row = baseAddress.advanced(by: y * CVPixelBufferGetBytesPerRow(depthMap))
            .assumingMemoryBound(to: Float32.self)
        let value = row[x]
        return value.isFinite && value > 0.08 && value < 3.0 ? value : nil
    }

    /// 0 = extended, 1 = curled. Degenerate vectors are rejected safely.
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
