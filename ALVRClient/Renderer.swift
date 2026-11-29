//
//  Renderer.swift
//  ALVRClient
//
//  Created by Viktor Varenik on 23.02.2024.
//

import SwiftUI
import VideoToolbox
import MetalKit
import CoreMotion
import Spatial
import ARKit
import simd

// TODO: Move to inside Renderer
let globalPixelFormat: MTLPixelFormat = .bgra8Unorm_srgb

final class Renderer {
    struct QueuedFrame {
        let imageBuffer: CVImageBuffer
        let timestamp: UInt64
        let viewParams: [AlvrViewParams]
    }
    
    static var shared: Renderer? = nil
    
    private let metalDevice: MTLDevice
    private let metalCommandQueue: MTLCommandQueue
    
    let inFlightSemaphore = DispatchSemaphore(value: 3)
    
    var deviceAnchorsLock = NSObject()
    var deviceAnchorsQueue = [UInt64]()
    var deviceAnchorsDictionary = [UInt64: simd_float4x4]()
    var metalTextureCache: CVMetalTextureCache!
    var videoFramePipelineState: MTLRenderPipelineState!
    private var handRenderPipelineState: MTLRenderPipelineState?
    var lastIpd: Float = -1
    
    var frameQueueLock = NSObject()
    
    var frameQueue = [QueuedFrame]()
    var frameQueueLastTimestamp: UInt64 = 0
    var frameQueueLastImageBuffer: CVImageBuffer? = nil
    var lastQueuedFrame: QueuedFrame? = nil
    var lastRequestedTimestamp: UInt64 = 0
    var lastSubmittedTimestamp: UInt64 = 0
    
    var framesRendered: Int = 0
    var framesSinceLastIDR: Int = 0
    var framesSinceLastDecode: Int = 0
    
    var vtDecompressionSession: VTDecompressionSession? = nil
    var videoFormat: CMFormatDescription? = nil
    
    var lastFps: Int = 0
    var currentFps: Int = 0
    var lastFpsUpdateTime: Int64 = 0
    
    init(metalDevice: MTLDevice) {
        guard let metalCommandQueue = metalDevice.makeCommandQueue() else { fatalError("Can't create command queue.") }
        
        self.metalDevice = metalDevice
        self.metalCommandQueue = metalCommandQueue
        
        if CVMetalTextureCacheCreate(nil, nil, metalDevice, nil, &metalTextureCache) != 0 {
            fatalError("CVMetalTextureCacheCreate")
        }
        handRenderPipelineState = try? Renderer.buildHandRenderPipelineWithDevice(device: metalDevice)
    }
    
    func draw(drawable: CAMetalDrawable, renderPassDescriptor: MTLRenderPassDescriptor) {
        let commandBuffer = metalCommandQueue.makeCommandBuffer()!
        
        framesRendered += 1
        
        var queuedFrame: QueuedFrame? = nil
        if true {
            let startPollTime = CACurrentMediaTime()
            while true {
                sched_yield()
                objc_sync_enter(frameQueueLock)
                queuedFrame = frameQueue.count > 0 ? frameQueue.removeFirst() : nil
                objc_sync_exit(frameQueueLock)
                if queuedFrame != nil {
                    break
                }
                
                // Recycle old frame with old timestamp/anchor (visionOS doesn't do timewarp for us?)
                if lastQueuedFrame != nil {
                    queuedFrame = lastQueuedFrame
                    break
                }
                
                if CACurrentMediaTime() - startPollTime > 0.002 {
                    break
                }
            }
        }
        
        if queuedFrame != nil && lastSubmittedTimestamp != queuedFrame!.timestamp {
            alvr_report_compositor_start(queuedFrame!.timestamp)
        }
        
        if queuedFrame != nil {
            objc_sync_enter(frameQueueLock)
            framesSinceLastDecode += 1
            objc_sync_exit(frameQueueLock)
            
            let vsyncTime = 1.0 / 60
            let vsyncTimeNs = UInt64(vsyncTime * Double(NSEC_PER_SEC))
            // let framePreviouslyPredictedPose = queuedFrame != nil ? lookupDeviceAnchorFor(timestamp: queuedFrame!.timestamp) : nil
            
            let semaphore = inFlightSemaphore
            commandBuffer.addCompletedHandler { (_ commandBuffer)-> Swift.Void in
                if queuedFrame != nil && self.lastSubmittedTimestamp != queuedFrame?.timestamp {
                    let currentTimeNs = UInt64(CACurrentMediaTime() * Double(NSEC_PER_SEC))
                    // print("Finished:", queuedFrame!.timestamp)
                    alvr_report_submit(queuedFrame!.timestamp, vsyncTimeNs &- currentTimeNs)
                    self.lastSubmittedTimestamp = queuedFrame!.timestamp
                }
                semaphore.signal()
            }
            
            renderStreamingFrame(renderPassDescriptor: renderPassDescriptor, commandBuffer: commandBuffer, drawable: drawable, queuedFrame: queuedFrame!)
            renderHandMeshes(renderPassDescriptor: renderPassDescriptor, commandBuffer: commandBuffer)
            
            commandBuffer.present(drawable)
            commandBuffer.commit()
        }
    }
    
    func updateStreamingState(isStarted: Bool) {
        if isStarted {
            videoFramePipelineState = try! Renderer.buildRenderPipelineWithDevice(device: metalDevice)
            framesSinceLastIDR = 0
            framesSinceLastDecode = 0
            
            lastIpd = 0.063 // What is it
        } else {
            vtDecompressionSession = nil
            videoFormat = nil
            lastRequestedTimestamp = 0
            lastSubmittedTimestamp = 0
            framesRendered = 0
            framesSinceLastIDR = 0
            framesSinceLastDecode = 0
            timeLastAlvrEvent = CACurrentMediaTime()
            timeLastFrameSent = CACurrentMediaTime()
            
            lastIpd = -1
        }
    }
    
    var timeLastSentPeriodicUpdatedValues: Double = 0.0
        var timeLastSentMdnsBroadcast: Double = 0.0
        var timeLastAlvrEvent: Double = 0.0
        var timeLastFrameGot: Double = 0.0
        var timeLastFrameSent: Double = 0.0
        var timeLastFrameDecoded: Double = 0.0
        var numberOfEventThreadRestarts: Int = 0
    
    var stutterSampleStart = 0.0
        var stutterEventsCounted = 0
        var lastStutterTime = 0.0
        var awdlAlertPresented = false
        var audioIsOff = false
    
    var renderStarted = false
    
    func setIsStarted(isStarted: Bool) {
        self.renderStarted = isStarted
    }
    
    // Poll for NALs and and, when decoded, add them to the frameQueue
        func handleNals() {
            timeLastFrameGot = CACurrentMediaTime()
            
            // Prevent NAL buildup
            if !renderStarted {
                VideoHandler.abandonAllPendingNals()
                return
            }
            
            while renderStarted {
                guard let (timestamp, viewParams, nal) = VideoHandler.pollNal() else {
                    break
                }
                
                objc_sync_enter(frameQueueLock)
                framesSinceLastIDR += 1

                // If we're receiving NALs timestamped from >400ms ago, stop decoding them
                // to prevent a cascade of needless decoding lag
                let ns_diff_from_last_req_ts = lastRequestedTimestamp > timestamp ? lastRequestedTimestamp &- timestamp : 0
                let lagSpiked = (ns_diff_from_last_req_ts > 1000*1000*600 && framesSinceLastIDR > 90*2)
                
                if CACurrentMediaTime() - stutterSampleStart >= 60.0 {
                    print("Stuttter events in the last minute:", stutterEventsCounted)
                    stutterSampleStart = CACurrentMediaTime()
                    
                    if stutterEventsCounted >= 50 {
                        print("AWDL detected!")
//                        if ALVRClientApp.gStore.settings.dontShowAWDLAlertAgain {
//                            print("User doesn't want to see the alert.")
//                        }
//                        else {
//                            DispatchQueue.main.async {
//                                if self.awdlAlertPresented {
//                                    return
//                                }
//                                self.awdlAlertPresented = true
//                                
//                                // Not super kosher but I don't see another way.
//                                // ALVRClientApp.shared.openWindow(id: "AWDLAlert")
//                            }
//                        }
                    }
                    
                    stutterEventsCounted = 0
                }
                if ns_diff_from_last_req_ts > 1000*1000*40 {
                    if (CACurrentMediaTime() - lastStutterTime > 0.25 && CACurrentMediaTime() - lastStutterTime < 10.0) || ns_diff_from_last_req_ts > 1000*1000*100 {
                        stutterEventsCounted += 1
                        //print(ns_diff_from_last_req_ts, CACurrentMediaTime() - lastStutterTime)
                    }
                    lastStutterTime = CACurrentMediaTime()
                }
                // TODO: adjustable framerate
                // TODO: maybe also call this if we fail to decode for too long.
                if lastRequestedTimestamp != 0 && (lagSpiked || framesSinceLastDecode > 90*2) {
                    objc_sync_exit(frameQueueLock)

                    print("Handle spike!", framesSinceLastDecode, framesSinceLastIDR, ns_diff_from_last_req_ts)

                    // We have to request an IDR to resume the video feed
                    VideoHandler.abandonAllPendingNals()
                    alvr_request_idr()
                    framesSinceLastIDR = 0
                    framesSinceLastDecode = 0

                    continue
                }
                objc_sync_exit(frameQueueLock)
                
                let startedDecodeTime = CACurrentMediaTime()

                if let vtDecompressionSession = vtDecompressionSession {
                    VideoHandler.feedVideoIntoDecoder(decompressionSession: vtDecompressionSession, nals: nal, timestamp: timestamp, videoFormat: videoFormat!) { [self] imageBuffer in
                        guard let imageBuffer = imageBuffer else {
                            return
                        }
                        
                        if (CACurrentMediaTime() - startedDecodeTime > Double(50*MSEC_PER_SEC)) {
                            objc_sync_enter(frameQueueLock)

                            print("Handle decode overrun!", CACurrentMediaTime() - startedDecodeTime, framesSinceLastDecode, framesSinceLastIDR, ns_diff_from_last_req_ts)

                            // We have to request an IDR to resume the video feed
                            VideoHandler.abandonAllPendingNals()
                            alvr_request_idr()
                            framesSinceLastIDR = 0
                            framesSinceLastDecode = 0
                            objc_sync_exit(frameQueueLock)

                            return
                        }
                        
                        //print(timestamp, (CACurrentMediaTime() - timeLastFrameDecoded) * 1000.0)
                        timeLastFrameDecoded = CACurrentMediaTime()

                        //let imageBufferPtr = Unmanaged.passUnretained(imageBuffer).toOpaque()
                        //print("finish decode: \(timestamp), \(imageBufferPtr), \(nal_type)")

                        objc_sync_enter(frameQueueLock)
                        framesSinceLastDecode = 0
                        if frameQueueLastTimestamp != timestamp || true
                        {
                            alvr_report_frame_decoded(timestamp)

                            // TODO: For some reason, really low frame rates seem to decode the wrong image for a split second?
                            // But for whatever reason this is fine at high FPS.
                            // From what I've read online, the only way to know if an H264 frame has actually completed is if
                            // the next frame is starting, so keep this around for now just in case.
                            if frameQueueLastImageBuffer != nil {
                                //frameQueue.append(QueuedFrame(imageBuffer: frameQueueLastImageBuffer!, timestamp: frameQueueLastTimestamp))
                                frameQueue.append(QueuedFrame(imageBuffer: imageBuffer, timestamp: timestamp, viewParams: viewParams))
                            }
                            else {
                                frameQueue.append(QueuedFrame(imageBuffer: imageBuffer, timestamp: timestamp, viewParams: viewParams))
                            }
                            if frameQueue.count > 3 {
                                frameQueue.removeFirst()
                            }


                            frameQueueLastTimestamp = timestamp
                            frameQueueLastImageBuffer = imageBuffer
                            timeLastFrameSent = CACurrentMediaTime()
                        }

                        // Pull the very last imageBuffer for a given timestamp
                        if frameQueueLastTimestamp == timestamp {
                            frameQueueLastImageBuffer = imageBuffer
                        }

                        objc_sync_exit(frameQueueLock)
                    }
                } else {
                    alvr_report_frame_decoded(timestamp)
                    alvr_report_compositor_start(timestamp)
                    alvr_report_submit(timestamp, 0)
                }
            }
        }
    
    func createDecoder() {
        // Don't reinstantiate the decoder if it's already created.
        // TODO: Switching from H264 -> HEVC at runtime?
        if vtDecompressionSession != nil {
            handleNals()
            return
        }
        
        while true {
            guard let (_, _, nal) = VideoHandler.pollNal() else {
                fatalError("create decoder: failed to poll nal?!")
                break
            }
            //print(nal.count, timestamp)
            NSLog("%@", nal as NSData)
            let val = (nal[4] & 0x7E) >> 1
            print("NAL type of \(val)")
            if (nal[3] == 0x01 && nal[4] & 0x1f == H264_NAL_TYPE_SPS) || (nal[2] == 0x01 && nal[3] & 0x1f == H264_NAL_TYPE_SPS) {
                // here we go!
                (vtDecompressionSession, videoFormat) = VideoHandler.createVideoDecoder(initialNals: nal, codec: H264_NAL_TYPE_SPS)
                break
            } else if (nal[3] == 0x01 && (nal[4] & 0x7E) >> 1 == HEVC_NAL_TYPE_VPS) || (nal[2] == 0x01 && (nal[3] & 0x7E) >> 1 == HEVC_NAL_TYPE_VPS) {
                // The NAL unit type is 32 (VPS)
                (vtDecompressionSession, videoFormat) = VideoHandler.createVideoDecoder(initialNals: nal, codec: HEVC_NAL_TYPE_VPS)
                break
            }
        }
    }
    
    func updateFrameStats() {
        if Int64.getCurrentMillis() - lastFpsUpdateTime > 1000 {
            lastFpsUpdateTime = Int64.getCurrentMillis()
            
            lastFps = currentFps
            currentFps = 0
            
            print("FPS: \(lastFps)")
        }
        
        currentFps += 1
    }
    
    func updateFrame() {
        if !renderStarted {
            renderStarted = true
        }
        
        handleNals()
//        while true {
//            guard let (nal, timestamp) = VideoHandler.pollNal() else {
//                break
//            }
//            
//            framesSinceLastIDR += 1
//            
//            // Don't submit NALs for decoding if we have already decoded a later frame
//            objc_sync_enter(frameQueueLock)
//            if timestamp < frameQueueLastTimestamp {
//                //print("Skip:", timestamp, frameQueueLastTimestamp)
//                //objc_sync_exit(frameQueueLock)
//                //break
//            }
//            
//            // If we're receiving NALs timestamped from >400ms ago, stop decoding them
//            // to prevent a cascade of needless decoding lag
//            let ns_diff_from_last_req_ts = lastRequestedTimestamp > timestamp ? lastRequestedTimestamp &- timestamp : 0
//            let lagSpiked = (ns_diff_from_last_req_ts > 1000*1000*600 && framesSinceLastIDR > 90*2)
//            // TODO: adjustable framerate
//            // TODO: maybe also call this if we fail to decode for too long.
//            if lastRequestedTimestamp != 0 && (lagSpiked || framesSinceLastDecode > 90*2) {
//                objc_sync_exit(frameQueueLock)
//                                    
//                print("Handle spike!", framesSinceLastDecode, framesSinceLastIDR, ns_diff_from_last_req_ts)
//                                    
//                // We have to request an IDR to resume the video feed
//                VideoHandler.abandonAllPendingNals()
//                alvr_request_idr()
//                framesSinceLastIDR = 0
//                framesSinceLastDecode = 0
//                                    
//                continue
//            }
//            objc_sync_exit(frameQueueLock)
//            
//            if let vtDecompressionSession = vtDecompressionSession {
//                VideoHandler.feedVideoIntoDecoder(decompressionSession: vtDecompressionSession, nals: nal, timestamp: timestamp, videoFormat: videoFormat!) { [weak self] imageBuffer in
//                    guard let imageBuffer = imageBuffer else {
//                        return
//                    }
//                    
//                    self?.processFrame(imageBuffer: imageBuffer)
//                    self?.updateFrameStats()
//                }
//            } else {
//                print("WARN: vtDecompressionSession is nil!")
//                // TODO(zhuowei): hax
//                // OR NOT? (kotleni)
//                alvr_report_frame_decoded(timestamp)
//                alvr_report_compositor_start(timestamp)
//                alvr_report_submit(timestamp, 0)
//            }
//        }
    }
    
    func processFrame(imageBuffer: CVImageBuffer) {
        //let timestamp = mach_absolute_time()
        
//        objc_sync_enter(frameQueueLock)
//        framesSinceLastDecode = 0
//        if frameQueueLastTimestamp != timestamp
//        {
//            // TODO: For some reason, really low frame rates seem to decode the wrong image for a split second?
//            // But for whatever reason this is fine at high FPS.
//            // From what I've read online, the only way to know if an H264 frame has actually completed is if
//            // the next frame is starting, so keep this around for now just in case.
//            if frameQueueLastImageBuffer != nil {
//                frameQueue.append(QueuedFrame(imageBuffer: frameQueueLastImageBuffer!, timestamp: frameQueueLastTimestamp))
//                //frameQueue.append(QueuedFrame(imageBuffer: imageBuffer, timestamp: timestamp))
//            }
//            else {
//                frameQueue.append(QueuedFrame(imageBuffer: imageBuffer, timestamp: timestamp))
//            }
//            if frameQueue.count > 2 {
//                frameQueue.removeFirst()
//            }
//            
//            //print("queue: \(frameQueueLastTimestamp) -> \(timestamp), \(test)")
//            
//            frameQueueLastTimestamp = timestamp
//            frameQueueLastImageBuffer = imageBuffer
//        }
        
        // Pull the very last imageBuffer for a given timestamp
//        if frameQueueLastTimestamp == timestamp {
//             frameQueueLastImageBuffer = imageBuffer
//        }
//        
//        objc_sync_exit(frameQueueLock)
    }
    
    func renderStreamingFrame(renderPassDescriptor: MTLRenderPassDescriptor, commandBuffer: MTLCommandBuffer, drawable: CAMetalDrawable, queuedFrame: QueuedFrame) {
        guard let renderEncoder = commandBuffer.makeRenderCommandEncoder(descriptor: renderPassDescriptor) else {
            fatalError("Failed to create render encoder")
        }
        
        renderEncoder.label = "Primary Render Encoder"
        renderEncoder.pushDebugGroup("Draw Box")
        renderEncoder.setRenderPipelineState(videoFramePipelineState)
        
        let pixelBuffer = queuedFrame.imageBuffer
        
        for i in 0...1 {
            var textureOut: CVMetalTexture! = nil
            var err: OSStatus = 0
            let width = CVPixelBufferGetWidth(pixelBuffer)
            let height = CVPixelBufferGetHeight(pixelBuffer)
            if i == 0 {
                err = CVMetalTextureCacheCreateTextureFromImage(
                    nil, metalTextureCache, pixelBuffer, nil, .r8Unorm,
                    width, height, 0, &textureOut);
            } else {
                err = CVMetalTextureCacheCreateTextureFromImage(
                    nil, metalTextureCache, pixelBuffer, nil, .rg8Unorm,
                    width/2, height/2, 1, &textureOut);
            }
            if err != 0 {
                fatalError("CVMetalTextureCacheCreateTextureFromImage \(err)")
            }
            guard let metalTexture = CVMetalTextureGetTexture(textureOut) else {
                fatalError("CVMetalTextureCacheCreateTextureFromImage")
            }
            
            renderEncoder.setFragmentTexture(metalTexture, index: i)
        }
        
        renderEncoder.drawPrimitives(type: .triangleStrip, vertexStart: 0, vertexCount: 4, instanceCount: 1)
        renderEncoder.popDebugGroup()
        renderEncoder.endEncoding()
    }
    

    /// Draw a solid, stereo hand mesh over the decoded ALVR frame.
    /// The mesh uses the 3D camera-space estimate for per-eye parallax and
    /// the detected landmarks for its projected joint layout.
    private func renderHandMeshes(renderPassDescriptor: MTLRenderPassDescriptor, commandBuffer: MTLCommandBuffer) {
        guard let pipeline = handRenderPipelineState else { return }
        let snapshot = HandTrackingManager.shared.snapshot()
        let vertices = HandMeshRenderer.makeVertices(snapshot: snapshot)
        guard !vertices.isEmpty else { return }

        let buffer: MTLBuffer? = vertices.withUnsafeBufferPointer { pointer in
            guard let baseAddress = pointer.baseAddress else { return nil }
            return metalDevice.makeBuffer(
                bytes: baseAddress,
                length: pointer.count * MemoryLayout<HandMeshVertex>.stride,
                options: .storageModeShared
            )
        }
        guard let vertexBuffer = buffer else { return }

        renderPassDescriptor.colorAttachments[0].loadAction = .load
        renderPassDescriptor.colorAttachments[0].storeAction = .store
        guard let encoder = commandBuffer.makeRenderCommandEncoder(descriptor: renderPassDescriptor) else { return }
        encoder.label = "3D Hand Mesh Overlay"
        encoder.setRenderPipelineState(pipeline)
        encoder.setVertexBuffer(vertexBuffer, offset: 0, index: 0)
        encoder.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: vertices.count)
        encoder.endEncoding()
    }

    private class func buildHandRenderPipelineWithDevice(device: MTLDevice) throws -> MTLRenderPipelineState {
        guard let library = device.makeDefaultLibrary(),
              let vertex = library.makeFunction(name: "handVertex"),
              let fragment = library.makeFunction(name: "handFragment") else {
            throw NSError(domain: "NeoiPhoneVR.HandRenderer", code: 1)
        }

        let descriptor = MTLRenderPipelineDescriptor()
        descriptor.label = "HandMeshPipeline"
        descriptor.vertexFunction = vertex
        descriptor.fragmentFunction = fragment
        descriptor.colorAttachments[0].pixelFormat = globalPixelFormat
        descriptor.colorAttachments[0].isBlendingEnabled = true
        descriptor.colorAttachments[0].sourceRGBBlendFactor = .sourceAlpha
        descriptor.colorAttachments[0].destinationRGBBlendFactor = .oneMinusSourceAlpha
        descriptor.colorAttachments[0].sourceAlphaBlendFactor = .one
        descriptor.colorAttachments[0].destinationAlphaBlendFactor = .oneMinusSourceAlpha
        descriptor.depthAttachmentPixelFormat = .invalid
        return try device.makeRenderPipelineState(descriptor: descriptor)
    }

    /// Build a render state pipeline object
    private class func buildRenderPipelineWithDevice(device: MTLDevice) throws -> MTLRenderPipelineState {
        let library = device.makeDefaultLibrary()

        let vertexFunction = library?.makeFunction(name: "mapTexture")
        let fragmentFunction = library?.makeFunction(name: "displayTexture")

        let pipelineDescriptor = MTLRenderPipelineDescriptor()
        pipelineDescriptor.label = "RenderPipeline"
        pipelineDescriptor.vertexFunction = vertexFunction
        pipelineDescriptor.fragmentFunction = fragmentFunction
        pipelineDescriptor.colorAttachments[0].pixelFormat = globalPixelFormat
        pipelineDescriptor.depthAttachmentPixelFormat = .invalid
            
        return try device.makeRenderPipelineState(descriptor: pipelineDescriptor)
    }
}


private struct HandMeshVertex {
    var position: SIMD2<Float>
    var padding: SIMD2<Float>
    var color: SIMD4<Float>
}

private enum HandMeshRenderer {
    private static let bones: [(String, String)] = [
        ("wrist", "thumbCMC"), ("thumbCMC", "thumbMP"), ("thumbMP", "thumbIP"), ("thumbIP", "thumbTip"),
        ("wrist", "indexMCP"), ("indexMCP", "indexPIP"), ("indexPIP", "indexDIP"), ("indexDIP", "indexTip"),
        ("wrist", "middleMCP"), ("middleMCP", "middlePIP"), ("middlePIP", "middleDIP"), ("middleDIP", "middleTip"),
        ("wrist", "ringMCP"), ("ringMCP", "ringPIP"), ("ringPIP", "ringDIP"), ("ringDIP", "ringTip"),
        ("wrist", "littleMCP"), ("littleMCP", "littlePIP"), ("littlePIP", "littleDIP"), ("littleDIP", "littleTip")
    ]

    static func makeVertices(snapshot: HandTrackingSnapshot) -> [HandMeshVertex] {
        var result: [HandMeshVertex] = []
        let skin = SIMD4<Float>(0.96, 0.68, 0.52, 0.96)
        let palmColor = SIMD4<Float>(0.88, 0.54, 0.40, 0.88)
        let jointColor = SIMD4<Float>(1.0, 0.78, 0.64, 1.0)

        func appendVertex(_ point: SIMD2<Float>, _ color: SIMD4<Float>) {
            result.append(HandMeshVertex(position: point, padding: .zero, color: color))
        }

        func triangle(_ a: SIMD2<Float>, _ b: SIMD2<Float>, _ c: SIMD2<Float>, _ color: SIMD4<Float>) {
            appendVertex(a, color)
            appendVertex(b, color)
            appendVertex(c, color)
        }

        func quad(_ a: SIMD2<Float>, _ b: SIMD2<Float>, width: Float, color: SIMD4<Float>) {
            let delta = b - a
            let length = simd_length(delta)
            guard length > 0.0001 else { return }
            let perpendicular = SIMD2<Float>(-delta.y, delta.x) / length * width
            let a0 = a + perpendicular
            let a1 = a - perpendicular
            let b0 = b + perpendicular
            let b1 = b - perpendicular
            triangle(a0, a1, b0, color)
            triangle(b0, a1, b1, color)
        }

        func circle(_ center: SIMD2<Float>, radius: Float, color: SIMD4<Float>) {
            let segments = 8
            for i in 0..<segments {
                let a0 = Float(i) * 2 * Float.pi / Float(segments)
                let a1 = Float(i + 1) * 2 * Float.pi / Float(segments)
                let p0 = center + SIMD2<Float>(cos(a0), sin(a0)) * radius
                let p1 = center + SIMD2<Float>(cos(a1), sin(a1)) * radius
                triangle(center, p0, p1, color)
            }
        }

        for hand in snapshot.hands where hand.confidence >= 0.25 {
            for eye in 0..<2 {
                let eyeBase: Float = eye == 0 ? -1.0 : 0.0
                let eyeSign: Float = eye == 0 ? 1.0 : -1.0

                func project(_ name: String) -> (SIMD2<Float>, Float)? {
                    guard let point = hand.joints[name] else { return nil }
                    let depth = max(0.18, abs(hand.joints3D[name]?.z ?? -hand.estimatedDepth))
                    let parallax = min(0.045, 0.5 * 0.063 * 0.25 / depth) * eyeSign
                    let x = eyeBase + min(1, max(0, point.x + parallax))
                    let y = point.y * 2 - 1
                    return (SIMD2<Float>(x, y), depth)
                }

                // Palm is a filled, triangulated patch rather than a wireframe.
                if let wrist = project("wrist")?.0,
                   let index = project("indexMCP")?.0,
                   let middle = project("middleMCP")?.0,
                   let ring = project("ringMCP")?.0,
                   let little = project("littleMCP")?.0 {
                    triangle(wrist, index, middle, palmColor)
                    triangle(wrist, middle, ring, palmColor)
                    triangle(wrist, ring, little, palmColor)
                }

                for (start, end) in bones {
                    guard let (a, depthA) = project(start),
                          let (b, depthB) = project(end) else { continue }
                    let depth = (depthA + depthB) * 0.5
                    let thickness = min(0.018, max(0.005, 0.009 * 0.4 / depth))
                    quad(a, b, width: thickness, color: skin)
                }

                for name in hand.joints.keys {
                    guard let (center, depth) = project(name) else { continue }
                    let radius = min(0.025, max(0.006, 0.012 * 0.4 / depth))
                    circle(center, radius: radius, color: jointColor)
                }
            }
        }
        return result
    }
}
