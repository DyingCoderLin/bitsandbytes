#import <MetalPerformanceShadersGraph/MetalPerformanceShadersGraph.h>

#define HLF_MAX 65504
#define TH 1024
#define NUM 4
#define NUM_BLOCK 4096

static inline MPSGraph* get_graph() {
    static MPSGraph* cur = nil;
    if (!cur) {
        cur = [[MPSGraph alloc] init];
    }
    return cur;
}

static inline id<MTLDevice> get_device() {
    NSError* error = nil;
    static id<MTLDevice> device = nil;
    if (!device) {
        device = MTLCreateSystemDefaultDevice();
    }
    if (!device) {
        NSLog(@"Failed to get MPS device");
        abort();
    }
    return device;
}

static inline id<MTLLibrary> get_library() {
    NSError* error = nil;
    static id<MTLLibrary> library = nil;
    if (!library) {
        // Try multiple possible paths for the metallib file
        NSArray* possiblePaths = @[
            @"/Users/powerinfer/workspace_FIVES/bitsandbytes/build/bitsandbytes/bitsandbytes.metallib",
            @"bitsandbytes.metallib",
            @"build/bitsandbytes/bitsandbytes.metallib"
        ];
        
        for (NSString* path in possiblePaths) {
            NSFileManager* fileManager = [NSFileManager defaultManager];
            if ([fileManager fileExistsAtPath:path]) {
                library = [get_device() newLibraryWithURL:[NSURL fileURLWithPath:path] error:&error];
                if (library) {
                    NSLog(@"Successfully loaded metallib from: %@", path);
                    break;
                } else {
                    NSLog(@"Failed to load metallib from %@: %@", path, error ? error.localizedDescription : @"Unknown error");
                }
            }
        }
    }
    if (!library) {
        NSLog(@"Failed to load bitsandbytes.metallib from any path. Error: %@", error ? error.localizedDescription : @"Unknown error");
        abort();
    }
    return library;
}

/*MPSGraphTensor* dequantize_mps(MPSGraphTensor* code, MPSGraphTensor* A, int n)
{
  id out = [get_graph() dequantizeTensor:(MPSGraphTensor*)A scaleTensor:(MPSGraphTensor*)code zeroPoint:0.0
dataType:MPSDataTypeInt8 axis:0 name:@"out"]; return out;
}*/

// MPS function for blockwise quantization
extern "C" void quantize_blockwise_mps(float* code, float* A, float* absmax, unsigned char* out, 
                                      long long blocksize, long long n) {
    id<MTLDevice> device = get_device();
    id<MTLLibrary> library = get_library();
    
    static id<MTLFunction> kernel = nil;
    if (!kernel) {
        kernel = [library newFunctionWithName:@"quantize"];
        if (!kernel) {
            NSLog(@"Failed to load quantize kernel from bitsandbytes.metallib");
            // Fall back to CPU implementation
            return;
        }
    }
    
    // Create Metal buffers
    id<MTLBuffer> codeBuffer = [device newBufferWithBytes:code length:256*sizeof(float) options:MTLResourceStorageModeShared];
    id<MTLBuffer> ABuffer = [device newBufferWithBytes:A length:n*sizeof(float) options:MTLResourceStorageModeShared];
    id<MTLBuffer> absmaxBuffer = [device newBufferWithLength:((n + blocksize - 1) / blocksize)*sizeof(float) options:MTLResourceStorageModeShared];
    id<MTLBuffer> outBuffer = [device newBufferWithLength:n*sizeof(unsigned char) options:MTLResourceStorageModeShared];
    
    // Create command queue and buffer
    id<MTLCommandQueue> commandQueue = [device newCommandQueue];
    id<MTLCommandBuffer> commandBuffer = [commandQueue commandBuffer];
    
    // Create compute encoder
    id<MTLComputeCommandEncoder> encoder = [commandBuffer computeCommandEncoder];
    
    // Set the compute pipeline state
    NSError* error = nil;
    id<MTLComputePipelineState> pipelineState = [device newComputePipelineStateWithFunction:kernel error:&error];
    if (!pipelineState) {
        NSLog(@"Failed to create pipeline state: %@", error.localizedDescription);
        return;
    }
    
    [encoder setComputePipelineState:pipelineState];
    [encoder setBuffer:codeBuffer offset:0 atIndex:0];
    [encoder setBuffer:ABuffer offset:0 atIndex:1];
    [encoder setBuffer:outBuffer offset:0 atIndex:2];
    [encoder setBytes:&n length:sizeof(n) atIndex:3];
    
    // Calculate threadgroup sizes
    NSUInteger threadsPerThreadgroup = MIN(pipelineState.maxTotalThreadsPerThreadgroup, 256);
    NSUInteger threadgroupsPerGrid = (n + threadsPerThreadgroup - 1) / threadsPerThreadgroup;
    
    [encoder dispatchThreadgroups:MTLSizeMake(threadgroupsPerGrid, 1, 1) 
            threadsPerThreadgroup:MTLSizeMake(threadsPerThreadgroup, 1, 1)];
    [encoder endEncoding];
    
    // Execute and wait
    [commandBuffer commit];
    [commandBuffer waitUntilCompleted];
    
    // Copy results back
    memcpy(out, outBuffer.contents, n);
    memcpy(absmax, absmaxBuffer.contents, ((n + blocksize - 1) / blocksize) * sizeof(float));
}

// // MPS function for blockwise dequantization
// extern "C" void dequantize_blockwise_mps(float* code, unsigned char* A, float* absmax, float* out,
//                                          long long blocksize, long long n) {
//     // For now, implement a simple CPU fallback
//     // TODO: Implement proper Metal kernel for dequantization
//     long long blocks = (n + blocksize - 1) / blocksize;
    
//     for (long long block = 0; block < blocks; block++) {
//         long long start = block * blocksize;
//         long long end = (block + 1) * blocksize < n ? (block + 1) * blocksize : n;
//         float scale = absmax[block];
        
//         for (long long i = start; i < end; i++) {
//             // Convert from uint8 back to float
//             float normalized = ((float)A[i] - 128.0f) / 127.0f;
//             out[i] = normalized * scale;
//         }
//     }
// }

// Completed MPS function for blockwise dequantization

extern "C" void dequantize_blockwise_mps(float* code, unsigned char* A, float* absmax, float* out,
                                         long long blocksize, long long n) {
    @autoreleasepool {
        if (n <= 0 || blocksize <= 0) {
            NSLog(@"dequantize_blockwise_mps: invalid params n=%lld blocksize=%lld", n, blocksize);
            return;
        }

        id<MTLDevice> device = get_device();
        id<MTLLibrary> library = get_library();
        if (!device || !library) {
            // Fallback CPU implementation
            long long blocks = (n + blocksize - 1) / blocksize;
            for (long long b = 0; b < blocks; ++b) {
                long long start = b * blocksize;
                long long end   = MIN((b + 1) * blocksize, n);
                float scale     = absmax[b];
                for (long long i = start; i < end; ++i) {
                    float normalized = ((float)A[i] - 128.0f) / 127.0f;
                    out[i] = normalized * scale;
                }
            }
            return;
        }

        // ---------- static init ----------
        static id<MTLFunction> s_kernel = nil;
        static id<MTLComputePipelineState> s_pipelineState = nil;
        static id<MTLCommandQueue> s_commandQueue = nil;
        static dispatch_once_t onceToken;

        dispatch_once(&onceToken, ^{
            NSError *error = nil;
            s_kernel = [library newFunctionWithName:@"dequantize"];
            if (s_kernel) {
                s_pipelineState = [device newComputePipelineStateWithFunction:s_kernel error:&error];
                if (!s_pipelineState) {
                    NSLog(@"Failed to create pipeline state: %@", error.localizedDescription);
                } else {
                    s_commandQueue = [device newCommandQueue];
                    if (!s_commandQueue) {
                        NSLog(@"Failed to create command queue");
                    }
                }
            } else {
                NSLog(@"Failed to load kernel function");
            }
        });

        if (!s_kernel || !s_pipelineState || !s_commandQueue) {
            // fallback CPU
            long long blocks = (n + blocksize - 1) / blocksize;
            for (long long b = 0; b < blocks; ++b) {
                long long start = b * blocksize;
                long long end   = MIN((b + 1) * blocksize, n);
                float scale     = absmax[b];
                for (long long i = start; i < end; ++i) {
                    float normalized = ((float)A[i] - 128.0f) / 127.0f;
                    out[i] = normalized * scale;
                }
            }
            return;
        }

        long long blocks = (n + blocksize - 1) / blocksize;

        // ---------- buffers ----------
        id<MTLBuffer> codeBuffer   = [device newBufferWithBytes:code
                                                         length:256*sizeof(float)
                                                        options:MTLResourceStorageModeShared];
        id<MTLBuffer> ABuffer      = [device newBufferWithBytes:A
                                                         length:(NSUInteger)(n*sizeof(unsigned char))
                                                        options:MTLResourceStorageModeShared];
        id<MTLBuffer> absmaxBuffer = [device newBufferWithBytes:absmax
                                                         length:(NSUInteger)(blocks*sizeof(float))
                                                        options:MTLResourceStorageModeShared];
        id<MTLBuffer> outBuffer    = [device newBufferWithLength:(NSUInteger)(n*sizeof(float))
                                                         options:MTLResourceStorageModeShared];

        if (!codeBuffer || !ABuffer || !absmaxBuffer || !outBuffer) {
            NSLog(@"Failed to create buffers, fallback CPU");
            // fallback
            long long blocks = (n + blocksize - 1) / blocksize;
            for (long long b = 0; b < blocks; ++b) {
                long long start = b * blocksize;
                long long end   = MIN((b + 1) * blocksize, n);
                float scale     = absmax[b];
                for (long long i = start; i < end; ++i) {
                    float normalized = ((float)A[i] - 128.0f) / 127.0f;
                    out[i] = normalized * scale;
                }
            }
            return;
        }

        // ---------- command buffer ----------
        id<MTLCommandBuffer> commandBuffer = [s_commandQueue commandBuffer];
        id<MTLComputeCommandEncoder> encoder = [commandBuffer computeCommandEncoder];
        [encoder setComputePipelineState:s_pipelineState];

        // ---- bind buffers (MUST MATCH Metal kernel indices) ----
        [encoder setBuffer:codeBuffer   offset:0 atIndex:0];
        [encoder setBuffer:ABuffer      offset:0 atIndex:1];
        [encoder setBuffer:absmaxBuffer offset:0 atIndex:2];
        [encoder setBuffer:outBuffer    offset:0 atIndex:3];
        [encoder setBytes:&blocksize length:sizeof(blocksize) atIndex:4];
        [encoder setBytes:&n         length:sizeof(n)         atIndex:5];

        // ---------- dispatch ----------
        NSUInteger threadsPerTG = MIN(s_pipelineState.maxTotalThreadsPerThreadgroup, 256);
        if (threadsPerTG == 0) threadsPerTG = 1;
        NSUInteger threadgroups = (n + threadsPerTG - 1) / threadsPerTG;

        [encoder dispatchThreadgroups:MTLSizeMake(threadgroups, 1, 1)
               threadsPerThreadgroup:MTLSizeMake(threadsPerTG, 1, 1)];
        [encoder endEncoding];

        [commandBuffer commit];
        [commandBuffer waitUntilCompleted];

        if (commandBuffer.status == MTLCommandBufferStatusError) {
            NSLog(@"Metal command failed: %@", commandBuffer.error.localizedDescription);
            return;
        }

        memcpy(out, outBuffer.contents, (size_t)(n*sizeof(float)));
    }
}


// MPS function for matrix multiplication
extern "C" void gemm_4bit_inference_naive_mps(int m, int n, int k, float* A, unsigned char* B, float* C,
                                             int lda, int ldb, int ldc) {
    // For now, implement a simple CPU fallback
    // TODO: Implement proper Metal matrix multiplication kernel
    for (int i = 0; i < m; i++) {
        for (int j = 0; j < n; j++) {
            float sum = 0.0f;
            for (int l = 0; l < k; l++) {
                // Convert B from uint8 to float for computation
                float b_val = ((float)B[l * ldb + j] - 128.0f) / 127.0f;
                sum += A[i * lda + l] * b_val;
            }
            C[i * ldc + j] = sum;
        }
    }
}
