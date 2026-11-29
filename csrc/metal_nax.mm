#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <dispatch/dispatch.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

extern "C" {

typedef struct {
    uint32_t fn_idx;
    uint32_t num_bufs;
    uint32_t buf_indices[16];
    uint32_t grid_x;
    uint32_t grid_y;
    uint32_t grid_z;
    uint32_t tg_x;
    uint32_t tg_y;
    uint32_t tg_z;
    uint32_t params[8];
    uint32_t num_params;
} JacobiMetalDispatch;

struct JacobiMetalProgram {
    id<MTLDevice> device;
    id<MTLCommandQueue> queue;
    id<MTLLibrary> library;
    NSArray<id<MTLComputePipelineState>> *psos;
    NSMutableArray<id<MTLBuffer>> *buffers;
};

static id<MTLDevice> shared_device(void) {
    static dispatch_once_t once;
    static id<MTLDevice> dev = nil;
    dispatch_once(&once, ^{
        dev = MTLCreateSystemDefaultDevice();
    });
    return dev;
}

static id<MTLCommandQueue> shared_queue(void) {
    static dispatch_once_t once;
    static id<MTLCommandQueue> q = nil;
    dispatch_once(&once, ^{
        id<MTLDevice> dev = shared_device();
        if (dev) {
            q = [dev newCommandQueue];
        }
    });
    return q;
}

int jacobi_metal4_available(void) {
    static dispatch_once_t once;
    static int ok = 0;
    dispatch_once(&once, ^{
        const char *disable = getenv("JACOBI_METAL_NAX");
        if (disable && (strcmp(disable, "0") == 0 || strcmp(disable, "false") == 0)) {
            ok = 0;
            return;
        }
        @autoreleasepool {
            id<MTLDevice> dev = shared_device();
            if (!dev) {
                ok = 0;
                return;
            }
            NSString *probe =
                @"#include <metal_stdlib>\n"
                 "#include <metal_tensor>\n"
                 "#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>\n"
                 "using namespace metal;\n"
                 "using namespace mpp::tensor_ops;\n"
                 "kernel void _probe(device float* o [[buffer(0)]]) { o[0] = 1.0f; }\n";
            MTLCompileOptions *opts = [MTLCompileOptions new];
            opts.languageVersion = MTLLanguageVersion4_0;
            NSError *err = nil;
            id<MTLLibrary> lib = [dev newLibraryWithSource:probe options:opts error:&err];
            if (lib) {
                id<MTLFunction> fn = [lib newFunctionWithName:@"_probe"];
                if (fn) {
                    id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:fn error:&err];
                    if (pso) {
                        ok = 1;
                    }
                }
            }
        }
    });
    return ok;
}

void *jacobi_metal_compile(
    const char *msl_src,
    const char *const *fn_names,
    uint32_t num_fns,
    const size_t *buf_sizes,
    uint32_t num_bufs
) {
    @autoreleasepool {
        id<MTLDevice> dev = shared_device();
        id<MTLCommandQueue> q = shared_queue();
        if (!dev || !q) return nullptr;

        MTLCompileOptions *opts = [MTLCompileOptions new];
        opts.languageVersion = MTLLanguageVersion4_0;
        NSError *err = nil;
        NSString *src = [NSString stringWithUTF8String:msl_src];
        id<MTLLibrary> lib = [dev newLibraryWithSource:src options:opts error:&err];
        if (!lib) {
            if (getenv("JACOBI_LOGS")) {
                fprintf(stderr, "jacobi metal4 compile error: %s\n",
                        err ? [[err localizedDescription] UTF8String] : "unknown");
            }
            return nullptr;
        }

        NSMutableArray<id<MTLComputePipelineState>> *psos =
            [NSMutableArray arrayWithCapacity:num_fns];
        for (uint32_t i = 0; i < num_fns; i++) {
            NSString *name = [NSString stringWithUTF8String:fn_names[i]];
            id<MTLFunction> fn = [lib newFunctionWithName:name];
            if (!fn) {
                if (getenv("JACOBI_LOGS")) {
                    fprintf(stderr, "jacobi metal4 missing kernel: %s\n", fn_names[i]);
                }
                return nullptr;
            }
            id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:fn error:&err];
            if (!pso) {
                if (getenv("JACOBI_LOGS")) {
                    fprintf(stderr, "jacobi metal4 pso error (%s): %s\n",
                            fn_names[i], err ? [[err localizedDescription] UTF8String] : "unknown");
                }
                return nullptr;
            }
            [psos addObject:pso];
        }

        NSMutableArray<id<MTLBuffer>> *buffers = [NSMutableArray arrayWithCapacity:num_bufs];
        for (uint32_t i = 0; i < num_bufs; i++) {
            size_t len = buf_sizes[i] > 0 ? buf_sizes[i] : 16;
            id<MTLBuffer> buf = [dev newBufferWithLength:len options:MTLResourceStorageModeShared];
            if (!buf) return nullptr;
            [buffers addObject:buf];
        }

        JacobiMetalProgram *prog = new JacobiMetalProgram();
        prog->device = dev;
        prog->queue = q;
        prog->library = lib;
        prog->psos = psos;
        prog->buffers = buffers;
        return prog;
    }
}

void *jacobi_metal_buf_ptr(void *prog_ptr, uint32_t buf_idx) {
    JacobiMetalProgram *prog = static_cast<JacobiMetalProgram *>(prog_ptr);
    if (!prog || buf_idx >= prog->buffers.count) return nullptr;
    return [prog->buffers[buf_idx] contents];
}

int jacobi_metal_execute(
    void *prog_ptr,
    const JacobiMetalDispatch *ops,
    size_t num_ops
) {
    JacobiMetalProgram *prog = static_cast<JacobiMetalProgram *>(prog_ptr);
    if (!prog) return 0;
    @autoreleasepool {
        if (getenv("JACOBI_METAL_PROFILE")) {
            // Measure GPU time per fn_idx by grouping in a quick diagnostic pass (only when env var is set).
            double fn_ms[256] = {0};
            uint64_t fn_cnt[256] = {0};
            for (size_t i = 0; i < num_ops; i++) {
                const JacobiMetalDispatch &op = ops[i];
                id<MTLCommandBuffer> pcb = [prog->queue commandBuffer];
                id<MTLComputeCommandEncoder> penc = [pcb computeCommandEncoder];
                [penc setComputePipelineState:prog->psos[op.fn_idx]];
                for (uint32_t b = 0; b < op.num_bufs; b++) {
                    [penc setBuffer:prog->buffers[op.buf_indices[b]] offset:0 atIndex:b];
                }
                if (op.num_params > 0) {
                    [penc setBytes:op.params length:op.num_params * sizeof(uint32_t) atIndex:op.num_bufs];
                }
                [penc dispatchThreadgroups:MTLSizeMake(op.grid_x, op.grid_y, op.grid_z)
                     threadsPerThreadgroup:MTLSizeMake(op.tg_x, op.tg_y, op.tg_z)];
                [penc endEncoding];
                [pcb commit];
                [pcb waitUntilCompleted];
                if (op.fn_idx < 256) {
                    fn_ms[op.fn_idx] += (pcb.GPUEndTime - pcb.GPUStartTime) * 1000.0;
                    fn_cnt[op.fn_idx] += 1;
                }
            }
            double tot = 0;
            for (int f = 0; f < 256; f++) {
                if (fn_cnt[f] > 0) {
                    fprintf(stderr, "  fn[%2d]: %4llu calls, %7.2f ms (avg %.1f us)\n",
                            f, fn_cnt[f], fn_ms[f], fn_ms[f] * 1000.0 / fn_cnt[f]);
                    tot += fn_ms[f];
                }
            }
            fprintf(stderr, "  TOTAL GPU kernel time: %.2f ms\n", tot);
            return 1;
        }
        id<MTLCommandBuffer> cb = [prog->queue commandBufferWithUnretainedReferences];
        if (!cb) return 0;
        id<MTLComputeCommandEncoder> enc =
            [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
        if (!enc) return 0;

        // Track written & read buffers since the last barrier so independent dispatches overlap
        // concurrently on the GPU while preserving exact RAW / WAR / WAW dependencies.
        const size_t nbufs = prog->buffers.count;
        uint8_t stack_written[512];
        uint8_t stack_read[512];
        uint8_t *written = nbufs <= 512 ? stack_written : (uint8_t *)calloc(nbufs, 1);
        uint8_t *was_read = nbufs <= 512 ? stack_read : (uint8_t *)calloc(nbufs, 1);
        if (nbufs <= 512) {
            memset(written, 0, nbufs);
            memset(was_read, 0, nbufs);
        }

        uint32_t cur_fn = UINT32_MAX;
        for (size_t i = 0; i < num_ops; i++) {
            const JacobiMetalDispatch &op = ops[i];
            bool need_barrier = false;
            if (op.num_bufs > 0) {
                uint32_t out_b = op.buf_indices[op.num_bufs - 1];
                if (written[out_b] || was_read[out_b]) {
                    need_barrier = true;
                }
                for (uint32_t b = 0; b + 1 < op.num_bufs; b++) {
                    if (written[op.buf_indices[b]]) {
                        need_barrier = true;
                        break;
                    }
                }
            }
            if (need_barrier) {
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                memset(written, 0, nbufs);
                memset(was_read, 0, nbufs);
            }
            if (op.fn_idx != cur_fn) {
                [enc setComputePipelineState:prog->psos[op.fn_idx]];
                cur_fn = op.fn_idx;
            }
            for (uint32_t b = 0; b < op.num_bufs; b++) {
                [enc setBuffer:prog->buffers[op.buf_indices[b]] offset:0 atIndex:b];
            }
            if (op.num_params > 0) {
                [enc setBytes:op.params
                       length:op.num_params * sizeof(uint32_t)
                      atIndex:op.num_bufs];
            }
            [enc dispatchThreadgroups:MTLSizeMake(op.grid_x, op.grid_y, op.grid_z)
                threadsPerThreadgroup:MTLSizeMake(op.tg_x, op.tg_y, op.tg_z)];
            if (op.num_bufs > 0) {
                for (uint32_t b = 0; b + 1 < op.num_bufs; b++) {
                    was_read[op.buf_indices[b]] = 1;
                }
                written[op.buf_indices[op.num_bufs - 1]] = 1;
            }
        }
        if (nbufs > 512) {
            free(written);
            free(was_read);
        }
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status == MTLCommandBufferStatusError) {
            if (getenv("JACOBI_LOGS")) {
                fprintf(stderr, "jacobi metal4 command buffer error: %s\n",
                        cb.error ? [[cb.error localizedDescription] UTF8String] : "unknown");
            }
            return 0;
        }
        return 1;
    }
}

void jacobi_metal_free(void *prog_ptr) {
    JacobiMetalProgram *prog = static_cast<JacobiMetalProgram *>(prog_ptr);
    if (prog) {
        delete prog;
    }
}

} // extern "C"
