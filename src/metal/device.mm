// minillm-metal — device.mm: the only Objective-C++ in the repo.
//
// Every Metal object lives in a C++ Impl struct as an ARC-managed __strong
// id, so the C++ side never sees an Objective-C type and never retains or
// releases anything by hand.

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <chrono>
#include <cstring>
#include <map>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

#include "metal/device.h"
#include "metal/msl_sources.h"

namespace minillm::metal {
namespace {

NSString* ns(std::string_view s) {
  return [[NSString alloc] initWithBytes:s.data() length:s.size() encoding:NSUTF8StringEncoding];
}

std::string str(NSString* s) { return s == nil ? std::string() : std::string(s.UTF8String); }

std::string describe(NSError* error) {
  if (error == nil) return "(no error object)";
  return str(error.localizedDescription);
}

/// The embedded kernels as one translation unit: common.metal first, each
/// file behind a #line directive so compiler errors name the right file and
/// line.
std::string embedded_source() {
  std::string source;
  for (const msl::File& f : msl::files()) {
    source += "#line 1 \"";
    source += f.name;
    source += "\"\n";
    source.append(f.data, f.size);
    source += "\n";
  }
  return source;
}

}  // namespace

// ---------------------------------------------------------------------------
// Buffer
// ---------------------------------------------------------------------------

struct Buffer::Impl {
  id<MTLBuffer> buffer;
};

std::size_t Buffer::size() const { return impl_ ? static_cast<std::size_t>(impl_->buffer.length) : 0; }

void* Buffer::data() const { return impl_ ? impl_->buffer.contents : nullptr; }

// ---------------------------------------------------------------------------
// Pipeline and Library
// ---------------------------------------------------------------------------

struct Pipeline::Impl {
  id<MTLComputePipelineState> state;
  std::string name;
};

const std::string& Pipeline::name() const {
  static const std::string kEmpty;
  return impl_ ? impl_->name : kEmpty;
}

std::uint32_t Pipeline::max_threads() const {
  return impl_ ? static_cast<std::uint32_t>(impl_->state.maxTotalThreadsPerThreadgroup) : 0;
}

std::uint32_t Pipeline::simd_width() const {
  return impl_ ? static_cast<std::uint32_t>(impl_->state.threadExecutionWidth) : 0;
}

std::size_t Pipeline::static_threadgroup_memory() const {
  return impl_ ? static_cast<std::size_t>(impl_->state.staticThreadgroupMemoryLength) : 0;
}

struct Library::Impl {
  id<MTLDevice> device;
  id<MTLLibrary> library;
};

Pipeline Library::pipeline(std::string_view function) const {
  if (!impl_) throw Error("Library::pipeline: empty library");
  @autoreleasepool {
    id<MTLFunction> fn = [impl_->library newFunctionWithName:ns(function)];
    if (fn == nil) throw Error("Metal: no kernel named '" + std::string(function) + "' in the library");
    NSError* error = nil;
    id<MTLComputePipelineState> state = [impl_->device newComputePipelineStateWithFunction:fn
                                                                                     error:&error];
    if (state == nil) {
      throw Error("Metal: cannot build a pipeline for '" + std::string(function) +
                  "': " + describe(error));
    }
    Pipeline p;
    p.impl_ = std::make_shared<Pipeline::Impl>();
    p.impl_->state = state;
    p.impl_->name = std::string(function);
    return p;
  }
}

// ---------------------------------------------------------------------------
// Device
// ---------------------------------------------------------------------------

struct Device::Impl {
  id<MTLDevice> device;
  id<MTLCommandQueue> queue;
  std::mutex mutex;  // guards the two members below
  Library kernels;
  std::map<std::string, Pipeline, std::less<>> pipelines;
  double kernels_compile_seconds = 0.0;
  Buffer scratch;
};

Device::Device() : impl_(std::make_unique<Impl>()) {
  @autoreleasepool {
    impl_->device = MTLCreateSystemDefaultDevice();
    if (impl_->device == nil) throw Error("Metal: this machine has no Metal device");
    impl_->queue = [impl_->device newCommandQueue];
    if (impl_->queue == nil) throw Error("Metal: cannot create a command queue");
  }
}

Device::~Device() = default;
Device::Device(Device&&) noexcept = default;
Device& Device::operator=(Device&&) noexcept = default;

std::string Device::name() const { return str(impl_->device.name); }

std::uint64_t Device::max_working_set_bytes() const {
  return impl_->device.recommendedMaxWorkingSetSize;
}

std::uint64_t Device::max_buffer_bytes() const { return impl_->device.maxBufferLength; }

std::uint32_t Device::max_threadgroup_memory_bytes() const {
  return static_cast<std::uint32_t>(impl_->device.maxThreadgroupMemoryLength);
}

Buffer Device::alloc(std::size_t bytes) const {
  // The pool matters: creating the buffer leaves an autoreleased reference
  // to it, and a plain C++ main has no pool to drain, so without this one no
  // buffer was ever freed (measured: phys_footprint grew 200 MB per 200 MB
  // buffer allocated and dropped; with the pool it stays at 5 MB).
  @autoreleasepool {
    const std::size_t n = bytes == 0 ? 1 : bytes;
    id<MTLBuffer> buffer = [impl_->device newBufferWithLength:n options:MTLResourceStorageModeShared];
    if (buffer == nil) throw Error("Metal: cannot allocate a buffer of " + std::to_string(n) + " bytes");
    // newBufferWithLength zero-fills, but the documentation does not promise
    // it, so do it ourselves.
    std::memset(buffer.contents, 0, n);
    Buffer b;
    b.impl_ = std::make_shared<Buffer::Impl>();
    b.impl_->buffer = buffer;
    return b;
  }
}

Buffer Device::upload(const void* data, std::size_t bytes) const {
  Buffer b = alloc(bytes);
  if (bytes > 0) std::memcpy(b.data(), data, bytes);
  return b;
}

Buffer Device::scratch(std::size_t bytes) {
  std::lock_guard<std::mutex> lock(impl_->mutex);
  if (impl_->scratch.size() < bytes) impl_->scratch = alloc(bytes);
  return impl_->scratch;
}

Library Device::compile(std::string_view source) const {
  @autoreleasepool {
    MTLCompileOptions* options = [MTLCompileOptions new];
    options.languageVersion = MTLLanguageVersion3_2;
    options.mathMode = MTLMathModeSafe;
    options.mathFloatingPointFunctions = MTLMathFloatingPointFunctionsPrecise;
    NSError* error = nil;
    id<MTLLibrary> library = [impl_->device newLibraryWithSource:ns(source)
                                                         options:options
                                                           error:&error];
    if (library == nil) throw Error("Metal: MSL compilation failed:\n" + describe(error));
    Library lib;
    lib.impl_ = std::make_shared<Library::Impl>();
    lib.impl_->device = impl_->device;
    lib.impl_->library = library;
    return lib;
  }
}

const Pipeline& Device::kernel(std::string_view function) {
  std::lock_guard<std::mutex> lock(impl_->mutex);
  if (auto it = impl_->pipelines.find(function); it != impl_->pipelines.end()) return it->second;
  if (impl_->kernels.empty()) {
    const auto start = std::chrono::steady_clock::now();
    impl_->kernels = compile(embedded_source());
    impl_->kernels_compile_seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
  }
  Pipeline p = impl_->kernels.pipeline(function);
  return impl_->pipelines.emplace(std::string(function), std::move(p)).first->second;
}

double Device::kernel_library_compile_seconds() const {
  std::lock_guard<std::mutex> lock(impl_->mutex);
  return impl_->kernels_compile_seconds;
}

// ---------------------------------------------------------------------------
// Batch
// ---------------------------------------------------------------------------

struct Batch::Impl {
  id<MTLCommandBuffer> command_buffer;
  id<MTLComputeCommandEncoder> encoder;  // nil once committed
  bool committed = false;
  bool waited = false;
  std::size_t dispatches = 0;
  // The pipeline set last: dispatches are checked against its limit and
  // logged under its name.
  std::shared_ptr<Pipeline::Impl> pipeline;
  bool logging = false;
  std::vector<std::string> log;

  void dispatched() {
    ++dispatches;
    if (logging) log.push_back(pipeline ? pipeline->name : std::string("(no pipeline)"));
  }

  std::uint64_t pipeline_max_threads = 0;  // 0: no pipeline set yet

  id<MTLComputeCommandEncoder> recording() const {
    if (encoder == nil) throw Error("Batch: recording into a committed batch");
    return encoder;
  }

  /// Outside the debug layer Metal does not reject a threadgroup larger than
  /// the pipeline's maxTotalThreadsPerThreadgroup: the command buffer
  /// completes without an error and the kernel never runs, leaving its
  /// outputs as they were. So refuse it here, and before the empty-grid skip,
  /// so that a bad launch choice fails even when the grid is empty.
  void check_group(const char* what, Size3 group_size) const {
    if (pipeline_max_threads == 0) throw Error(std::string("Batch::") + what + ": no pipeline set");
    if (group_size.x == 0 || group_size.y == 0 || group_size.z == 0) {
      throw std::invalid_argument(std::string("Batch::") + what + ": pipeline '" + pipeline->name +
                                  "': a threadgroup extent is zero");
    }
    const std::uint64_t threads = group_size.x * group_size.y * group_size.z;
    if (threads > pipeline_max_threads) {
      throw std::invalid_argument(std::string("Batch::") + what + ": pipeline '" + pipeline->name + "': " +
                                  std::to_string(threads) + " threads per threadgroup is over its " +
                                  std::to_string(pipeline_max_threads) + " (maxTotalThreadsPerThreadgroup)");
    }
  }
};

Batch::Batch() : impl_(std::make_unique<Impl>()) {}

Batch Device::batch() const {
  @autoreleasepool {
    Batch b;
    b.impl_->command_buffer = [impl_->queue commandBuffer];
    if (b.impl_->command_buffer == nil) throw Error("Metal: cannot create a command buffer");
    b.impl_->encoder = [b.impl_->command_buffer computeCommandEncoderWithDispatchType:MTLDispatchTypeSerial];
    if (b.impl_->encoder == nil) throw Error("Metal: cannot create a compute encoder");
    return b;
  }
}

Batch::~Batch() {
  // An encoder must be ended before it is released, even if nothing is ever
  // committed; an uncommitted command buffer is then simply dropped.
  if (impl_ && impl_->encoder != nil) [impl_->encoder endEncoding];
}

Batch::Batch(Batch&&) noexcept = default;
Batch& Batch::operator=(Batch&&) noexcept = default;

void Batch::set_pipeline(const Pipeline& pipeline) {
  if (pipeline.empty()) throw Error("Batch::set_pipeline: empty pipeline");
  [impl_->recording() setComputePipelineState:pipeline.impl_->state];
  impl_->pipeline_max_threads = pipeline.impl_->state.maxTotalThreadsPerThreadgroup;
  impl_->pipeline = pipeline.impl_;
}

void Batch::set_buffer(std::uint32_t index, const Buffer& buffer, std::size_t offset) {
  if (buffer.empty()) throw Error("Batch::set_buffer: empty buffer at index " + std::to_string(index));
  // Metal requires offset < length (the debug layer asserts it), so not even
  // a zero-byte view at the very end of a buffer can be bound.
  if (offset >= buffer.size()) {
    throw Error("Batch::set_buffer: offset " + std::to_string(offset) + " at index " + std::to_string(index) +
                " is not inside the buffer's " + std::to_string(buffer.size()) + " bytes");
  }
  [impl_->recording() setBuffer:buffer.impl_->buffer offset:offset atIndex:index];
}

void Batch::set_bytes(std::uint32_t index, const void* data, std::size_t bytes) {
  // Metal requires non-nil bytes even for a length of 0 (the debug layer
  // asserts it).
  if (data == nullptr) throw Error("Batch::set_bytes: null data at index " + std::to_string(index));
  if (bytes > 4096) throw Error("Batch::set_bytes: " + std::to_string(bytes) + " bytes is over Metal's 4 KiB");
  [impl_->recording() setBytes:data length:bytes atIndex:index];
}

void Batch::set_threadgroup_memory(std::uint32_t index, std::size_t bytes) {
  // Metal requires a multiple of 16 bytes.
  [impl_->recording() setThreadgroupMemoryLength:(bytes + 15) / 16 * 16 atIndex:index];
}

void Batch::dispatch_groups(Size3 groups, Size3 group_size) {
  impl_->check_group("dispatch_groups", group_size);
  if (groups.x == 0 || groups.y == 0 || groups.z == 0) return;
  [impl_->recording() dispatchThreadgroups:MTLSizeMake(groups.x, groups.y, groups.z)
                     threadsPerThreadgroup:MTLSizeMake(group_size.x, group_size.y, group_size.z)];
  impl_->dispatched();
}

void Batch::dispatch_threads(Size3 threads, Size3 group_size) {
  impl_->check_group("dispatch_threads", group_size);
  if (threads.x == 0 || threads.y == 0 || threads.z == 0) return;
  [impl_->recording() dispatchThreads:MTLSizeMake(threads.x, threads.y, threads.z)
                threadsPerThreadgroup:MTLSizeMake(group_size.x, group_size.y, group_size.z)];
  impl_->dispatched();
}

void Batch::commit() {
  if (impl_->committed) throw Error("Batch::commit: already committed");
  [impl_->recording() endEncoding];
  impl_->encoder = nil;
  [impl_->command_buffer commit];
  impl_->committed = true;
}

void Batch::wait() {
  if (!impl_->committed) throw Error("Batch::wait: not committed");
  [impl_->command_buffer waitUntilCompleted];
  impl_->waited = true;
  if (impl_->command_buffer.status == MTLCommandBufferStatusError) {
    throw Error("Metal: command buffer failed: " + describe(impl_->command_buffer.error));
  }
}

void Batch::run() {
  commit();
  wait();
}

double Batch::gpu_seconds() const {
  if (!impl_->waited) throw Error("Batch::gpu_seconds: call wait() first");
  return impl_->command_buffer.GPUEndTime - impl_->command_buffer.GPUStartTime;
}

std::size_t Batch::dispatches() const { return impl_->dispatches; }

void Batch::log_dispatches(bool on) { impl_->logging = on; }

const std::vector<std::string>& Batch::dispatch_log() const { return impl_->log; }

}  // namespace minillm::metal
