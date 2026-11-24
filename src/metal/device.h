// minillm-metal — device.h
//
// A thin C++ face on Metal: a device, shared-memory buffers, kernels compiled
// from MSL source at run time, and a Batch that records dispatches into one
// command buffer. No Objective-C type appears here, so everything above this
// layer is plain C++20; device.mm is the only Objective-C++ file.
//
// Why run-time compilation: this machine has no offline `metal` compiler
// (`xcrun metal` fails without full Xcode), so the kernels in kernels/*.metal
// are embedded in the binary as source (cmake/embed_msl.cmake) and compiled
// with MTLDevice newLibraryWithSource on first use. Options: MSL 3.2, safe
// math, precise math functions — correctness first; a kernel that wants a
// fast:: function asks for it by name.
//
// Memory: every buffer is MTLStorageModeShared. On Apple silicon the CPU and
// GPU share physical memory, so data() is a CPU pointer to the very bytes the
// GPU reads, and tests compare GPU output in place, without a copy.

#ifndef MINILLM_METAL_DEVICE_H
#define MINILLM_METAL_DEVICE_H

#include <cstddef>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <vector>

namespace minillm::metal {

/// Anything Metal reports: no device, a compile error (with the compiler's
/// log), a missing function, a failed command buffer.
class Error : public std::runtime_error {
 public:
  using std::runtime_error::runtime_error;
};

struct Size3 {
  std::uint64_t x = 1;
  std::uint64_t y = 1;
  std::uint64_t z = 1;
};

/// A shared-storage MTLBuffer. Copies share the buffer.
class Buffer {
 public:
  Buffer() = default;
  bool empty() const { return impl_ == nullptr; }
  std::size_t size() const;
  /// CPU pointer to the buffer's contents (shared storage: the GPU's bytes).
  void* data() const;
  template <class T>
  T* data_as() const {
    return static_cast<T*>(data());
  }

 private:
  friend class Device;
  friend class Batch;
  struct Impl;
  std::shared_ptr<Impl> impl_;
};

/// A compute pipeline: one kernel function, ready to dispatch.
class Pipeline {
 public:
  Pipeline() = default;
  bool empty() const { return impl_ == nullptr; }
  const std::string& name() const;
  /// maxTotalThreadsPerThreadgroup for this kernel (register pressure can
  /// make it smaller than the device's 1024).
  std::uint32_t max_threads() const;
  /// threadExecutionWidth: the SIMD-group width, 32 on Apple GPUs.
  std::uint32_t simd_width() const;
  /// Threadgroup memory the kernel declares statically, in bytes.
  std::size_t static_threadgroup_memory() const;

 private:
  friend class Library;
  friend class Batch;
  struct Impl;
  std::shared_ptr<Impl> impl_;
};

/// A compiled MSL library.
class Library {
 public:
  Library() = default;
  bool empty() const { return impl_ == nullptr; }
  /// The pipeline for kernel `function`. Throws Error if the library has no
  /// such function or the pipeline cannot be built.
  Pipeline pipeline(std::string_view function) const;

 private:
  friend class Device;
  struct Impl;
  std::shared_ptr<Impl> impl_;
};

class Batch;

/// The system's default Metal device, its command queue, and the embedded
/// kernel library.
class Device {
 public:
  /// Throws Error if the machine has no Metal device.
  Device();
  ~Device();
  Device(Device&&) noexcept;
  Device& operator=(Device&&) noexcept;
  Device(const Device&) = delete;
  Device& operator=(const Device&) = delete;

  std::string name() const;
  /// recommendedMaxWorkingSetSize: how much the GPU may use without paging.
  std::uint64_t max_working_set_bytes() const;
  std::uint64_t max_buffer_bytes() const;
  std::uint32_t max_threadgroup_memory_bytes() const;

  /// A zero-filled shared buffer. bytes == 0 allocates one byte, so a Buffer
  /// is never empty() after this. Throws Error if Metal refuses.
  Buffer alloc(std::size_t bytes) const;
  /// A shared buffer holding a copy of `bytes` bytes at `data`.
  Buffer upload(const void* data, std::size_t bytes) const;

  /// A shared scratch buffer of at least `bytes`, owned by the Device and
  /// reused by every caller (it grows, never shrinks). For kernels' transient
  /// partial results: dispatches in a serial Batch run in order, so two ops
  /// in one batch can use it one after the other. Not for anything that must
  /// survive past the next op that uses it.
  Buffer scratch(std::size_t bytes);

  /// Compiles MSL source (MSL 3.2, safe math, precise functions). Throws
  /// Error carrying the compiler's diagnostics if it does not compile.
  Library compile(std::string_view source) const;

  /// The pipeline for `function` in the embedded kernel library
  /// (kernels/*.metal), which is compiled on the first call. Pipelines are
  /// cached by name; the reference stays valid for the Device's lifetime.
  const Pipeline& kernel(std::string_view function);
  /// Wall time the embedded library took to compile, in seconds (0 before
  /// the first kernel() call).
  double kernel_library_compile_seconds() const;

  /// A new command buffer with one compute encoder, ready to record.
  Batch batch() const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

/// One command buffer with one serial compute encoder. Record dispatches,
/// then commit() and wait(), or run() for both. Dispatches in a Batch execute
/// in order, each seeing the previous one's writes (MTLDispatchTypeSerial).
class Batch {
 public:
  ~Batch();
  Batch(Batch&&) noexcept;
  Batch& operator=(Batch&&) noexcept;
  Batch(const Batch&) = delete;
  Batch& operator=(const Batch&) = delete;

  void set_pipeline(const Pipeline& pipeline);
  /// Throws Error unless offset < buffer.size(), Metal's own rule.
  void set_buffer(std::uint32_t index, const Buffer& buffer, std::size_t offset = 0);
  /// Small constant data (setBytes; Metal's limit is 4 KiB). Throws Error if
  /// data is null, which Metal forbids even for 0 bytes.
  void set_bytes(std::uint32_t index, const void* data, std::size_t bytes);
  template <class T>
  void set_value(std::uint32_t index, const T& value) {
    static_assert(std::is_trivially_copyable_v<T>);
    set_bytes(index, &value, sizeof(T));
  }
  /// Dynamic threadgroup memory for [[threadgroup(index)]].
  void set_threadgroup_memory(std::uint32_t index, std::size_t bytes);

  /// dispatchThreadgroups: `groups` threadgroups of `group_size` threads.
  /// Both dispatch calls throw std::invalid_argument, naming the pipeline,
  /// if group_size has a zero extent or more threads than the pipeline's
  /// max_threads() (outside the debug layer Metal would silently skip the
  /// kernel), and Error if no pipeline is set. An empty grid records nothing.
  void dispatch_groups(Size3 groups, Size3 group_size);
  /// dispatchThreads: exactly `threads` threads (partial edge groups allowed).
  void dispatch_threads(Size3 threads, Size3 group_size);

  /// Ends encoding and submits. Recording after commit() throws Error.
  void commit();
  /// Blocks until the GPU is done. Throws Error if the command buffer failed.
  void wait();
  /// commit() then wait().
  void run();

  /// GPU execution time of the whole command buffer (GPUEndTime -
  /// GPUStartTime), valid after wait().
  double gpu_seconds() const;
  /// Dispatches recorded so far.
  std::size_t dispatches() const;

  /// From now on (or, with false, no longer), record the pipeline name of
  /// every dispatch, so a benchmark or a test can see which kernels an op
  /// launched. Off by default, so the forward pass does not pay for it (a
  /// reference-count update per set_pipeline is all it costs then).
  void log_dispatches(bool on = true);
  /// The pipeline name of each dispatch recorded while logging was on, in
  /// order.
  const std::vector<std::string>& dispatch_log() const;

 private:
  friend class Device;
  Batch();
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace minillm::metal

#endif  // MINILLM_METAL_DEVICE_H
