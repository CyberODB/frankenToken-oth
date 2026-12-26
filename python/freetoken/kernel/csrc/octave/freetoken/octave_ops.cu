// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
// tvm-ffi bindings for the vendored vLLM Octave RDNA4 kernels. They replace vLLM's
// csrc/attention/octave_rdna4/torch_bindings.cpp (TORCH_LIBRARY_FRAGMENT(_C)) and keep its
// argument order and checks. The caller allocates every output and scratch buffer, so the
// ops are safe to capture in a graph; kernels run on the stream tvm-ffi reports for the device.

#include <hip/hip_runtime.h>

#include <tvm/ffi/container/tensor.h>
#include <tvm/ffi/error.h>
#include <tvm/ffi/extra/c_env_api.h>
#include <tvm/ffi/function.h>
#include <tvm/ffi/optional.h>

#include <cstdint>
#include <sstream>

#include "../octave_rdna4/kernels.h"

using tvm::ffi::Optional;
using tvm::ffi::TensorView;

namespace {

using namespace octave_rdna4;
constexpr int kHeadDim = 256;

#define OCT_CHECK(cond, msg)                                  \
  do {                                                        \
    if (!(cond)) TVM_FFI_THROW(ValueError) << "octave: " << msg; \
  } while (0)

bool is_dtype(const TensorView& t, uint8_t code, uint8_t bits) {
  return t.dtype().code == code && t.dtype().bits == bits && t.dtype().lanes == 1;
}
bool is_half(const TensorView& t) { return is_dtype(t, kDLFloat, 16); }
bool is_bf16(const TensorView& t) { return is_dtype(t, kDLBfloat, 16); }

template <typename T = void>
T* ptr(const TensorView& t) {
  return reinterpret_cast<T*>(static_cast<char*>(t.data_ptr()) + t.byte_offset());
}

bool same_device(const TensorView& a, DLDevice d) {
  return a.device().device_type == d.device_type && a.device().device_id == d.device_id;
}

bool contiguous(const TensorView& t) {
  int64_t expect = 1;
  for (int i = t.ndim() - 1; i >= 0; --i) {
    if (t.size(i) != 1 && t.stride(i) != expect) return false;
    expect *= t.size(i);
  }
  return true;
}

struct Guard {
  int prev = 0;
  explicit Guard(DLDevice d) {
    OCT_CHECK(d.device_type == kDLROCM, "tensors must be on a ROCm device");
    (void)hipGetDevice(&prev);
    if (prev != d.device_id) (void)hipSetDevice(d.device_id);
  }
  ~Guard() { (void)hipSetDevice(prev); }
};

hipStream_t stream_of(DLDevice d) {
  return static_cast<hipStream_t>(TVMFFIEnvGetStream(d.device_type, d.device_id));
}

Activation activation(const TensorView& t, DLDevice d, bool bf16) {
  OCT_CHECK(same_device(t, d) && (bf16 ? is_bf16(t) : is_half(t)) && t.ndim() == 3 &&
                t.size(2) == kHeadDim && t.stride(2) == 1,
            "expected (tokens, heads, 256) fp16 or bf16 on one ROCm device");
  return {ptr(t), t.stride(0), t.stride(1)};
}

PagedCache paged_cache(const TensorView& t, DLDevice d, int64_t fmt) {
  const int slot_bytes = cache_slot_bytes(fmt);
  OCT_CHECK(slot_bytes > 0, "unsupported RDNA4 Octave format " << fmt);
  OCT_CHECK(same_device(t, d) && is_dtype(t, kDLUInt, 8) && t.ndim() == 4 &&
                t.size(3) == slot_bytes && t.size(1) > 0 && t.size(2) > 0 && t.stride(3) == 1 &&
                t.stride(0) % 4 == 0 && t.stride(1) % 4 == 0 && t.stride(2) % 4 == 0 &&
                reinterpret_cast<uintptr_t>(ptr(t)) % 4 == 0,
            "expected aligned uint8 cache view (pages, kv heads, page size, slot)");
  return {ptr<uint8_t>(t), t.stride(0), t.stride(1), t.stride(2), static_cast<int>(t.size(2)),
          static_cast<int>(t.size(1))};
}

template <typename T>
T* vector_data(const TensorView& t, int64_t length, DLDevice d, uint8_t code, uint8_t bits) {
  OCT_CHECK(t.ndim() == 1 && t.size(0) == length && (length <= 1 || t.stride(0) == 1) &&
                same_device(t, d) && is_dtype(t, code, bits),
            "expected a contiguous vector with " << length << " entries");
  return ptr<T>(t);
}

const int32_t* i32_vec(const TensorView& t, int64_t n, DLDevice d) {
  return vector_data<const int32_t>(t, n, d, kDLInt, 32);
}
const int64_t* i64_vec(const TensorView& t, int64_t n, DLDevice d) {
  return vector_data<const int64_t>(t, n, d, kDLInt, 64);
}

const uint32_t* sign_words(const TensorView& signs, DLDevice d) {
  return reinterpret_cast<const uint32_t*>(i32_vec(signs, kHeadDim / 32, d));
}

const int32_t* int_rows(const TensorView& t, DLDevice d, const char* name) {
  OCT_CHECK(t.ndim() == 2 && t.stride(1) == 1 && is_dtype(t, kDLInt, 32) && same_device(t, d),
            "expected " << name << " with contiguous int32 rows");
  return ptr<const int32_t>(t);
}

void check_buffer(const TensorView& t, std::initializer_list<int64_t> shape, uint8_t code,
                  uint8_t bits, DLDevice d, const char* name) {
  bool ok = t.ndim() == static_cast<int>(shape.size()) && is_dtype(t, code, bits) &&
            same_device(t, d) && contiguous(t);
  int i = 0;
  for (int64_t s : shape) ok = ok && t.size(i++) == s;
  OCT_CHECK(ok, "bad buffer " << name);
}

Shadow shadow_table(const TensorView& table, const TensorView& tags, const TensorView* locks,
                    DLDevice d, bool bf16, int64_t heads) {
  OCT_CHECK(table.ndim() == 3, "expected a 3D exact K/V table");
  const int64_t entries = table.size(0);
  OCT_CHECK(entries > 0 && (entries & (entries - 1)) == 0,
            "expected a power-of-two exact K/V table");
  check_buffer(table, {entries, heads, 2 * kHeadDim}, bf16 ? kDLBfloat : kDLFloat, 16, d,
               "exact K/V table");
  return {ptr(table), const_cast<int32_t*>(i32_vec(tags, entries, d)),
          locks ? const_cast<int32_t*>(i32_vec(*locks, entries, d)) : nullptr,
          static_cast<int>(entries)};
}

struct AttentionInputs {
  Activation query;
  PagedCache cache;
  const int32_t* table;
  const uint32_t* signs;
  float* out;
  float* partials;
  int tokens, heads;
  bool bf16;
  DLDevice device;
};

AttentionInputs attention_inputs(const TensorView& out, const TensorView& query,
                                 const TensorView& cache, const TensorView& table,
                                 const Optional<TensorView>& scratch, const TensorView& signs,
                                 int64_t splits, int64_t fmt, int max_splits) {
  const DLDevice d = query.device();
  const bool bf16 = is_bf16(query);
  const auto q = activation(query, d, bf16);
  const auto pages = paged_cache(cache, d, fmt);
  const int64_t tokens = query.size(0), heads = query.size(1);
  OCT_CHECK(heads > 0 && heads % pages.heads == 0 && splits >= 1 && splits <= max_splits,
            "invalid GQA group or split count");
  check_buffer(out, {tokens, heads, kHeadDim}, kDLFloat, 32, d, "out (fp32)");
  float* partials = nullptr;
  if (splits > 1) {
    OCT_CHECK(scratch.has_value(), "split attention requires scratch");
    check_buffer(scratch.value(), {tokens, heads, splits, kHeadDim + 2}, kDLFloat, 32, d,
                 "scratch");
    partials = ptr<float>(scratch.value());
  }
  return {q,         pages, int_rows(table, d, "page table"), sign_words(signs, d), ptr<float>(out),
          partials,  static_cast<int>(tokens), static_cast<int>(heads), bf16, d};
}

void check_launch(int status) {
  if (status != hipSuccess)
    TVM_FFI_THROW(RuntimeError) << "RDNA4 Octave launch failed: "
                                << hipGetErrorString(static_cast<hipError_t>(status));
}

int64_t slot_bytes(int64_t fmt) { return cache_slot_bytes(fmt); }

void cache_store(TensorView key, TensorView value, TensorView cache, TensorView slot_mapping,
                 TensorView signs, int64_t fmt, bool use_geometry) {
  const DLDevice d = key.device();
  const bool bf16 = is_bf16(key);
  const auto k = activation(key, d, bf16), v = activation(value, d, bf16);
  const auto pages = paged_cache(cache, d, fmt);
  const int64_t tokens = slot_mapping.numel();
  OCT_CHECK(key.size(0) == value.size(0) && key.size(1) == value.size(1) &&
                key.size(1) == pages.heads && tokens <= key.size(0),
            "cache head count or slot count does not match K/V");
  if (tokens == 0) return;
  Guard g(d);
  const auto launch = use_geometry ? geometry::launch_store : launch_store;
  check_launch(launch(k, v, pages, i64_vec(slot_mapping, tokens, d), sign_words(signs, d),
                      static_cast<int>(tokens), bf16, static_cast<int>(fmt), stream_of(d)));
}

void decode(TensorView out, TensorView query, TensorView cache, TensorView table,
            TensorView q_to_req, TensorView q_to_klen, Optional<TensorView> scratch,
            TensorView signs, double scale, int64_t splits, int64_t fmt, bool use_geometry) {
  const auto x = attention_inputs(out, query, cache, table, scratch, signs, splits, fmt, 256);
  if (x.tokens == 0) return;
  Guard g(x.device);
  const auto launch = use_geometry ? geometry::launch_decode : launch_decode;
  check_launch(launch(x.out, x.partials, x.query, x.cache, x.table, table.stride(0),
                      i32_vec(q_to_req, x.tokens, x.device), i32_vec(q_to_klen, x.tokens, x.device),
                      x.signs, x.tokens, x.heads, static_cast<int>(splits),
                      static_cast<float>(scale), x.bf16, static_cast<int>(fmt),
                      stream_of(x.device)));
}

void prefill(TensorView out, TensorView query, TensorView key, TensorView value, TensorView cache,
             TensorView table, TensorView starts, TensorView lengths, Optional<TensorView> scratch,
             TensorView signs, double scale, int64_t splits, int64_t fmt, bool use_geometry) {
  const auto x = attention_inputs(out, query, cache, table, scratch, signs, splits, fmt, 256);
  const auto k = activation(key, x.device, x.bf16), v = activation(value, x.device, x.bf16);
  const int64_t requests = lengths.numel();
  OCT_CHECK(key.size(0) == x.tokens && key.size(1) == x.cache.heads &&
                value.size(0) == key.size(0) && value.size(1) == key.size(1),
            "expected one unquantized chunk K/V row per query");
  OCT_CHECK(requests == table.size(0) && (x.tokens == 0 || requests > 0),
            "prefill sequence lengths must match the page table");
  if (x.tokens == 0) return;
  Guard g(x.device);
  const auto launch = use_geometry ? geometry::launch_prefill : launch_prefill;
  check_launch(launch(x.out, x.partials, x.query, k, v, x.cache, x.table, table.stride(0),
                      i32_vec(starts, requests + 1, x.device), i32_vec(lengths, requests, x.device),
                      static_cast<int>(requests), x.signs, x.tokens, x.heads,
                      static_cast<int>(splits), static_cast<float>(scale), x.bf16,
                      static_cast<int>(fmt), stream_of(x.device)));
}

void window_store(TensorView key, TensorView value, TensorView slot_mapping, TensorView positions,
                  TensorView wtab, TensorView wtags, TensorView wlocks, TensorView stab,
                  TensorView stags, TensorView slocks) {
  const DLDevice d = key.device();
  const bool bf16 = is_bf16(key);
  const auto k = activation(key, d, bf16), v = activation(value, d, bf16);
  const int64_t tokens = slot_mapping.numel(), heads = key.size(1);
  OCT_CHECK(key.size(0) == value.size(0) && key.size(1) == value.size(1) && tokens <= key.size(0),
            "exact K/V rows and slot counts must match");
  const auto recent = shadow_table(wtab, wtags, &wlocks, d, bf16, heads);
  const auto sinks = shadow_table(stab, stags, &slocks, d, bf16, heads);
  if (tokens == 0) return;
  Guard g(d);
  check_launch(geometry::launch_window_store(k, v, i64_vec(slot_mapping, tokens, d),
                                             i32_vec(positions, tokens, d), recent, sinks,
                                             static_cast<int>(tokens), static_cast<int>(heads),
                                             bf16, stream_of(d)));
}

void decode_sparse(TensorView out, TensorView query, TensorView cache, TensorView table,
                   TensorView q_to_req, TensorView indices, Optional<TensorView> scratch,
                   TensorView signs, double scale, int64_t splits, int64_t fmt,
                   Optional<TensorView> positions, Optional<TensorView> wtab,
                   Optional<TensorView> wtags, Optional<TensorView> stab,
                   Optional<TensorView> stags, bool direct) {
  const auto x = attention_inputs(out, query, cache, table, scratch, signs, splits, fmt, 1024);
  const auto* selected = int_rows(indices, x.device, "sparse index table");
  OCT_CHECK(indices.size(0) == x.tokens, "expected one sparse index row per query");
  const int32_t* position_data = nullptr;
  Shadow recent{}, sinks{};
  if (positions.has_value()) {
    OCT_CHECK(wtab.has_value() && wtags.has_value() && stab.has_value() && stags.has_value(),
              "exact sparse attention requires both tagged tables");
    position_data = i32_vec(positions.value(), x.tokens, x.device);
    recent = shadow_table(wtab.value(), wtags.value(), nullptr, x.device, x.bf16, x.cache.heads);
    sinks = shadow_table(stab.value(), stags.value(), nullptr, x.device, x.bf16, x.cache.heads);
  }
  if (x.tokens == 0) return;
  Guard g(x.device);
  check_launch(geometry::launch_decode_sparse(
      x.out, x.partials, x.query, x.cache, x.table, table.stride(0),
      static_cast<int>(table.size(1)), static_cast<int>(table.size(0)),
      static_cast<int>(cache.size(0)), i32_vec(q_to_req, x.tokens, x.device), selected,
      indices.stride(0), static_cast<int>(indices.size(1)), x.signs, position_data, recent, sinks,
      x.tokens, x.heads, static_cast<int>(splits), static_cast<float>(scale), x.bf16,
      static_cast<int>(fmt), stream_of(x.device), direct));
}

}  // namespace

TVM_FFI_DLL_EXPORT_TYPED_FUNC(slot_bytes, slot_bytes);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(cache_store, cache_store);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(decode, decode);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(prefill, prefill);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(window_store, window_store);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(decode_sparse, decode_sparse);
