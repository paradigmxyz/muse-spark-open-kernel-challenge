// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Patrick Steele <p@psteele.net>, <patrick@hyperprior.net>
// Licensed under the Apache License, Version 2.0 (http://www.apache.org/licenses/LICENSE-2.0).

// Host-side helpers shared by the Muse Spark JIT kernels (qkv_prep.cuh, muse_verify_attn_sm90.cuh): shape, dtype and
// stride checks on tvm-ffi tensor views and optional-argument unpacking for their entry points. No device code.

#pragma once
#include <sgl_kernel/tensor.h>

#include <tvm/ffi/optional.h>

#include <utility>
namespace sglang::muse_host {
using TensorView = tvm::ffi::TensorView;
using OptionalTensor = tvm::ffi::Optional<TensorView>;
using Shape = std::initializer_list<host::details::SizeRef>;
template <typename Element>
Element* tensor_data(TensorView tensor) {
	return static_cast<Element*>(tensor.data_ptr());
}
template <typename... Elements>
void check_tensor(TensorView tensor, host::SymbolicDevice& device, Shape shape, Shape strides = {}) {
	auto matcher = host::TensorMatcher(shape);
	if (strides.size()) std::move(matcher).with_strides(strides);
	std::move(matcher).with_dtype<Elements...>().template with_device<kDLCUDA>(device).verify(tensor);
}
}  // namespace sglang::muse_host
