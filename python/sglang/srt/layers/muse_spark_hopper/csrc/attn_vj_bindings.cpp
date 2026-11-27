// Python binding of the verify attention (attn_vj.py): an extension of its own, so a failed build leaves the rest on.
#include <torch/extension.h>

using T_ = torch::Tensor;
void attn_vj_run(T_, T_, T_, T_, T_, T_, T_, T_, T_, T_, T_, T_, T_, int64_t, int64_t, int64_t, int64_t, int64_t,
                 int64_t, int64_t, int64_t, int64_t, int64_t, double, int64_t);

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("attn_vj", &attn_vj_run, "a verify step's attention layer in one launch (attn_vj.py)");
}
