// Python bindings of prefill_attn.cu
#include <torch/extension.h>
void pf_init(int64_t smem);
std::vector<int64_t> pf_attrs();
void pf_prep(torch::Tensor kc, torch::Tensor vc, torch::Tensor page_table, torch::Tensor seq_lens, torch::Tensor cu_q,
             int64_t page, int64_t window, torch::Tensor kt, torch::Tensor vt);
void pf_attn(torch::Tensor q, torch::Tensor kt, torch::Tensor vt, torch::Tensor seq_lens, torch::Tensor cu_q,
             torch::Tensor out, int64_t max_q, int64_t window, double c, double v_scale, int64_t smem, int64_t nsplit,
             torch::Tensor ws);

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("pf_init", torch::wrap_pybind_function(pf_init), "pf_init");
  m.def("pf_attrs", torch::wrap_pybind_function(pf_attrs), "pf_attrs");
  m.def("pf_prep", torch::wrap_pybind_function(pf_prep), "pf_prep");
  m.def("pf_attn", torch::wrap_pybind_function(pf_attn), "pf_attn");
}
