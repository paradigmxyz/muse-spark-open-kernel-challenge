// Python bindings of the okc MoE module (moe_dec.cu: decode / verify family; moe_pf.cu: prefill family).
#include <torch/extension.h>

void moe_dec_forward(at::Tensor x, at::Tensor ids, at::Tensor tw, at::Tensor w13, at::Tensor gs13, at::Tensor w2,
                     at::Tensor gs2, at::Tensor pw1, at::Tensor out, at::Tensor info, at::Tensor route_tok,
                     at::Tensor pos_of, at::Tensor inter, at::Tensor y, at::Tensor xs, at::Tensor err, int64_t ls,
                     int64_t variant, int64_t hot, int64_t routed, double eps, bool std_order);
void moe_route(at::Tensor ids, at::Tensor ls, at::Tensor info, at::Tensor route_tok, at::Tensor pos_of,
               at::Tensor local_ids);
void moe_prep(at::Tensor x, at::Tensor w, double eps, at::Tensor xp);
void moe_pf_route(at::Tensor ids, at::Tensor local_start, at::Tensor info, at::Tensor route_tok, at::Tensor pos_of,
                  at::Tensor scr);
void moe_pf_norm_gather(at::Tensor x, at::Tensor w1, double eps, at::Tensor pos_of, at::Tensor xs);
void moe_pf_gemm(int64_t mode, at::Tensor act, at::Tensor wrec, at::Tensor gs, at::Tensor info, at::Tensor out,
                 at::Tensor err);
void moe_pf_moe2(at::Tensor xs, at::Tensor w13, at::Tensor gs13, at::Tensor inter, at::Tensor w2, at::Tensor gs2,
                 at::Tensor y, at::Tensor info, at::Tensor sync, int64_t a, int64_t b, int64_t c, at::Tensor err);
void moe_pf_combine(at::Tensor y, at::Tensor pos_of, at::Tensor tw, at::Tensor w1, double eps, at::Tensor out);

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("moe_dec_forward", &moe_dec_forward, "okc MoE decode-family forward");
  m.def("moe_route", &moe_route, "okc MoE routing ahead");
  m.def("moe_prep", &moe_prep, "okc MoE pre-expert RMSNorm into the permuted K order");
  m.def("moe_pf_route", &moe_pf_route, "okc MoE prefill: multi-CTA routing");
  m.def("moe_pf_norm_gather", &moe_pf_norm_gather, "okc MoE prefill: pre-expert norm + gather by expert");
  m.def("moe_pf_gemm", &moe_pf_gemm, "okc MoE prefill: two-launch 256-route grouped GEMM");
  m.def("moe_pf_moe2", &moe_pf_moe2, "okc MoE prefill: hybrid fused gate/up + down");
  m.def("moe_pf_combine", &moe_pf_combine, "okc MoE prefill: post-expert norm + weighted sum");
}
