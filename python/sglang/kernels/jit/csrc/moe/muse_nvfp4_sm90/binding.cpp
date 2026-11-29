// Python binding of the SM90 NVFP4 routed-expert kernels (moe_big.cu, moe_prefill.cu).
#include <torch/extension.h>

int64_t max_ctas_per_sm(int64_t bs);
torch::Tensor make_tmaps(torch::Tensor xs, torch::Tensor inter);
void moe_big_forward(
    torch::Tensor x,
    torch::Tensor ids,
    torch::Tensor tw,
    torch::Tensor w13,
    torch::Tensor w2,
    torch::Tensor gs13,
    torch::Tensor gs2,
    torch::Tensor pw,
    torch::Tensor out,
    torch::Tensor inter,
    torch::Tensor ybuf,
    torch::Tensor sync,
    torch::Tensor xs,
    torch::Tensor tmaps,
    int64_t lstart,
    int64_t grid,
    bool det);
void pf_set_pdl(int64_t v);
void pf_count(torch::Tensor ids, int64_t offset, torch::Tensor slot, torch::Tensor cnt);
void pf_scatter(torch::Tensor x, torch::Tensor slot, torch::Tensor cnt, torch::Tensor xs);
void pf_gemm_pair(
    torch::Tensor xs,
    torch::Tensor inter,
    torch::Tensor y,
    torch::Tensor w13,
    torch::Tensor gs13,
    torch::Tensor w2,
    torch::Tensor gs2,
    torch::Tensor cnt,
    int64_t grid);
void pf_combine(
    torch::Tensor y, torch::Tensor gain, torch::Tensor slot, torch::Tensor cnt, torch::Tensor tw, torch::Tensor out);
int64_t ep_plan_bytes();
void ep_plan(torch::Tensor ids, torch::Tensor plan, int64_t gate_t, int64_t owner_cap);
void pf_count_ep(torch::Tensor ids, torch::Tensor slot, torch::Tensor cnt, torch::Tensor plan, int64_t rank);
void pf_gemm_pair_ep(
    torch::Tensor xs,
    torch::Tensor inter,
    torch::Tensor y,
    torch::Tensor w13,
    torch::Tensor gs13,
    torch::Tensor w2,
    torch::Tensor gs2,
    torch::Tensor cnt,
    int64_t grid,
    torch::Tensor plan,
    torch::Tensor ring13,
    torch::Tensor ring2,
    torch::Tensor gsf,
    torch::Tensor peers,
    torch::Tensor gs13_all,
    torch::Tensor gs2_all,
    int64_t rank,
    int64_t nfetch);
torch::Tensor ep_ipc_export(torch::Tensor t);
int64_t ep_ipc_open(torch::Tensor rec, int64_t device);

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("max_ctas_per_sm", &max_ctas_per_sm, "moe_big CTAs per SM at a row count");
  m.def("make_tmaps", &make_tmaps, "tensor maps of the shared xs / inter workspace");
  m.def("moe_big_forward", &moe_big_forward, "routed NVFP4 experts, one rank's partial sum");
  m.def("pf_set_pdl", &pf_set_pdl, "prefill: launch the combine as a programmatic dependent");
  m.def("pf_count", &pf_count, "prefill: per-expert pair counts and positions");
  m.def("pf_scatter", &pf_scatter, "prefill: token rows into expert-sorted rows");
  m.def("pf_gemm_pair", &pf_gemm_pair, "prefill: grouped W13 + SwiGLU and W2 GEMMs");
  m.def("pf_combine", &pf_combine, "prefill: post-expert norm and weighted sum per token");
  m.def("ep_plan_bytes", &ep_plan_bytes, "EP balance: bytes of the per-rank plan buffer");
  m.def("ep_plan", &ep_plan, "EP balance: histogram and plan of one prefill call");
  m.def("pf_count_ep", &pf_count_ep, "prefill: pair counts under an EP balance plan");
  m.def("pf_gemm_pair_ep", &pf_gemm_pair_ep, "prefill: the GEMM pair with fetched experts");
  m.def("ep_ipc_export", &ep_ipc_export, "EP balance: IPC record of a tensor's allocation");
  m.def("ep_ipc_open", &ep_ipc_open, "EP balance: map a peer's IPC record on this device");
}
