// Python bindings of the experts' kernels (jit.NAME): r3.cu (r3.py) and moe_v3.cu (moe.py), on one expert bank.
#include <torch/extension.h>

void r3_route(torch::Tensor ids, torch::Tensor offs, torch::Tensor order, torch::Tensor inv, torch::Tensor items1,
              torch::Tensor items2, torch::Tensor light1, torch::Tensor light2, torch::Tensor meta, bool lpt);
void r3_gather(torch::Tensor h, torch::Tensor order, torch::Tensor offs, torch::Tensor x, int64_t top_k, torch::Tensor w,
               double eps);
void r3_gemm(torch::Tensor x, torch::Tensor w, torch::Tensor gs, torch::Tensor nw, torch::Tensor out,
             torch::Tensor out_rows, torch::Tensor items, torch::Tensor light_items, torch::Tensor meta, bool k1,
             int64_t ctas, int64_t so, int64_t light);
void r3_route_w2(torch::Tensor ids, torch::Tensor offs, torch::Tensor order, torch::Tensor inv, torch::Tensor items1,
                 torch::Tensor items2, torch::Tensor light1, torch::Tensor light2, torch::Tensor wl2, torch::Tensor meta,
                 bool lpt);
void r3_gemm_w2(torch::Tensor x, torch::Tensor w, torch::Tensor gs, torch::Tensor nw, torch::Tensor out,
                torch::Tensor out_rows, torch::Tensor items, torch::Tensor light_items, torch::Tensor wl2,
                torch::Tensor meta, int64_t ctas, int64_t so);
void moe3_forward_pf(torch::Tensor x, torch::Tensor ids, torch::Tensor w, torch::Tensor w13, torch::Tensor g13,
                     torch::Tensor w2, torch::Tensor g2, torch::Tensor nw, torch::Tensor h1, torch::Tensor counters,
                     torch::Tensor inter, torch::Tensor y, torch::Tensor pos, torch::Tensor out, int64_t local_start,
                     int64_t S1, int64_t S2, int64_t grid1, int64_t cfg, bool pdl);

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("r3_route", &r3_route, "the routes' counting sort by local expert and the GEMMs' items");
  m.def("r3_gather", &r3_gather, "the GEMMs' input rows in routed order (r3_route's programmatic dependent)");
  m.def("r3_gemm", &r3_gemm, "one R3 GEMM (K1: gate / up + SwiGLU; K2: down) over its items");
  m.def("r3_route_w2", &r3_route_w2, "r3_route with K2's whole 256-row tiles on a wide list (r3.WIDE_MIN_TOKENS)");
  m.def("r3_gemm_w2", &r3_gemm_w2, "K2 as a chain: the wide kernel's 256-row tiles, the main kernel, mlight2 (r3.WIDE_MIN_TOKENS)");
  m.def("moe3_forward_pf", &moe3_forward_pf, "the routed experts and their finalize on moe_v3 (routing, K1, K2, K3)");
}
